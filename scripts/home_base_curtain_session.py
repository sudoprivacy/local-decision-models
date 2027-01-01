"""Offline review of a named curtain and optional lamp, never device dispatch.

Only an explicit Yeelight Pro LAN profile supplies the manufacturer's end
points. Physical installation direction is a separate site acceptance step.
A pause has no numeric goal and the pinned position interface cannot send it.
"""

from dataclasses import dataclass
from datetime import datetime

import home_base_lamp_session as lamps
import home_base_office_room as office
from home_base_prepare import encoded


@dataclass(frozen=True, repr=False)
class Pause:
    label: str
    current: int
    target: int
    observed_at: str


@dataclass(frozen=True, repr=False)
class Projection:
    status: str
    goals: tuple[lamps.Goal, ...] = ()
    pause: Pause | None = None

    @property
    def changes(self):
        return tuple(g for g in self.goals if g.before != g.value)


def project(
    request,
    answer,
    text,
    observation,
    *,
    source,
    catalog_pin,
    kit_pin,
    room,
    now,
    registered_names=False,
    lamp_sets=False,
    room_options=False,
    pro_lan=False,
):
    """Resolve the complete advisory plan or none. No fallback to a lamp-only write."""
    if type(pro_lan) is not bool:
        raise ValueError("invalid_curtain_profile")
    doc, plan = office.session_advice(
        request,
        answer,
        text,
        source,
        catalog_pin,
        kit_pin,
        registered_names,
        lamp_sets,
        room_options=room_options,
    )
    if doc["room"] != room:
        raise ValueError("different_request")
    if plan["route"] != "write":
        return Projection("not_immediate")
    if (
        plan["preserve"]
        or answer.get("scope_batches")
        or not lamps._grounded(doc, text, plan, registered_names, kinds=("curtain", "lamp"))
    ):
        return Projection("unresolved_scope")
    catalog = office.observed_catalog(doc, observation, now)
    steps = plan["steps"]
    curtains = [s for s in steps if catalog[s["device"]][1] == 6]
    if len(curtains) != 1:
        return Projection("unsupported_targets")
    step = curtains[0]
    name, op = step["device"], step["operation"]
    label = catalog[name][0]
    row = next(d for d in observation["devices"] if d["label"] == label)
    state = row["state"]
    before, target = state.get("position_percent"), state.get("target_position_percent")
    if (
        row.get("online") is not True
        or state.get("travel_calibrated") is not True
        or not office._number(before, 0, 100)
        or not office._number(target, 0, 100)
    ):
        return Projection("unverified_curtain")
    if op == "halt":
        if not pro_lan or len(steps) != 1:
            return Projection("unsupported_pause")
        # Never infer "already stopped" from a single pair of equal readings.
        return Projection(
            "pause_requires_action", pause=Pause(label, before, target, observation["observed_at"])
        )
    if before != target:
        return Projection("moving_curtain")
    if op == "position":
        value = step["value"]
    elif op in ("fully_open", "fully_closed") and pro_lan:
        # ha_yeelight_pro 002f8839, cover.py and projector/cover.py. A conflicting
        # direction in the fresh reading invalidates this specific profile.
        direction = state.get("fully_open_at_percent")
        if direction is not None and (type(direction) is not int or direction != 100):
            return Projection("conflicting_direction")
        value = 100 if op == "fully_open" else 0
    else:
        return Projection("unsupported_action")
    curtain = lamps.Goal(name, label, "position_percent", before, value)
    goals = []
    for member in steps:
        if member is step:
            goals.append(curtain)
            continue
        lamp, action = member["device"], member["operation"]
        if catalog[lamp][1] != 3 or action not in ("on", "off"):
            return Projection("unsupported_pair")
        level = lamps._lighting(observation)[lamp]["power"]
        goals.append(lamps.Goal(lamp, catalog[lamp][0], "power", level, action == "on"))
    status = "proposed" if any(g.value != g.before for g in goals) else "already_at_goal"
    return Projection(status, tuple(goals))


def _inventory(registration, observation):
    nodes = registration["read_nodes"]
    catalog = office._catalog(observation["devices"])
    room = registration["room_id"]
    if (
        type(room) is not int
        or room <= 0
        or any(
            type(n["room_id"]) is not int
            or n["room_id"] != room
            or type(n["product_type"]) is not int
            or type(n["node_id"]) is not int
            or n["node_id"] <= 0
            for n in nodes
        )
        or len(nodes) != len(catalog)
        or len({n["node_id"] for n in nodes}) != len(nodes)
        or {n["label"]: n["product_type"] for n in nodes} != {label: pt for label, pt, _ in catalog.values()}
    ):
        raise ValueError("ambiguous_site_identity")
    return catalog


def prepare(projection, *, planner, registration, policy, observation):
    """Exercise the original native member checks without registering or approving a scene."""
    if not projection.goals or projection.pause is not None:
        raise ValueError("no_position_proposal")
    # The pinned planner accepts only a room-wide curtain selector. Explicitly
    # require a singleton before calling it and check the resulting set again.
    rows = [r for r in observation["devices"] if r["product_type"] == 6]
    if len(rows) != 1:
        raise ValueError("ambiguous_curtain_scope")
    if any(
        type(policy.get(k)) is not str or not policy[k].strip() or registration.get(k) != policy[k]
        for k in ("actor", "thread")
    ):
        raise ValueError("different_site_binding")
    _inventory(registration, observation)
    steps = []
    expected = []
    for goal in projection.goals:
        if goal.field == "power":
            steps.append(dict(targets="named_lamps", goals={goal.label: goal.value}))
        elif goal.field == "position_percent" and goal.label == rows[0]["label"]:
            steps.append(dict(targets="room_curtains", goal=goal.value))
        else:
            raise ValueError("unsupported_member")
        expected.append((goal.label, goal.field, goal.value, goal.before))
    recipe = dict(id="offline-review", name="Offline review", steps=steps)
    result = planner.prepare(recipe, registration, policy, observation)
    actual = [
        (m["label"], m["property"], m["goal"], before)
        for m, before in zip(result["members"], result["observations"], strict=True)
    ]
    if actual != expected:
        raise ValueError("different_native_plan")
    return result


def audit_pause(pause, *, registration, expected_id, sent, ack, before, first, second, now):
    """Inspect a captured Pro pause, without creating commands or approving delivery.

    The caller binds the independently captured frames and target registration.
    Require two separate settled readings short of the old destination. This
    conservative test does not establish physical motion or its cause.
    """
    if not isinstance(pause, Pause) or pause.observed_at != before["observed_at"]:
        raise ValueError("different_pause_observation")
    catalog = _inventory(registration, before)
    entries = registration["read_nodes"]
    (node,) = (n for n in entries if n["label"] == pause.label and n["product_type"] == 6)
    if type(expected_id) is not int or expected_id <= 0:
        raise ValueError("invalid_pause_id")
    action = {"motorAdjust": {"type": "pause"}}
    expected = dict(
        id=expected_id, method="gateway_set.prop", nodes=[dict(id=node["node_id"], nt=2, action=action)]
    )
    if encoded(sent) != encoded(expected) or encoded(ack) != encoded(dict(id=expected_id, result="ok")):
        return "unverified_action"
    samples = before, first, second
    times = [datetime.fromisoformat(s["observed_at"]) for s in samples]
    if any(t.tzinfo is None for t in [*times, now]) or not times[0] < times[1] < times[2] <= now:
        return "unverified_time"
    if (now - times[0]).total_seconds() > 5 or (times[2] - times[1]).total_seconds() < 0.25:
        return "unverified_time"
    readings, rest = [], []
    for sample in samples:
        if office._catalog(sample["devices"]) != catalog:
            return "different_inventory"
        remaining = {}
        for row in sample["devices"]:
            state = dict(row["state"])
            if row["label"] == pause.label:
                pos = state.pop("position_percent", None)
                dest = state.pop("target_position_percent", None)
                if (
                    row.get("online") is not True
                    or state.get("travel_calibrated") is not True
                    or not office._number(pos, 0, 100)
                    or not office._number(dest, 0, 100)
                ):
                    return "unverified_readback"
                readings.append((pos, dest))
            remaining[row["label"]] = (row["online"], state)
        rest.append(encoded(remaining))
    if len(set(rest)) != 1:
        return "other_state_changed"
    if readings[0] != (pause.current, pause.target) or pause.current == pause.target:
        return "no_travel_evidence"
    position = readings[1][0]
    if readings[1] != readings[2] or readings[1][1] != position:
        return "unsettled"
    low, high = sorted((pause.current, pause.target))
    if not low <= position <= high or position == pause.target:
        return "unverified_interruption"
    return "stationary_before_target"
