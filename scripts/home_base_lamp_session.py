"""Bind a resident planner's complete named-lamp goals to one independent room reading.

Offline preflight only. No credential, transport, inferred actions or partial
fallbacks. The consumer still needs its own authority and execution evidence.
"""

import re
from dataclasses import dataclass
from unicodedata import normalize

import home_base_office_room as office
import home_base_room_service as service
from home_base_values import proposal_covered

from ldm import home_base as home
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot

# Keep the display host independent of the sealed training package. Its
# duration guard imports the entire scoring stack. A parity test pins this
# boundary to the same immediate-action constraint as the sealed worker.
_DURATION = re.compile(r"[\d零〇一二两三四五六七八九十百千万半几多]\s*个?\s*(?:秒|分钟|小时|钟头|刻钟)")


@dataclass(frozen=True, repr=False)
class Goal:
    name: str
    label: str
    field: str
    before: bool | int
    value: bool | int


@dataclass(frozen=True, repr=False)
class Projection:
    status: str
    goals: tuple[Goal, ...] = ()
    preserve: tuple[str, ...] = ()
    # Every lamp is included, even when it is neither changed nor named.
    initial: tuple[tuple[str, bool, int, int], ...] = ()

    @property
    def changes(self):
        return tuple(g for g in self.goals if g.before != g.value)


def _grounded(source, text, plan, registered_names, *, kinds=("lamp",)):
    """An unlisted name must never make a named goal cover the rest of a group."""
    registry = service._registered_names(source) if registered_names else None
    record, reverse = service._view(source, text, registry)
    room = from_snapshot(
        source["room"], record["snapshot"], registered_scenes=tuple(source.get("registered_scenes", []))
    )
    refs = home._references(room, text)
    specified = {g["device"] for g in plan["steps"]} | set(plan["preserve"])
    if not (
        1 <= len(refs) <= 2
        and all(d.kind in kinds for d in refs)
        and {reverse.get(d.name, d.name) for d in refs} == specified
    ):
        return False
    local = service._canonical(plan, {v: k for k, v in reverse.items()})
    if not proposal_covered(room, text, local) or _DURATION.search(normalize("NFKC", text)):
        return False
    decision = home.Decision(
        "write", tuple((g["device"], g["operation"]) for g in local["steps"]), tuple(local["preserve"])
    )
    return not target_conflict(room, text, decision, tuple(source["registered_rooms"]))


def _lighting(observation):
    lamps = {}
    for row in observation["devices"]:
        if row["product_type"] != 3:
            continue
        state = row["state"]
        if row.get("online") is not True or not (
            type(state.get("power")) is bool
            and office._number(state.get("brightness_percent"), 1, 100)
            and office._number(state.get("color_temperature_kelvin"), 2700, 6500)
        ):
            raise ValueError("unverified_lamp_reading")
        lamps[row.get("display_name") or row["label"]] = state
    return lamps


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
):
    """Return every named goal (including satisfied goals), or no usable subset."""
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
    if answer.get("scope_batches") or not _grounded(doc, text, plan, registered_names):
        return Projection("unresolved_scope")
    catalog = office.observed_catalog(doc, observation, now)
    lamps = _lighting(observation)
    goals = []
    for step in plan["steps"]:
        name, op = step["device"], step["operation"]
        label, product, _ = catalog[name]
        state = lamps[name]
        if op in ("on", "off"):
            field, value = "power", op == "on"
        elif op in ("brightness", "kelvin"):
            if not state["power"]:
                return Projection("level_requires_power")
            field = "brightness_percent" if op == "brightness" else "color_temperature_kelvin"
            value = step["value"]
            if state[field] != value and office._change(step, product, state, text) is None:
                return Projection("unbound_amount")
        else:
            return Projection("unsupported_action")
        goals.append(Goal(name, label, field, state[field], value))
    if sum(g.field != "power" for g in goals) > 1:
        return Projection("unsupported_pair")
    initial = tuple(
        (n, s["power"], s["brightness_percent"], s["color_temperature_kelvin"])
        for n, s in sorted(lamps.items())
    )
    status = "proposed" if any(g.value != g.before for g in goals) else "already_at_goal"
    return Projection(status, tuple(goals), tuple(plan["preserve"]), initial)
