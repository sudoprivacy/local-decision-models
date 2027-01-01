"""Count the effects of a sealed room proposal using the native site's local checks.

Run inside a read-only diagnostic process. The caller supplies its authenticated
binding, native room_scene module, independent observation and pre-request pins.
The result is deliberately incapable of carrying commands, handles or a grant.
"""

from dataclasses import dataclass

import home_base_collective_session as collective
import home_base_curtain_session as curtains
import home_base_lamp_session as lamps
import home_base_office_room as office

_FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


@dataclass(frozen=True)
class Review:
    path: str
    targets: int = 0
    changes: int = 0
    preserve: int = 0
    scene_approval_matches: bool | None = None


def _power_inventory(batch, policy, snapshot):
    if snapshot.get("absolute_lamp_power") is not True:
        raise ValueError("absolute_power_required")
    identities = set()
    for row in snapshot["devices"]:
        if row["product_type"] != 3:
            continue
        binding = snapshot["lamp_bindings"][row["display_name"]]
        grant = "room_named_lamp_control" if binding.get("target_handle") else "room_lamp_control"
        reference = batch.lamp_reference(row, binding, policy)
        if policy.get(grant) is not True or not reference or reference in identities:
            raise ValueError("unverified_lamp_registration")
        identities.add(reference)
    if not identities:
        raise ValueError("missing_lamps")


def review(
    request,
    answer,
    text,
    observation,
    *,
    native,
    policy,
    scene_revision,
    source,
    catalog_pin,
    kit_pin,
    room,
    now,
    selected_families=False,
    pro_curtain_registration=None,
):
    """Replay only. Never sign, call a model, open a ledger, submit or retry.

    A count of zero changes is meaningful only for an enumerated proposal.
    Unsupported writes are never treated as already satisfied. Native site
    errors propagate to the operator, who must discard the whole review.
    """
    opts = dict(source=source, catalog_pin=catalog_pin, kit_pin=kit_pin, room=room, now=now, **_FLAGS)
    doc, plan = office.session_advice(request, answer, text, source, catalog_pin, kit_pin, **_FLAGS)
    if room != doc["room"]:
        raise ValueError("different_request")
    if plan["route"] != "write":
        return Review(plan["route"])
    if policy.get("room_advice") is not True or policy.get("legacy_field_transport"):
        raise ValueError("native_room_required")
    office.observed_catalog(doc, observation, now)
    planner, batch = native.planner, native.room_batch
    directory = planner.catalog(policy)
    if directory["revision"] != scene_revision or sorted(s["name"] for s in directory["scenes"]) != sorted(
        doc.get("registered_scenes", [])
    ):
        raise ValueError("different_scene_directory")
    args = request, answer, text, observation
    nomination = collective.project(
        *args,
        scene_directory=directory,
        scene_revision=scene_revision,
        selected_families=selected_families,
        **opts,
    )
    if nomination is None:
        if pro_curtain_registration is not None and any(
            step["operation"] in ("position", "fully_open", "fully_closed", "halt") for step in plan["steps"]
        ):
            if planner.device_scope_issue(directory, text, dict(action="position")):
                raise ValueError("unrepresented_scene")
            proposal = curtains.project(*args, **opts, pro_lan=True)
            if proposal.pause is not None:
                return Review("unsupported_pause")
            if not proposal.goals:
                return Review("unsupported")
            if len(proposal.goals) == 2:
                _power_inventory(batch, policy, observation)
            curtains.prepare(
                proposal,
                planner=planner,
                registration=pro_curtain_registration,
                policy=policy,
                observation=observation,
            )
            path = "lamp_curtain" if len(proposal.goals) == 2 else "curtain"
            return Review(path, len(proposal.goals), len(proposal.changes))
        proposal = lamps.project(*args, **opts)
        if not proposal.goals or any(g.field != "power" for g in proposal.goals):
            return Review("unsupported")
        for goal in proposal.goals:
            if planner.device_scope_issue(
                directory, text, dict(action="turn_on" if goal.value else "turn_off")
            ):
                raise ValueError("unrepresented_scene")
        _power_inventory(batch, policy, observation)
        return Review("named_power", len(proposal.goals), len(proposal.changes), len(proposal.preserve))
    if policy.get("room_batch_control") is not True:
        raise ValueError("missing_batch_scope")
    if nomination["target"] == "scene":
        offer, selection = native.offer_and_frame(policy, observation, nomination)
        if planner.scene_scope_issue(offer["name"], text, observation):
            raise ValueError("unrepresented_device")
        return Review(
            "scene",
            offer["targets"],
            len(selection.frame["steps"]),
            scene_approval_matches=planner.approved_directly(policy, offer),
        )
    if nomination["target"] != "group" or observation.get("group_lamp_power") is not True:
        raise ValueError("group_power_required")
    if planner.device_scope_issue(directory, text, nomination) or batch.scope_issue(
        nomination, observation, text
    ):
        raise ValueError("unrepresented_target")
    members = batch.members(nomination, observation, policy)
    _power_inventory(batch, policy, observation)
    rows = {row["label"]: row for row in observation["devices"]}
    arrived = batch.at_goal_count(dict(nomination, members=members), rows)
    path = "all_power" if nomination["group"] == "全部灯具" else "numbered_power"
    if nomination["group"].startswith("选定灯具/"):
        path = "selected_power"
    return Review(path, len(members), len(members) - arrived)
