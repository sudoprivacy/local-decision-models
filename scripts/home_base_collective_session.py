"""Bind complete room-session proposals to native review inputs, offline only.

These selections carry neither permissions nor member votes. A group is never
inferred from a missing name. The planner must already have enumerated every
lamp. A scene's actions remain private to the independently pinned site registry.
"""

import re
from unicodedata import normalize

import home_base_lamp_family as sets
import home_base_office_room as office
import home_base_room_service as service
from home_base_lamp_session import _DURATION, _lighting
from home_base_values import proposal_covered

from ldm import home_base as home
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot


def _scene_id(doc, name, directory, revision):
    # directory is the *current* result of the native planner.catalog(policy).
    # revision comes from the caller's separate, pre-request registration.
    if (
        type(revision) is not str
        or not re.fullmatch("[0-9a-f]{64}", revision)
        or type(directory) is not dict
        or set(directory) != {"revision", "scenes"}
        or directory["revision"] != revision
        or type(directory["scenes"]) is not list
    ):
        raise ValueError("different_scene_directory")
    by_name = {}
    identities = set()
    for row in directory["scenes"]:
        if (
            type(row) is not dict
            or set(row) != {"name", "id", "description"}
            or not all(type(v) is str and v and v.strip() == v and v.isprintable() for v in row.values())
            or row["id"] in identities
            or row["name"] in by_name
        ):
            raise ValueError("ambiguous_scene")
        identities.add(row["id"])
        by_name[row["name"]] = row["id"]
    if set(doc.get("registered_scenes", [])) != by_name.keys() or name not in by_name:
        raise ValueError("different_scene_names")
    return by_name[name]


def _family_group(layout, doc, text, steps, catalog, selected_families):
    """Confirm a complete scoped vote. Never add a member to repair a proposal."""
    try:
        family = sets._find(layout, text, doc["registered_rooms"], shared_endings=True)
    except ValueError:
        return None
    if family is None or family.alias in ("灯具", "开关面板", "双路继电器"):
        return None
    names = {step["device"] for step in steps}
    if names != set(family.members):
        return None
    expected = {family.alias + str(i + 1) for i in range(len(family.members))}
    if expected == names:
        return "全部" + family.alias
    # A common ending is not a native numbered family. The plugin has a
    # separate explicit-subset format tied to the entire lamp inventory.
    if not selected_families or not all(name.endswith(family.alias) for name in names):
        return None
    return selected_group(names, [(label, name) for name, (label, pt, _) in catalog.items() if pt == 3])


def selected_group(names, inventory):
    """Encode an explicit subset in the native plugin's inventory-bound format."""
    inventory = sorted(inventory)
    if any(len(set(column)) != len(inventory) for column in zip(*inventory, strict=True)):
        return None
    if not 2 <= len(names) < len(inventory) <= 13:
        return None
    bits = sum(1 << index for index, (_, name) in enumerate(inventory) if name in names)
    if bits.bit_count() != len(names):
        return None
    digest = service.sha(service.encoded(inventory))[:24]
    return f"选定灯具/{digest}/{bits:x}"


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
    scene_directory=None,
    scene_revision=None,
    selected_families=False,
):
    """Return a native nomination for review or None. Do not dispatch this data.

    Verify the site's scope vetoes, registration, identity and independent
    member checks again at the consumer. The wire digest is not authentication.
    """
    if type(selected_families) is not bool:
        raise ValueError("invalid_family_mode")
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
    if plan["route"] != "write" or plan["preserve"] or _DURATION.search(normalize("NFKC", text)):
        return None
    steps = plan["steps"]
    scoped = bool(answer.get("scope_batches"))
    if scoped and not (registered_names and lamp_sets and room_options):
        return None
    run = len(steps) == 1 and steps[0]["operation"] == "run"
    # A one- or two-endpoint plan could be a named power request. The current
    # protocol carries no independent all-room tag on the flattened steps.
    if (scoped and run) or (
        not run
        and not (
            (2 if scoped else 3) <= len(steps) <= 13 and {s["operation"] for s in steps} in ({"on"}, {"off"})
        )
    ):
        return None

    layout = from_snapshot(room, doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", [])))
    proposal = home.Decision("write", tuple((s["device"], s["operation"]) for s in steps))
    if target_conflict(layout, text, proposal, tuple(doc["registered_rooms"])) or not proposal_covered(
        layout, text, plan
    ):
        return None
    spellings, _ = service._registered_names(doc)
    mentions = home._reference_spans(spellings, text)
    catalog = office.observed_catalog(doc, observation, now)
    if run:
        name = steps[0]["device"]
        if len(mentions) != 1 or mentions[0][2] != home.Device(name, "scene"):
            return None
        scene_id = _scene_id(doc, name, scene_directory, scene_revision)
        return dict(target="scene", action="run_scene", scene_id=scene_id, revision=scene_revision)
    if mentions:
        return None
    lamps = _lighting(observation)
    group = "全部灯具"
    if scoped:
        group = _family_group(layout, doc, text, steps, catalog, selected_families)
        if not group or not {s["device"] for s in steps} <= lamps.keys():
            return None
    else:
        if {s["device"] for s in steps} != lamps.keys():
            return None
        # A lost family vote cannot widen an explicitly named series to
        # the whole room, even when the proposal enumerates every light.
        aliases = tuple(home.Device(f.alias, "lamp") for f in sets._candidates(layout, shared_endings=True))
        if aliases and home._reference_spans(aliases, text):
            return None
    return dict(
        target="group",
        group=group,
        action="turn_" + steps[0]["operation"],
        members=[catalog[s["device"]][0] for s in steps],
    )
