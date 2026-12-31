"""Bind complete room-session proposals to native review inputs, offline only.

These selections carry neither permissions nor member votes. A group is never
inferred from a missing name. The planner must already have enumerated every
lamp. A scene's actions remain private to the independently pinned site registry.
"""

import re
from unicodedata import normalize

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
):
    """Return a native nomination for review or None. Do not dispatch this data.

    Verify the site's scope vetoes, registration, identity and independent
    member checks again at the consumer. The wire digest is not authentication.
    """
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
    if (
        plan["route"] != "write"
        or plan["preserve"]
        or answer.get("scope_batches")
        or _DURATION.search(normalize("NFKC", text))
    ):
        return None
    steps = plan["steps"]
    run = len(steps) == 1 and steps[0]["operation"] == "run"
    # A one- or two-endpoint plan could be a named power request. The current
    # protocol carries no independent all-room tag on the flattened steps.
    if not run and not (3 <= len(steps) <= 13 and {s["operation"] for s in steps} in ({"on"}, {"off"})):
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
    if {s["device"] for s in steps} != lamps.keys():
        return None
    return dict(
        target="group",
        group="全部灯具",
        action="turn_" + steps[0]["operation"],
        members=[catalog[s["device"]][0] for s in steps],
    )
