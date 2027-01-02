"""Replay verified whole-room suggestions into the *test* office observation protocol.

No model, signing, HTTP or device interface. The export is private test input.
The field fixture must still check its own policy and current room independently.
"""

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def export(inputs, proposals, output):
    """Audit both pinned files in full before producing a fixture for the MossWork interpreter."""
    import home_base_release_audit as audit
    from home_base_prepare import encoded, private_path

    private_path(output)
    records, replies = (audit._read(*pair) for pair in (inputs, proposals))
    rows = []
    for record, reply in zip(records, replies, strict=True):
        audit._validate_shape(reply)
        audit.quantities.checked(record, reply)
        plan = reply["plan"]
        if plan["mode"] != "advice" or plan["executed"] is not False:
            raise ValueError("advice_required")
        rows.append({"record": record, "plan": plan})
    payload = encoded(dict(format="office.loopback.v1", inputs=inputs[1], proposals=proposals[1], rows=rows))
    with output.open("xb") as stream:
        stream.write(payload)
    return _sha(payload)


def load_fixture(path, digest):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 33 * 1024 * 1024:
        raise ValueError("invalid_fixture")
    raw = path.read_bytes()
    if _sha(raw) != digest:
        raise ValueError("fixture_digest_mismatch")
    batch = json.loads(raw)
    if batch["format"] != "office.loopback.v1" or not batch["rows"]:
        raise ValueError("invalid_fixture")
    return batch["rows"]


def project_session(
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
    """Test one session reply against an independent observation. Never dispatch it.

    The caller supplies the original request (including its nonce), a trusted
    kit/catalog selection, and a separate source for the expected turn and room.
    The session digest checks correspondence, not provenance or user authority.
    """
    catalog, plan = session_advice(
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
    if lamp_sets and answer["scope_batches"]:
        return None
    record = dict(catalog, text=request["text"])
    return project(dict(record=record, plan=plan), text, observation, room=room, now=now)


def session_advice(
    request, answer, text, source, catalog_pin, kit_pin, registered_names, lamp_sets, *, room_options=False
):
    """Check the session and the caller's unmodified utterance before any adapter selects a shape."""
    import home_base_room_service as service

    # Only caller-owned configuration selects a protocol. Never infer it from the packet.
    if any(type(x) is not bool for x in (registered_names, lamp_sets, room_options)):
        raise ValueError("invalid_session_options")
    key = service.session_key(
        kit_pin,
        catalog_pin,
        registered_names=registered_names,
        lamp_sets=lamp_sets,
        room_options=room_options,
    )
    service._validate(request, key, lamp_sets=lamp_sets)
    plan = service.unpack(request, answer)["plan"]
    if text != request["text"]:
        raise ValueError("different_request")
    catalog = service.catalog(source, catalog_pin)
    if registered_names:
        service._view(catalog, text, service._registered_names(catalog))
    return catalog, plan


def _single_scope(doc, plan, text):
    """Veto conflicting addresses and quantities. Never pick a replacement."""
    from unicodedata import normalize

    import home_base_room_service as service
    from home_base_lamp_session import _DURATION
    from home_base_values import covered

    from ldm import home_base as home
    from ldm.home_base_scope import target_conflict
    from ldm.home_base_yeelight import from_snapshot

    if plan["preserve"] or len(plan["steps"]) != 1 or _DURATION.search(normalize("NFKC", text)):
        return False
    (step,) = plan["steps"]
    spellings, aliases = service._registered_names(doc)
    refs = home._reference_spans(spellings, text)
    if len(refs) != 1 or aliases[refs[0][2].name] != step["device"]:
        return False
    # Use the spelling the employee saw. A registered alias can include digits
    # that the channel and quantity checks must not mistake for arguments.
    view, _ = service._view(doc, text, (spellings, aliases))
    layout = from_snapshot(doc["room"], view["snapshot"])
    op = step["operation"]
    if "channel" in step:
        op += ":" + str(step["channel"])
    if "value" in step:
        op += ":" + str(step["value"])
    decision = home.Decision("write", ((refs[0][2].name, op),))
    return not target_conflict(layout, text, decision, tuple(doc["registered_rooms"])) and covered(
        layout, text, decision
    )


def employee_advice(request, answer, text, observation, *, source, catalog_pin, kit_pin, room, now):
    """Translate a registered planner response for a synthetic v6 employee turn.

    Only the plugin supplies the observation. A read uses that same observation,
    never model-supplied values. No authority, device client or signing here.
    """
    import home_base_read_session as reads

    doc, plan = session_advice(request, answer, text, source, catalog_pin, kit_pin, **reads._FLAGS)
    if doc["room"] != room:
        raise ValueError("different_request")
    if answer["scope_batches"] or "abstained" in plan:
        return None
    if plan["route"] == "write":
        if not _single_scope(doc, plan, text):
            return None
        return project(dict(record=dict(doc, text=text), plan=plan), text, observation, room=room, now=now)
    if reads._selected(doc, plan, text, room, answer["scope_batches"]) is None:
        return None

    catalog = observed_catalog(doc, observation, now)
    if plan["route"] == "inventory" and not plan["steps"]:
        target, action = "room", "list_devices"
    elif plan["route"] == "read" and len(plan["steps"]) == 1:
        (step,) = plan["steps"]
        if set(step) != {"device", "operation"} or step["device"] not in catalog:
            return None
        target, pt, _ = catalog[step["device"]]
        (row,) = (r for r in observation["devices"] if r["label"] == target)
        op = step["operation"]
        if row.get("online") is not True or op not in ("status", "lux", "motion"):
            return None
        if (pt == 138) != (op in ("lux", "motion")):
            return None
        if not reads._fields(row, op):
            return None
        if pt in (7, 13) and any(type(v) is not bool for v in row["state"]["channel_power"].values()):
            return None
        action = "read" if op == "status" else "read_" + op
    else:
        return None
    return dict(
        model="home-decision-9b",
        mode="advice",
        executed=False,
        inference_ms=round(plan["inference_ms"]),
        observed_at=observation["observed_at"],
        target=target,
        action=action,
    )


def registered_turn(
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
    scene_directory,
    scene_revision,
):
    """Map one plan onto a native employee turn, without granting or signing anything.

    The scene registry and authority stay on the employee side. Only the local
    plugin may expand a nomination, verify the member votes and decide whether
    to submit it. Never translate an unsupported multiple goal into a partial act.
    """
    import home_base_collective_session as collective
    import home_base_lamp_session as lamps

    opts = dict(source=source, catalog_pin=catalog_pin, kit_pin=kit_pin, room=room, now=now)
    flags = dict(registered_names=True, lamp_sets=True, room_options=True)
    doc, plan = session_advice(request, answer, text, source, catalog_pin, kit_pin, **flags)
    if doc["room"] != room:
        raise ValueError("different_request")
    if answer["scope_batches"] or plan["preserve"] or "abstained" in plan:
        return None
    if plan["route"] != "write":
        return employee_advice(request, answer, text, observation, **opts)
    if len(plan["steps"]) != 1:
        return None
    op = plan["steps"][0]["operation"]
    if op == "run":
        if scene_directory is None or scene_revision is None:
            return None
        selection = collective.project(
            request,
            answer,
            text,
            observation,
            **opts,
            **flags,
            scene_directory=scene_directory,
            scene_revision=scene_revision,
        )
        if selection is None or selection["target"] != "scene":
            return None
    elif op in ("on", "off"):
        if not _single_scope(doc, plan, text):
            return None
        proposal = lamps.project(request, answer, text, observation, **opts, **flags)
        if len(proposal.goals) != 1 or proposal.goals[0].field != "power":
            return None
        # Preserve even an already satisfied goal. The plugin reports the
        # no-op using the current read and never receives a fabricated ACK.
        selection = dict(target=proposal.goals[0].label, action="turn_" + op)
    else:
        return employee_advice(request, answer, text, observation, **opts)
    return dict(
        model="home-decision-9b",
        mode="advice",
        executed=False,
        inference_ms=round(plan["inference_ms"]),
        observed_at=observation["observed_at"],
        **selection,
    )


def registered_reply(request, answer, text, observation, *, source, catalog_pin, kit_pin, room, now, **scene):
    """Tell the plugin when a valid plan entails no submission on this route.

    A refusal, local handoff or unsupported compound plan is not a failed RPC.
    Keep the original route in the planner receipt. The legacy hold response
    only says there was no device command or booking. Integrity errors propagate.
    """
    config = dict(source=source, catalog_pin=catalog_pin, kit_pin=kit_pin, room=room, now=now)
    result = registered_turn(request, answer, text, observation, **config, **scene)
    if result is not None:
        return result
    # registered_turn has verified the request, plan and catalog. Never turn
    # an invalid or missing single-device selection into an apparent success.
    plan = answer["plan"]
    if plan["route"] not in ("stop", "mentor") and not (
        plan["route"] == "write" and (len(plan["steps"]) > 1 or plan["preserve"])
    ):
        return None
    from home_base_room_service import catalog

    observed_catalog(catalog(source, catalog_pin), observation, now)
    return dict(
        model="home-decision-9b",
        mode="advice",
        executed=False,
        inference_ms=round(plan["inference_ms"]),
        observed_at=observation["observed_at"],
        target=None,
        action="hold",
    )


def _catalog(devices):
    if type(devices) is not list or not devices:
        raise ValueError("missing_catalog")
    found = {}
    labels = set()
    for row in devices:
        label, pt = row["label"], row["product_type"]
        name = row.get("display_name") or label
        if (
            not all(type(v) is str and v.strip() == v and v for v in (name, label))
            or type(pt) is not int
            or pt not in (3, 6, 7, 13, 138)
            or name in found
            or label in labels
        ):
            raise ValueError("ambiguous_catalog")
        channels = ()
        if pt in (7, 13):
            powers = row["state"]["channel_power"]
            if not powers or any(k not in ("1", "2", "3", "4", "5", "6") for k in powers):
                raise ValueError("invalid_channel_map")
            channels = tuple(sorted(powers))
        found[name] = (label, pt, channels)
        labels.add(label)
    return found


def _number(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _change(step, pt, state, text):
    op = step["operation"]
    fields = set(step) - {"device", "operation"}
    if op in ("close", "open") and pt in (7, 13) and fields == {"channel"}:
        channel = step["channel"]
        if not _number(channel, 1, 2 if pt == 7 else 6):
            raise ValueError("invalid_channel")
        before = state["channel_power"].get(str(channel))
        goal = op == "close"
        if type(before) is not bool or before == goal:
            return None
        return {"action": op + "_contact", "room_contact": dict(channel=channel, before=before, goal=goal)}
    if op in ("backlight_on", "backlight_off") and pt in (7, 13) and not fields:
        before = state.get("backlight_on")
        goal = op == "backlight_on"
        if type(before) is not bool or before == goal:
            return None
        return {"action": op, "room_backlight": dict(before=before, goal=goal)}
    if fields != {"value"}:
        return None
    goal = step["value"]
    if op == "position" and pt == 6:
        before = state.get("position_percent")
        target = state.get("target_position_percent")
        if (
            not _number(before, 0, 100)
            or not _number(goal, 0, 100)
            or before == goal
            or state.get("travel_calibrated") is not True
            or type(target) is not int
            or target != before
        ):
            return None
        return {"action": "position", "curtain_position": dict(before=before, goal=goal)}
    if pt != 3 or state.get("power") is not True or op not in ("brightness", "kelvin"):
        return None
    level = op == "brightness"
    bounds = (1, 100) if level else (2700, 6500)
    before = state.get("brightness_percent" if level else "color_temperature_kelvin")
    if not _number(before, *bounds) or not _number(goal, *bounds) or before == goal:
        return None
    # The legacy signed interface requires a verbatim whole amount, including unit.
    pattern = r"(?<![\d.,+\-负])" + str(goal) + (r"%" if level else r"[Kk]") + r"(?![a-zA-Z0-9])"
    amounts = re.findall(pattern, text)
    if len(amounts) != 1:
        return None
    change = dict(before=before, goal=goal, literal=amounts[0])
    if level:
        change.update(mode="set", amount=goal)
        return dict(action="brighten" if goal > before else "dim", room_brightness=change)
    return dict(action="cooler" if goal > before else "warmer", room_kelvin=change)


def observed_catalog(record, observation, now):
    """Require a fresh observation of the same complete capability directory."""
    timestamp = datetime.fromisoformat(observation["observed_at"])
    if timestamp.tzinfo is None or now.tzinfo is None or not 0 <= (now - timestamp).total_seconds() <= 5:
        raise ValueError("stale_snapshot")
    catalog = _catalog(record["snapshot"]["devices"])
    if catalog != _catalog(observation["devices"]):
        raise ValueError("different_catalog")
    return catalog


def project(case, text, observation, *, room, now):
    """Return one representable typed change or None. Never flatten pairs or drop preservation."""
    plan, record = case["plan"], case["record"]
    if record["text"] != text or record["room"] != room:
        raise ValueError("different_request")
    if (
        plan["mode"] != "advice"
        or plan["executed"] is not False
        or plan["route"] != "write"
        or "abstained" in plan
        or plan["preserve"] != []
        or type(plan["steps"]) is not list
        or len(plan["steps"]) != 1
    ):
        return None
    cost = plan["inference_ms"]
    if type(cost) not in (float, int) or not math.isfinite(cost) or cost < 0:
        raise ValueError("invalid_latency")
    catalog = observed_catalog(record, observation, now)
    step = plan["steps"][0]
    target = step["device"]
    if step["operation"] == "run" and target in record.get("registered_scenes", ()):
        # A scene is a logical action. This adapter accepts one physical change only.
        return None
    if target not in catalog:
        raise ValueError("unknown_target")
    label, product, _ = catalog[target]
    (row,) = (d for d in observation["devices"] if d["label"] == label)
    if row.get("online") is not True:
        return None
    fields = _change(step, product, row["state"], text)
    if fields is None:
        return None
    return dict(
        model="home-decision-9b",
        mode="advice",
        executed=False,
        inference_ms=round(cost),
        observed_at=observation["observed_at"],
        target=label,
        **fields,
    )
