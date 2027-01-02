"""Resolve a room read against a fresh independent, locally authorised observation.

Never dispatch a decision, request another device, or export a raw room reading.
The caller, not the model, owns the status registration and observation window.
"""

import http.client
import json
import math
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import home_base_office_room as office
import home_base_registered_room as registered
import home_base_room_service as service

from ldm import home_base as home
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot

_FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


@dataclass(frozen=True, repr=False)
class Reading:
    name: str
    label: str
    operation: str
    fields: tuple[tuple[str, bool | int | float], ...]


@dataclass(frozen=True, repr=False)
class Answer:
    observed_at: str
    inventory: tuple[str, ...] = ()
    readings: tuple[Reading, ...] = ()


def _fields(row, operation):
    pt, state = row["product_type"], row["state"]
    if pt == 138:
        result = {}
        if operation in ("lux", "status"):
            value = state.get("illuminance_lux")
            if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
                raise ValueError("missing_lux")
            result["illuminance_lux"] = value
        if operation in ("motion", "status"):
            value = state.get("motion_detected")
            if type(value) is not bool:
                raise ValueError("missing_motion")
            result["motion_detected"] = value
        return result
    if operation != "status":
        raise ValueError("different_read_capability")
    if pt == 3:
        if (
            type(state.get("power")) is not bool
            or not office._number(state.get("brightness_percent"), 1, 100)
            or not office._number(state.get("color_temperature_kelvin"), 2700, 6500)
        ):
            raise ValueError("unknown_lamp_state")
        return {k: state[k] for k in ("power", "brightness_percent", "color_temperature_kelvin")}
    if pt == 6:
        if state.get("travel_calibrated") is not True or not office._number(
            state.get("position_percent"), 0, 100
        ):
            raise ValueError("unknown_motor_state")
        return {"position_percent": state["position_percent"]}
    if pt in (7, 13):
        # catalog() checks the channel numbers and every value before this call.
        if type(state.get("backlight_on")) is not bool:
            raise ValueError("unknown_indicator")
        return {
            "backlight_on": state["backlight_on"],
            **{"channel_power." + ch: closed for ch, closed in sorted(state["channel_power"].items())},
        }
    raise ValueError("unknown_product")


def _scope(request, answer, text, room, source, catalog_pin, kit_pin):
    doc, plan = office.session_advice(request, answer, text, source, catalog_pin, kit_pin, **_FLAGS)
    if doc["room"] != room:
        raise ValueError("different_request")
    return _selected(doc, plan, text, room, answer["scope_batches"])


def _selected(doc, plan, text, room, scope_batches):
    """Select from the same verified session snapshot, without reloading the catalog."""
    if plan["route"] not in ("read", "inventory") or plan["preserve"] or scope_batches:
        return None
    layout = from_snapshot(room, doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ())))
    if target_conflict(layout, text, home.Decision(plan["route"]), tuple(doc["registered_rooms"])):
        return None
    spellings, aliases = service._registered_names(doc)
    refs = {aliases[d.name] for _, _, d in home._reference_spans(spellings, text)}
    if plan["route"] == "inventory":
        if refs:
            return None
    elif not refs or refs != {s["device"] for s in plan["steps"]}:
        return None
    return doc, plan


def select(
    request,
    answer,
    text,
    observation,
    *,
    room,
    source,
    catalog_pin,
    kit_pin,
    members,
    request_id,
    started,
    now,
):
    """Return only the requested registered fields. A refusal never returns a subset."""
    scope = _scope(request, answer, text, room, source, catalog_pin, kit_pin)
    if scope is None:
        return None
    doc, plan = scope
    if (
        started.utcoffset() is None
        or now.utcoffset() is None
        or started > now
        or type(request_id) is not str
        or not request_id
    ):
        raise ValueError("invalid_observation_window")
    registered.catalog(room, members, observation, request_id, started.timestamp(), now.timestamp())
    office.observed_catalog(doc, observation, now)
    rows = {r.get("display_name") or r["label"]: r for r in observation["devices"]}
    stamp = observation["observed_at"]
    if plan["route"] == "inventory":
        return Answer(stamp, inventory=tuple(sorted(rows)))
    if any(step["device"] not in rows for step in plan["steps"]):
        return None
    readings = []
    for step in plan["steps"]:
        name, op = step["device"], step["operation"]
        row = rows[name]
        readings.append(Reading(name, row["label"], op, tuple(_fields(row, op).items())))
    return Answer(stamp, readings=tuple(readings))


def _read_once(status, employee, nonce):
    client = http.client.HTTPConnection("127.0.0.1", status["port"], timeout=4)
    try:
        body = dict(actor=employee["actor"], thread=employee["thread"], request_id=nonce)
        client.request(
            "POST",
            "/room-property-observation",
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + employee["status"]["service_key"],
            },
        )
        response = client.getresponse()
        if response.status == 503:
            return None
        if response.status != 200:
            raise ValueError("read_failed")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("oversize_response")
        parsed = json.loads(raw, object_pairs_hook=registered._unique)
        if type(parsed) is not dict:
            raise ValueError("invalid_observation")
        return parsed
    finally:
        client.close()


def select_fresh(request, answer, text, *, binding, room, source, catalog_pin, kit_pin):
    """Query the installed status service only. Never replay a turn or reuse a prior result."""
    if _scope(request, answer, text, room, source, catalog_pin, kit_pin) is None:
        return None
    initial = registered.registration(binding)
    status, employee = initial[-2:]
    members = registered._members(status)
    for delay in (0, 0.35, 0.7, 1.05):
        if delay:
            time.sleep(delay)
            registered.recheck(binding, initial)
        nonce = uuid.uuid4().hex
        started = datetime.now(UTC)
        observation = _read_once(status, employee, nonce)
        finished = datetime.now(UTC)
        if observation is None:
            continue
        if type(observation) is not dict or observation.get("request_id") != nonce:
            raise ValueError("different_observation")
        stamp = datetime.fromisoformat(observation["observed_at"])
        if started <= finished and stamp.tzinfo and 0 < (stamp - finished).total_seconds() <= 0.02:
            # Windows wall clocks may tick at different resolutions. Discard this
            # whole response. Do not move either timestamp or wait it into scope.
            continue
        result = select(
            request,
            answer,
            text,
            observation,
            room=room,
            source=source,
            catalog_pin=catalog_pin,
            kit_pin=kit_pin,
            members=members,
            request_id=nonce,
            started=started,
            now=finished,
        )
        registered.recheck(binding, initial)
        office.observed_catalog(service.catalog(source, catalog_pin), observation, datetime.now(UTC))
        return result
    raise ValueError("fresh_read_unavailable")
