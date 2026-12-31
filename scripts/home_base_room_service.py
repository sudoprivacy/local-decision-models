"""One sealed 9B and one pinned capability catalog per local Linux worker.

The requester supplies only text. This is a planning interface, with no gateway,
scheduler, account credentials or fallback to a remote inference service.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from time import monotonic_ns

import home_base_preview_wire as wire
from home_base_prepare import _key, encoded, private_path, sha

from ldm import home_base as home
from ldm.home_base_scope import target_conflict

SCHEMA = "home.room.session.v1"
SET_SCHEMA = "home.room.numbered-sets.v1"
OPTIONS_VERSION = "room-options.v1"
CATALOG_LIMIT = 65536


def session_key(kit, catalog, *, registered_names=False, lamp_sets=False, room_options=False):
    if not all(type(p) is str and re.fullmatch("[a-f0-9]{64}", p) for p in (kit, catalog)):
        raise ValueError("invalid_session_pins")
    fields = [SET_SCHEMA if lamp_sets else SCHEMA, kit, catalog]
    if registered_names:
        fields.append("registered-names.v1")
    if room_options:
        if not registered_names or not lamp_sets:
            raise ValueError("room_options_require_registered_sets")
        fields.append(OPTIONS_VERSION)
    return wire.digest(fields)


def _current(path, pin):
    private_path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > CATALOG_LIMIT:
        raise ValueError("invalid_catalog")
    with path.open("rb") as stream:
        data = stream.read(CATALOG_LIMIT + 1)
    if len(data) > CATALOG_LIMIT or sha(data) != pin:
        raise ValueError("room_changed")
    return data


def catalog(path, pin):
    # The dependency-free MossWork client only needs the packet codec.
    from ldm.home_base_yeelight import from_snapshot

    doc = json.loads(_current(path, pin), object_pairs_hook=wire._unique)
    if (
        type(doc) is not dict
        or set(doc) - {"registered_scenes"} != {"room", "registered_rooms", "snapshot"}
        or type(doc["registered_rooms"]) is not list
        or not doc["registered_rooms"]
        or type(doc.get("registered_scenes", [])) is not list
        or type(doc["snapshot"]) is not dict
        or set(doc["snapshot"]) != {"devices"}
    ):
        raise ValueError("invalid_catalog")
    room = from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", []))
    )
    target_conflict(room, "", home.Decision("stop"), tuple(doc["registered_rooms"]))
    if len({_key(d.name) for d in room.devices}) != len(room.devices):
        raise ValueError("ambiguous_catalog")
    for row in doc["snapshot"]["devices"]:
        if set(row) - {"display_name"} != {"label", "product_type", "state"}:
            raise ValueError("unexpected_device_field")
        home._text(row["label"], 50)
        if "display_name" in row:
            home._text(row["display_name"], 40)
        state = row["state"]
        if row["product_type"] in (7, 13):
            if set(state) != {"channel_power"} or any(v is not None for v in state["channel_power"].values()):
                raise ValueError("unmasked_channels")
        elif state:
            raise ValueError("readings_not_allowed")
    return doc


def _validate(request, key, *, lamp_sets=False):
    if type(request) is not dict or request.get("schema") != (SET_SCHEMA if lamp_sets else SCHEMA):
        raise ValueError("invalid_room_packet")
    wire.validate(dict(request, schema=wire.SCHEMA), key)
    home._text(request["text"], 300)


def packet(kit, catalog_pin, text, *, registered_names=False, lamp_sets=False, room_options=False):
    key = session_key(
        kit, catalog_pin, registered_names=registered_names, lamp_sets=lamp_sets, room_options=room_options
    )
    request = dict(wire.packet(text, key), schema=SET_SCHEMA if lamp_sets else SCHEMA)
    _validate(request, key, lamp_sets=lamp_sets)
    return request


def _advice(plan):
    fields = {"schema", "mode", "executed", "inference_ms", "preserve", "steps", "route", "request_binding"}
    if (
        type(plan) is not dict
        or set(plan) - {"abstained"} != fields
        or plan["schema"] != "home.turn.experiment.v1"
        or plan["mode"] != "advice"
        or plan["executed"] is not False
        or plan["route"] not in ("write", "read", "inventory", "mentor", "stop")
        or type(plan["steps"]) is not list
        or type(plan["preserve"]) is not list
        or type(plan["request_binding"]) is not str
        or not re.fullmatch("[0-9a-f]{64}", plan["request_binding"])
        or type(plan["inference_ms"]) not in (int, float)
        or not math.isfinite(plan["inference_ms"])
        or plan["inference_ms"] < 0
        or bool(plan["steps"]) != (plan["route"] in ("write", "read"))
        or (plan["preserve"] and not plan["steps"])
        or ("abstained" in plan and (plan["route"] != "stop" or type(plan["abstained"]) is not str))
    ):
        raise ValueError("invalid_advice")
    names = list(plan["preserve"])
    for row in plan["steps"]:
        if type(row) is not dict or type(row.get("operation")) is not str:
            raise ValueError("invalid_step")
        op = row["operation"]
        if (op in ("status", "lux", "motion")) != (plan["route"] == "read"):
            raise ValueError("wrong_route")
        extra = set()
        if op in ("open", "close", "brightness", "kelvin", "position"):
            name, low, high = {
                "open": ("channel", 1, 6),
                "close": ("channel", 1, 6),
                "brightness": ("value", 1, 100),
                "kelvin": ("value", 2700, 6500),
                "position": ("value", 0, 100),
            }[op]
            if type(row.get(name)) is not int or not low <= row[name] <= high:
                raise ValueError("invalid_step_argument")
            extra.add(name)
        elif op not in (
            "on",
            "off",
            "backlight_on",
            "backlight_off",
            "fully_open",
            "fully_closed",
            "halt",
            "run",
            "status",
            "lux",
            "motion",
        ):
            raise ValueError("unknown_operation")
        if set(row) != {"device", "operation"} | extra:
            raise ValueError("unexpected_step_fields")
        names.append(row["device"])
    for name in names:
        home._text(name, 40)
    if len(set(names)) != len(names):
        raise ValueError("repeated_target")


def unpack(request, answer):
    scoped = request["schema"] == SET_SCHEMA
    _validate(request, request["kit"], lamp_sets=scoped)
    fields = {"schema", "binding", "scheduled", "cloud", "plan", "planner_ms", "batches"}
    if scoped:
        fields.add("scope_batches")
    if (
        type(answer) is not dict
        or set(answer) != fields
        or answer["schema"] != request["schema"]
        or answer["scheduled"] is not False
        or answer["cloud"] is not False
        or type(answer["batches"]) is not int
        or answer["batches"] not in ((0, 1, 2) if scoped else (1, 2))
        or type(answer["planner_ms"]) is not int
        or answer["planner_ms"] < 0
        or answer["binding"]
        != wire.digest(
            [request, answer["plan"], answer["planner_ms"], answer["batches"]]
            + ([answer["scope_batches"]] if scoped else [])
        )
    ):
        raise ValueError("unbound_room_advice")
    _advice(answer["plan"])
    if scoped:
        count = answer["scope_batches"]
        decision = answer["plan"]
        if (
            type(count) is not int
            or count not in (0, 1)
            or (count and (answer["batches"] != 1 or decision["route"] not in ("read", "write", "stop")))
            or (not answer["batches"] and (decision["route"] != "stop" or decision["inference_ms"] != 0))
        ):
            raise ValueError("wrong_group_result")
    if answer["batches"] == 2 and answer["plan"]["route"] not in ("mentor", "stop"):
        raise ValueError("wrong_timing_result")
    return answer


def ask(directory, kit, catalog_pin, text, *, registered_names=False, lamp_sets=False, room_options=False):
    """Client for a trusted local consumer. Never retry or dispatch a partial answer."""
    return ask_with_packet(
        directory,
        kit,
        catalog_pin,
        text,
        registered_names=registered_names,
        lamp_sets=lamp_sets,
        room_options=room_options,
    )[1]


def ask_with_packet(
    directory, kit, catalog_pin, text, *, registered_names=False, lamp_sets=False, room_options=False
):
    """Keep the original private packet alongside its verified reply for local replay."""
    request = packet(
        kit,
        catalog_pin,
        text,
        registered_names=registered_names,
        lamp_sets=lamp_sets,
        room_options=room_options,
    )
    path = directory / (request["kit"][:24] + ".sock")
    return request, unpack(request, wire.exchange(path, request))


def _registered_names(source):
    """Build an unambiguous, catalog-owned set of spellings, never new endpoints."""
    from ldm.home_base_yeelight import from_snapshot

    room = from_snapshot(
        source["room"], source["snapshot"], registered_scenes=tuple(source.get("registered_scenes", []))
    )
    by_name = {device.name: device for device in room.devices}
    names = {name: name for name in by_name}
    owners = {_key(name): name for name in names}
    rooms = {_key(name) for name in source["registered_rooms"]}
    for row in source["snapshot"]["devices"]:
        label = row["label"]
        canonical = row.get("display_name") or label
        if (
            _key(label) in rooms
            or _key(canonical) in rooms
            or owners.setdefault(_key(label), canonical) != canonical
        ):
            raise ValueError("ambiguous_registered_name")
        names[label] = canonical
    spellings = tuple(
        home.Device(name, by_name[owner].kind, by_name[owner].channels) for name, owner in names.items()
    )
    return spellings, names


def _view(source, text, registry):
    """Keep the utterance and the endpoint set intact. Only the displayed spelling may vary."""
    if registry is None:
        return dict(source, text=text), {}
    spellings, names = registry
    selected = {}
    for _, _, mention in home._reference_spans(spellings, text):
        owner = names[mention.name]
        if selected.setdefault(owner, mention.name) != mention.name:
            raise ValueError("conflicting_device_names")
    reverse = {name: owner for owner, name in selected.items() if name != owner}
    if not reverse:
        return dict(source, text=text), {}
    record = dict(deepcopy(source), text=text)
    for row in record["snapshot"]["devices"]:
        owner = row.get("display_name") or row["label"]
        if owner in selected and selected[owner] != owner:
            row["display_name"] = selected[owner]
    return record, reverse


def _canonical(plan, reverse):
    """The inner binding stays tied to the question view. The wire binds the canonical plan."""
    if not reverse:
        return plan
    steps = [dict(s, device=reverse.get(s["device"], s["device"])) for s in plan["steps"]]
    result = dict(plan, steps=steps, preserve=[reverse.get(n, n) for n in plan["preserve"]])
    _advice(result)
    return result


def handler(key, path, catalog_pin, propose, *, registered_names=False, lamp_sets=False):
    answer = responder(
        key, path, catalog_pin, propose, registered_names=registered_names, lamp_sets=lamp_sets
    )

    def handle(conn):
        wire.check_peer(conn)
        conn.settimeout(2)
        wire.send(conn, answer(wire.receive(conn)))

    return handle


def responder(key, path, catalog_pin, propose, *, registered_names=False, lamp_sets=False):
    """Validate and answer one request, independently of its enclosing local transport."""
    from home_base_room_cli import _checked

    source = catalog(path, catalog_pin)
    registry = _registered_names(source) if registered_names else None

    def respond(request):
        _validate(request, key, lamp_sets=lamp_sets)
        _current(path, catalog_pin)
        start = monotonic_ns()
        record, reverse = _view(source, request["text"], registry)
        if lamp_sets:
            plan, batches, scopes = propose(source, record)
        else:
            result = propose(deepcopy(record))
            plan = _checked(record, result)["plan"]
            batches = 1 + int(result.timing is not None)
        plan = _canonical(plan, reverse)
        elapsed = round((monotonic_ns() - start) / 1e6)
        _current(path, catalog_pin)
        answer = dict(
            schema=request["schema"],
            scheduled=False,
            cloud=False,
            plan=plan,
            planner_ms=elapsed,
            batches=batches,
            binding=wire.digest([request, plan, elapsed, batches] + ([scopes] if lamp_sets else [])),
        )
        if lamp_sets:
            answer["scope_batches"] = scopes
        return unpack(request, answer)

    return respond


def serve(
    directory,
    model,
    bundle,
    pin,
    source,
    catalog_pin,
    *,
    seconds,
    requests,
    registered_names=False,
    lamp_sets=False,
    room_options=False,
    review_update=None,
):
    import home_base_preview_worker as worker
    import home_base_room_kit as kit
    import torch

    key = session_key(
        pin, catalog_pin, registered_names=registered_names, lamp_sets=lamp_sets, room_options=room_options
    )
    wire.check_owner(directory, directory=True)
    if not 1 <= seconds <= 86400 or not 1 <= requests <= 10000:
        raise ValueError("bounded_session_required")
    doc = catalog(source, catalog_pin)
    if registered_names:
        _registered_names(doc)
    torch.set_num_threads(1)
    if review_update is not None:
        import home_base_room_update as update

        propose = update.load(
            model, bundle, pin, review_update, lamp_sets=lamp_sets, room_options=room_options
        )
    elif lamp_sets:
        import home_base_set_session as experiment

        propose = experiment.load(model, bundle, pin, room_options=room_options)
    else:
        propose = kit.load(model, bundle, pin)
    worker.listen(
        directory,
        key,
        handler(key, source, catalog_pin, propose, registered_names=registered_names, lamp_sets=lamp_sets),
        seconds=seconds,
        requests=requests,
    )


def relay(
    source,
    sink,
    directory,
    kit,
    catalog_pin,
    *,
    requests,
    registered_names=False,
    lamp_sets=False,
    room_options=False,
):
    """One bounded authenticated parent pipe. Forward only fresh, correctly bound planning requests."""
    if type(requests) is not int or not 1 <= requests <= 10000:
        raise ValueError("bounded_session_required")
    key = session_key(
        kit, catalog_pin, registered_names=registered_names, lamp_sets=lamp_sets, room_options=room_options
    )
    path = directory / (key[:24] + ".sock")
    seen = set()
    for _ in range(requests):
        line = source.readline(wire.LIMIT + 1)
        if not line:
            return
        if len(line) > wire.LIMIT or not line.endswith(b"\n"):
            raise ValueError("invalid_room_pipe")
        request = json.loads(line.decode("utf8"), object_pairs_hook=wire._unique)
        _validate(request, key, lamp_sets=lamp_sets)
        if request["id"] in seen:
            raise ValueError("duplicate_request")
        seen.add(request["id"])
        answer = unpack(request, wire.exchange(path, request))
        sink.write(encoded(answer) + b"\n")
        sink.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    run, query = cmd.add_parser("serve"), cmd.add_parser("ask")
    pipe = cmd.add_parser("pipe", help="Serve one trusted parent on private stdin/stdout")
    pipe.add_argument("--requests", required=True, type=int)
    for sub in (run, query, pipe):
        sub.add_argument(
            "--room-options",
            action="store_true",
            help="Use capability-specific choice descriptions for registered lamp-set previews",
        )
        sub.add_argument(
            "--lamp-sets",
            action="store_true",
            help="Experiment with numbered lamp families in local planning only",
        )
        sub.add_argument(
            "--registered-names",
            action="store_true",
            help="Accept unique registered labels as well as display names",
        )
        sub.add_argument("--directory", type=Path, required=True)
        sub.add_argument("--digest", required=True, dest="pin")
        sub.add_argument("--catalog-sha256", required=True, dest="catalog_pin")
    for item in ("model", "bundle", "catalog"):
        run.add_argument("--" + item, required=True, type=Path)
    run.add_argument("--seconds", required=True, type=int)
    run.add_argument("--requests", required=True, type=int)
    run.add_argument(
        "--review-update",
        type=Path,
        help="Pinned offline double-lamp update. Use its digest for serve and ask.",
    )
    query.add_argument("--with-request-id", action="store_true", help="Include the nonce for offline checks")
    args = parser.parse_args()
    try:
        if args.mode == "serve":
            os.umask(0o077)
            serve(
                args.directory,
                args.model,
                args.bundle,
                args.pin,
                args.catalog,
                args.catalog_pin,
                seconds=args.seconds,
                requests=args.requests,
                review_update=args.review_update,
                registered_names=args.registered_names,
                lamp_sets=args.lamp_sets,
                room_options=args.room_options,
            )
        elif args.mode == "pipe":
            relay(
                sys.stdin.buffer,
                sys.stdout.buffer,
                args.directory,
                args.pin,
                args.catalog_pin,
                requests=args.requests,
                registered_names=args.registered_names,
                lamp_sets=args.lamp_sets,
                room_options=args.room_options,
            )
        else:
            raw = sys.stdin.buffer.readline(1202)
            if len(raw) > 1201 or not raw.endswith(b"\n") or sys.stdin.buffer.read(1):
                raise ValueError("expected_one_line")
            request, response = ask_with_packet(
                args.directory,
                args.pin,
                args.catalog_pin,
                raw[:-1].decode("utf8"),
                registered_names=args.registered_names,
                lamp_sets=args.lamp_sets,
                room_options=args.room_options,
            )
            if args.with_request_id:
                response = {"request_id": request["id"], "answer": response}
            sys.stdout.buffer.write(encoded(response) + b"\n")
    except Exception:
        parser.error("Local planner unavailable. Check the pinned room, kit and request.")


if __name__ == "__main__":
    main()
