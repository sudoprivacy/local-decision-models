"""Prepare private model replay inputs from a completed local Pro LAN scan.

The caller selects one room on the local machine. Each request carries text
only. Never infer scene registration from the vendor list.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from home_base_prepare import _key, encoded, private_path, sha
from home_base_registered_room import verified_scan

from ldm.contracts import DomainError
from ldm.home_base import Decision, questions
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_profile, from_snapshot

_TYPES = {"lamp": 3, "curtain": 6, "relay": 7, "panel": 13, "sensor": 138}


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate_key")
    return obj


def _extract(root, room_id, scenes=None):
    profile, topology = verified_scan(root)
    connection = profile["connection_id"]
    room = from_profile(profile, topology, room_id)
    rooms = [r["name"] for r in profile["collections"]["rooms"]]
    target_conflict(room, "", Decision("stop"), tuple(rooms))
    devices = []
    for d in room.devices:
        state = {"channel_power": {str(c): None for c in d.channels}} if d.channels else {}
        devices.append({"label": d.name, "product_type": _TYPES[d.kind], "state": state})
    snapshot = {"devices": devices}
    base = {"room": room.name, "snapshot": snapshot, "registered_rooms": rooms}
    if scenes is not None:
        local = json.loads(private_path(scenes).read_bytes(), object_pairs_hook=_unique)
        if (
            type(local) is not dict
            or set(local) != {"connection_id", "room_id", "scenes"}
            or local["connection_id"] != connection
            or type(local["room_id"]) is not int
            or local["room_id"] != room_id
            or type(local["scenes"]) is not list
        ):
            raise ValueError("invalid_scene_registry")
        base["registered_scenes"] = local["scenes"]
        room = from_profile(profile, topology, room_id, registered_scenes=tuple(local["scenes"]))
    if len({_key(d.name) for d in room.devices}) != len(room.devices):
        raise ValueError("ambiguous_discovery_names")
    if from_snapshot(room.name, snapshot, registered_scenes=tuple(base.get("registered_scenes", ()))) != room:
        raise ValueError("capability_mismatch")
    return room, base


def prepare(root, room_id, requests, output, *, scenes=None):
    """Freeze into a separate private directory. Never modify scanner state."""
    root = private_path(root).resolve()
    output = private_path(output)
    if output.resolve().is_relative_to(root) or output.is_symlink():
        raise ValueError("separate_private_destination_required")
    room, base = _extract(root, room_id, scenes)
    rows = []
    with private_path(requests).open(encoding="utf8") as f:
        for line in f:
            item = json.loads(line, object_pairs_hook=_unique)
            if type(item) is not dict or set(item) != {"text"} or len(rows) >= 4096:
                raise ValueError("invalid_offline_request")
            questions(room, item["text"])
            rows.append(encoded(base | item) + b"\n")
    if not rows:
        raise ValueError("empty_offline_request")
    # No output if autoscan replaced the catalog while we read the requests.
    if _extract(root, room_id, scenes) != (room, base):
        raise ValueError("room_changed")
    data = b"".join(rows)
    with open(output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as dest:
        dest.write(data)
    return dict(
        requests=len(rows), devices=len(base["snapshot"]["devices"]), sha256=sha(data), device_commands=0
    )


def freeze(root, room_id, output, *, scenes=None):
    """Export the same projected capabilities for a room worker, without a user utterance."""
    root = private_path(root).resolve()
    output = private_path(output)
    if output.resolve().is_relative_to(root) or output.is_symlink():
        raise ValueError("separate_private_destination_required")
    room, catalog = _extract(root, room_id, scenes)
    data = encoded(catalog)
    if _extract(root, room_id, scenes) != (room, catalog):
        raise ValueError("room_changed")
    with open(output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as dest:
        dest.write(data)
    return dict(devices=len(catalog["snapshot"]["devices"]), sha256=sha(data), device_commands=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--room-id", type=int, required=True)
    parser.add_argument("--scenes", type=Path, help="optional private, room-bound local scene list")
    args = parser.parse_args()
    try:
        if args.catalog_only:
            report = freeze(args.root, args.room_id, args.output, scenes=args.scenes)
        else:
            report = prepare(args.root, args.room_id, args.requests, args.output, scenes=args.scenes)
    except (ValueError, TypeError, KeyError, AttributeError, DomainError, OSError, OverflowError):
        parser.error("Unable to verify the local scan or prepare private requests.")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
