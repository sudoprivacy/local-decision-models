"""Pinned synthetic catalog preview for MossWork. No device-review or teacher fallback."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import office_preview, room_client

_FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def catalog_room(path, pin):
    """Validate the immutable, capability-only catalog before formatting advice."""
    import home_base_room_service as service

    from ldm.home_base_yeelight import from_snapshot

    if not path.is_absolute():
        raise ValueError("absolute_preview_paths_required")
    source = service.catalog(path, pin)
    service._registered_names(source)
    room = from_snapshot(
        source["room"], source["snapshot"], registered_scenes=tuple(source.get("registered_scenes", ()))
    )
    # The response is rendered as Markdown. Reject markup instead of changing
    # a display name that could then be confused with another endpoint.
    if any(re.search(r"[<>*_\x60\\\[\]~|]", s) for s in (room.name, *(d.name for d in room.devices))):
        raise ValueError("unsupported_preview_spelling")
    return room


def render(room, reply, *, clarification=None, extra_ms=None):
    """Only the trusted local planner may supply additional display text."""
    plan = reply["plan"]
    devices = {d.name: d for d in room.devices}
    for step in plan["steps"]:
        device = devices[step["device"]]
        if device.kind == "scene" and step["operation"] != "run":
            raise ValueError("invalid_preview_scene")
    body = room_client._body(plan, catalog_room=room)
    if clarification is not None:
        body = clarification
    who = "本地 9B 基模" if reply["batches"] else "本地目录核对"
    timing = f"{who} · 规划用时 {reply['planner_ms']} 毫秒"
    if extra_ms is not None:
        timing += f" · 补充核对 {extra_ms} 毫秒"
    return f"**合成房间 · 仅预览**\n\n{body}\n\n{timing} · 未操作设备，未创建预约。"


def planner(directory, kit, path, pin):
    """Only the local launcher selects this simulation, never the chat message."""
    import home_base_room_service as service

    if not directory.is_absolute():
        raise ValueError("absolute_preview_paths_required")
    service.session_key(kit, pin, **_FLAGS)
    room = catalog_room(path, pin)

    def preview(text):
        service._current(path, pin)
        _, reply = service.ask_with_packet(directory, kit, pin, text, **_FLAGS)
        service._current(path, pin)
        return render(room, reply)

    return preview


def serve(source, sink, preview):
    """Keep the four-field preview protocol. All other frames fail closed."""
    for line in iter(lambda: source.readline(16385), b""):
        if len(line) > 16384 or not line.endswith(b"\n"):
            return
        try:
            data = json.loads(line.decode("utf8"), object_pairs_hook=office_preview.local_teacher.unique)
            answer = office_preview.synthetic_response(data, room_preview=preview)
        except Exception:
            answer = {"error": "unavailable"}
        sink.write(json.dumps(answer).encode("ascii") + b"\n")
        sink.flush()


def main(kit, pin):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--synthetic-catalog", type=Path, required=True)
    args = parser.parse_args()
    try:
        preview = planner(args.directory, kit, args.synthetic_catalog, pin)
    except Exception:
        parser.error("Cannot verify the pinned synthetic room.")
    serve(sys.stdin.buffer, sys.stdout.buffer, preview)
