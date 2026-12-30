"""Host half of the synthetic two-lamp trial. No gateway, device IDs or model keys."""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import struct
import uuid
from pathlib import Path
from time import perf_counter

import home_base_pair_inventory as inventory
from home_base_pair_verdict import digest, room_pair

from ldm import home_base

SCHEMA = "home.preview.counted.levels.v1"
LIMIT = 8192


def fixture(lamps):
    return home_base.Room("双灯模拟", tuple(home_base.Device(n, "lamp") for n in lamps))


def packet(text, kit):
    return {"schema": SCHEMA, "id": uuid.uuid4().hex, "kit": kit, "text": text}


def validate(packet, kit):
    if (
        type(packet) is not dict
        or set(packet) != {"schema", "id", "kit", "text"}
        or packet["schema"] != SCHEMA
        or packet["kit"] != kit
        or type(kit) is not str
        or not re.fullmatch("[0-9a-f]{64}", kit)
        or type(packet["id"]) is not str
        or not re.fullmatch("[0-9a-f]{32}", packet["id"])
        or type(packet["text"]) is not str
        or not 0 < len(packet["text"]) <= 300
        or not packet["text"].isprintable()
        or "<|" in packet["text"]
    ):
        raise ValueError("wrong_preview_request")


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate_preview_key")
    return dict(items)


def receive(conn):
    with conn.makefile("rb") as stream:
        line = stream.readline(LIMIT + 1)
        if len(line) > LIMIT or not line.endswith(b"\n") or stream.read(1):
            raise ValueError("one_preview_message_required")
    return json.loads(line.decode("utf8"), object_pairs_hook=_unique)


def send(conn, value):
    line = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if len(line) > LIMIT:
        raise ValueError("oversized_preview")
    conn.sendall(line)
    conn.shutdown(socket.SHUT_WR)


def check_owner(path, *, directory=False):
    attrs = path.lstat()
    matches = stat.S_ISDIR if directory else stat.S_ISSOCK
    if not matches(attrs.st_mode) or attrs.st_uid != os.getuid() or attrs.st_mode & 0o077:
        raise ValueError("private_socket_required")


def check_peer(conn):
    creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    if struct.unpack("3i", creds)[1] != os.getuid():
        raise ValueError("private_peer_required")


def exchange(path, request):
    check_owner(path.parent, directory=True)
    check_owner(path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5)
        conn.connect(str(path))
        check_peer(conn)
        send(conn, request)
        return receive(conn)


def unpack(request, answer):
    if (
        type(answer) is not dict
        or set(answer) != {"schema", "binding", "goals"}
        or answer["schema"] != SCHEMA
        or answer["binding"] != digest(request)
    ):
        raise ValueError("unbound_preview")
    return answer["goals"]


def _display(names, ordered):
    if type(ordered) is not list or len(ordered) != 2:
        raise ValueError("incomplete_plan")
    goals = {}
    steps, keep = [], []
    for row in ordered:
        if type(row) is not list or len(row) != 3:
            raise ValueError("invalid_lamp_goal")
        name, op, value = row
        if name not in names or name in goals or op not in ("on", "off", "bright", "preserve"):
            raise ValueError("wrong_lamp_goal")
        if op == "bright":
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError("invalid_brightness")
        elif value is not None:
            raise ValueError("unexpected_value")
        goals[name] = dict(op=op, value=value)
        if op == "preserve":
            keep.append(name)
        else:
            steps.append({"设备": name, "动作": op, "值": value})
    if not steps:
        raise ValueError("empty_plan")
    if sum(step["动作"] == "bright" for step in steps) > 1:
        raise ValueError("unsupported_pair")
    return goals, {"步骤": steps, "保持原状": keep}


def reviewed(text, room, propose, complete, states, *, method=inventory, allow_handoff=False):
    """A pair is final even when declined. Do not fall back after a failure."""
    if len(home_base._references(room, text)) != 2:
        return None
    start = perf_counter()
    result = {
        "实物写入": False,
        "云端调用": False,
        "路径": "本地 9B 基模",
        "计划": None,
        "结果": "unverified_plan",
    }
    reviewing = False
    try:
        names = room_pair(room, text)
        ordered = propose(text, names)
        if allow_handoff is True and type(ordered) is dict and ordered == {"route": "mentor"}:
            result["结果"] = "mentor_requested"
        elif type(ordered) is dict and ordered == {"declined": "invalid_amount"}:
            result["结果"] = "invalid_amount"
        elif type(ordered) is dict and ordered == {"declined": "unverified_lamp_scope"}:
            result["结果"] = "unverified_lamp_scope"
        elif ordered is not None:
            goals, plan = _display(names, ordered)
            reviewing = True
            result["路径"] += " · 30B 独立复核"
            raw = complete(*method.question(text, names))
            if goals == method.parse(text, names, raw):
                for device in states()["devices"]:
                    name = device["display_name"]
                    if goals.get(name, {}).get("op") == "bright" and device["state"]["power"] is False:
                        result["调光前需开灯"] = name
                result["计划"] = plan
                result["结果"] = "verified"
            else:
                result["结果"] = "unconfirmed_roles"
    except (ValueError, TypeError, KeyError, OSError, RuntimeError):
        result["结果"] = "local_review_failed" if reviewing else "local_failed"
    result["总耗时毫秒"] = round(1000 * (perf_counter() - start))
    return result


def client(kit, nine_wire, complete, *, method=inventory, allow_handoff=False):
    """Only used inside the authenticated preview worker published by the host."""
    validate(packet("test", kit), kit)
    room = fixture(nine_wire.LAMPS)
    path = Path("/run/user") / str(os.getuid()) / "ldm-preview" / (kit[:24] + ".sock")

    def propose(text, names):
        request = packet(text, kit)
        return unpack(request, exchange(path, request))

    def plan(text):
        return reviewed(
            text,
            room,
            propose,
            complete,
            lambda: nine_wire.synthetic_room(""),
            method=method,
            allow_handoff=allow_handoff,
        )

    return plan
