"""Replay-only verdict envelope. Incompatible with the operational review protocol."""

from __future__ import annotations

import home_base_pair_protection as protection
from home_base_pair_methods import REVISION_VERSION, VERSIONS, reviewer
from home_base_pair_verdict import VERSION, digest, room_pair

from ldm import home_base as home
from ldm.mentor.nine_wire import LAMPS, synthetic_room

_FIXTURE = home.Room("双灯模拟", tuple(home.Device(n, "lamp") for n in LAMPS))
__all__ = ["REVISION_VERSION", "VERSION", "VERSIONS", "archive", "opinion", "protection", "room_pair"]


def _request(text, names, request_id, version):
    if version not in VERSIONS:
        raise ValueError("invalid_shadow_version")
    if (
        type(request_id) is not str
        or len(request_id) != 32
        or any(c not in "0123456789abcdef" for c in request_id)
    ):
        raise ValueError("invalid_shadow_id")
    frame = synthetic_room("")["devices"]
    lamps = {
        x["display_name"]: [
            x["state"][v] for v in ("power", "brightness_percent", "color_temperature_kelvin")
        ]
        for x in frame
    }
    if set(names) != set(room_pair(_FIXTURE, text)):
        raise ValueError("invalid_shadow_names")
    q = reviewer(version).question(text, tuple(names))
    return dict(
        schema=version,
        request_id=request_id,
        text=text,
        lamps=lamps,
        question_sha256=digest(q),
    )


def archive(
    text, request_id, question_sha256, raw, elapsed_ms, *, version=None, revision=False, protect_first=False
):
    """Correlate a model answer to the exact question. Missing output stays missing."""
    if type(text) is not str:
        raise ValueError("invalid_shadow_text")
    names = room_pair(_FIXTURE, text)
    method = reviewer(version, revision=revision, protect_first=protect_first)
    req = _request(text, names, request_id, method.version)
    if question_sha256 != req["question_sha256"]:
        raise ValueError("wrong_shadow_question")
    reply = dict(
        schema=req["schema"],
        request_id=request_id,
        executed=False,
        raw=raw,
        elapsed_ms=elapsed_ms,
        source="offline_local_teacher",
        binding=digest([req, raw, elapsed_ms]),
    )
    opinion(text, names, req, reply)
    return dict(request=req, reply=reply)


def opinion(text, names, request, reply):
    """Reject relabelled trials and parse the original response again on every replay."""
    if type(request) is not dict or type(reply) is not dict:
        raise ValueError("invalid_shadow_record")
    expected = _request(text, names, request.get("request_id"), request.get("schema"))
    # Pin the canonical fixture serialization too. Bool and int must remain distinct.
    if (
        request != expected
        or digest(request["lamps"]) != digest(expected["lamps"])
        or set(reply) != {"schema", "request_id", "executed", "raw", "elapsed_ms", "source", "binding"}
        or reply["schema"] != expected["schema"]
        or reply["request_id"] != request["request_id"]
        or reply["source"] != "offline_local_teacher"
        or reply["executed"] is not False
        or type(reply["elapsed_ms"]) is not int
        or not 0 <= reply["elapsed_ms"] <= 15000
        or reply["binding"] != digest([request, reply["raw"], reply["elapsed_ms"]])
    ):
        raise ValueError("invalid_shadow_record")
    decode = reviewer(expected["schema"]).parse
    return None if reply["raw"] is None else decode(text, tuple(names), reply["raw"])
