"""Expose the synthetic desktop exercise over the existing authenticated DGX link.

There is no observed room, target handle, scheduler, or gateway in this request.
The office client receives presentation text, never a signed operation or vote.
"""

import io
import json
import re
from time import perf_counter

from . import local_teacher, native_power, nine_wire, preview_checks, web
from .power_review import power_check


def _probe(kind, data):
    if kind == "nine":
        return nine_wire.run(data)
    if kind == "teacher":
        return local_teacher.suggest(data)
    if kind == "power_check":
        return power_check(data, nine_wire.LAMPS, local_teacher._complete, explain=True)
    if kind == "preview_check":
        text, plan, checked = data
        return preview_checks.check(text, plan, checked, complete=local_teacher._complete)
    raise ValueError("unknown_preview_step")


def _verified(text, probe):
    start = perf_counter()
    result = web.guarded_preview(text, probe=probe)
    plan = result["计划"]
    if not plan or not plan["步骤"]:
        return result
    checked = result.get("单灯复核") is True
    if checked and not plan["保持原状"]:
        return result
    try:
        reason = probe("preview_check", (text, plan, checked))
    except (ValueError, OSError, KeyError, TypeError):
        reason = "local_review_failed"
    if reason != "verified":
        result["计划"] = None
        result["结果"] = (
            reason
            if reason in ("unknown_location", "extra_effect", "uncertain_keep")
            else "local_review_failed"
        )
    result["路径"] += " · 30B 范围复核"
    result["总耗时毫秒"] = round((perf_counter() - start) * 1000)
    return result


def synthetic_response(request, *, probe=_probe):
    if (
        type(request) is not dict
        or set(request) != {"schema", "request_id", "text", "synthetic_preview"}
        or request["synthetic_preview"] is not True
        or request["schema"] != native_power.SCHEMA
        or type(request["request_id"]) is not str
        or not re.fullmatch("[a-f0-9]{32}", request["request_id"])
        or type(request["text"]) is not str
        or not 0 < len(request["text"]) <= 300
        or not request["text"].strip()
        or "<|" in request["text"]
        or any(ord(c) < 32 for c in request["text"])
    ):
        raise ValueError("invalid_synthetic_request")
    message = web.render(_verified(request["text"], probe))
    return {
        "schema": native_power.SCHEMA,
        "request_id": request["request_id"],
        "binding": native_power._binding(request),
        "synthetic_preview": True,
        "executed": False,
        "scheduled": False,
        "cloud": False,
        "message": message,
    }


def serve(source, sink):
    """Leave every existing device-review packet on its original implementation."""
    for raw in iter(lambda: source.readline(16385), b""):
        if len(raw) > 16384 or not raw.endswith(b"\n"):
            return
        try:
            data = json.loads(raw.decode("utf8"), object_pairs_hook=local_teacher.unique)
            if type(data) is dict and "synthetic_preview" in data:
                answer = synthetic_response(data)
            else:
                native_power.serve(io.BytesIO(raw), sink)
                continue
        except Exception:
            answer = {"error": "unavailable"}
        sink.write(json.dumps(answer).encode("ascii") + b"\n")
        sink.flush()
