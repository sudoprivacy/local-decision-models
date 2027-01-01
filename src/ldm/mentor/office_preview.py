"""Expose the synthetic desktop exercise over the existing authenticated DGX link.

There is no observed room, target handle, scheduler, or gateway in this request.
The office client receives presentation text, never a signed operation or vote.
"""

import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from . import local_teacher, native_power, nine_wire, preview_checks, web
from .power_review import power_check


def _probe(kind, data):
    if kind == "nine":
        room = nine_wire.synthetic_room(data)
        reply = nine_wire.run(data, room_factory=lambda _: room)
        if reply["entry"] == "delegate" and reply["result"]["action"] == "keep":
            reply["synthetic_frame"] = room
        return reply
    if kind == "teacher":
        return local_teacher.suggest(data)
    if kind == "power_check":
        return power_check(data, nine_wire.LAMPS, local_teacher._complete, explain=True)
    if kind == "preview_check":
        text, plan, checked = data
        return preview_checks.check(text, plan, checked, complete=local_teacher._complete)
    if kind == "keep_check":
        return preview_checks.check_unchanged(*data, complete=local_teacher._complete)
    raise ValueError("unknown_preview_step")


def _explain_keep(text, result, frame, probe):
    goal = result.pop("待核实灯态")
    if not preview_checks.at_goal(frame, *goal):
        return
    name, power, _ = goal
    result["单灯复核"] = True
    try:
        vote = probe("power_check", text)
        if vote == {"reason": "unknown_location"}:
            result["结果"] = "unknown_location"
            return
        if (
            type(vote) is not dict
            or vote.get("power") is not power
            or vote != {"target": name, "power": power}
        ):
            result["结果"] = "power_scope"
            return
        result["路径"] += " · 30B 范围复核"
        if probe("keep_check", (text, *goal)) is not True:
            result["结果"] = "unconfirmed_roles"
            return
    except (ValueError, OSError, KeyError, TypeError):
        result["结果"] = "local_review_failed"
        return
    result["已核实灯态"] = goal
    result["结果"] = "verified_unchanged"


def _verified(text, probe, *, on_unconfirmed=None, overlap=False):
    start = perf_counter()
    frame = None

    def observe(kind, data):
        nonlocal frame
        reply = probe(kind, data)
        if kind == "nine" and type(reply) is dict:
            frame = reply.get("synthetic_frame")
        return reply

    if overlap:
        # preview() supplies an input-bound, local-only projection only for
        # multiple targets. These requests always need the alias review.
        def paired(raw, payload):
            with ThreadPoolExecutor(max_workers=1) as pool:
                alias = pool.submit(probe, "teacher", dict(payload, local_review=True))
                first = observe("nine", raw)
                try:
                    answer = alias.result()
                except (ValueError, OSError, KeyError, TypeError):
                    # Preserve the distinction between a failed primary and a
                    # failed review. The consumer will reject the missing answer.
                    answer = None
                return first, answer

        observe.paired = paired

    if on_unconfirmed is None:
        result = web.guarded_preview(text, probe=observe)
    else:
        result = web.guarded_preview(text, probe=observe, on_unconfirmed=on_unconfirmed)
    plan = result["计划"]
    if not plan:
        if "待核实灯态" in result:
            _explain_keep(text, result, frame, probe)
            result["总耗时毫秒"] = round((perf_counter() - start) * 1000)
        return result
    if not plan["步骤"] and len(plan["保持原状"]) > 1:
        result["结果"] = "no_action_identified"
        result["计划"] = None
        return result
    if not plan["步骤"]:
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


def synthetic_response(request, *, probe=_probe, pair_planner=None, room_preview=None):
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
    if room_preview is not None:
        if pair_planner is not None:
            raise ValueError("multiple_preview_planners")
        # A refusal, timeout or unsupported feature is final for the whole room.
        return _response(request, room_preview(request["text"]))
    if pair_planner is not None:
        # A decline is a complete answer. Only requests outside the paired
        # planner's domain may continue to the original preview implementation.
        result = pair_planner(request["text"])
        if result is not None:
            return _response(request, web.render(result))
    message = web.render(_verified(request["text"], probe))
    return _response(request, message)


def _response(request, message):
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


def serve(source, sink, *, pair_planner=None, room_preview=None, mixed=None):
    """Leave every existing device-review packet on its original implementation."""
    for raw in iter(lambda: source.readline(16385), b""):
        if len(raw) > 16384 or not raw.endswith(b"\n"):
            return
        try:
            data = json.loads(raw.decode("utf8"), object_pairs_hook=local_teacher.unique)
            if type(data) is dict and "synthetic_preview" in data:
                answer = synthetic_response(data, pair_planner=pair_planner, room_preview=room_preview)
            else:
                if mixed is None:
                    native_power.serve(io.BytesIO(raw), sink)
                else:
                    native_power.serve(io.BytesIO(raw), sink, mixed=mixed)
                continue
        except Exception:
            answer = {"error": "unavailable"}
        sink.write(json.dumps(answer).encode("ascii") + b"\n")
        sink.flush()
