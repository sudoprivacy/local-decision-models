"""One request to the local DGX for a supervised single-lamp proposal.

No permission, account, gateway or history is carried on the wire. The peer
must be authenticated by the transport. A reply is never execution evidence.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from time import perf_counter

from . import local_teacher, nine_wire
from .power_review import power_check
from .power_selection import review_single
from .preview import _bound_values, preview
from .privacy import Plan, Step
from .trial_wire import observed_room, observed_runner

SCHEMA = "residential.review_power.v1"


def packet(raw, frame, request_id):
    return {
        "schema": SCHEMA,
        "request_id": request_id,
        "text": raw,
        "observed_at": datetime.fromtimestamp(frame.observed, timezone.utc).isoformat(
            timespec="microseconds"
        ),
        "lamps": {k: list(v) for k, v in zip(nine_wire.LAMPS, frame.lamps, strict=True)},
    }


def _validate(data):
    if type(data) is not dict or set(data) != {"schema", "request_id", "text", "lamps", "observed_at"}:
        raise ValueError("unexpected_fields")
    ref, raw = data["request_id"], data["text"]
    if (
        data["schema"] != SCHEMA
        or type(ref) is not str
        or len(ref) != 32
        or any(c not in "0123456789abcdef" for c in ref)
        or type(raw) is not str
        or not 0 < len(raw) <= 300
        or not raw.strip()
        or "<|" in raw
        or any(ord(c) < 32 for c in raw)
    ):
        raise ValueError("invalid_turn")
    frame = {k: data[k] for k in ("text", "lamps", "observed_at")}
    observed_room(frame, nine_wire.synthetic_room, nine_wire.LAMPS)
    return frame


def _binding(data):
    # Correlation only. Authentication belongs to the enclosing transport.
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _blind(raw):
    return power_check(raw, nine_wire.LAMPS, local_teacher._complete)


class _Probe:
    def __init__(self, frame, nine, roles, blind, pool):
        self.frame = frame
        self.nine = nine
        self.roles = roles
        self.blind = blind
        self.pool = pool
        self.pending = None

    def __call__(self, kind, raw):
        if kind == "teacher":
            return self.roles(raw)
        if kind != "nine" or self.frame["text"] != raw:
            raise ValueError("wrong_request")
        return self.nine(self.frame)

    def paired(self, raw, review):
        decision = self("nine", raw)
        # Only after 9B has seen the original request. The two independent
        # 30B prompts do not see each other's inputs or outputs.
        if self.pool is not None:
            self.pending = self.pool.submit(self.blind, raw)
        return decision, self.roles(dict(review, local_review=True))

    def veto(self, raw):
        return self.blind(raw) if self.pending is None else self.pending.result()


def propose(data, *, nine=None, roles=local_teacher.suggest, blind=_blind, overlap=True):
    """Run on the DGX. This function has no callback to a device executor."""
    start = perf_counter()
    frame = _validate(data)
    binding = _binding(data)
    if nine is None:
        nine = observed_runner(nine_wire.run, nine_wire.synthetic_room, nine_wire.LAMPS)
    raw = frame["text"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        probe = _Probe(frame, nine, roles, blind, pool if overlap else None)
        result = preview(raw, probe=probe)
        vote = None

        def independent(text):
            nonlocal vote
            vote = probe.veto(text)
            return vote

        try:
            review_single(result, raw, independent)
        except (KeyError, TypeError, ValueError, OSError):
            result = vote = None
    _validate(data)
    evidence = None
    if result is not None:
        evidence = {k: result[k] for k in ("实物写入", "云端调用", "路径", "计划", "9B")}
    return {
        "schema": SCHEMA,
        "request_id": data["request_id"],
        "binding": binding,
        "observed_at": frame["observed_at"],
        "executed": False,
        "evidence": evidence,
        "review": vote,
        "elapsed_ms": round(1000 * (perf_counter() - start)),
    }


def checked_reply(data, reply, *, allowed):
    """Bind the reply to this fresh frame. Site scope always comes from the caller."""
    _validate(data)
    if (
        type(reply) is not dict
        or set(reply)
        != {"schema", "request_id", "binding", "observed_at", "executed", "evidence", "review", "elapsed_ms"}
        or any(reply[k] != data[k] for k in ("schema", "request_id", "observed_at"))
        or reply["binding"] != _binding(data)
        or reply["executed"] is not False
        or type(reply["elapsed_ms"]) is not int
        or not 0 <= reply["elapsed_ms"] <= 15000
        or type(reply["evidence"]) is not dict
        or type(allowed) is not frozenset
        or not allowed
        or any(
            type(item) is not tuple
            or len(item) != 2
            or item[0] not in nine_wire.LAMPS
            or type(item[1]) is not bool
            for item in allowed
        )
    ):
        raise ValueError("no_verified_plan")
    step, teacher, preserve = review_single(
        reply["evidence"], data["text"], lambda _: reply["review"], allowed=allowed
    )
    if data["lamps"][step["设备"]][0] is (step["动作"] == "on"):
        raise ValueError("already_at_goal")
    return step, teacher, preserve


def review_only(data, *, blind=None):
    """An independent vote only. The employee retains both full-room 9B scores."""
    start = perf_counter()
    if type(data) is not dict or data.get("review_only") is not True:
        raise ValueError("missing_review_mode")
    request = {k: v for k, v in data.items() if k != "review_only"}
    frame = _validate(request)
    text = frame["text"]
    names = [name for name in nine_wire.LAMPS if name in text]
    if len(names) != 1:
        raise ValueError("not_one_named_lamp")
    name = names[0]
    vote = (
        power_check(text, nine_wire.LAMPS, local_teacher._complete, explain=True)
        if blind is None
        else blind(text)
    )
    evidence = {"source": "independent_review"}
    if vote == {"reason": "unknown_location"}:
        evidence["reason"] = "unknown_location"
        vote = None
    elif type(vote) is dict and set(vote) == {"reason", "span"} and vote["reason"] == "additional_device":
        span = vote["span"]
        if (
            type(span) is not list
            or len(span) != 2
            or not all(type(i) is int for i in span)
            or not 0 <= span[0] < span[1] <= len(text)
        ):
            raise ValueError("invalid_mention")
        evidence.update(vote)
        vote = None
    if vote is not None:
        if (
            type(vote) is not dict
            or set(vote) != {"target", "power"}
            or vote["target"] != name
            or type(vote["power"]) is not bool
        ):
            raise ValueError("invalid_independent_vote")
        step = Step(nine_wire.LAMPS[name], "on" if vote["power"] else "off")
        if not _bound_values(text, Plan((step,))):
            vote = None
    _validate(request)
    return {
        "schema": SCHEMA,
        "request_id": data["request_id"],
        "binding": _binding(data),
        "observed_at": frame["observed_at"],
        "executed": False,
        "evidence": evidence,
        "review": vote,
        "elapsed_ms": round(1000 * (perf_counter() - start)),
    }


def pair_opinion(data):
    """Pair diagnostics never carry an executable vote, even when both roles agree."""
    from .pair_review import evaluate_complete

    return _pair_opinion(data, evaluate_complete)


def _pair_opinion(data, evaluate_complete):
    start = perf_counter()
    if type(data) is not dict or data.get("pair_only") is not True:
        raise ValueError("missing_pair_mode")
    request = {k: v for k, v in data.items() if k != "pair_only"}
    frame = _validate(request)
    evidence = evaluate_complete(frame["text"])
    _validate(request)
    return {
        "schema": SCHEMA,
        "request_id": data["request_id"],
        "binding": _binding(data),
        "observed_at": frame["observed_at"],
        "executed": False,
        "evidence": evidence,
        "review": None,
        "elapsed_ms": round(1000 * (perf_counter() - start)),
    }


def serve(source, sink, *, mixed=None):
    """One trusted, size-bounded stream. No listener, logs, retry or persistent state."""
    for raw in iter(lambda: source.readline(16385), b""):
        if len(raw) > 16384 or not raw.endswith(b"\n"):
            return
        try:
            data = json.loads(raw.decode("utf8"), object_pairs_hook=local_teacher.unique)
            if "mixed_plan" in data:
                if mixed is None:
                    raise ValueError("mixed_not_configured")
                response = mixed(data)
            elif "pair_only" in data:
                response = pair_opinion(data)
            else:
                response = review_only(data) if "review_only" in data else propose(data)
        except Exception:
            response = {"error": "unavailable"}
        sink.write(json.dumps(response).encode("ascii") + b"\n")
        sink.flush()
