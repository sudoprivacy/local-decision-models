"""A separate read-only worker for two named lamps and one immediate power effect.

The independent reviewer never receives either the original plan or the device
states. No dispatch, credentials from the caller, retries or fallbacks.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import NamedTuple

from . import local_teacher, native_power, nine_wire

SCHEMA = "residential.keep_review.v1"


class Opinion(NamedTuple):
    target: str
    power: bool
    preserve: str


def _request(data):
    if type(data) is not dict or data.get("schema") != SCHEMA:
        raise ValueError("expected_keep_review")
    original = dict(data, schema=native_power.SCHEMA)
    frame = native_power._validate(original)
    if sum(name in frame["text"] for name in nine_wire.LAMPS) != 2:
        raise ValueError("expected_two_names")
    return dict(original, pair_only=True)


def agree(text, evidence, vote) -> Opinion | None:
    """Check typed independent opinions, including the protected member."""
    names = {n for n in nine_wire.LAMPS if n in text}
    if len(names) != 2 or type(evidence) is not dict or evidence.get("source") != "independent_pair":
        raise ValueError("bad_pair_opinion")
    if vote is not None and (
        type(vote) is not dict
        or set(vote) != {"target", "power"}
        or type(vote["power"]) is not bool
        or type(vote["target"]) is not str
        or vote["target"] not in nine_wire.LAMPS
    ):
        raise ValueError("bad_blind_opinion")
    if set(evidence) == {"source", "reason"} and evidence["reason"] in (
        "location",
        "scope",
        "order",
        "not_immediate",
        "incomplete",
    ):
        return None
    goals = evidence.get("goals")
    if set(evidence) != {"source", "goals"} or type(goals) is not dict or set(goals) != names:
        raise ValueError("bad_goal_set")
    for goal in goals.values():
        if type(goal) is not dict or set(goal) != {"op", "value"}:
            raise ValueError("invalid_role")
        if goal["op"] == "bright":
            if type(goal["value"]) is not int or not 1 <= goal["value"] <= 100:
                raise ValueError("invalid_level")
        elif goal["op"] not in ("on", "off", "preserve") or goal["value"] is not None:
            raise ValueError("invalid_power")
    if vote is None or vote["target"] not in names:
        return None
    target, power = vote["target"], vote["power"]
    (keep,) = names - {target}
    if goals[target]["op"] != ("on" if power else "off") or goals[keep]["op"] != "preserve":
        return None
    return Opinion(target, power, keep)


def checked(data, reply):
    """Validate a *current* reply. A stale or substituted frame cannot be reused."""
    request = _request(data)
    if (
        type(reply) is not dict
        or set(reply) != {"schema", "binding", "pair", "blind", "executed", "elapsed_ms"}
        or reply["schema"] != SCHEMA
        or reply["binding"] != native_power._binding(data)
        or reply["executed"] is not False
        or type(reply["elapsed_ms"]) is not int
        or not 0 <= reply["elapsed_ms"] <= 15000
    ):
        raise ValueError("invalid_keep_reply")
    pair = reply["pair"]
    if (
        type(pair) is not dict
        or set(pair)
        != {"schema", "request_id", "observed_at", "binding", "executed", "evidence", "review", "elapsed_ms"}
        or any(pair[k] != request[k] for k in ("schema", "request_id", "observed_at"))
        or pair["binding"] != native_power._binding(request)
        or pair["review"] is not None
        or pair["executed"] is not False
        or type(pair["elapsed_ms"]) is not int
        or not 0 <= pair["elapsed_ms"] <= reply["elapsed_ms"]
    ):
        raise ValueError("invalid_pair_reply")
    return agree(request["text"], pair["evidence"], reply["blind"])


def evaluate(data):
    return _evaluate(data, native_power.pair_opinion)


def study_speech(data, *, speech_check):
    """Isolated comparison only. The installed stream cannot select this reviewer."""
    from . import pair_review

    if not callable(speech_check):
        raise ValueError("missing_speech_check")

    def check(text):
        return pair_review._evaluate(
            text,
            None,
            local_teacher._complete,
            local_teacher.suggest,
            check_coverage=True,
            speech_check=speech_check,
        )

    return _evaluate(data, lambda req: native_power._pair_opinion(req, check))


def _evaluate(data, pair_check, *, blind_check=None, started=None):
    start = perf_counter() if started is None else started
    request = _request(data)
    binding = native_power._binding(data)
    with ThreadPoolExecutor(max_workers=1) as pool:
        blind = pool.submit(native_power._blind if blind_check is None else blind_check, request["text"])
        pair = pair_check(request)
        vote = blind.result()
    reply = dict(
        schema=SCHEMA,
        binding=binding,
        pair=pair,
        blind=vote,
        executed=False,
        elapsed_ms=round(1000 * (perf_counter() - start)),
    )
    checked(data, reply)
    return reply


def serve(source, sink, *, review=None):
    """One authenticated parent stream, separate from all installed review routes."""
    for raw in iter(lambda: source.readline(16385), b""):
        if len(raw) > 16384 or not raw.endswith(b"\n"):
            return
        try:
            data = json.loads(raw.decode("utf8"), object_pairs_hook=local_teacher.unique)
            reply = (evaluate if review is None else review)(data)
        except Exception:
            reply = {"error": "unavailable"}
        sink.write(json.dumps(reply).encode("ascii") + b"\n")
        sink.flush()
