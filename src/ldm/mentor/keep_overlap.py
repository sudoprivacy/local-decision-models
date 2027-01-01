"""Overlap independent local language checks with a separate state-free planning call.

One private authenticated stream per caller. Every start is paired with the
original plugin request or an explicit discard. Never reuse a review, infer
an action, or construct an observation from the language model's answers.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import monotonic

from . import keep_review, local_teacher, native_power, nine_wire, pair_review

SCHEMA = "residential.keep_overlap.v1"


def _start(data):
    if (
        type(data) is not dict
        or set(data) != {"schema", "id", "text"}
        or data["schema"] != SCHEMA
        or type(data["id"]) is not str
        or not re.fullmatch("[0-9a-f]{32}", data["id"])
    ):
        raise ValueError("invalid_start")
    text = data["text"]
    if (
        type(text) is not str
        or not 0 < len(text) <= 300
        or "<|" in text
        or any(ord(c) < 32 for c in text)
        or sum(n in text for n in nine_wire.LAMPS) != 2
    ):
        raise ValueError("invalid_pair_text")
    return text


def _bound(start, finish):
    if (
        type(finish) is not dict
        or set(finish) != {"schema", "id", "query"}
        or finish["schema"] != SCHEMA
        or finish["id"] != start["id"]
    ):
        raise ValueError("different_turn")
    if finish["query"] is None:
        return None
    request = keep_review._request(finish["query"])
    if request["text"] != start["text"] or request["request_id"] == start["id"]:
        raise ValueError("different_turn")
    return request


def _read(stream):
    raw = stream.readline(16385)
    if not raw:
        return None
    if len(raw) > 16384 or not raw.endswith(b"\n"):
        raise ValueError("invalid_frame")
    data = json.loads(raw.decode("utf8"), object_pairs_hook=local_teacher.unique)
    if type(data) is not dict:
        raise ValueError("invalid_frame")
    return data


def _start_reviews(text, pool):
    return pool.submit(pair_review.evaluate_complete, text), pool.submit(native_power._blind, text)


def _turn(start, source, pool, begin=_start_reviews):
    text = _start(start)
    began = monotonic()
    # Neither task receives a frame, an identity, a direction, or the other vote.
    roles, blind, *dependencies = begin(text, pool)
    finish = _read(source)
    request = _bound(start, finish)
    result = None
    if request is None:
        # Bound queue depth even when the planner declines every request.
        for job in (roles, blind, *dependencies):
            if not job.cancel():
                job.exception()
    else:
        # The original reviewer validates the real four-lamp sample before
        # and after waiting. No verdict exists until the request arrives.
        pair = native_power._pair_opinion(request, lambda raw: roles.result())
        vote = blind.result()
        elapsed = round((monotonic() - began) * 1000)
        result = dict(
            schema=keep_review.SCHEMA,
            binding=native_power._binding(finish["query"]),
            pair=pair,
            blind=vote,
            executed=False,
            elapsed_ms=elapsed,
        )
        keep_review.checked(finish["query"], result)
    return dict(schema=SCHEMA, binding=native_power._binding([start, finish, result]), review=result)


def serve(source, sink, *, begin=_start_reviews):
    """Bounded two-frame protocol. Terminate on any ambiguity about stream alignment."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            try:
                start = _read(source)
                if start is None:
                    return
                out = _turn(start, source, pool, begin)
            except Exception:
                sink.write(b'{"error":"unavailable"}\n')
                sink.flush()
                return
            sink.write(json.dumps(out).encode("ascii") + b"\n")
            sink.flush()


class Review:
    """Use for one turn only. The owning transport enforces timeouts and authentication."""

    def __init__(self, send, exchange):
        self._send = send
        self._exchange = exchange
        self._started = False
        self._pending = None

    def begin(self, planner_packet):
        if self._started:
            raise ValueError("duplicate_start")
        self._started = True
        start = dict(schema=SCHEMA, id=planner_packet["id"], text=planner_packet["text"])
        _start(start)
        self._send(dict(start))
        self._pending = start

    def _finish(self, query):
        start = self._pending
        if start is None:
            raise ValueError("no_pending_turn")
        finish = dict(schema=SCHEMA, id=start["id"], query=query)
        try:
            _bound(start, finish)
        except Exception:
            # No frame was sent. Close exactly this pending turn before the
            # caller can submit a different one on the same stream.
            if query is not None:
                self.discard()
            raise
        self._pending = None
        original = native_power._binding(finish)
        reply = self._exchange(finish)
        if (
            type(reply) is not dict
            or set(reply) != {"schema", "binding", "review"}
            or reply["schema"] != SCHEMA
            or native_power._binding(finish) != original
            or reply["binding"] != native_power._binding([start, finish, reply["review"]])
        ):
            raise ValueError("invalid_overlap_reply")
        value = reply["review"]
        if query is not None:
            keep_review.checked(query, value)
        elif value is not None:
            raise ValueError("undiscarded_opinion")
        return value

    def __call__(self, query):
        if query is None:
            raise ValueError("missing_review")
        return self._finish(query)

    def discard(self):
        if self._pending is not None:
            self._finish(None)


@contextmanager
def overlap(planner, send, exchange):
    """Keep all planner calls intact. Never start a second review for confirmation."""
    review = Review(send, exchange)
    first = True

    def plan(packet):
        nonlocal first
        if first:
            first = False
            # Match the existing review protocol's two registered names.
            # This is not a decision about whether the user wants a change.
            if sum(name in packet["text"] for name in nine_wire.LAMPS) == 2:
                review.begin(packet)
        return planner(packet)

    try:
        yield plan, review
    finally:
        review.discard()


def _candidate(packet, checked):
    """Schedule work only. The original room projection and execution checks still apply."""
    plan = checked["plan"]
    if (
        checked["scheduled"] is not False
        or checked["cloud"] is not False
        or checked["scope_batches"] != 0
        or plan["mode"] != "advice"
        or plan["executed"] is not False
        or plan["route"] != "write"
        or len(plan["steps"]) != 1
        or len(plan["preserve"]) != 1
    ):
        return False
    step = plan["steps"][0]
    names = {n for n in nine_wire.LAMPS if n in packet["text"]}
    return (
        set(step) == {"device", "operation"}
        and step["operation"] in ("on", "off")
        and len(names) == 2
        and names == {step["device"], plan["preserve"][0]}
    )


@contextmanager
def after_plan(packet, checked, send, exchange):
    """Start on the trusted planner host *after* validating a first room reply.

    The caller owns the private streams and checks the planner's session,
    nonce and reply binding. Forward the original answer unmodified even when
    no review is scheduled. Confirmation must go back to the original planner.
    """
    if not _candidate(packet, checked):
        yield None
        return
    review = Review(send, exchange)
    review.begin(packet)
    try:
        yield review
    finally:
        review.discard()
