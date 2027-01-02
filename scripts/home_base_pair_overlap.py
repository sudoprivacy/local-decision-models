"""Overlap one local, text-only opinion with the first lab planning call.

The parent owns a single turn and provides a bounded worker. There is no
cache between turns. Only a byte-identical query can consume the completion.
The normal signed request and all binding, timing and receipt checks remain
downstream, including independent sampling after the plan has arrived.
"""

import json
from threading import Lock
from time import monotonic

from ldm.mentor import keep_framing, nine_wire, pair_review


def _encode(args):
    return json.dumps(args, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


class Overlap:
    """Text-only work can start at ingress. Never construct an observation here."""

    def __init__(self, pool, endpoints, complete, text):
        if (
            type(text) is not str
            or not 0 < len(text) <= 300
            or not text.strip()
            or "<|" in text
            or any(ord(c) < 32 for c in text)
            or sum(n in text for n in nine_wire.LAMPS) != 2
        ):
            raise ValueError("expected_named_pair")
        self._lock = Lock()
        self._state = "open"
        self._start = monotonic()
        self._text = text
        self._complete = complete
        self._endpoints = endpoints
        self._future = pool.submit(self._original)

    def _original(self):
        captured = []

        def collect(*inputs):
            key = _encode(inputs)
            result = self._complete(*inputs)
            if _encode(inputs) != key:
                raise ValueError("changed_reviewer_inputs")
            captured.append((key, result))
            return result

        def ask(*args):
            return self._endpoints._translate(collect, *args)

        pair_review._original(self._text, ask, keep_framing.PROMPT)
        (stored,) = captured
        return stored

    def discard(self):
        with self._lock:
            if self._state == "open":
                self._state = "closed"
                self._future.cancel()

    def _take(self, *args):
        fields = args[2]["properties"]
        if "形式" not in fields or "涉及设备" not in fields:
            return self._complete(*args)
        with self._lock:
            if self._state != "reviewing":
                raise ValueError("duplicate_original")
            self._state = "consumed"
        remaining = 5 - (monotonic() - self._start)
        if remaining <= 0:
            raise ValueError("expired_original")
        key, result = self._future.result(timeout=remaining)
        if key != _encode(args) or not 0 <= monotonic() - self._start <= 5:
            raise ValueError("unmatched_original")
        return result

    def evaluate(self, data, *, room_name, catalog, score):
        with self._lock:
            if self._state != "open":
                raise ValueError("closed_turn")
            self._state = "reviewing"
        try:
            if data["text"] != self._text or not 0 <= monotonic() - self._start <= 5:
                raise ValueError("wrong_turn")
            reply = self._endpoints.evaluate(
                data, room_name=room_name, catalog=catalog, complete=self._take, score=score
            )
            if self._state != "consumed":
                raise ValueError("missing_original")
            return reply
        finally:
            with self._lock:
                self._state = "closed"
                self._future.cancel()
