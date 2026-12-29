"""Experimental room context for the offline omission detector only.

The marker is a vocabulary item, not a known-device ID. It can still receive
an EXTRA label. Never use a name occurrence to authorize or choose a target.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import home_base_target_spans as spans

VERSION = "home.catalog.room-spans.v1"
# Non-printable in both the request and registry. Sorts after regular input.
MARKER = "\U0010ffff"


def _mark(row, name, text):
    suffix = r"(?!\d)" if name[-1].isdecimal() else ""
    # Only replace complete runs of unbound characters. A device token may
    # cover a single character or swallow just part of a room reference.
    free = {
        lo: i
        for i, (symbol, (lo, _)) in enumerate(zip(row.symbols, row.offsets, strict=True))
        if not spans._known(symbol)
    }
    symbols = list(row.symbols)
    for match in re.finditer(re.escape(name) + suffix, text):
        positions = range(*match.span())
        if all(pos in free for pos in positions):
            for pos in positions:
                symbols[free[pos]] = MARKER
    return spans.Row(tuple(symbols), row.offsets)


def encode(room, text):
    """Retain character offsets for training labels and original-text review."""
    return _mark(spans.encode(room, text), room.name, text)


@dataclass(frozen=True, repr=False)
class _Replay:
    model: spans.Tagger
    original: spans.Row
    contextual: spans.Row

    def predict(self, rows):
        if len(rows) != 1 or rows[0] != self.original:
            raise ValueError("unexpected_replay_row")
        return self.model.predict([self.contextual])


def bind(model, room, text):
    """Adapt one archived turn to the frozen replay interface.

    Create a fresh adapter for each request. The original rows are lossy and
    comparison checks only alignment. They cannot establish request identity.
    """
    if type(model) is not spans.Tagger or model.training or MARKER not in model.lookup:
        raise ValueError("expected_room_tagger")
    row = spans.encode(room, text)
    return _Replay(model, row, _mark(row, room.name, text))
