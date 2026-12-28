"""Offline sequence labeling of requests that may exceed a home's catalog.

Raw text stays local. The optional tagger only withholds proposals. It never
authorizes actions, assigns a device, edits a command or calls a model service.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ldm import home_base as h

VERSION = "home.catalog.spans.v1"
PLAIN, EXTRA, CONTEXT = range(3)
PAD, UNKNOWN, DIGIT, SPACE, PUNCT = range(5)
_KINDS = tuple(sorted(h.KINDS))
FIRST = 5 + len(_KINDS)
MAX_ROWS = 16384
MAX_VOCAB = 8192
MAX_BATCH = 128


@dataclass(frozen=True, repr=False)
class Row:
    symbols: tuple[str | int, ...]
    offsets: tuple[tuple[int, int], ...]


def _symbol(ch):
    if ch.isspace():
        return SPACE
    if ch.isdecimal():
        return DIGIT
    if unicodedata.category(ch).startswith("P"):
        return PUNCT
    return ch


def encode(room, text):
    if type(room) is not h.Room:
        raise ValueError("invalid_room")
    h._text(text, 300)
    entries = h._reference_spans(room.devices, text)
    symbols = []
    offsets = []
    cursor = 0
    for start, end, obj in entries:
        for i in range(cursor, start):
            symbols.append(_symbol(text[i]))
            offsets.append((i, i + 1))
        symbols.append(5 + _KINDS.index(obj.kind))
        offsets.append((start, end))
        cursor = end
    for i in range(cursor, len(text)):
        symbols.append(_symbol(text[i]))
        offsets.append((i, i + 1))
    return Row(tuple(symbols), tuple(offsets))


def _known(symbol):
    return type(symbol) is int and 5 <= symbol < FIRST


def labels(row, annotations):
    """Annotations are exact codepoint ranges. Never infer a label from a verb."""
    if type(annotations) not in (tuple, list):
        raise ValueError("invalid_spans")
    y = [PLAIN] * len(row.symbols)
    prior = 0
    for span in annotations:
        if type(span) not in (list, tuple) or len(span) != 3 or any(type(v) is not int for v in span):
            raise ValueError("invalid_span")
        start, end, tag = span
        if not prior <= start < end <= row.offsets[-1][1] or tag not in (EXTRA, CONTEXT):
            raise ValueError("invalid_span")
        for i, (lo, hi) in enumerate(row.offsets):
            if hi > start and lo < end:
                if _known(row.symbols[i]):
                    raise ValueError("overlaps_registered_name")
                y[i] = tag
        prior = end
    return tuple(y)


def vocabulary(rows):
    if not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("invalid_training_size")
    chars = tuple(sorted({ch for row in rows for ch in row.symbols if type(ch) is str}))
    if len(chars) > MAX_VOCAB:
        raise ValueError("vocabulary_too_large")
    return chars


def table(chars):
    if (
        type(chars) is not tuple
        or len(chars) > MAX_VOCAB
        or any(type(c) is not str or len(c) != 1 or c != _symbol(c) for c in chars)
        or tuple(sorted(set(chars))) != chars
    ):
        raise ValueError("invalid_vocabulary")
    return {c: i + FIRST for i, c in enumerate(chars)}


def batch(rows, lookup):
    if not 1 <= len(rows) <= MAX_BATCH:
        raise ValueError("invalid_batch")
    lens = [len(r.symbols) for r in rows]
    if min(lens) < 1 or max(lens) > 300:
        raise ValueError("invalid_sequence")

    def ids(row):
        return [s if type(s) is int else lookup.get(s, UNKNOWN) for s in row.symbols] + [PAD] * (
            max(lens) - len(row.symbols)
        )

    return torch.tensor([ids(r) for r in rows], dtype=torch.long, device="cpu"), torch.tensor(
        lens, dtype=torch.long, device="cpu"
    )


class Tagger(nn.Module):
    """Two-sided context, one tag distribution per unbound character."""

    def __init__(self, chars):
        super().__init__()
        self.lookup = table(chars)
        self.embed = nn.Embedding(FIRST + len(chars), 32, padding_idx=PAD, device="cpu")
        self.context = nn.GRU(32, 48, batch_first=True, bidirectional=True, device="cpu")
        self.project = nn.Linear(96, 3, device="cpu")

    def forward(self, ids, lengths):
        seq = pack_padded_sequence(self.embed(ids), lengths, batch_first=True, enforce_sorted=False)
        data, _ = self.context(seq)
        hidden, _ = pad_packed_sequence(data, batch_first=True)
        return self.project(hidden)

    @torch.inference_mode()
    def predict(self, rows):
        if self.training:
            raise ValueError("evaluation_mode_required")
        v = self(*batch(rows, self.lookup)).softmax(-1)
        if not v.isfinite().all().item():
            raise ValueError("nonfinite_scores")
        return [
            segments(row, p[: len(row.symbols)]) for row, p in zip(rows, v[:, :, EXTRA].tolist(), strict=True)
        ]


def segments(row, scores):
    """Decode half-open character ranges, with no span crossing a known name."""
    if len(scores) != len(row.symbols):
        raise ValueError("invalid_scores")
    result = []
    for ch, (start, end), value in zip(row.symbols, row.offsets, scores, strict=True):
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError("invalid_scores")
        if _known(ch) or value <= 0.5:
            continue
        if result and result[-1][1] == start:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return tuple(result)


def reviewed(original, spans):
    if type(original) is not h.Decision or type(spans) is not tuple:
        raise ValueError("invalid_comparison")
    return h.Decision("stop") if spans and original.route == "write" else original
