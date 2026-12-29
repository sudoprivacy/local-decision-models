"""Aggregate exact-plan outcomes by wording for local, retrospective analysis.

Replace registered names only. This is a diagnostic grouping, not a privacy
filter, an intent classifier or a way to decide which requests to execute.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

from home_base_grade import _outcome
from home_base_review import WRITE_ERRORS

from ldm import home_base as h


def _shape(room, text):
    if type(room) is not h.Room:
        raise ValueError("expected_room")
    h._text(text, 300)
    hits = h._reference_spans(room.devices, text)
    covered = {i for lo, hi, _ in hits for i in range(lo, hi)}
    order = {}
    spans = {}
    for lo, hi, device in hits:
        ordinal = order.setdefault(device.name, len(order))
        spans[lo] = hi, ("device", device.kind, ordinal)
    suffix = r"(?!\d)" if room.name[-1].isdecimal() else ""
    for match in re.finditer(re.escape(room.name) + suffix, text):
        if covered.isdisjoint(range(*match.span())):
            spans[match.start()] = match.end(), ("room",)
    result = []
    i = 0
    while i < len(text):
        if i in spans:
            i, token = spans[i]
            result.append(token)
        else:
            for ch in unicodedata.normalize("NFKC", text[i]).casefold():
                if not ch.isspace() and not unicodedata.category(ch).startswith("P"):
                    result.append(ch)
            i += 1
    if not result:
        raise ValueError("empty_wording")
    return tuple(result)


def compare(training, reviewed):
    """Compare two sequences of complete decisions, grouped by first mention.

    Training contains (room, text), reviewed contains (room, text, expected,
    reference, candidate). Include only cases with an exact full-plan label.
    Keys can contain private text. Keep them local and return counts only.
    """
    known = {_shape(room, text) for room, text in training}
    if not known:
        raise ValueError("missing_training")
    groups = defaultdict(list)
    for room, text, expected, left, right in reviewed:
        if not all(type(x) is h.Decision for x in (expected, left, right)):
            raise ValueError("exact_decisions_required")
        groups[_shape(room, text)].append(tuple(_outcome(expected, x, "exact") for x in (left, right)))
    if not groups:
        raise ValueError("empty_review")
    counts = {"seen": Counter(), "unseen": Counter()}
    for key, values in groups.items():
        bucket = counts["seen" if key in known else "unseen"]
        bucket["requests"] += len(values)
        bucket["wordings"] += 1
        for col, name in enumerate(("reference", "candidate")):
            bucket[name + "_all_correct"] += all(v[col] == "exact" for v in values)
            bucket[name + "_correct"] += sum(v[col] == "exact" for v in values)
            bucket[name + "_write_errors"] += sum(v[col] in WRITE_ERRORS for v in values)
    return {name: dict(bucket) for name, bucket in counts.items()}
