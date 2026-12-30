"""Offline ablation of spoken lamp percentages. No execution or change to the default planner."""

from __future__ import annotations

import re
from copy import deepcopy

import home_base_turn as turn
import home_base_values as values
from home_base_prepare import encoded
from home_base_score import score_batch

from ldm import home_base as h

ARMS = ("original", "options", "digits")
_NUM = "〇零一二两三四五六七八九十百千万亿半点"
_WORD = re.compile(rf"百分之\s*([{_NUM}]+)|([{_NUM}]+)\s*成")
_VALUE = {word: n for n, word in values._PERCENT_WORDS.items() if 1 <= n <= 100}
_LEFT = re.compile(
    rf"(?:[{_NUM}\d+＋\-－−.．/负正约近超~～]|[{_NUM}\d]\s*[到至或]|大概|差不多|至少|最多|不超过)\s*$"
)
_RIGHT = re.compile(
    rf"^\s*(?:亮度?\s*)?(?:[{_NUM}\d%％+＋\-－−.．/成多余至到倍折~～]|或|左右|以上|以下|上下|以内|附近|大约)"
)


def _variant(room, text):
    """Construct one numeric control and check that no target was added or lost."""
    h._text(text, 300)
    if type(room) is not h.Room:
        raise ValueError("invalid_room")
    refs = h._reference_spans(room.devices, text)
    if not 1 <= len(refs) <= 2 or any(d.kind != "lamp" for _, _, d in refs):
        raise ValueError("expected_named_lamps")
    # Separate the mentions before scanning, including names that contain numbers.
    start = 0
    literals = []
    for lo, hi, _ in (*refs, (len(text), len(text), None)):
        part = text[start:lo]
        matches = list(_WORD.finditer(part))
        if (
            part.count("百分之") != sum(m[1] is not None for m in matches)
            or len(list(values._TENTHS.finditer(part))) != sum(m[2] is not None for m in matches)
            or values._UNSUPPORTED_RATIO.search(part)
            or values._UNIT_END.search(part)
        ):
            raise ValueError("unsupported_quantity")
        for m in matches:
            before, after = part[: m.start()], part[m.end() :]
            # A value after 调到 is valid. A numeric range is not a second candidate.
            if _LEFT.search(before) or _RIGHT.search(after):
                raise ValueError("inexact_quantity")
            pct = _VALUE.get(m[1]) if m[1] else values._PERCENT.get(m[2])
            if pct is None:
                raise ValueError("invalid_quantity")
            literals.append((start + m.start(), start + m.end(), pct))
        start = hi
    if len(literals) != 1:
        raise ValueError("expected_one_quantity")
    lo, hi, pct = literals[0]
    owners = [d.name for _, end, d in refs if end <= lo]
    if not owners:
        raise ValueError("unbound_quantity")
    digits = f"{pct}%"
    canonical = text[:lo] + digits + text[hi:]
    shift = len(digits) - (hi - lo)
    expected = tuple((a, b, d) if b <= lo else (a + shift, b + shift, d) for a, b, d in refs)
    if h._reference_spans(room.devices, canonical) != expected:
        raise ValueError("changed_references")
    if values._sources(room, canonical) != [(owners[-1], ("%", pct))]:
        raise ValueError("unbound_quantity")
    return canonical, owners[-1], pct


def questions(room, text):
    """Only the middle arm changes the options while holding the whole input fixed."""
    canonical, _, pct = _variant(room, text)
    original = turn.questions(room, text)
    numeric = turn.questions(room, canonical)
    options = deepcopy(numeric)
    for old, new in zip(original, options, strict=True):
        new["state"]["用户原话"] = text
        added = [k for k in new["codes"] if k not in old["codes"]]
        if (
            old["state"] != new["state"]
            or old["question"]["question"] != new["question"]["question"]
            or [k for k in new["codes"] if k in old["codes"]] != old["codes"]
            or added not in ([], [f"brightness:{pct}"], [f"others/brightness:{pct}"])
        ):
            raise ValueError("changed_question")
    if any(f"brightness:{pct}" not in row["codes"] for row in options[1:-1]):
        raise ValueError("missing_numeric_option")
    return dict(zip(ARMS, (original, options, numeric), strict=True))


def checked(room, text, arm, result):
    """Recheck a private score trace. Return the draft and a separate value-coverage flag."""
    if (
        arm not in ARMS
        or type(result) is not dict
        or set(result) != {"ms", "votes", "h"}
        or type(result["votes"]) is not list
        or any(type(v) is not list or len(v) != 2 or type(v[1]) is not list for v in result["votes"])
    ):
        raise ValueError("invalid_percent_study")
    batch = questions(room, text)[arm]
    raw = [p for _, p in result["votes"]]
    replay = score_batch(batch, lambda _: (raw, result["ms"]), turn_review=True)
    if encoded(replay) != encoded(result):
        raise ValueError("changed_percent_study")
    canonical, owner, pct = _variant(room, text)
    source = text if arm == "original" else canonical
    draft = turn.resolve(room, source, [code for code, _ in replay["votes"]])
    covered = values.covered(room, source, draft)
    if draft.route == "write":
        bindings = [(name, op) for name, op in draft.steps if op.startswith("brightness:")]
        covered = covered and bindings == [(owner, f"brightness:{pct}")]
    return draft, covered
