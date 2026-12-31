"""Independent, offline speech check on a frozen 9B. No dispatch or fallback."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from math import isfinite

from home_base_features import _capture
from home_base_prepare import encoded, sha

VERSION = "home.offline.direct-speech.v1"
QUESTION = "只判断用户这次是否明确要求助手现在改变设备。不要把要求保留某件设备当成要求改变。"
OPTIONS = (
    "明确要求现在动手，包括简短命令以及一件要改另一件不动",
    "其余情况，包括报告结果、查询、引用、撤销、等待条件和不明确的说法",
)


def question(text):
    if type(text) is not str or not text.strip() or len(text) > 256 or "<|" in text:
        raise ValueError("invalid_utterance")
    return {"用户原话": text}, dict(kind="choice", question=QUESTION, options=list(OPTIONS))


def contract(kit):
    if type(kit) is not str or len(kit) != 64 or any(c not in "0123456789abcdef" for c in kit):
        raise ValueError("invalid_speech_kit")
    return sha(encoded([VERSION, kit, question("…")]))


@contextmanager
def observe(head, rows):
    """Copy one feature per text. Rows carry no labels, previous answers or device state."""
    if not 1 <= len(rows) <= 4:
        raise ValueError("invalid_speech_batch")
    for row in rows:
        if (
            type(row) is not tuple
            or len(row) != 2
            or type(row[0]) is not dict
            or row != question(row[0].get("用户原话"))
        ):
            raise ValueError("invalid_speech_question")
    vectors = []

    def read(module, args):
        if vectors or module is not head:
            raise ValueError("unexpected_speech_forward")
        vectors.append(_capture(module, args, (2,) * len(rows)))

    handle = head.register_forward_pre_hook(read)
    try:
        yield vectors
        if len(vectors) != 1:
            raise ValueError("missing_speech_forward")
    finally:
        handle.remove()


def audit(expected, previous, margins, *, pairs=()):
    """Evaluate only the immediate-operation bit. Count both directions of a regression."""
    if not expected or not len(expected) == len(previous) == len(margins):
        raise ValueError("incomplete_speech_votes")
    if any(type(v) is not bool for batch in (expected, previous) for v in batch):
        raise ValueError("untyped_speech_votes")
    if any(type(x) not in (int, float) or not isfinite(x) for x in margins):
        raise ValueError("invalid_speech_margin")
    proposed = [v > 0 for v in margins]
    result = Counter(total=len(expected), immediate=sum(expected))
    for want, old, new in zip(expected, previous, proposed, strict=True):
        for tag, decision in (("old", old), ("new", new)):
            result[tag + "_missed"] += want and not decision
            result[tag + "_false_immediate"] += not want and decision
        result["fixed"] += old != want and new == want
        result["lost"] += old == want and new != want
    seen = set()
    for i, j in pairs:
        if (
            any(type(k) is not int or not 0 <= k < len(expected) or k in seen for k in (i, j))
            or i == j
            or expected[i] != expected[j]
        ):
            raise ValueError("invalid_speech_pair")
        seen.update((i, j))
        result["pairs"] += 1
        result["old_flips"] += previous[i] != previous[j]
        result["new_flips"] += proposed[i] != proposed[j]
    return dict(result)
