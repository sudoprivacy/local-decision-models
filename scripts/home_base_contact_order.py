"""Offline ablation of device order cues in paired contact instructions.

Only the device question is varied. The original utterance, intent, timing,
options and catalog remain fixed. Each arm is scored as a separate batch.
No channel state, credentials or control transport are accepted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import home_base_turn as turn
from home_base_grade import _evaluate
from home_base_score import score_batch

from ldm import home_base as h
from ldm.home_base_scope import _channels, _norm

VERSION = "home.contact.order.study.v1"


def eligible(room, text):
    # Repeated references can describe a correction, not a new step.
    turn.questions(room, text)
    mentions = h._reference_spans(room.devices, text)
    return (
        len(mentions) == 2
        and mentions[0][2] != mentions[1][2]
        and all(d.kind in ("relay", "panel") for _, _, d in mentions)
        and len(_channels(_norm(text), room)) == 2
    )


def questions(room, text):
    if not eligible(room, text):
        raise ValueError("expected_two_contact_mentions")
    batch = turn.questions(room, text)
    spans = h._reference_spans(room.devices, text)
    for item, (_, _, device), ordinal in zip(batch[1:-1], spans, ("第一", "第二"), strict=True):
        if item["state"]["指定对象"] != device.name:
            raise ValueError("unexpected_mention_order")
        question = item["question"]
        question["question"] = f"指定对象是原话中{ordinal}个被点名的设备。" + question["question"]
    return batch


def binding(room, text):
    body = [VERSION, asdict(room), questions(room, text)]
    return hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()


def infer(room, text, score):
    before = binding(room, text)
    result = score_batch(questions(room, text), score, turn_review=True)
    if binding(room, text) != before:
        raise ValueError("input_changed")
    return turn.resolve(room, text, [vote for vote, _ in result["votes"]]), result["ms"]


def compare(room, text, original, ordered):
    """Verify independently bound raw votes, never transplant them between arms."""
    import sys

    baseline = _evaluate(room, text, turn.questions(room, text), original, interface=turn)
    changed = _evaluate(room, text, questions(room, text), ordered, interface=sys.modules[__name__])
    return baseline, changed
