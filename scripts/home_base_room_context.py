"""Compare room labels on frozen, synthetic 9B requests without dispatch.

Keep the complete room for identity, scope checks and downstream audit.
Only the state presented to the scorer can differ between the two arms.
"""

from __future__ import annotations

import unicodedata
from copy import deepcopy

import home_base_channel_preview as channel
from home_base_prepare import encoded, sha

VERSION = "home.offline.room-context.v1"
ALIAS = "当前房间"


def _fold(name):
    return unicodedata.normalize("NFKC", name).casefold()


def implicit(record):
    """Never alias an explicitly named registered place or a colliding symbol."""
    room = channel._input(record)
    text = _fold(record["text"])
    names = {_fold(n) for n in record["registered_rooms"]}
    reserved = names | {_fold(d.name) for d in room.devices}
    return ALIAS not in reserved and not any(n in text for n in names)


def questions(record, *, neutral):
    if type(neutral) is not bool:
        raise ValueError("explicit_context_arm_required")
    room = channel._input(record)
    batch = channel.turn.questions(room, record["text"])
    if neutral and implicit(record):
        for row in batch:
            row["state"]["房间"] = ALIAS
    return batch


def _inputs(batch):
    return [(row["state"], row["question"]) for row in batch]


def evaluate(record, score, heads, referee, *, neutral):
    """Return a private comparison record, never a transport-compatible proposal."""
    source = deepcopy(record)
    original = questions(source, neutral=False)
    arm = questions(source, neutral=neutral)
    inputs = _inputs(arm)
    before = encoded(inputs)
    calls = 0

    def bound(batch):
        nonlocal calls
        calls += 1
        if calls != 1 or encoded(batch) != encoded(_inputs(original)):
            raise ValueError("unexpected_room_batch")
        probabilities, ms = score(inputs)
        if before != encoded(inputs):
            raise ValueError("modified_room_context")
        return probabilities, ms

    result = channel.submit(source, bound, heads, referee=referee)
    if calls != 1 or encoded(source) != encoded(record):
        raise ValueError("room_comparison_changed")
    plan = result["plan"]
    if plan["mode"] != "advice" or plan["executed"] is not False:
        raise ValueError("expected_offline_advice")
    return {
        "trial": VERSION,
        "neutral": neutral,
        "changed": original != arm,
        "record": sha(encoded(source)),
        "model_input": sha(before),
        "choice": [plan["route"], plan["steps"], plan["preserve"]],
        "ms": plan["inference_ms"],
    }


def load(model, kit, digest, referee, referee_sha256):
    """Use the immutable turn runtime. No replacement of the office service."""
    score, heads, ref = channel.load_runtime(
        model, kit, digest, referee=referee, referee_sha256=referee_sha256
    )
    return lambda record, *, neutral: evaluate(record, score, heads, ref, neutral=neutral)
