"""Compare three whole-turn scope questions offline without changing the action heads."""

from __future__ import annotations

from copy import deepcopy

import home_base_turn as turn
from home_base_prepare import encoded
from home_base_score import score_batch

from ldm import home_base as home

VERSION = "home.scope.prompt.study.v1"
ARMS = ("original", "scope", "counts")
SCOPE = (
    "集合词的范围由它指向的对象决定。逐一点名后要求一起操作，可以只涉及列出的灯。"
    "区分只改点名的灯、保留点名的灯并改其余灯、全房间每一盏灯都改。"
)


def questions(room, text):
    """Identical state, original utterance, choices and ordering in all three rows."""
    original = turn.questions(room, text)[-1]
    lamps = sum(d.kind == "lamp" for d in room.devices)
    named = sum(d.kind == "lamp" for d in home._references(room, text))
    if not lamps or named > lamps:
        raise ValueError("invalid_lamp_count")
    count = f"本房间共登记{lamps}盏灯，原话点名{named}盏，另有{lamps - named}盏未点名。"
    rows = [deepcopy(original) for _ in ARMS]
    for row, suffix in zip(rows, ("", SCOPE, count), strict=True):
        row["question"]["question"] += suffix
    return rows


def probe(room, text, score):
    return score_batch(questions(room, text), score)


def checked_choices(room, text, response):
    """Recompute the question digest and every selected code from raw scores."""
    if (
        type(response) is not dict
        or set(response) != {"ms", "votes", "h"}
        or type(response["votes"]) is not list
        or len(response["votes"]) != len(ARMS)
        or any(type(v) is not list or len(v) != 2 or type(v[1]) is not list for v in response["votes"])
    ):
        raise ValueError("invalid_scope_study")
    result = probe(room, text, lambda _: ([v[1] for v in response["votes"]], response["ms"]))
    if encoded(result) != encoded(response):
        raise ValueError("inconsistent_scope_study")
    return dict(zip(ARMS, (v[0] for v in result["votes"]), strict=True))
