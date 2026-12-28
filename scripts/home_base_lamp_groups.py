"""Experimental scope choices for local lamp proposals. No gateway or web integration.

Excepted groups are deliberately narrow: one shared goal for the other lamps
and one or two named exceptions. Never infer a group from an endpoint vote.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

from home_base_score import score_batch

from ldm import home_base as h

VERSION = "home.lamps.experiment.v1"
_SCOPE = (
    "根据完整原话判断本次范围。只改点名的对象时按实际改动数选一台或两台，保持原样的不算改动。"
    "只有用户明确要求同时调整本房间没点名的全部灯时，才选择含其余灯的选项。"
    "地点不符、还有要求不能完成、否定或只问方法时不要操作。"
)


def _remaining(room, text):
    named = h._references(room, text)
    if not 1 <= len(named) <= 2 or any(d.kind != "lamp" for d in named):
        return ()
    return tuple(d for d in room.devices if d.kind == "lamp" and d not in named)


def questions(room, text):
    rows = h.questions(room, text)
    others = _remaining(room, text)
    if not others:
        return rows
    route = rows[0]
    # The catalog is local. Show neither the names nor states of unrelated devices.
    route["question"]["question"] = _SCOPE
    for op, desc in h._choices(others[0], text).items():
        if op in ("status", "preserve", "stop"):
            continue
        route["codes"].append("others/" + op)
        route["question"]["options"].append(f"留出点名的例外，未点名的其余{len(others)}盏灯全部{desc}")
    if len(route["codes"]) > 20:
        raise ValueError("too_many_scope_options")
    return rows


def resolve(room, text, votes):
    rows = questions(room, text)
    if (
        type(votes) not in (list, tuple)
        or len(votes) != len(rows)
        or any(v is not None and v not in q["codes"] for v, q in zip(votes, rows, strict=True))
    ):
        raise ValueError("unknown_choice")
    if votes[0] is None or not votes[0].startswith("others/"):
        return h.resolve(room, text, votes)
    op = votes[0].split("/", 1)[1]
    named = h._references(room, text)
    others = _remaining(room, text)
    keep = tuple(d.name for d, v in zip(named, votes[1:], strict=True) if v == "preserve")
    # A group exception must be explicit. No partial actions if a named
    # choice conflicts, is tied, or asks for a different operation.
    if not others or not keep or any(v not in ("preserve", op) for v in votes[1:]):
        return h.Decision("stop")
    if any(op not in h._choices(d, text) for d in others):
        return h.Decision("stop")
    goals = tuple((d.name, op) for d in room.devices if d.kind == "lamp" and d.name not in keep)
    return h.Decision("write", goals, keep)


def binding(room, text):
    return hashlib.sha256(
        json.dumps([VERSION, asdict(room), questions(room, text)], ensure_ascii=False).encode()
    ).hexdigest()


def training_rows(room, text, labels):
    rows = questions(room, text)
    plan = resolve(room, text, labels)
    if (
        any(v is None for v in labels)
        or (labels[0] in ("stop", "mentor") and any(v != "stop" for v in labels[1:]))
        or (labels[0] != "stop" and plan.route == "stop")
    ):
        raise ValueError("inconsistent_training_target")
    return [
        dict(
            state=json.dumps(q["state"], ensure_ascii=False),
            questions=[q["question"] | {"gold": q["codes"].index(v)}],
        )
        for q, v in zip(rows, labels, strict=True)
    ]


def infer(room, text, score):
    before = binding(room, text)
    result = score_batch(questions(room, text), score)
    if before != binding(room, text):
        raise ValueError("input_changed")
    decision = resolve(room, text, [v for v, p in result["votes"]])
    return decision, result["ms"]
