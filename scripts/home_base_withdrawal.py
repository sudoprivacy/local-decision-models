"""Offline two-lamp question experiment. Never send the draft to a device.

The two named actions are scored in the original batch. A retracted action
is absent from the draft, while an explicit preservation remains observable.
This interface is excluded from the deployed planner and its permissions.
"""

import hashlib
import json
from dataclasses import asdict

import home_base_turn as turn
from home_base_score import score_batch

from ldm import home_base as h

VERSION = "home.withdrawal.experiment.v1"
WITHDRAW = "withdraw"
_ROLE = (
    "判断指定对象最终还要做什么。第一个要求和第二个要求按原话顺序区分。"
    "用户改口取消了这一项，选撤回。明确要求这盏灯维持当前状态，选保持原样。"
    "只取消另一项时，本项仍按用户要求选择。整句话不执行或不确定时选暂不处理。"
)


def questions(room, text):
    rows = turn.questions(room, text)
    refs = h._references(room, text)
    if (
        len(refs) == 2
        and len(h._reference_spans(room.devices, text)) == 2
        and all(d.kind == "lamp" for d in refs)
        and all(set(q["codes"]) == {"status", "on", "off", "preserve", "stop"} for q in rows[1:-1])
    ):
        for row in rows[1:-1]:
            row["codes"].append(WITHDRAW)
            row["question"]["question"] = _ROLE
            row["question"]["options"].append("撤回这一个要求，不再列入计划")
    return rows


def resolve(room, text, votes):
    rows = questions(room, text)
    if (
        type(votes) not in (tuple, list)
        or len(votes) != len(rows)
        or any(v is not None and v not in row["codes"] for v, row in zip(votes, rows, strict=True))
    ):
        raise ValueError("invalid_withdrawal_choices")
    if WITHDRAW not in votes:
        return turn.resolve(room, text, votes)
    if votes[0] != "one" or votes[-1] != "named_now" or votes.count(WITHDRAW) != 1:
        return h.Decision("stop")
    remaining = [
        (row["state"]["指定对象"], v) for row, v in zip(rows[1:-1], votes[1:-1], strict=True) if v != WITHDRAW
    ]
    if len(remaining) != 1 or remaining[0][1] not in ("on", "off"):
        return h.Decision("stop")
    return h.Decision("write", tuple(remaining))


def binding(room, text):
    raw = json.dumps([VERSION, asdict(room), questions(room, text)], ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def infer(room, text, score):
    before = binding(room, text)
    result = score_batch(questions(room, text), score, turn_review=True)
    if before != binding(room, text):
        raise ValueError("input_changed")
    return resolve(room, text, [v for v, _ in result["votes"]]), result["ms"]
