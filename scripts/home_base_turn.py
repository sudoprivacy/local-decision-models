"""An offline, parallel whole-request question for the 9B lamp experiment.

The reviewer never sees a draft. It cannot select a device or add a write.
A mentor outcome is a local routing suggestion and sends nothing externally.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import home_base_lamp_groups as groups
from home_base_score import score_batch

from ldm import home_base as h

VERSION = "home.turn.experiment.v1"
_QUESTION = (
    "独立判断用户这次是否要求立即操作本房间，范围包括哪些对象。"
    "先看是否有取消、举例、地点限制、附加要求或未满足的时间条件。"
    "只保留某一盏不代表取消整句。已经发生的事和仍需等待的事分开判断。"
)
_OPTIONS = {
    "named_now": "立即操作，只改变点名的对象。可同时要求保留另一个对象",
    "except_now": "立即操作未点名的其余所有灯，另有点名的灯明确不动",
    "room_now": "立即开关本房间所有灯，无一例外",
    "observe": "只查询设备或房间信息",
    "defer": "预约、等待条件、设计场景或复杂安排，交给老师，不立刻动设备",
    "hold": "不操作。取消、引用、讲解、地点不对、目标不明确或有要求无法满足",
}


def review_question(state):
    return {
        "state": state.copy(),
        "question": dict(kind="choice", question=_QUESTION, options=list(_OPTIONS.values())),
        "codes": list(_OPTIONS),
    }


def questions(room, text):
    rows = groups.questions(room, text)
    rows.append(review_question(rows[0]["state"]))
    return rows


def category(route):
    if route in ("one", "pair"):
        return "named_now"
    if route in ("all_on", "all_off"):
        return "room_now"
    if route in ("read", "inventory"):
        return "observe"
    if route == "mentor":
        return "defer"
    if route == "stop":
        return "hold"
    if isinstance(route, str) and route.startswith("others/"):
        return "except_now"
    raise ValueError("unknown_whole_request")


def training_rows(room, text, labels):
    # Validate the full target first. Use one new training row per utterance,
    # independent of how many target names it contains.
    groups.training_rows(room, text, labels)
    row = questions(room, text)[-1]
    gold = row["codes"].index(category(labels[0]))
    return [
        dict(state=json.dumps(row["state"], ensure_ascii=False), questions=[row["question"] | {"gold": gold}])
    ]


def binding(room, text):
    return hashlib.sha256(
        json.dumps([VERSION, asdict(room), questions(room, text)], ensure_ascii=False).encode()
    ).hexdigest()


def resolve(room, text, votes):
    if type(votes) not in (list, tuple) or len(votes) < 2:
        raise ValueError("missing_turn_review")
    review = votes[-1]
    draft = groups.resolve(room, text, votes[:-1])
    if review is not None and review not in _OPTIONS:
        raise ValueError("invalid_turn_review")
    if review is None or review == "hold":
        return h.Decision("stop")
    if review == "defer":
        return h.Decision("mentor")
    if votes[0] is None or review != category(votes[0]):
        return h.Decision("stop")
    return draft


def infer(room, text, score):
    before = binding(room, text)
    result = score_batch(questions(room, text), score, turn_review=True)
    if before != binding(room, text):
        raise ValueError("input_changed")
    return resolve(room, text, [v for v, _ in result["votes"]]), result["ms"]
