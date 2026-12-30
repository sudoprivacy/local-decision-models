"""Review explicit durations in offline home advice. Never produce a new action."""

from __future__ import annotations

import re
import unicodedata
from copy import deepcopy

import home_base_turn as turns
from home_base_channel_referee import _input
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as h

_TIMING = (
    "只根据用户原话判断。先看是否只是咨询、引述、撤销或不属于本房间，再看是否有等待、定时或要求持续一段时间。"
    "操作有时间限制应交给老师，不能选立即操作。保持原状不是一次设备操作。"
)
_WHEN = "时间限制是什么？只有从现在开始计时，等待结束后才改变一盏灯，另一盏灯明确保持原样，才选单次等待。"
_ROLES = {
    "wait": "单次等待，等够时长才开灯或关灯",
    "lasting": "要求亮着或灭着一段时间，或到时恢复",
    "deadline": "要求在一段时间内完成，或指定时刻完成",
    "other": "其他前提、多步、取消、咨询、没有明确要求执行或无法确定",
}

# A constraint on the output schema, not a parser for user intent. Immediate
# actions cannot represent an explicit duration. Keep the original text for 9B.
_DURATION = re.compile(r"[\d零〇一二两三四五六七八九十百千万半几多]\s*个?\s*(?:秒|分钟|小时|钟头|刻钟)")


def timing_vote(room, text, score):
    """Ask the same two questions as the office trial, using the caller's actual catalog."""
    turn = turns.questions(room, text)[-1]
    turn["question"]["question"] = _TIMING
    when = dict(
        state=deepcopy(turn["state"]),
        question=dict(kind="choice", question=_WHEN, options=list(_ROLES.values())),
        codes=list(_ROLES),
    )
    verdict = score_batch([turn, when], score)
    return [code for code, _ in verdict["votes"]] == ["defer", "wait"], verdict["ms"]


def _supported(room, text, plan):
    refs = h._references(room, text)
    if len(refs) != 2 or not all(d.kind == "lamp" for d in refs):
        return False
    if len(plan["steps"]) != 1 or len(plan["preserve"]) != 1:
        return False
    step = plan["steps"][0]
    return (
        set(step) == {"device", "operation"}
        and step["operation"] in ("on", "off")
        and {step["device"], *plan["preserve"]} == {d.name for d in refs}
    )


def protect(submit, score):
    """Preserve refusals and reads. A timed write may only stop or hand off empty."""

    def propose(record):
        before = sha(encoded(record))
        result = submit(record)
        plan = result["plan"]
        if (
            result["record"] != before
            or sha(encoded(record)) != before
            or plan["mode"] != "advice"
            or plan["executed"] is not False
        ):
            raise ValueError("inconsistent_duration_review")
        text = record["text"]
        if plan["route"] != "write":
            return result
        spans = _DURATION.findall(unicodedata.normalize("NFKC", text))
        if not spans:
            return result
        room = _input(record)
        if plan["request_binding"] != turns.binding(room, text):
            raise ValueError("mismatched_duration_input")
        defer, ms = False, 0
        if len(spans) == 1 and _supported(room, text, plan):
            defer, ms = timing_vote(room, text, score)
        if sha(encoded(record)) != before:
            raise ValueError("changed_duration_input")
        return dict(
            result,
            plan=dict(
                plan,
                route="mentor" if defer else "stop",
                steps=[],
                preserve=[],
                inference_ms=plan["inference_ms"] + ms,
            ),
        )

    return propose
