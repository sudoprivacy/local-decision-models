"""Offline follow-up for conflicting mixed-device routing votes. No dispatch or planning."""

from copy import deepcopy

import home_base_mixed_scope as mixed
import home_base_turn as turn
from home_base_score import score_batch

_QUESTION = (
    "用户最后是否留下需要以后执行的安排？仅说现在先别动、撤回或者取消时，"
    "不能替用户补上时间或触发条件。明确约定稍后做或条件满足后再做时，保留安排。"
)
_CHOICES = {
    "withdraw": "没留下要办理的安排，停下",
    "retain": "仍然明确要求预约、等待触发或创建规则，转交规划",
}


def questions(room, text):
    """Ask the same question in both option orders. No target or action is available."""
    if not mixed.eligible(room, text):
        raise ValueError("not_one_lamp_and_one_endpoint")
    state = turn.questions(room, text)[0]["state"]
    result = []
    for codes in (list(_CHOICES), list(reversed(_CHOICES))):
        opts = [_CHOICES[key] for key in codes]
        result.append(
            dict(
                state=deepcopy(state),
                question=dict(kind="choice", question=_QUESTION, options=opts),
                codes=codes,
            )
        )
    return result


def review(room, text, score):
    """Diagnostics only. Record disagreement separately from a positive withdrawal vote."""
    result = score_batch(questions(room, text), score)
    first, last = [value for value, _ in result["votes"]]
    return first if first is not None and first == last else None, result
