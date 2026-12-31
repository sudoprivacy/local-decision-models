"""Offline third comparison: a typed reference and locally bound constraints.

Assumes a complete pending history for one authenticated conversation. No use
against a filtered remainder of the history. No scheduler or device interface.
"""

from __future__ import annotations

from home_base_cancel import _check, _vote
from home_base_cancel_fields import batch as fields
from home_base_prepare import encoded, sha


def batch(text, tasks):
    intent, order, *_ = fields(text, tasks)

    def choice(prompt, options):
        return dict(
            state=dict(intent["state"]),
            question=dict(kind="choice", question=prompt, options=list(options.values())),
            codes=list(options),
        )

    reference = choice(
        "用户怎样指明要撤销的预约？只看说出来的线索，选择最具体的一类。",
        {
            "latest": "刚刚创建或最后添加的那笔",
            "first": "最早、最先添加的那笔",
            "second": "第二笔或三笔中间的那笔",
            "third": "第三笔",
            "name": "说了具体设备的名字",
            "single": "只提到有一条预约，没有其他指示",
            "other": "多条或其他情况",
        },
    )
    power = choice(
        "原定是在未来开灯，还是在未来关灯？原话如果只提设备名或序号，选未说明。",
        {"on": "开灯", "off": "关灯", "none": "原话未说明开或关"},
    )
    timing = choice(
        "用户想在什么时候撤销？注意区分撤销本身的时间与原先定时开关灯的时间。",
        {"now": "现在就撤销原预约", "later": "过一段时间或满足条件再撤销", "other": "没有要求撤销"},
    )
    return [intent, order, reference, power, timing]


def compare(text, tasks, probabilities, room):
    rows = batch(text, tasks)
    _check(type(probabilities) in (tuple, list) and len(probabilities) == len(rows))
    values = [_vote(q, p) for q, p in zip(rows, probabilities, strict=True)]
    return _resolve(text, tasks, values, room)


def _resolve(text, tasks, values, room):
    from home_base_delay_roles import seconds

    from ldm import home_base as home

    intent, order, ref, power, timing = values
    result = dict(intent=intent, order=order, reference=ref, power=power, timing=timing, match=0, proposal=0)
    _check(type(room) is home.Room)
    lights = {d.name for d in room.devices if d.kind == "lamp"}
    _check(all(t.target in lights and set(t.preserve) <= lights for t in tasks))
    names = tuple(d.name for d in home._references(room, text))
    if None in values or ref == "other" or len(names) > 1 or bool(names) != (ref == "name"):
        return result
    delay = seconds(room, text)
    residual = text
    for start, end, _ in reversed(home._reference_spans(room.devices, text)):
        residual = residual[:start] + " " + residual[end:]
    if delay is None and (
        any(ch.isdecimal() for ch in residual)
        or any(unit in residual for unit in ("秒", "分钟", "小时", "点钟", "刻钟", "钟头"))
    ):
        return result
    if names:
        # A duration or direction can only narrow the set for this exact lamp.
        ids = [
            i
            for i, t in enumerate(tasks, 1)
            if t.target == names[0]
            and (power == "none" or t.power == (power == "on"))
            and (delay is None or t.seconds == delay)
        ]
        if len(ids) != 1 or order != "none":
            return result
        index = ids[0]
    else:
        # A rank is complete by itself only in the absence of other selectors.
        index = {"latest": len(tasks), "first": 1, "second": 2, "third": 3, "single": 1}[ref]
        if delay is not None or index > len(tasks) or (ref == "single" and len(tasks) != 1):
            return result
        if order not in (ref, "none"):
            return result
        if power != "none" and tasks[index - 1].power != (power == "on"):
            return result
    result["match"] = index
    if intent == "cancel" and timing == "now":
        result["proposal"] = index
    return result


def replay(text, tasks, room, *, question_digest, probabilities):
    """Reuse an offline score only when the entire model input is identical.

    Rebind against the supplied catalog even when the wording has not changed.
    A counterfactual comparison is not a fresh model call or an authorization.
    """
    _check(sha(encoded(batch(text, tasks))) == question_digest)
    return compare(text, tasks, probabilities, room)
