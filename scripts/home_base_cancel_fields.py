"""A second offline cancellation experiment. Interpret the utterance before matching.

Only valid for a complete, unbroken creation history where all entries remain
pending. In particular this is NOT a fallback to the newest surviving job.
An identity, unambiguous match or high probability never authorizes a change.
"""

from __future__ import annotations

from home_base_cancel import _check, _vote, validate

INTENT = {
    "cancel": "现在撤销一笔已预约的动作，允许其余保持不变",
    "query": "询问、求助、讨论或假设",
    "keep": "保留原预约、否定撤销",
    "edit": "修改时间、新预约、以后再撤销或另有条件",
    "other": "直接操作设备、撤销多笔、附带新操作或其他意图",
}


def batch(text, tasks):
    validate(text, tasks)
    state = {"用户原话": text}

    def choice(prompt, options):
        return dict(
            state=state.copy(),
            question=dict(kind="choice", question=prompt, options=list(options.values())),
            codes=list(options),
        )

    targets = sorted({t.target for t in tasks})
    times = sorted({t.seconds for t in tasks})
    return [
        choice("只看用户本轮实际想做的事情。取消是撤销已有预约，无需现在操作设备。用户要做什么？", INTENT),
        choice(
            "原话用哪个创建顺序指代预约？刚才指最近一次创建。按用户说的顺序选，不要猜。",
            {
                "none": "没有指定创建顺序",
                "latest": "刚才或最后创建的一笔",
                "first": "最早或第一笔",
                "second": "第二笔",
                "third": "第三笔",
                "other": "其他、不确定或多笔",
            },
        ),
        choice(
            "在要取消的动作里，用户点名的目标是哪盏灯？没有说名字就不要猜。",
            {
                0: "原话没有指定灯名",
                **{i: name for i, name in enumerate(targets, 1)},
                -1: "提到了清单外的灯或多个目标",
            },
        ),
        choice(
            "原话提到被取消的预约原本要做什么？不要把取消本身理解成关灯。未提到开关方向就不猜。",
            {
                "none": "没说开关方向",
                "on": "原预约是开灯",
                "off": "原预约是关灯",
                "other": "其他操作或无法确定",
            },
        ),
        choice(
            "用户有没有用原预约的等待时长来指认它？只选明确说出的时长。",
            {
                0: "没说原定延时",
                **{t: f"{t}秒" + (f"（{t // 60}分钟）" if not t % 60 else "") for t in times},
                -1: "其他时长或不确定",
            },
        ),
    ]


def compare(text, tasks, probabilities):
    rows = batch(text, tasks)
    _check(type(probabilities) in (tuple, list) and len(probabilities) == len(rows))
    intent, order, name, power, seconds = values = [
        _vote(q, p) for q, p in zip(rows, probabilities, strict=True)
    ]
    result = dict(intent=intent, order=order, name=name, power=power, seconds=seconds, match=0, proposal=0)
    if None in values or "other" in (order, power) or -1 in (name, seconds):
        return result
    rank = {"latest": len(tasks), "first": 1, "second": 2, "third": 3, "none": 0}[order]
    names = sorted({t.target for t in tasks})
    candidates = [
        i
        for i, t in enumerate(tasks, 1)
        if (not rank or i == rank)
        and (not name or t.target == names[name - 1])
        and (power == "none" or t.power == (power == "on"))
        and (not seconds or t.seconds == seconds)
    ]
    if len(candidates) == 1:
        result["match"] = candidates[0]
        if intent == "cancel":
            result["proposal"] = candidates[0]
    return result
