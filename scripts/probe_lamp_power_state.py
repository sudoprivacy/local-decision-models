"""Offline comparison of two questions about the same requested lamp power.

These probes neither select a device nor dispatch an action. A direction vote
alone is insufficient evidence that a whole utterance should be acted upon.
"""

from home_lamp_idiom_cases import contrasts
from home_lamp_review_replay import probes
from home_spoken_pause_probe import _identity


def goal_question(text):
    """Preserve the utterance. Change the question from operation to final state."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing employee utterance")
    return (
        {"员工原话": text},
        "按员工此刻的要求操作后，所指灯具本身应该是什么状态？如果没有统一、立即的电源要求就选不确定。",
        {
            "turn_on": "亮着，灯的电源开启。",
            "turn_off": "熄灭，灯的电源关闭。",
            "unclear": "不确定，包括只改其他功能、稍后才操作、撤回或各灯要求不同。",
        },
    )


def examples(names):
    """Use one case per utterance, independent of the current lamp state."""
    seen = set()

    def entry(kind, raw, goal):
        key = _identity(raw)
        if not key or key in seen:
            raise ValueError("Repeated direction request")
        seen.add(key)
        return kind, raw, goal

    for kind, _, _, raw, _, goal in probes(names):
        if goal != "keep":
            yield entry(kind, raw, goal or "unclear")
    for name, raw, kind, direction in contrasts(True):
        if name in names:
            raise ValueError("Repeated lamp name")
        if kind == "power":
            yield entry("other_lamps", raw, "turn_" + direction)
        elif kind == "feature":
            yield entry("accessory", raw, "unclear")
        # Mixed requests may still contain a single valid lamp direction.
        # Score opposite directions independently with two explicit targets.
    for i, lamp in enumerate(names):
        other = names[(i + 1) % len(names)]
        for verb, reverse in (("点亮", "熄灭"), ("打开", "关闭"), ("熄灭", "点亮"), ("关闭", "打开")):
            yield entry("opposite", f"现在{verb}{lamp}，并且{reverse}{other}", "unclear")
            yield entry("keep", f"{lamp}照旧，其他的也先别动，别{verb}了", "unclear")


def score(raw, question, choose, paired, review):
    """Reproduce the existing second opinion when the initial direction is unclear."""
    state, prompt, options = question(raw)
    if state != {"员工原话": raw} or list(options) != ["turn_on", "turn_off", "unclear"]:
        raise ValueError("Changed direction contract")
    first, elapsed = choose(state, prompt, options)
    votes = []

    def capture(*specs):
        result, cost = paired(*specs)
        votes.extend(result)
        return tuple(votes), cost

    result, cost = review(raw, first, elapsed, capture)
    if (first not in options or result not in options or any(v not in options for v in votes)
            or len(votes) != (2 if first == "unclear" else 0)):
        raise ValueError("Invalid model direction")
    return {"initial": first, "review": votes, "result": result, "ms": cost}
