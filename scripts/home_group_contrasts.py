"""Contrast an offline lamp power proposal with wrong direction and scope. No control calls."""

from unicodedata import normalize


def _check_names(values):
    if any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError("Empty lamp name")
    if len({"".join(normalize("NFKC", n).casefold().split()) for n in values}) != len(values):
        raise ValueError("Ambiguous lamp name")


def check_plan(lamps, chosen, action):
    if isinstance(lamps, str) or isinstance(chosen, str) or not 2 <= len(chosen) <= len(lamps) <= 13:
        raise ValueError("Expected a multi-lamp proposal")
    _check_names(lamps)
    _check_names(chosen)
    if not set(chosen) <= set(lamps) or action not in ("turn_on", "turn_off"):
        raise ValueError("Unknown target or direction")


def contrasts(lamps, chosen, action, subset, *, retained):
    """Hold the wording fixed and change one feature in each negative control."""
    check_plan(lamps, chosen, action)
    check_plan(lamps, subset, action)
    # Supply the expected unchanged names from the case definition. Inferring
    # them from the proposed group would make an erroneous exclusion invisible.
    if isinstance(retained, str):
        raise ValueError("Expected the unchanged lamp list")
    _check_names(retained)
    if set(lamps).difference(chosen) != set(retained):
        raise ValueError("Selected and expected unchanged lamps must partition the inventory")
    if len(lamps) == len(subset):
        raise ValueError("Need a proper multi-lamp subset")
    other = list(lamps) if len(chosen) < len(lamps) else list(subset)
    opposite = {"turn_on": "turn_off", "turn_off": "turn_on"}[action]
    return {"given": (list(chosen), action), "opposite": (list(chosen), opposite),
            "scope": (other, action)}


def questions(raw, lamps, chosen, action):
    """Require both answer orders, retaining the raw utterance and the unselected lamps."""
    check_plan(lamps, chosen, action)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Missing original utterance")
    selected = [n for n in lamps if n in chosen]
    plan = {"员工原话": raw,
            "立即打开": selected if action == "turn_on" else [],
            "立即关闭": selected if action == "turn_off" else [],
            "不动": [n for n in lamps if n not in chosen]}
    question = "只做这次开关操作，能否完整执行原话？请核对开关方向、每一盏灯和执行时间。"
    answers = {"exact": "能。现在就要这样操作，没有多做或遗漏。",
               "other": "不能。方向或灯具不符、还要求别的操作、没有要求现在动手，或无法确定。"}
    return (plan, question, answers), (plan, question, dict(reversed(list(answers.items()))))


def verdict(pair):
    first, second = pair
    if any(v not in ("exact", "other") for v in (first, second)):
        raise ValueError("Unknown answer")
    return "agree" if first == second == "exact" else "reject" if first == second else "split"
