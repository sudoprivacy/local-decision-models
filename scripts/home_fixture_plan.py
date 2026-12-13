"""Score joint lighting goals for fixtures sharing a registered display-name stem."""

import re
from itertools import product

from home_device_action_plan import questions


def fixture_groups(names):
    if not names or not all(isinstance(name, str) and name.strip() for name in names) or len(names) != len(set(names)):
        raise ValueError("Expected unique registered fixture names")
    by_stem = {}
    for name in names:
        stem = re.sub(r"[\s_-]*[0-9]+$", "", name).strip() or name
        by_stem.setdefault(stem, []).append(name)
    # Two fixtures give nine combinations, fitting the deployed scoring head.
    groups = []
    for stem, members in by_stem.items():
        for i in range(0, len(members), 2):
            groups.append((stem, tuple(members[i:i + 2])))
    return groups


def fixture_questions(text, names, curtain):
    existing = questions(text, names, curtain)
    room = existing[-1][0]
    specs = []
    word = {"keep": "保留原状态", "on": "打开", "off": "关闭"}
    for stem, members in fixture_groups(names):
        options = {}
        for goals in product(("keep", "on", "off"), repeat=len(members)):
            options[goals] = "；".join(f"{name}：{word[g]}" for name, g in zip(members, goals, strict=True))
        focus = {**room, "本组登记名称": stem, "本题灯具": list(members)}
        specs.append((focus, "只填写本题列出的灯具。根据原话逐项选择电源操作，没有要求改变的灯保留原状态。", options))
    specs.extend(existing[-2:])
    return specs


def score_fixtures(scorer, text, names, curtain, adapter="default"):
    groups = fixture_groups(names)
    specs = fixture_questions(text, names, curtain)
    reverse = [(state, prompt, dict(reversed(options.items()))) for state, prompt, options in specs]
    raw_votes, elapsed = scorer.option_votes(specs + reverse, adapter)
    from home_decision_provider import TiedDecision

    try:
        votes = list(raw_votes)
    except TiedDecision:
        return {}, {}, elapsed
    if len(votes) != 2 * len(specs):
        raise ValueError("Incomplete fixture plan score")
    plans = []
    for offset in (0, len(specs)):
        answers = votes[offset:offset + len(specs)]
        *lighting, position, coverage = answers
        result = {}
        if coverage == "now" and position != "other":
            for (_, members), goals in zip(groups, lighting, strict=True):
                for name, goal in zip(members, goals, strict=True):
                    if goal != "keep":
                        result[name] = goal
            if position != "keep":
                result[curtain] = position
        plans.append(result)
    return plans[0], plans[1], elapsed
