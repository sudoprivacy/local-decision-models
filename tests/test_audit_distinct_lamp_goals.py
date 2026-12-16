from collections import Counter

import pytest

from audit_distinct_lamp_goals import check_answer, lamp_goal_cases


NAMES = ["照明甲", "照明乙", "工作灯", "角灯"]


def test_distinct_goals_replay_separates_properties_and_compound_requests():
    rows = list(lamp_goal_cases(NAMES))
    assert len(set(r[1] for r in rows)) == len(rows) == 48
    assert Counter(x[0] for x in rows) == {
        "brightness": 16, "kelvin": 8, "mixed": 12, "deny": 4, "later": 4, "explain": 4}
    for kind, text, name, before, goal, amount, literal in rows:
        assert name in text and (literal is None or literal in text)
        assert goal is None or before != goal
    with pytest.raises(ValueError):
        list(lamp_goal_cases(["重复"] * 4))


def test_numeric_answer_needs_exact_device_direction_and_full_goal():
    labels = {name: str(i) for i, name in enumerate(NAMES)}
    for r in lamp_goal_cases(NAMES):
        kind, raw, name, before, target, _, _ = r
        if target is None:
            assert check_answer(r, {"executed": False}, labels) is None
            continue
        field = "room_brightness" if kind == "brightness" else "room_kelvin"
        actions = ["dim", "brighten"] if kind == "brightness" else ["warmer", "cooler"]
        answer = {"target": labels[name], "action": actions[int(target > before)],
                  field: dict(before=before, goal=target), "executed": False}
        assert check_answer(r, answer, labels)
        for patch in ({"target": "other"}, {"action": actions[int(target < before)]},
                      {field: {"before": before, "goal": target + 1}}, {"members": ["extra"]}):
            assert not check_answer(r, answer | patch, labels)
        with pytest.raises(ValueError):
            check_answer(r, answer | {"executed": True}, labels)
