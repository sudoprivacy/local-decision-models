from collections import Counter

import pytest
from home_room_selection import lamp_direction_question, review_unclear_direction
from probe_lamp_power_state import examples, goal_question, score


def test_direction_utterances_are_unique_and_both_polarities_are_present():
    lamps = ("窗边灯", "灯带7", "灯带8", "书桌灯")
    rows = list(examples(lamps))
    assert len(rows) == len({raw for _, raw, _ in rows}) == 344
    assert Counter(kind for kind, _, _ in rows) == {
        "power": 60, "pause": 60, "guide": 16, "quote": 16, "later": 16,
        "other_lamps": 72, "accessory": 72, "opposite": 16, "keep": 16,
    }
    assert Counter(op for _, _, op in rows) == {"turn_on": 76, "turn_off": 56, "unclear": 212}
    with pytest.raises(ValueError, match="Repeated lamp name"):
        list(examples(("展柜灯", *lamps[1:])))


@pytest.mark.parametrize("question", (lamp_direction_question, goal_question))
@pytest.mark.parametrize("initial,pair,goal", [
    ("turn_on", (), "turn_on"),
    ("turn_off", (), "turn_off"),
    ("unclear", ("turn_off", "turn_off"), "turn_off"),
    ("unclear", ("turn_off", "turn_on"), "unclear"),
    ("unclear", ("turn_on", "unclear"), "unclear"),
])
def test_state_probe_preserves_input_and_uncertainty(question, initial, pair, goal):
    text = "  麻烦帮我把窗前那盏灯点亮吧。"

    def choose(state, prompt, options):
        assert state == {"员工原话": text}
        assert prompt and list(options) == ["turn_on", "turn_off", "unclear"]
        return initial, 7

    def paired(*specs):
        assert initial == "unclear" and len(specs) == 2
        assert all(item[0] == {"员工原话": text} for item in specs)
        return iter(pair), 13

    result = score(text, question, choose, paired, review_unclear_direction)
    assert result == {"initial": initial, "review": list(pair), "result": goal, "ms": 20 if pair else 7}


def test_rejects_rewritten_input():
    with pytest.raises(ValueError, match="contract"):
        score("打开落地灯", lambda raw: goal_question("打开所有灯"), None, None, None)
