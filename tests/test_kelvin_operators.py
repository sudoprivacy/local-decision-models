from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kelvin_operators import amounts, resolve


@pytest.mark.parametrize("raw,qty", [
    ("请减去两百开尔文", 200), ("请增加十五K", 15), ("提高２５０Ｋ", 250),
    ("到四千零五十开尔文", 4050), ("调低一千三百K", 1300),
    ("调整到三千五开尔文", None), ("降至0K", None), ("降至-50K", None),
])
def test_quantity_uses_employee_spelling(raw, qty):
    [(literal, value)] = amounts(raw)
    assert literal in raw and value == qty


@pytest.mark.parametrize("before,vote,expected", [
    (4200, "set", 2700), (4200, "subtract", None),
    (6000, "subtract", 3300), (4000, "lower_to", 2700),
    (4000, "raise_to", None), (4000, "add", None),
    (4000, "defer", None), (4000, "context", None),
])
def test_state_and_operator_set_goal(before, vote, expected):
    mentions = amounts("两千七百开尔文")
    answer = resolve(mentions, [vote], before, online=True, power=True)
    if expected is None:
        assert answer is None
    else:
        assert answer["room_kelvin"]["goal"] == expected
        assert answer["room_kelvin"]["literal"] == mentions[0][0]
        assert ("operator" in answer["room_kelvin"]) == (vote == "subtract")


def test_multiple_goals_off_device_and_malformed_votes():
    mentions = amounts("从四千开尔文再减两百开尔文")
    assert resolve(mentions, ["set", "subtract"], 4000, online=True, power=True) is None
    assert resolve(mentions, ["context", "subtract"], 4000, online=True, power=False) is None
    assert resolve([("200K", -200)], ["add"], 4000, online=True, power=True) is None
    assert resolve(mentions, ["context", "subtract"], 4200, online=True, power=True) is None
    assert resolve(mentions, ["context", "subtract"], 4000, online=True, power=True)["room_kelvin"]["goal"] == 3800
    assert resolve(mentions, [], 4000, online=True, power=True) is None
