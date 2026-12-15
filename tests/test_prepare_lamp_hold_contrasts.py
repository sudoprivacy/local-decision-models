import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_lamp_hold_contrasts import TEST, TRAIN, cases, freeze, full_labels


@pytest.mark.parametrize("scope", [1, 2, 3])
def test_no_immediate_power_goal_for_each_lamp(scope):
    row = full_labels("sample request", ["A", "B"], scope, None)
    assert [q["gold"] for q in row["questions"]] == [scope, 0, 0]
    with pytest.raises(ValueError):
        full_labels("sample request", ["A", "B"], scope, "-.")


def test_held_rooms_are_distinct_and_text_does_not_leak():
    held, train = freeze([], [])
    assert {r[1] for r in TRAIN}.isdisjoint(r[1] for r in TEST)
    assert len(held) == 60
    assert {r["text"] for r in held}.isdisjoint(json.loads(r["state"])["员工原话"] for r in train)
    with pytest.raises(ValueError, match="overlaps"):
        freeze([next(cases(TRAIN[0], held=False))], [])


def test_goals_stay_with_named_members_after_reordering():
    names = ["过道灯带", "圆灯", "书架灯带", "格栅灯"]
    row = full_labels("只开两条灯带", names[::-1], 0, ".+.+")
    states = json.loads(row["state"])["可直接开关的房间灯具"]
    selected = [name for name, q in zip(states, row["questions"][1:], strict=True) if q["gold"] == 1]
    assert set(selected) == {"过道灯带", "书架灯带"}
