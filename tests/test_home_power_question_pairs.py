import pytest
from home_family_review_cases import normalized
from home_power_question_pairs import HELD_LAMPS, TRAIN_LAMPS, expand, make_split, pairs


def test_questions_stay_in_pairs_and_are_distinct_from_replay():
    fit, original, held = make_split([("开台灯", "他让你开台灯")], [("关台灯", "怎么关台灯")], [])
    assert (len(fit), len(original), len(held)) == (161, 1, 48)
    assert not set(TRAIN_LAMPS).intersection(HELD_LAMPS)
    assert len({normalized(t) for k, t in expand(fit + held + original)}) == 420
    first, second = next(pairs(False))
    reduced, _, _ = make_split([], [], [first.replace("1", " １ ")])
    assert len(reduced) == 159 and all(second != text for k, text in expand(reduced))
    assert [k for k, t in expand(held)] == ["uniform", "other"] * 48


def test_preserve_held_out_and_reject_contradictions():
    with pytest.raises(ValueError, match="Duplicate"):
        make_split([], [], [next(pairs(True))[1]])
    with pytest.raises(ValueError, match="Conflicting"):
        make_split([("灯1", "灯１")], [], [])
    with pytest.raises(ValueError):
        expand([("开顶灯",)])
