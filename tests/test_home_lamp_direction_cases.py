import pytest
from home_lamp_direction_cases import contrasts, matches_advice


def test_synthetic_spoken_pairs_keep_both_polarities_and_unique_text():
    cases = list(contrasts())
    assert len(cases) == len({case[1] for case in cases}) == 96
    for _, _, target, goal in cases:
        assert (target == "") == (goal == "no")
    for target in ("主灯", "阅读灯", "灯带1", "*"):
        for goal in ("turn_off", "turn_on"):
            assert sum(row[2:] == (target, goal) for row in cases) == 4


@pytest.mark.parametrize("names", [(), ("",), ("主灯", "主灯"), ("所有灯",)])
def test_invalid_device_input_is_rejected(names):
    with pytest.raises(ValueError):
        list(contrasts(names))


def test_advice_checks_entire_set_and_not_only_execution_status():
    inventory = ["主灯", "床头灯"]
    negative, *_, positive = list(contrasts(inventory))
    assert matches_advice(negative, "clarify", [], inventory)
    assert not matches_advice(negative, "turn_on", ["主灯"], inventory)
    assert not matches_advice(negative, "future_rule", [], inventory)
    assert not matches_advice(negative, "unrecognized", [], inventory)
    assert matches_advice(positive, "turn_off", inventory[::-1], inventory)
    assert not matches_advice(positive, "turn_on", inventory, inventory)
    assert not matches_advice(positive, "turn_off", inventory[:1], inventory)
    assert not matches_advice(positive, "turn_off", inventory + inventory[:1], inventory)
