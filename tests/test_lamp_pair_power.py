import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from lamp_pair_power import CHOICES, combine, question
from score_lamp_pair_power import PARTITIONS, outcome, winner


@pytest.mark.parametrize("plan", ["+-..", ".--+", "++++", "--..", "-+-+"])
def test_partitions_preserve_per_device_direction(plan):
    for partition in PARTITIONS:
        choices = ["".join(plan[i] for i in pair) for pair in partition]
        assert combine(partition, choices) == plan


def test_every_candidate_value_is_mapped_to_the_named_recipient():
    names = ["甲", "乙", "丙", "丁"]
    raw = "关丙开甲"
    order = tuple(reversed(CHOICES))
    state, prompt = question(raw, names, (2, 0), order)
    assert state["原话"] == raw and state["本题两盏"] == ["丙", "甲"]
    assert prompt["options"][order.index("-+")] == "丙：关；甲：开"


def test_incomplete_and_unsupported_plans_are_not_emitted():
    assert combine(PARTITIONS[0], ["outside", "+-"]) is None
    assert combine(PARTITIONS[0], [None, "+-"]) is None
    assert combine(PARTITIONS[0], ["..", ".."]) is None
    with pytest.raises(ValueError):
        combine(((0, 1), (1, 2)), ["++", "--"])
    assert winner(["+", "-"], [0.5, 0.5]) is None
    assert outcome({"want": "+-.."}, "+...") == "wrong"


def test_negative_indices_cannot_silently_relabel_a_lamp():
    with pytest.raises(ValueError, match="Invalid lamp index"):
        question("关灯", ["甲", "乙", "丙", "丁"], (-1, 0))
