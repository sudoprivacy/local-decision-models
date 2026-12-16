"""Exercise training rows and distributed readout offsets on the actual Swift build."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("swift.model.decision_head")

from home_joint_swift_plugin import JointHead, JointPreprocessor
from joint_lamp_decision import supervised


def test_training_keeps_gold_for_every_named_lamp():
    row = supervised("关 A，开 B", ["D", "A", "C", "B"], 0, ".-.+")
    prepared = JointPreprocessor().preprocess(row)
    assert prepared["messages"][0]["content"] == row["state"]
    assert prepared["questions"] == [q["question"] for q in row["questions"]]
    assert [p.index(max(p)) for p in prepared["target_probs"]] == [0, 0, 2, 0, 1]
    later = JointPreprocessor().preprocess(supervised("later", ["A"], 1, None))
    assert len(later["questions"]) == len(later["target_probs"]) == 1


def test_training_order_contrasts_keep_every_negative_lamp_label():
    from prepare_lamp_order_contrasts import order_examples, training_item

    prepare = JointPreprocessor().preprocess
    counts = [0, 0, 0, 0]
    for item in order_examples(held=False):
        row = training_item(item)
        result = prepare(row)
        expected = [item["scope"]]
        expected.extend(".+-".index(c) for c in (item["want"] or "." * len(item["names"])))
        actual = [p.index(max(p)) for p in result["target_probs"]]
        assert actual == expected
        assert result["messages"][0]["content"] == row["state"]
        counts[item["scope"]] += 1
    assert counts == [192, 32, 64, 32]


@pytest.mark.parametrize("left,expected", [(False, [4, 9, 3]), (True, [4, 9, 8])])
def test_position_stays_with_field_and_batch_record(left, expected):
    meta = {"seq_lens": [10, 5], "left_padding": left, "readout_positions": [4, 9, 3]}
    rows, cols = JointHead._readout_positions([0, 0, 1], meta, 10, "cpu")
    assert rows.tolist() == [0, 0, 1] and cols.tolist() == expected
    meta["readout_positions"][-1] = 5
    with pytest.raises(ValueError):
        JointHead._readout_positions([0, 0, 1], meta, 10, "cpu")
