import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_joint_lamp_trial import HELD_NAMES, TRAIN_NAMES, synthetic, training_rows
from probe_lamp_field_pair import assemble, specifications


def test_generated_labels_reconstruct_requested_device_goals():
    for held in (False, True):
        rng = random.Random(95)
        for i in range(48):
            raw, room, labels, expected = synthetic(rng, i, held=held)
            questions = specifications(raw, room)
            for field, winner in labels.items():
                state, _, options = questions[field]
                assert state["员工原话"] == raw and winner in options
            assert assemble(labels, "joint") == expected


def test_training_is_repeatable_and_disjoint_from_new_room_names():
    rows, turns = training_rows()
    assert (rows, turns) == training_rows()
    assert len(rows) == 312 and len(turns) == 104
    assert not set(HELD_NAMES).intersection(TRAIN_NAMES)
    for row in rows:
        assert json.loads(row["state"])["员工原话"] in turns
        question, = row["questions"]
        assert 0 <= question["gold"] < len(set(question["options"])) == len(question["options"])
