import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_lamp_decision import ballot, decision, model_request, supervised
from joint_lamp_training import training_rows


def one_hot(index, size):
    return {"probs": [float(i == index) for i in range(size)]}


def test_room_request_keeps_words_and_all_goals_in_one_message():
    names = ["A", "B", "C", "D"]
    text = "Turn A on, B off; leave the other two alone"
    request = model_request(ballot(text, names))
    assert json.loads(request["messages"][0]["content"])["员工原话"] == text
    assert [len(q) for q in request["options"]] == [4, 3, 3, 3, 3]
    assert all(name in q for name, q in zip(names, request["questions"][1:], strict=True))
    output = [one_hot(0, 4)] + [one_hot(i, 3) for i in (1, 2, 0, 0)]
    assert decision(output, names) == (0, "+-..", "+-..")
    for non_command in (1, 2, 3):
        assert decision([one_hot(non_command, 4), *output[1:]], names)[2] is None
    with pytest.raises(ValueError):
        decision(output[:-1], names)
    output[2] = {"probs": [0.0, 0.5, 0.5]}
    assert decision(output, names)[2] is None


def test_training_supervises_member_direction_only_when_defined():
    rows = training_rows()
    assert len(rows) == 320
    assert sum(len(r["questions"]) == 5 for r in rows) == 128
    assert sum(len(r["questions"]) == 1 for r in rows) == 192
    row = supervised("act", ["B", "A"], 0, "-+")
    assert [q["gold"] for q in row["questions"]] == [0, 2, 1]
    with pytest.raises(ValueError):
        supervised("later", ["A"], 1, "+")
    with pytest.raises(ValueError):
        ballot("act", ["A", "A"])
