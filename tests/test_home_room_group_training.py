"""Validate synthetic scope training against the frozen evaluation boundary."""

import hashlib
import json

import pytest

from home_room_group_training import prepare


def test_group_training_reproducible_and_disjoint(tmp_path):
    def rehearse(index):
        return {"state": json.dumps({"员工原话": f"合成练习{index}"}), "questions": [
            {"kind": "choice", "question": "查看哪一项？", "options": ["甲", "乙"], "gold": index % 2}]}

    previous = [rehearse(index) for index in range(81)]
    (tmp_path / "parent-train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in previous), encoding="utf-8")
    held_file = tmp_path / "held-texts.json"
    held_file.write_text(json.dumps(["合成练习0"]), encoding="utf-8")
    prepare(tmp_path)
    training = tmp_path / "data/train.jsonl"
    data = training.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    design = json.loads((tmp_path / "design.json").read_bytes())
    assert len(rows) == design["examples"] == 320
    assert design["train"] == hashlib.sha256(data).hexdigest()
    assert all(0 <= q["gold"] < len(q["options"]) for row in rows for q in row["questions"])
    texts = [json.loads(row["state"]) for row in rows]
    texts = [state.get("员工原话") or state["用户原话"] for state in texts]
    assert sum(t.startswith("合成练习") for t in texts) == 80
    assert "合成练习0" not in texts
    prepare(tmp_path)
    assert training.read_bytes() == data
    held_file.write_text(json.dumps(["合成练习0", next(t for t in texts if not t.startswith("合成练习"))]), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        prepare(tmp_path)
