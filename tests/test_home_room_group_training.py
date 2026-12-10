"""Validate synthetic scope training against the frozen evaluation boundary."""

import hashlib
import json

import pytest

from home_room_group_training import prepare
from home_room_member_training import prepare as prepare_members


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


def test_member_training_balances_scope_and_rejects_held_utterances(tmp_path):
    original = [{"state": json.dumps({"员工原话": f"合成复习{i}"}), "questions": [
        {"kind": "choice", "question": "哪一项？", "options": ["甲", "乙"], "gold": 0}
    ]} for i in range(90)]
    (tmp_path / "parent-train.jsonl").write_text("\n".join(map(json.dumps, original)), encoding="utf8")
    held = tmp_path / "held-texts.json"
    held.write_text(json.dumps(["合成复习0"]), encoding="utf8")
    prepare_members(tmp_path)
    path = tmp_path / "data/train.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    design = json.loads((tmp_path / "design.json").read_bytes())
    assert (design["new_rows"], design["rehearsal_rows"], len(rows)) == (240, 80, 320)
    states = [json.loads(row["state"]) for row in rows]
    texts = [s.get("员工原话") or s["用户原话"] for s in states]
    assert "合成复习0" not in texts
    assert sum("正在核对的这一盏灯" in s for s in states) == 96
    assert sum("只准备操作这一盏" in s for s in states) == 72
    prepare_members(tmp_path)
    assert path.read_bytes() == raw
    held.write_text(json.dumps([next(t for t in texts if not t.startswith("合成复习"))]), encoding="utf8")
    with pytest.raises(ValueError, match="overlap"):
        prepare_members(tmp_path)
