"""The isolated contact specialist is trained against the same structured choices it serves."""

import hashlib
import json
from collections import Counter

import pytest

from home_full_contact_training import prepare


def test_training_is_balanced_and_rejects_overlap(tmp_path):
    held = tmp_path / "held.private.json"
    held.write_text(json.dumps([["fixed", "只在雨停后关灯", 0, "other"]]))
    prepare(tmp_path)
    raw = (tmp_path / "data/train.jsonl").read_bytes()
    receipt = json.loads((tmp_path / "design.json").read_bytes())
    assert receipt["train"] == hashlib.sha256(raw).hexdigest()
    assert receipt["held"] == hashlib.sha256(held.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines()]
    gold = Counter()
    for row in rows:
        question, = row["questions"]
        gold[question["options"][question["gold"]]] += 1
        state = json.loads(row["state"])
        assert state["该类别的全部设备和通道"]
    assert len(rows) == 320 and list(sorted(gold.values())) == [80] * 4
    overlapping = json.loads(rows[0]["state"])["员工原话"]
    held.write_text(json.dumps([["fixed", overlapping, 0, "other"]]))
    with pytest.raises(ValueError, match="overlaps"):
        prepare(tmp_path)

