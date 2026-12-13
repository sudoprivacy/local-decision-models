import json
from collections import Counter

import pytest

from diagnose_contact_axes import contact_axes, contact_axis_questions
from home_contact_axes_training import prepare


def test_questions_share_verbatim_request_and_independently_reverse_options():
    room = {"devices": [{"label": "合成面板", "product_type": 13, "online": True,
                         "state": {"channel_power": {"1": False}}}]}
    raw = "  不要接通，请全部断开  "
    first = contact_axis_questions(raw, room)
    second = contact_axis_questions(raw, room, reverse=True)
    for forward, reverse in zip(first, second, strict=True):
        assert forward[0]["员工原话"] == raw
        assert reverse[:2] == forward[:2]
        assert list(reverse[2]) == list(reversed(forward[2]))
    assert "登记的触点设备" in first[0][0] and "登记的触点设备" not in first[1][0]

    def score(questions, role):
        assert questions == second and role == "contact"
        return iter(("panel", "open")), 15

    assert contact_axes(raw, room, score, reverse=True, role="contact") == {
        "scope": "panel", "direction": "open", "batch_ms": 15}
    assert contact_axes(raw, {"devices": []}, score) is None


def test_paired_training_keeps_evaluation_utterances_disjoint(tmp_path):
    held = tmp_path / "held.private.json"
    held.write_text("[]")
    prepare(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "data/train.jsonl").read_bytes().splitlines()]
    occurrences = Counter(json.loads(row["state"])["员工原话"] for row in rows)
    assert len(occurrences) == 160 and set(occurrences.values()) == {2}
    held.write_text(json.dumps([["test", next(iter(occurrences)), 0, "other"]]))
    with pytest.raises(ValueError, match="overlap"):
        prepare(tmp_path)
