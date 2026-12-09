"""The offline labels must use the deployed question and survive option reversal."""
import json

import pytest

from home_recovery_training_rows import recovery_training_rows


def test_labels_follow_candidate_order_and_survive_missing_receipt():
    devices = [{"label": "A", "display_name": "阅读灯", "product_type": 3,
                "online": True, "state": {"power": False}}]
    text = "将阅读灯恢复原样"
    forward, reverse = recovery_training_rows(text, devices, [], None, "A")
    for row in (forward, reverse):
        assert json.loads(row["state"]) == {"员工原话": text, "已经执行的操作记录": []}
        q, = row["questions"]
        assert q["options"][q["gold"]] == "现在还原阅读灯这一个灯的开关状态"
    a, b = forward["questions"][0], reverse["questions"][0]
    assert a["options"] == b["options"][::-1]
    assert a["gold"] != b["gold"]
    with pytest.raises(ValueError, match="missing"):
        recovery_training_rows(text, devices, [], None, "unknown")
