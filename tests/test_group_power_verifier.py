"""Check complete per-lamp receipts across two inventory orders."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from group_power_verifier import score_group_power


@pytest.mark.parametrize("reverse,last_scope,expected", [
    ((2, 0, 2), 0, "immediate"),
    ((0, 2, 2), 0, "unverified"),
    ((2, 0, 2), 2, "unverified"),
])
def test_keeps_actor_words_and_every_lamp_goal(reverse, last_scope, expected):
    observed = {"observed_at":"snapshot", "lamps":[{"label":str(i), "name":f"测试灯{i}"} for i in range(3)]}
    text = "请同时关闭两侧的灯"
    def one_hot(scope, goals):
        return [{"probs":[float(i == v) for i in range(length)]}
                for v, length in zip([scope, *goals], [4, 3, 3, 3], strict=True)]
    def infer(requests):
        import json
        for request, order in zip(requests, [[0, 1, 2], [2, 1, 0]], strict=True):
            state = json.loads(request["messages"][0]["content"])
            assert state["员工原话"] == text
            assert state["可直接开关的房间灯具"] == [f"测试灯{i}" for i in order]
        return [one_hot(0, (2, 0, 2)), one_hot(last_scope, reverse)]
    result = score_group_power(observed, text, infer)
    assert result["scope"] == expected
    assert result["executed"] is False and result["observed_at"] == "snapshot"
    assert result["goals"] == ({"0":"off", "1":"keep", "2":"off"} if expected == "immediate" else {})
