"""Check that only room context and general guidance vary across comparison arms."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_lamp_room_prompts import room_ballot
from joint_lamp_decision import ballot


def test_context_is_independent_of_request_and_preserves_names_and_members():
    names = ["壁灯2", "吊灯", "壁灯1"]
    for order in (names, names[::-1]):
        groups = []
        for text in ("关闭所有壁灯", "“关闭所有壁灯”这句话是什么意思？", "  Leave them as they are  "):
            assert room_ballot(text, order, catalog=False) == ballot(text, order)
            candidate = room_ballot(text, order, catalog=True)
            state = json.loads(candidate["state"])
            assert state["员工原话"] == text
            assert state["可直接开关的房间灯具"] == order
            assert candidate["questions"] == ballot(text, order)["questions"]
            groups.append(state["登记灯组及其成员"])
        assert groups[0] == groups[1] == groups[2]
        assert groups[0]["全部灯具"] == order
        assert set(groups[0]["全部壁灯"]) == {"壁灯1", "壁灯2"}
