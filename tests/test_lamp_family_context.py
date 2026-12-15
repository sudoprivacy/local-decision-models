import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from family_context import with_family_context


def ballot(names):
    state = {"员工原话": "只开登记的两盏廊灯，其余保持。", "可直接开关的房间灯具": names}
    return {"state": json.dumps(state, ensure_ascii=False), "questions": [
        {"question": question, "options": ["一", "二"]} for question in ["范围", *names]
    ]}


@pytest.mark.parametrize("mode", ["state", "question"])
def test_family_comes_from_the_registered_names_and_preserves_the_utterance(mode):
    for names in (["廊灯1", "阅读灯", "廊灯2"], ["廊灯2", "阅读灯", "廊灯1"]):
        row = ballot(names)
        result = with_family_context(row, names, mode)
        assert row == ballot(names)
        old, new = [json.loads(item["state"]) for item in (row, result)]
        assert old["员工原话"] == new["员工原话"]
        assert new["可直接开关的房间灯具"] == names
        if mode == "state":
            assert new["同类灯具及完整成员"] == {"廊灯": ["廊灯1", "廊灯2"]}
            assert result["questions"] == row["questions"]
        else:
            original = row["questions"]
            amended = result["questions"]
            assert old == new and amended[0] == original[0] and amended[2] == original[2]
            for index in (1, 3):
                assert "廊灯1、廊灯2" in amended[index]["question"]
                assert amended[index]["question"].endswith(original[index]["question"])
                assert amended[index]["options"] == original[index]["options"]


def test_no_implicit_family_for_unrelated_names():
    names = ["阅读灯", "壁灯"]
    row = ballot(names)
    for mode in ("plain", "state", "question"):
        assert with_family_context(row, names, mode) is row
