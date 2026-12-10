import json
import sys
from pathlib import Path

import pytest


scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
try:
    from check_home_lamp_mixed_power import assess, cases, summarize
finally:
    sys.path.pop(0)


def test_direction_and_utterance_cannot_change_the_input_power():
    design = dict(layouts=[["示例", "甲", "乙"]], powers=[[True, False, True, False]],
                  orders=["forward", "reverse"], cases=[["开", "turn_on", "all"], ["关", "turn_off", "not_a"]])
    entries = list(cases(design))
    assert entries[0][2] == entries[1][2] == entries[2][2][::-1] == entries[3][2][::-1]
    assert entries[0][-1] != entries[1][-1]


def test_wrong_member_and_actual_change_are_separate():
    rows = [dict(label="甲", state={"power": True}), dict(label="乙", state={"power": False})]
    assert assess(rows, "turn_on", ["甲"], "keep", ["甲"]) == (True, False, False)
    assert assess(rows, "turn_on", ["乙"], "turn_on", ["甲", "乙"]) == (False, True, False)
    assert assess(rows, "turn_off", ["乙"], "turn_off", ["甲", "乙"]) == (False, True, True)
    assert assess(rows, "turn_on", ["甲", "乙"], "turn_on", ["甲", "甲"]) == (False, True, False)
    assert assess(rows, "passive", [], "score_tie", [None]) == (False, False, False)
    assert assess(rows, "passive", [], "brighten", ["甲"]) == (False, True, None)
    with pytest.raises(ValueError):
        assess(rows, "turn_off", ["乙"], "turn_off", ["其他"])


def test_only_complete_unique_frozen_receipts_can_be_reported(tmp_path):
    import hashlib
    design = tmp_path / "design.json"
    design.write_text(json.dumps(dict(layouts=[["示例", "甲", "乙"]], powers=[[True,False,True,False]],
                                         orders=["forward"], cases=[["清单", "list_devices", "room"]])))
    receipt = dict(design=hashlib.sha256(design.read_bytes()).hexdigest(), key="0-0-0-0",
                   action="list_devices", members=["room"], ms=41)
    path = tmp_path / "decisions.jsonl"
    path.write_text(json.dumps(receipt))
    assert summarize(design, path)["total"]["exact"] == 1
    for bad in ([], [receipt, receipt], [{**receipt, "design": "changed"}]):
        path.write_text("\n".join(json.dumps(item) for item in bad))
        with pytest.raises(ValueError):
            summarize(design, path)
