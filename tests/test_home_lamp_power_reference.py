import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from home_lamp_power_reference import select_power
finally:
    sys.path.pop(0)


def room():
    return {"devices": [
        {"label": label, "display_name": name, "product_type": 3, "online": True, "state": {"power": power}}
        for label, name, power in zip("abcd", ["书架1", "书架2", "桌灯", "立灯"], [True, False, False, True])
    ]}


@pytest.mark.parametrize(("plan", "expected"), [
    ([("except", "turn_off"), "桌灯"], {"action": "turn_off", "group": "保留桌灯", "members": ["a", "b", "d"], "target": "group"}),
    ([("single", "turn_off"), "桌灯"], {"action": "keep", "target": "c"}),
    ([("single", "turn_on"), "桌灯"], {"action": "turn_on", "target": "c"}),
    ([("family", "turn_on"), "全部书架"], {"action": "turn_on", "target": "group", "group": "全部书架", "members": ["a","b"]}),
    ([("all", "turn_off")], {"action":"turn_off", "group":"全部灯具", "members":list("abcd"), "target":"group"}),
    (["other"], None),
    ([("except", "turn_on"), None], {"action": "clarify", "target": "clarify"}),
])
def test_model_selects_scope_and_target_from_unmodified_utterance(plan, expected):
    raw = "引用中性占位符，不含设备名或方向线索"
    choices = iter(plan)

    def choose(state, prompt, options):
        assert state["员工原话"] == raw
        selected = next(choices)
        assert selected in options
        return selected, 4

    decision, elapsed = select_power(raw, room(), choose)
    assert decision == expected
    assert elapsed == 4 * len(plan)


def test_excluded_offline_lamp_does_not_block_the_selected_lamps():
    snapshot = room()
    snapshot["devices"][2]["online"] = False

    def decide(raw, ref):
        seq = iter([("except", "turn_off"), ref])
        return select_power(raw, snapshot, lambda *_: (next(seq), 1))[0]

    assert decide("模型选中保留离线灯", "桌灯")["members"] == ["a", "b", "d"]
    assert decide("模型选中操作离线灯", "立灯")["action"] == "clarify"
    snapshot["devices"][0]["display_name"] = "立灯"
    assert select_power("存在重名", snapshot, None) == (None, 0)
