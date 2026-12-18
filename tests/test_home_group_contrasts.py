import pytest
from home_group_contrasts import contrasts, questions, verdict

ROOM = ["角灯1", "顶灯", "角灯2", "落地灯"]
SUB = ["角灯2", "角灯1"]


@pytest.mark.parametrize("action,other", [("turn_on", "turn_off"), ("turn_off", "turn_on")])
@pytest.mark.parametrize("whole", [True, False])
def test_exactly_one_variable_changes(action, other, whole):
    group, changed = (ROOM, SUB) if whole else (SUB, ROOM)
    before = list(group)
    v = contrasts(ROOM, group, action, SUB)
    assert v == {"given": (group, action), "opposite": (group, other), "scope": (changed, action)}
    v["given"][0].clear()
    assert group == before


def test_prompt_includes_retained_lamps_and_swaps_only_answer_order():
    raw = "  角灯一起亮起来吧。"
    a, b = questions(raw, ROOM, SUB, "turn_on")
    assert a[:2] == b[:2]
    assert list(a[2].items()) == list(reversed(list(b[2].items())))
    assert a[0] == {"员工原话": raw, "立即打开": ["角灯1", "角灯2"],
                    "立即关闭": [], "不动": ["顶灯", "落地灯"]}
    assert questions(raw, ROOM, ROOM, "turn_off")[0][0]["立即关闭"] == ROOM


@pytest.mark.parametrize("inventory,chosen,action", [
    (ROOM, ["角灯2", "角灯2"], "turn_on"), (ROOM, ["角灯1", "床头灯"], "turn_on"),
    (ROOM, SUB, "set_brightness"), (ROOM, ["角灯1"], "turn_on"),
    (ROOM + ["角灯１"], SUB, "turn_off"), (ROOM + ["  "], SUB, "turn_off"),
    (ROOM, "角灯1", "turn_on"),
])
def test_malformed_plans(inventory, chosen, action):
    with pytest.raises(ValueError):
        questions("看一下", inventory, chosen, action)


def test_pair_integrity():
    assert verdict(["exact", "exact"]) == "agree"
    assert verdict(["other", "other"]) == "reject"
    assert verdict(["exact", "other"]) == verdict(["other", "exact"]) == "split"
    for invalid in (["exact"], ["exact", "unknown"], ["exact"] * 3):
        with pytest.raises(ValueError):
            verdict(invalid)
    with pytest.raises(ValueError):
        contrasts(ROOM, ROOM, "turn_on", ROOM)
    with pytest.raises(ValueError):
        questions("  ", ROOM, ROOM, "turn_on")
