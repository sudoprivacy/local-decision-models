import pytest
from home_room_kelvin import kelvin_mentions, select_room_kelvin


@pytest.mark.parametrize(("raw", "items"), [
    ("从4,500 K调到３０００Ｋ", [("4,500 K", 4500), ("３０００Ｋ", 3000)]),
    ("设为3000.6K", [("3000.6K", None)]),
    ("13000K和1e4K", [("13000K", None), ("1e4K", None)]),
    ("+3500开尔文", [("+3500开尔文", 3500)]),
    ("负3000K", []),
    ("错误分组 13,00K", []),
    ("亮度到50%", []),
])
def test_quantity_spans(raw, items):
    assert kelvin_mentions(raw) == items


@pytest.mark.parametrize(("before", "vote", "expected"), [
    (4500, (1, "lower"), "warmer"), (2700, (1, "lower"), "clarify"),
    (3000, (1, "set"), "keep"), (2700, (1, "set"), "cooler"),
    (None, (1, "set"), "clarify"), (4500, "passive", "clarify"),
])
def test_model_selected_endpoint_and_current_reading(before, vote, expected):
    text = "原先4500K，请把壁灯色温调到3000K。"
    device = {"在线": True, "power": True, "color_temperature_kelvin": before}

    def choose(inputs, question, options):
        assert inputs["员工原话"] == text
        if isinstance(vote, tuple):
            return (vote[1] if "lower" in options else vote[0]), 15
        return vote, 15

    plan, ms = select_room_kelvin(text, "灯2", device, choose)
    assert plan["action"] == expected and ms in (15, 45)
    if expected != "clarify":
        assert plan["room_kelvin"] == {"before": before, "goal": 3000, "literal": "3000K"}


def test_power_off_or_offline_stays_unmodified():
    for online, power in [(False, True), (True, False)]:
        device = {"在线": online, "power": power, "color_temperature_kelvin": 4500}
        plan, _ = select_room_kelvin("调到3000K", "灯2", device, lambda *_: ("set", 10))
        assert plan == {"target": "灯2", "action": "clarify"}


@pytest.mark.parametrize("second", ["delta", "lower", "passive"])
def test_contradictory_quantity_cannot_increase_kelvin(second):
    votes = iter(["set", second])
    device = {"在线": True, "power": True, "color_temperature_kelvin": 2700}
    plan, _ = select_room_kelvin("把壁灯降到3000K", "灯2", device, lambda *_: (next(votes), 8))
    assert plan == {"target": "灯2", "action": "clarify"}


def test_paired_questions_preserve_a_conditional_second_vote_and_raw_text():
    text = "  帮我把壁灯降到3000K  "
    lamp = {"在线": True, "power": True, "color_temperature_kelvin": 4000}
    def only_first():
        yield "passive"
        pytest.fail("a passive request must ignore the speculative row")

    def paired(first, second):
        assert first[0]["员工原话"] == second[0]["员工原话"] == text
        assert first[1] != second[1]
        return only_first(), 13

    decision, elapsed = select_room_kelvin(text, "壁灯", lamp, None, choose_pair=paired)
    assert (decision, elapsed) == ({"target": "壁灯", "action": "clarify"}, 13)


def test_paired_votes_select_an_ordinary_endpoint_and_count_the_forward_once():
    lamp = {"在线": True, "power": True, "color_temperature_kelvin": 4000}
    plan, elapsed = select_room_kelvin("降到3000K", "壁灯", lamp, None,
                                      choose_pair=lambda *specs: (iter(("lower", "set")), 13))
    assert plan["action"] == "warmer" and plan["room_kelvin"]["goal"] == 3000
    assert elapsed == 13

@pytest.mark.parametrize("role", ["scalar", "power", "delta", "mixed", "passive", "both", "both_up", "both_down"])
def test_compound_scope_receives_raw_and_only_same_lamp_plan_continues(role):
    from home_room_kelvin import compound_choice

    raw = "  灯色选 4200 K，顺便让它亮起来。  "
    lamp = {"label": "L", "display_name": "书桌灯", "product_type": 3, "online": True,
            "state": {"power": False, "color_temperature_kelvin": 4000}}
    def scope(state, question, options):
        assert state == {"员工原话": raw, "本次房间灯具": ["书桌灯"]}
        assert role in options
        return role, 11

    def choose(state, question, options):
        assert role in ("both", "both_up", "both_down") and state["员工原话"] == raw
        if "L" not in options:
            assert state["灯"] == "书桌灯" and state["当前电源"] is False and state["目标电源"] is True
            assert (state["当前色温K"], state["目标色温K"], state["实际色温变化K"]) == (4000, 4200, 200)
        return ("L" if "L" in options else True), 2

    result, elapsed = compound_choice(raw, [lamp], choose, choose_scope=scope)
    if role in ("both", "both_up"):
        assert result["target"] == "L" and result["same_lamp_open"] is True
        assert result["room_kelvin"] == {"before": 4000, "goal": 4200, "literal": "4200 K"}
        assert elapsed == 17
    elif role == "both_down":
        assert (result, elapsed) == ({"target": None, "action": "clarify"}, 13)
    else:
        expected = None if role in ("scalar", "power") else {"target": None, "action": "clarify"}
        assert result == expected and elapsed == 11
