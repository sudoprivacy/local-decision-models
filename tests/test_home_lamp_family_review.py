import pytest
from home_lamp_family_review import review_family, scope_check
from home_room_selection import room_power_groups, select_power_group


def fixture(*names):
    return {"devices": [{"product_type": 3, "display_name": name, "label": f"light-{i}"}
                        for i, name in enumerate(names)]}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("action", ["turn_on", "turn_off"])
def test_multi_device_scope_cannot_resolve_to_a_singleton_family(action, reverse):
    room = fixture("柜灯1", "阅读灯", "柜灯2", "顶灯")
    if reverse:
        room["devices"].reverse()

    def members(raw, names, *, direction):
        assert direction() == action
        return [action if n == "阅读灯" else "preserve" for n in names], 7

    def pair(first, second):
        assert "lamp" in first[2]
        return iter(["lamp", action]), 5

    def unexpected(*_):
        pytest.fail("A cardinality conflict should stop before further scoring")

    advice = select_power_group("柜灯和阅读灯一起操作", room, unexpected, member_batch=members,
                                use_member_direction=True, review_all_lamps=True, direction_pair=pair,
                                family_votes=unexpected)
    assert advice == {"target": "clarify", "action": "clarify", "inference_ms": 12}


@pytest.mark.parametrize(("label", "verdict", "expected", "elapsed"), [
    ("all", "different", "全部台灯", 24),
    ("family", "different", "全部台灯", 24),
    ("all", "exact", "全部灯具", 9),
    ("family", "exact", "全部台灯", 9),
    ("all", "unknown", None, 9),
    ("all", "except", None, 9),
    ("all", "disputed", None, 9),
    ("family", "disputed", None, 9),
    ("all", "unresolved", None, 9),
    ("family", "listed", "全部台灯", 13),
    ("family", "wider", None, 13),
    ("family", "additional", None, 13),
    ("family", "none", None, 13),
    ("all", "listed", None, 9),
])
def test_only_a_disputed_set_is_reconsidered(label, verdict, expected, elapsed):
    text = "  把书房台灯都关上。  "
    room = fixture("台灯9", "廊灯", "台灯1", "顶灯")
    room["devices"][1]["demo_lamp"] = True
    target = frozenset(["台灯1", "台灯9"])

    def scope(specs):
        first, second = specs
        assert first[0]["员工原话"] == second[0]["员工原话"] == text
        assert first[0]["已登记灯具"][1] == "廊灯（办公室演示灯）"
        assert second[2][("台灯1", "台灯9")] == "台灯这一类（台灯1、台灯9）"
        return iter(["only", ("台灯1", "台灯9")]), 5

    def pair(first, second):
        assert first[0]["员工原话"] == second[0]["员工原话"] == text
        if "lamp" in first[2]:
            return iter(["lamp", "turn_off"]), 3
        if "family" in second[2]:
            assert second[0]["房间内的各类灯具"] == {"台灯": ["台灯9", "台灯1"], "廊灯": ["廊灯"], "顶灯": ["顶灯"]}
            if verdict == "disputed":
                return iter(["exact", "family" if label == "all" else "all"]), 3
            if verdict == "unresolved":
                return iter(["different", "mixed"]), 3
            if verdict in ("listed", "wider", "additional", "none"):
                return iter(["exact", "mixed"]), 3
            return iter([verdict, "family" if verdict == "different" else label]), 3
        if "family" in first[2]:
            assert first[0] == second[0] and "选中的组" not in first[0]
            assert len(second[2]) == 12 and "逐盏点名台灯9、台灯1" in first[2]["family"]
            wide = target | {"顶灯"}
            assert second[2][wide] == "全部台灯和顶灯（台灯9、台灯1、顶灯）"
            return iter([{"none": "none", "additional": "mixed"}.get(verdict, "family"),
                         wide if verdict == "wider" else target]), 4
        if "complete" in first[2]:
            assert first[0]["该类包含的灯"] == ["台灯9", "台灯1"]
            assert set(first[2]) == {"complete", "more", "scope", "other"}
            return iter(["complete", "turn_off"]), 5
        assert "选中的组" not in second[0] and len(second[2]) == 12
        assert first[0]["其余会保持原状的灯"] == ["廊灯", "顶灯"]
        assert first[0]["登记的同类灯具"] == {"台灯": ["台灯9", "台灯1"]}
        return iter(["exact", target]), 5

    def members(raw, names, *, direction):
        assert raw == text
        op = direction()
        return [op if label == "all" or name in target else "preserve" for name in names], 3

    decision = select_power_group(text, room, lambda *_: (verdict, 3), member_batch=members,
                                  use_member_direction=True, review_all_lamps=True,
                                  direction_pair=pair, family_votes=scope)
    assert decision["inference_ms"] == elapsed
    assert decision.get("group") == expected
    assert decision["action"] == ("turn_off" if expected else "clarify")
    if expected == "全部台灯":
        assert decision["members"] == ["light-0", "light-2"]


@pytest.mark.parametrize(("scope", "ref", "partition", "menu", "task", "power", "cost"), [
    ("all", (), "exact", (), "complete", "turn_on", 1),
    ("except", ("壁灯1",), "exact", (), "complete", "turn_on", 1),
    ("only", ("壁灯1",), "exact", (), "complete", "turn_on", 1),
    ("only", ("壁灯1", "壁灯2"), "different", ("壁灯1", "壁灯2"), "complete", "turn_on", 2),
    ("only", ("壁灯1", "壁灯2"), "exact", ("顶灯", "壁灯2"), "complete", "turn_on", 2),
    ("only", ("壁灯1", "壁灯2"), "exact", ("壁灯1", "壁灯2"), "other", "turn_on", 3),
    ("only", ("壁灯1", "壁灯2"), "exact", ("壁灯1", "壁灯2"), "complete", "turn_off", 3),
    ("only", ("壁灯1", "壁灯2"), "exact", ("壁灯1", "壁灯2"), "complete", "unclear", 3),
])
def test_inconsistent_models_cannot_add_a_family(scope, ref, partition, menu, task, power, cost):
    groups = room_power_groups(fixture("壁灯1", "壁灯2", "顶灯"))
    answers = iter([(partition, frozenset(menu)), (task, power)])
    result = review_family("测试", groups, "全部灯具", "turn_on", lambda _: (iter([scope, ref]), 1),
                           lambda *_: (next(answers), 1))
    assert result == (None, cost)


def test_no_cross_family_substitution():
    groups = room_power_groups(fixture("壁灯1", "壁灯2", "台灯1", "台灯2"))
    assert review_family("测试", groups, "全部壁灯", "turn_on",
                         lambda _: (iter(["only", ("台灯1", "台灯2")]), 1), None) == (None, 1)


@pytest.mark.parametrize("names", [
    ["壁灯1", "壁灯2"], ["壁灯1", "壁灯2", "顶灯", "廊灯", "夜灯"],
    ["壁灯1", "壁灯1", "顶灯"], ["台灯", "壁灯", "桌灯"],
])
def test_no_partial_menu_or_unregistered_family(names):
    groups = room_power_groups(fixture(*names))
    assert review_family("原话", groups, "全部灯具", "turn_off", None, None) == (None, 0)
    assert scope_check("原话", groups, "全部灯具") is None


def test_a_split_family_scores_the_entire_menu_and_does_not_supply_the_answer():
    room = fixture("灯带1", "台灯", "灯带2", "吊灯")
    groups = room_power_groups(room)
    groups["subset"] = room["devices"][:2]
    spec, required = scope_check("原话", groups, "subset")
    assert spec[0] == {"员工原话": "原话", "已登记灯具": ["灯带1", "台灯", "灯带2", "吊灯"]}
    assert required == frozenset(["灯带1", "台灯"])
    assert required in spec[2] and frozenset(["灯带1", "台灯", "灯带2"]) in spec[2]
    groups["outside"] = room["devices"][1::2]
    assert scope_check("原话", groups, "outside") is None
    groups = room_power_groups(fixture("壁灯1", "壁灯2", "台灯1", "台灯2"))
    assert scope_check("原话", groups, "全部灯具") is None
