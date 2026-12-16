import pytest

from home_room_selection import lamp_scope_vote, select_power_group


def device(label, kind, alias=None):
    return {"label": label, "product_type": kind, **({"display_name": alias} if alias else {})}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("review", "menu", "accepted"), [
    ("exact", ("线灯1", "线灯2"), True),
    ("different", ("线灯1", "线灯2"), False),
    ("exact", (), False),
    ("exact", ("线灯1", "门灯"), False),
    ("exact", ("线灯1", "线灯2", "门灯", "壁灯"), False),
])
def test_family_review_requires_the_same_independent_selection(reverse, review, menu, accepted):
    from itertools import combinations

    names = ["线灯1", "门灯", "线灯2", "壁灯"]
    if reverse:
        names.reverse()
    raw = "  员工的原话  "
    room = {"devices": [device(str(i), 3, n) for i, n in enumerate(names)]}
    selected = {"线灯1", "线灯2"}
    calls = []

    def pair(first, second, immediate=None):
        if not calls:
            calls.append("scope")
            return iter(["lamp", "turn_on"]), 4
        calls.append("review")
        assert first[0]["员工原话"] == raw
        assert set(first[0]["登记的同类灯具"]["线灯"]) == selected
        assert set(first[0]["将被操作的全部设备"]) == selected
        assert set(first[0]["其余会保持原状的灯"]) == set(names) - selected
        assert second[0] == {"员工原话": raw, "已登记灯具": names}
        assert set(second[2]) == {frozenset(c) for k in (0, 2, 3, 4) for c in combinations(names, k)}
        assert immediate[0] == {"员工原话": raw} and set(immediate[2]) == {"yes", "no"}
        return iter([review, frozenset(menu), "yes"]), 5

    def members(text, inventory, *, direction):
        assert text == raw and inventory == names
        action = direction()
        return [action if name in selected else "preserve" for name in inventory], 7

    result = select_power_group(raw, room, None, review_all_lamps=True, use_member_direction=True,
                                member_batch=members, direction_pair=pair)
    assert calls == ["scope", "review"]
    assert result["inference_ms"] == 16
    assert result["action"] == ("turn_on" if accepted else "clarify")
    assert {names[int(i)] for i in result.get("members", [])} == (selected if accepted else set())


def test_family_review_does_not_signal_the_selected_family_or_drop_candidates():
    from home_lamp_relation import family_scope_review

    names = ["桌灯1", "壁灯2", "壁灯1", "桌灯2"]
    assert family_scope_review("原话", names, names[1:3]) == family_scope_review("原话", names, names[::3])
    assert family_scope_review("原话", names, names[:2]) is None
    assert family_scope_review("原话", names + ["夜灯"], names[1:3]) is None
    assert family_scope_review("原话", names[:3] + [names[0]], names[1:3]) is None


@pytest.mark.parametrize(("member_votes", "verification", "expected"), [
    (["turn_off", "turn_off", "preserve"], "exact", ["甲", "乙"]),
    (["turn_off", "turn_off", "preserve"], "different", []),
    (["turn_off", "turn_on", "preserve"], None, []),
    (["turn_off", "unclear", "preserve"], None, []),
])
def test_member_batch_keeps_original_request_and_requires_exact_set(member_votes, verification, expected):
    text = "  麻烦只关墙上这对。  "
    names = ["壁灯1", "壁灯2", "桌灯"]
    room = {"devices": [device(label, 3, name) for label, name in zip(["甲", "乙", "丙"], names)]}
    stages = ["lamp"] + ([verification] if verification else []) + (["turn_off"] if expected else [])
    observed = []

    def choose(state, question, options):
        assert state["员工原话"] == text
        value = stages.pop(0)
        if value == verification:
            assert state["将被操作的全部设备"] == names[:2]
            assert state["其余会保持原状的灯"] == names[2:]
        assert value in options
        return value, 3

    def batch(raw, registered_names):
        assert raw == text
        observed.extend(registered_names)
        return iter(member_votes), 11

    decision = select_power_group(text, room, choose, member_batch=batch)
    assert not stages and observed == names
    assert decision.get("members", []) == expected
    assert decision["action"] == ("turn_off" if expected else "clarify")
    assert decision["inference_ms"] == 14 + 3 * bool(verification) + 3 * bool(expected)


@pytest.mark.parametrize(("roles", "direction", "expected"), [
    (["included", "unchanged"], "turn_off", ["turn_off", "preserve"]),
    (["unchanged", "included"], "turn_on", ["preserve", "turn_on"]),
    (["included", "unchanged"], "unclear", ["unclear", "preserve"]),
    (["no_instruction", "included"], None, ["unclear", "unclear"]),
    (["unchanged", "unchanged"], None, ["unclear", "unclear"]),
])
def test_scope_and_power_votes_use_original_request(roles, direction, expected):
    raw = "  给这对灯留一盏。  "
    names = ["甲灯", "乙灯"]

    def batch(questions):
        assert [state["只核对这一盏"] for state, _, _ in questions] == names
        assert all(state["员工原话"] == raw and state["本房间登记的所有灯"] == names for state, _, _ in questions)
        return iter(roles), 7

    def choose(state, question, options):
        assert state["员工原话"] == raw and direction in options
        return direction, 3

    assert lamp_scope_vote(raw, names, batch, choose) == (expected, 10 if direction else 7)


def test_single_registered_group_still_requires_a_model_scope_decision():
    raw = "  走廊那几只都切断。  "
    room = {"devices": [device("面板一", 13), device("面板二", 13)]}

    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "panel", 1
        assert set(options) == {"全部开关面板", "clarify"}
        return "clarify", 8

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 9}


@pytest.mark.parametrize("group,targets", [("全部灯具", ["灯甲", "灯乙", "灯丙"]), ("全部灯带", ["灯甲", "灯乙"]),
                                        ("全部壁灯", ["灯丙"])])
def test_model_can_select_any_registered_group_from_unchanged_input(group, targets):
    raw = "把刚才说的那一类都关了。"
    room = {"devices": [device("灯甲", 3, "灯带1"), device("灯乙", 3, "灯带2"), device("灯丙", 3, "壁灯")]}
    calls = []

    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "lamp", 1
        calls.append(options)
        if len(calls) == 1:
            assert set(options) == {"全部灯具", "全部灯带", "全部壁灯", "clarify"}
            return group, 4
        if len(calls) == 2:
            assert "different" in options and "except" in options
            return "exact", 2
        return "turn_off", 5

    assert select_power_group(raw, room, choose) == {"target": "group", "action": "turn_off", "group": group,
                                                     "members": targets, "inference_ms": 12}

@pytest.mark.parametrize("verdict", ["different", "except", "unknown"])
def test_model_rejects_inexact_member_set_before_action_scoring(verdict):
    raw = "楼梯旁边那盏留着，其余都关了"
    room = {"devices": [device("灯甲", 3), device("灯乙", 3)]}
    votes = iter([("lamp", 1), ("全部灯具", 4), (verdict, 3)])

    def choose(state, question, options):
        assert state["员工原话"] == raw
        answer, elapsed = next(votes)
        assert answer in options
        return answer, elapsed

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 8}

@pytest.mark.parametrize("absent", ["lamp", "relay", "unspecified"])
def test_unavailable_device_class_cannot_fall_through_to_the_only_room_group(absent):
    raw = "一并打开它们。"
    room = {"devices": [device("面板一", 13), device("面板二", 13)]}

    def choose(state, question, options):
        assert state == {"员工原话": raw}
        assert set(options) == {"lamp", "panel", "relay", "unspecified", "other"}
        return absent, 2

    assert select_power_group(raw, room, choose) == {"action": "clarify", "target": "clarify", "inference_ms": 2}


@pytest.mark.parametrize(("votes", "expected"), [
    (["lamp", "whole", "exact", "turn_off"], ["灯甲", "灯乙", "灯丙"]),
    (["lamp", "other", "全部灯带", "exact", "turn_off"], ["灯甲", "灯乙"]),
    (["lamp", "whole", "except"], []),
])
def test_whole_room_proposal_requires_exact_members(votes, expected):
    raw = "  请按我说的范围操作。  "
    room = {"devices": [device("灯甲", 3, "灯带1"), device("灯乙", 3, "灯带2"), device("灯丙", 3, "壁灯")]}
    stages = iter(votes)

    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "whole" in options:
            assert state["房间内的灯"] == ["灯带1", "灯带2", "壁灯"]
        answer = next(stages)
        assert answer in options
        return answer, 1

    result = select_power_group(raw, room, choose, review_all_lamps=True)
    assert result.get("members", []) == expected
    assert result["action"] == ("turn_off" if expected else "clarify")
    assert result["inference_ms"] == len(votes)


def test_model_can_select_registered_lamps_outside_a_preserved_family():
    raw = "让画灯照旧，别的灯都关了"
    room = {"devices": [device("灯甲", 3, "画灯1"), device("灯乙", 3, "画灯2"),
                        device("灯丙", 3, "吸顶灯"), device("灯丁", 3, "柜灯")]}
    stages = iter(["lamp", "灯具保留：画灯", "exact", "turn_off"])
    def choose(state, question, options):
        assert state["员工原话"] == raw
        answer = next(stages)
        assert answer in options
        if answer == "灯具保留：画灯":
            assert state["登记分组及每组完整成员"][answer] == ["吸顶灯", "柜灯"]
        return answer, 1

    result = select_power_group(raw, room, choose)
    assert result["members"] == ["灯丙", "灯丁"]
    assert result["action"] == "turn_off"


def test_maximum_inventory_stays_within_model_candidate_limit():
    suffixes = "甲乙丙丁戊己庚辛壬癸子丑寅"
    room = {"devices": [device(f"灯-{c}", 3, f"灯{c}") for c in suffixes]}
    votes = iter(["lamp", "exclude", "灯具保留：灯辛", "exact", "turn_on"])
    def choose(state, question, options):
        assert len(options) <= 16
        answer = next(votes)
        assert answer in options
        return answer, 1
    result = select_power_group("灯辛不动，其他灯都亮着", room, choose)
    assert result["members"] == [f"灯-{c}" for c in suffixes if c != "辛"]


@pytest.mark.parametrize(("votes", "group_action", "expected"), [
    (["turn_off", "turn_off", "preserve", "turn_off"], "turn_off", "灯具保留：壁灯"),
    (["turn_off", "turn_on", "preserve", "turn_off"], None, None),
    (["unclear"], None, None),
    (["preserve"] * 4, None, None),
    (["turn_off", "turn_off", "preserve", "turn_off"], "turn_on", None),
])
def test_lamp_members_conserve_the_original_request_and_direction(votes, group_action, expected):
    from collections import deque

    raw = "  留下壁灯，其他照明都关了。 "
    aliases = ["灯带1", "灯带2", "壁灯", "射灯"]
    room = {"devices": [device("灯" + str(i), 3, name) for i, name in enumerate(aliases)]}
    todo = deque(votes)
    seen = []
    def choose(state, question, options):
        assert state["员工原话"] == raw
        if "lamp" in options:
            return "lamp", 1
        if "preserve" in options:
            seen.append(state["正在核对的这一盏灯"])
            assert state["房间灯具名称"] == aliases
            return todo.popleft(), 1
        assert group_action is not None
        if "exact" in options:
            return "exact", 1
        return group_action, 1

    out = select_power_group(raw, room, choose, lamp_members=True)
    assert not todo and seen == aliases[:len(votes)]
    if expected:
        assert out == {"target": "group", "action": group_action, "group": expected,
                       "members": ["灯0", "灯1", "灯3"], "inference_ms": 7}
    else:
        assert out["action"] == "clarify" and "members" not in out


@pytest.mark.parametrize(("verification", "action"), [("exact", "turn_on"), ("different", "clarify")])
def test_scope_adapter_reuses_uniform_direction_after_full_set_review(verification, action):
    text = "两盏壁灯都打开，其他不动。"
    names = ["壁灯1", "壁灯2", "门灯"]
    room = {"devices": [device(label, 3, name) for label, name in zip("甲乙丙", names)]}
    answers = iter(["lamp", verification])

    def choose(state, question, choices):
        assert state["员工原话"] == text
        answer = next(answers)
        if "exact" in choices:
            assert state["将被操作的全部设备"] == names[:2]
            assert state["其余会保持原状的灯"] == names[2:]
        assert answer in choices
        return answer, 2

    decision = select_power_group(text, room, choose, use_member_direction=True,
                                  member_batch=lambda *_: (["turn_on", "turn_on", "preserve"], 7))
    assert decision["action"] == action
    assert decision.get("members", []) == (["甲", "乙"] if verification == "exact" else [])
    assert decision["inference_ms"] == 11


@pytest.mark.parametrize(("relation", "reference", "expected"), [
    ("all", None, ["turn_off"] * 4),
    ("only", ("地灯", "射灯"), ["preserve", "preserve", "turn_off", "turn_off"]),
    ("except", ("灯带1", "灯带2"), ["preserve", "preserve", "turn_off", "turn_off"]),
    ("except", (), ["unclear"] * 4),
    ("none", None, ["unclear"] * 4),
])
def test_relation_vote_uses_inventory_and_consumes_only_needed_answers(relation, reference, expected):
    from home_room_selection import lamp_relation_vote

    text = "原样保留的员工输入"
    names = ["灯带1", "灯带2", "地灯", "射灯"]

    def batch(specs):
        first, second = specs
        assert first[0] == second[0] == {"员工原话": text, "已登记灯具": names}
        def votes():
            yield relation
            assert reference in second[2]
            yield reference
        return votes(), 5

    def direction(state, question, options):
        assert state == {"员工原话": text}
        return "turn_off", 3

    roles, elapsed = lamp_relation_vote(text, names, batch, direction)
    assert roles == expected
    assert elapsed == (8 if "turn_off" in roles else 5)


def test_relation_options_preserve_registered_names_and_head_capacity():
    from home_lamp_relation import reference_options

    assert reference_options(["灯", "灯"]) is None
    assert reference_options([str(i) for i in range(7)]) is None
    assert len(reference_options(list("甲乙丙丁戊"))) == 16
    assert reference_options(["壁灯1", "壁灯2", "壁灯3", "桌灯", "顶灯"]) is None


def test_bound_role_is_visible_to_the_model_but_does_not_change_member_identity():
    from home_room_selection import lamp_relation_vote

    names = ["壁灯10", "壁灯1", "主灯"]
    text = "把做演示用的灯打开"

    def batch(specs):
        scope, reference = specs
        assert scope[0] == reference[0] == {
            "员工原话": text, "已登记灯具": ["壁灯10", "壁灯1（办公室演示灯）", "主灯"]}
        choices = reference[2]
        assert choices[("壁灯1",)] == "壁灯1（办公室演示灯）"
        assert choices[("壁灯10",)] == "壁灯10"
        assert choices[("壁灯1", "壁灯10")] == "壁灯这一类（壁灯1（办公室演示灯）、壁灯10）"
        return iter(["only", ("壁灯1",)]), 5

    roles, _ = lamp_relation_vote(text, names, batch, lambda *args: ("turn_on", 4), demo_name="壁灯1")
    assert roles == ["preserve", "turn_on", "preserve"]


def test_two_named_lamps_from_different_families_are_a_reviewable_subset():
    names = dict(A="灯带1", B="灯带2", C="门灯", D="桌灯")
    text = "灯带2和桌灯都关一下，其他不用跟着动。"
    room = {"devices": [device(k, 3, v) for k, v in reversed(names.items())]}
    def choose(state, question, choices):
        assert state["员工原话"] == text
        if "lamp" in choices:
            return "lamp", 2
        assert "exact" in choices
        assert state["选中的组"] == "本次选定的灯具"
        assert set(state["将被操作的全部设备"]) == {"灯带2", "桌灯"}
        assert set(state["其余会保持原状的灯"]) == {"灯带1", "门灯"}
        return "exact", 3
    def batch(raw, ordered):
        return ["turn_off" if n in ("灯带2", "桌灯") else "preserve" for n in ordered], 7
    result = select_power_group(text, room, choose, member_batch=batch, use_member_direction=True)
    assert result == {"target": "group", "group": "选定灯具/4c3afdc27f366e9cd14e48b4/a",
                      "members": ["D", "B"], "action": "turn_off", "inference_ms": 12}


@pytest.mark.parametrize(("votes", "accepted"), [
    (["turn_off", "preserve", "preserve"], "A"),
    (["preserve", "turn_off", "preserve"], "clarify"),
    (["turn_on", "preserve", "preserve"], "clarify"),
    (["turn_off", "turn_off", "preserve"], "group"),
    (["turn_off", "unclear", "preserve"], "clarify"),
])
def test_single_power_selection_checks_all_members_before_it_can_write(votes, accepted):
    from home_room_selection import verify_single_lamp_scope

    raw = "员工点名的灯具"
    room = {"devices": [device(k, 3, n) for k,n in zip("ABC", ["灯带1", "灯带2", "门灯"])]}
    calls = []
    def member_batch(text, names):
        assert text == raw and names == ["灯带1", "灯带2", "门灯"]
        calls.append(text)
        return votes, 4
    def choose(state, question, choices):
        assert state["员工原话"] == raw
        return ("lamp" if "lamp" in choices else "exact"), 2
    result = verify_single_lamp_scope(raw, room, choose, member_batch, "A", "turn_off", 7)
    assert calls == [raw] and result["target"] == accepted
    assert result["action"] == ("clarify" if accepted == "clarify" else "turn_off")
    assert result["inference_ms"] == (15 if accepted == "group" else 11)
    if accepted == "group":
        assert result["members"] == ["A", "B"]


@pytest.mark.parametrize(("device_class", "members_found", "exact", "expected"), [
    ("lamp", True, True, "turn_off"), ("lamp", True, False, "clarify"),
    ("lamp", False, False, "clarify"), ("other", False, False, "clarify"),
])
def test_direction_pair_requires_lamp_members_and_exact_review(device_class, members_found, exact, expected):
    from home_room_selection import group_device_class_question, lamp_direction_question

    raw = "  只处理这两盏。  "
    room = {"devices": [device("甲", 3, "灯带1"), device("乙", 3, "灯带2")]}
    consumed = []

    def pair(first, second):
        assert first == group_device_class_question(raw)
        assert second == lamp_direction_question(raw)
        def votes():
            yield device_class
            assert device_class == "lamp" and members_found
            consumed.append("direction")
            yield "turn_off"
        return votes(), 7

    def members(text, names, *, direction):
        assert text == raw and names == ["灯带1", "灯带2"]
        return ([direction()] * 2 if members_found else ["unclear"] * 2), 4

    def verify(state, question, choices):
        assert state["员工原话"] == raw and "exact" in choices
        consumed.append("review")
        return ("exact" if exact else "different"), 3

    actual = select_power_group(raw, room, verify, member_batch=members,
                               use_member_direction=True, direction_pair=pair)
    assert actual["action"] == expected
    assert consumed == (["direction", "review"] if members_found else [])
    assert actual["inference_ms"] == (7 if device_class == "other" else 14 if members_found else 11)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("direction_index", "expected"), [(0, "turn_off"), (1, "turn_on"), (2, "clarify")])
def test_family_uses_direction_slot_and_verifies_both_lists(reverse, direction_index, expected):
    from home_room_selection import lamp_relation_vote

    # Use the same utterance with different model votes. No text matching may
    # override the head's selected index or silently widen the family.
    raw = "  请按刚才说的处理所有壁灯。  "
    rows = [device("L1", 3, "壁灯1"), device("L2", 3, "顶灯"), device("L3", 3, "壁灯2")]
    if reverse:
        rows.reverse()
    calls = []

    def paired(kind, direction):
        assert kind[0] == direction[0] == {"员工原话": raw}
        assert list(direction[2].items()) == [
            ("turn_off", "关掉"), ("turn_on", "打开"), ("unclear", "非单纯开关灯"),
        ]
        return iter(["lamp", list(direction[2])[direction_index]]), 5

    def members(text, names, *, direction):
        assert text == raw

        def batch(specs):
            (spec,) = specs
            assert spec[0] == {"员工原话": raw, "已登记灯具": names}
            if "only" in spec[2]:
                assert spec[2]["all"] == "房间内所有种类的灯都要操作。"
                assert spec[2]["only"] == "只对指定灯或指定类型操作，即使包括了这一类的所有灯。"
                calls.append("scope")
                return iter(["only"]), 2
            calls.append("reference")
            pair = ("壁灯1", "壁灯2")
            assert pair in spec[2]
            return iter([pair]), 3

        return lamp_relation_vote(text, names, batch, lambda *_: (direction(), 0), defer_reference=True)

    def verify(state, question, options):
        calls.append("verify")
        assert state["员工原话"] == raw
        assert set(state["将被操作的全部设备"]) == {"壁灯1", "壁灯2"}
        assert state["其余会保持原状的灯"] == ["顶灯"]
        return "exact", 4

    result = select_power_group(raw, {"devices": rows}, verify, member_batch=members,
                                use_member_direction=True, direction_pair=paired)
    assert result["action"] == expected
    if expected == "clarify":
        assert calls == ["scope", "reference"] and "members" not in result
    else:
        assert calls == ["scope", "reference", "verify"]
        assert set(result["members"]) == {"L1", "L3"}
        assert result["inference_ms"] == 14


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("first", "second", "protected"), [
    (("床头灯1", "床头灯2"), ("床头灯2",), None),
    (("床头灯2",), ("床头灯1",), None),
    (("床头灯2",), (), None),
    (("床头灯2",), ("床头灯2",), {"床头灯2"}),
    (("床头灯1", "床头灯2"), ("床头灯1", "床头灯2"), {"床头灯1", "床头灯2"}),
])
def test_exclusions_compare_identities_before_power_direction(first, second, protected, reverse):
    from home_room_selection import lamp_relation_vote

    raw = "除去床头灯2，麻烦把房间里的其余照明打开"
    names = ["床头灯1", "主灯", "床头灯2", "壁灯"]
    if reverse:
        names.reverse()
    descriptions = [name + "（办公室演示灯）" if name == "主灯" else name for name in names]
    calls = []

    def batch(specs):
        calls.append(len(specs))
        if len(calls) == 1:
            return iter(["except"]), 2
        forward, backward = specs
        for spec, expected in ((forward, descriptions), (backward, descriptions[::-1])):
            assert spec[0] == {"员工原话": raw, "已登记灯具": expected}
            assert spec[2][("主灯",)] == "主灯（办公室演示灯）"
        assert list(forward[2]) != list(backward[2])
        return iter([first, second] if not reverse else [second, first]), 3

    def direction(*args):
        assert protected
        return "turn_on", 7

    votes, cost = lamp_relation_vote(raw, names, batch, direction, demo_name="主灯", defer_reference=True)
    assert calls == [1, 2]
    if protected:
        assert votes == ["preserve" if name in protected else "turn_on" for name in names]
        assert cost == 12
    else:
        assert votes == ["unclear"] * 4
        assert cost == 5


@pytest.mark.parametrize(("relation", "reference", "goals"), [
    ("all", (), ["turn_on", "turn_on"]), ("none", (), ["unclear", "unclear"]),
    ("only", ("乙",), ["preserve", "turn_on"]), ("except", ("乙",), ["turn_on", "preserve"]),
])
def test_deferred_reference_uses_the_same_member_questions_only_when_needed(relation, reference, goals):
    from home_lamp_relation import reference_options, relation_questions
    from home_room_selection import lamp_relation_vote

    raw, names = "  员工的完整原话。  ", ["甲", "乙"]
    expected = relation_questions(raw, names, reference_options(names))
    seen = []
    def batch(rows):
        assert len(rows) == 1
        index = len(seen)
        seen.append(rows[0])
        return iter([(relation, reference)[index]]), 5
    actions, ms = lamp_relation_vote(raw, names, batch, lambda *_: ("turn_on", 2), defer_reference=True)
    assert actions == goals
    assert seen == list(expected[:2 if relation in ("only", "except") else 1])
    assert ms == 5 * len(seen) + (0 if relation == "none" else 2)


@pytest.mark.parametrize("direction", ["turn_off", "turn_on"])
@pytest.mark.parametrize("membership,permission,outcome", [
    ("exact", "yes", "propose"), ("different", "yes", "clarify"),
    ("exact", "no", "hold"), ("different", "no", "hold"),
])
def test_group_needs_both_the_requested_set_and_an_immediate_command(direction, membership, permission, outcome):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from home_decision_provider import Scorer
    from home_room_selection import group_execution_question, lamp_direction_question

    # Identical wording with conflicting model votes: no command phrase may override the votes.
    raw = "  请把所有壁灯都打开。  "
    room = dict(observed_at="2026-12-01T08:00:00Z", completed_power_changes=[], latest_change=None,
                devices=[dict(label=label, display_name=name, product_type=3, online=True, state={"power": False})
                         for label, name in [("甲", "壁灯1"), ("乙", "壁灯2"), ("丙", "顶灯")]])
    model = object.__new__(Scorer)
    model.args = SimpleNamespace(score_request_purpose=True, batch_group_direction=True,
                                 ground_room_panel=True, member_adapter="member", relation_members=True,
                                 defer_lamp_reference=True)
    model.choose = Mock(side_effect=[("operate", 1), (True, 2)])
    model.option_votes = Mock(side_effect=[
        (iter(["lamp", direction]), 3), (iter(["only"]), 4),
        (iter([("壁灯1", "壁灯2")]), 5), (iter([membership, frozenset({"壁灯1", "壁灯2"}), permission]), 6),
    ])
    answer = model.observed_room(raw, room)
    assert answer["executed"] is False and answer["inference_ms"] == 21
    calls = model.option_votes.call_args_list
    assert [c.args[1] for c in calls] == ["default", "member", "member", "default"]
    assert all(spec[0]["员工原话"] == raw for call in calls for spec in call.args[0])
    assert calls[0].args[0][1] == lamp_direction_question(raw)
    assert "指定类型" in calls[1].args[0][0][2]["only"]
    partition, menu, imperative = calls[-1].args[0]
    assert frozenset({"壁灯1", "壁灯2"}) in menu[2]
    assert partition[0]["将被操作的全部设备"] == ["壁灯1", "壁灯2"]
    assert partition[0]["其余会保持原状的灯"] == ["顶灯"]
    assert imperative == group_execution_question(raw) and imperative[0] == {"员工原话": raw}
    if outcome == "propose":
        assert answer["action"] == direction and answer["members"] == ["甲", "乙"]
    else:
        assert answer["action"] == outcome and "members" not in answer


@pytest.mark.parametrize("execution,expected", [("yes", "turn_off"), ("no", "hold"), ("?", None)])
def test_whole_room_operation_still_needs_a_raw_intent_vote(execution, expected):
    from home_room_selection import group_execution_question

    raw = "  所有灯都别打开  "
    room = {"devices": [device("lamp-a", 3, "壁灯1"), device("lamp-b", 3, "壁灯2"),
                        device("lamp-c", 3, "顶灯")]}
    calls = []

    def batch(first, second):
        calls.append((first, second))
        if len(calls) == 1:
            return iter(["lamp", "turn_off"]), 3
        assert second == group_execution_question(raw)
        assert first[0]["将被操作的全部设备"] == ["壁灯1", "壁灯2", "顶灯"]
        return iter(["exact", execution]), 7

    def members(text, names, *, direction):
        assert text == raw
        return [direction()] * len(names), 5

    def score():
        return select_power_group(raw, room, None, review_all_lamps=True, member_batch=members,
                                  use_member_direction=True, direction_pair=batch)

    if expected is None:
        with pytest.raises(ValueError, match="Unknown group execution"):
            score()
    else:
        answer = score()
        assert answer["action"] == expected and answer["inference_ms"] == 15
        if execution == "no":
            assert answer["target"] is None and "members" not in answer
    assert len(calls) == 2
