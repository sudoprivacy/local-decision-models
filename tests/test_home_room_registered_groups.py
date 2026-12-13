import pytest

from home_room_selection import lamp_scope_vote, select_power_group


def device(label, kind, alias=None):
    return {"label": label, "product_type": kind, **({"display_name": alias} if alias else {})}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("abstain", [False, True])
def test_direct_lamp_list_scores_only_affected_members_and_preserves_inventory_order(reverse, abstain):
    from home_room_selection import lamp_relation_vote

    names = ["灯甲", "灯乙", "灯丙", "灯丁"]
    if reverse:
        names.reverse()
    raw = "  请按我说的范围操作。  "
    calls = []
    def choose(state, question, options):
        assert state["员工原话"] == raw
        calls.append(question)
        if len(calls) == 1:
            assert len(options) == 16 and len(set(options.values())) == 16
            subset = tuple(n for n in names if n in ("灯甲", "灯丙"))
            assert "灯甲（办公室演示灯）" in options[subset]
            return (() if abstain else subset), 6
        return "turn_off", 3
    votes, elapsed = lamp_relation_vote(raw, names, None, choose, demo_name="灯甲", direct_targets=True)
    assert votes == (["unclear"] * 4 if abstain else [
        "turn_off" if n in ("灯甲", "灯丙") else "preserve" for n in names
    ])
    assert (len(calls), elapsed) == ((1, 6) if abstain else (2, 9))


def test_dedicated_subset_vote_keeps_power_direction_on_operational_adapter():
    from home_room_selection import lamp_relation_vote

    raw = "让我指定哪两盏要开。"
    names = ["甲灯", "乙灯", "丙灯"]
    def targets(state, question, options):
        assert state["员工原话"] == raw and ("乙灯", "丙灯") in options
        return ("乙灯", "丙灯"), 13
    def direction(state, question, options):
        assert state == {"员工原话": raw} and set(options) == {"turn_on", "turn_off", "unclear"}
        return "turn_on", 7
    assert lamp_relation_vote(raw, names, None, direction, direct_targets=True, target_choose=targets) == (
        ["preserve", "turn_on", "turn_on"], 20)


@pytest.mark.parametrize("group", [True, False])
def test_group_scope_pair_preserves_each_original_question_and_skips_unused_class(group):
    from home_room_selection import select_room_action

    raw = "  请照我的原话办理。  "
    room = {"observed_at": "2026-12-13T00:00:00Z", "devices": [
        {"label": label, "product_type": 3, "online": True, "state": {"power": True}}
        for label in ("灯甲", "灯乙")
    ]}
    seen = []

    def serial(state, question, options):
        seen.append((state, question, options))
        if len(seen) == 1:
            return group, 5
        return ("other" if group else "clarify"), 7

    kwargs = dict(include_inventory=False, include_groups=True, panel_purpose="operate")
    original = select_room_action(raw, room, serial, **kwargs)
    paired_rows = []

    def paired(first, second):
        paired_rows.extend([first, second])
        def votes():
            yield group
            assert group, "an unused speculative class must not influence a single-device request"
            yield "other"
        return votes(), 3

    def remaining(state, question, options):
        assert (state, question, options) == seen[1]
        return "clarify", 7

    actual = select_room_action(raw, room, remaining, group_pair=paired, **kwargs)
    assert paired_rows[0] == seen[0]
    assert paired_rows[1][0] == {"员工原话": raw}
    if group:
        assert paired_rows[1] == seen[1]
    assert actual == {**original, "inference_ms": 3 if group else 10}


def test_single_group_kind_vote_keeps_mixed_operations_out_of_a_partial_plan():
    from home_room_selection import group_kind_question, select_room_action

    raw = "先关两盏灯，然后合上窗帘。"
    room = {"observed_at": "2026-12-13T00:00:00Z", "devices": [
        {"label": label, "product_type": 3, "online": True, "state": {"power": True}}
        for label in ("甲", "乙")
    ]}
    calls = []

    def vote(*spec):
        calls.append(spec)
        return "other", 4

    result = select_room_action(raw, room, vote, include_inventory=False, include_groups=True,
                                panel_purpose="operate", rank_group_kind=True)
    assert calls == [group_kind_question(raw)]
    assert result == {"target": "clarify", "action": "clarify", "inference_ms": 4}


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
