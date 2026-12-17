"""Exercise the optional review after the original room plan, with no device transport."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_room_selection import lamp_group_conflicts, lamp_number_conflicts, lamp_reference_review

LAMPS = [
    {"label": "a", "display_name": "走廊灯1", "product_type": 3},
    {"label": "b", "display_name": "走廊灯2", "product_type": 3},
    {"label": "c", "display_name": "台灯", "product_type": 3, "demo_lamp": True},
]
ROOM = {"devices": LAMPS + [{"label": "panel", "product_type": 13}]}
TEXT = "  同事说把一号走廊灯关了？  "
ADVICE = {"mode": "advice", "model": hp.MODEL, "observed_at": "2026-01-01T00:00:00Z",
          "executed": False, "target": "a", "action": "turn_off", "inference_ms": 11}
PAIR = {**ADVICE, "target": "group", "members": ["a", "b"], "group": "sample"}


def run(advice, answers, room=ROOM, raw=TEXT, tokenizer=None):
    scorer = object.__new__(hp.Scorer)
    scorer.utterance_tokenizer = tokenizer
    scorer.option_votes = Mock(return_value=(answers, 19))
    original = advice.copy()
    result = scorer.review_lamp_reference(raw, room, advice)
    assert advice == original
    if scorer.option_votes.called:
        scorer.option_votes.assert_called_once()
        questions, role = scorer.option_votes.call_args.args
        assert role == "purpose" and all(raw in row.values() for row, _, _ in questions)
    return result, scorer.option_votes.called


def test_aliases_come_from_the_registered_names_only():
    questions = lamp_reference_review(TEXT, LAMPS)
    assert questions[1][0]["登记灯名与别名"] == ["走廊灯1（一号走廊灯、走廊灯一）", "走廊灯2（二号走廊灯、走廊灯二）",
                                         "台灯（办公室演示灯）"]
    assert list(questions[1][2]) == ["a", "b", "c", False, None]
    more = [{**LAMPS[0], "display_name": "走廊灯12"}]
    assert lamp_reference_review(TEXT, more)[1][0]["登记灯名与别名"] == ["走廊灯12"]


@pytest.mark.parametrize("advice,answers", [
    (ADVICE, ["direct", "a", "direct"]),
    ({**ADVICE, "action": "read"}, ["a"]),
])
def test_consistent_result_only_adds_elapsed_time(advice, answers):
    result, called = run(advice, answers)
    assert called and result == {**advice, "inference_ms": 30}


def tied():
    yield "direct"
    raise hp.TiedDecision(0)


@pytest.mark.parametrize("advice,answers", [
    (ADVICE, ["relate", "a", "direct"]),
    (ADVICE, ["other", "a", "direct"]),
    (ADVICE, ["direct", "a", "relate"]),
    (ADVICE, ["direct", "b", "direct"]),
    (ADVICE, ["direct", False, "direct"]),
    (ADVICE, ["direct", None, "direct"]),
    (ADVICE, tied()),
    (PAIR, ["one", "direct"]),
    (PAIR, ["other", "direct"]),
    (PAIR, ["many", "relate"]),
    (PAIR, ["many", "direct"]),
    ({**ADVICE, "action": "keep"}, ["direct", "b", "direct"]),
    ({**ADVICE, "action": "read"}, [None]),
])
def test_conflict_drops_the_entire_plan(advice, answers):
    result, called = run(advice, answers)
    assert called and result == {**ADVICE, "action": "clarify", "target": None, "inference_ms": 30}


@pytest.mark.parametrize("name", ["走廊灯一", "一号走廊灯", "走廊灯1", "办公室演示灯"])
def test_ambiguous_alias_abstains_without_scoring(name):
    room = {"devices": [*LAMPS, {**LAMPS[0], "label": "d", "display_name": name}]}
    result, called = run(PAIR, [], room)
    assert not called and result == {**ADVICE, "target": None, "action": "clarify"}


@pytest.mark.parametrize("changes", [{"action": "hold"}, {"action": "clarify"}, {"target": "panel"},
                                    {"action": "run_scene"}, {"action": "brighten"}])
def test_no_promotion_or_unrelated_checks(changes):
    advice = {**ADVICE, **changes}
    result, called = run(advice, [])
    assert not called and result is advice


@pytest.mark.parametrize("raw,conflict", [
    ("十一号走廊灯呢", True), ("走廊灯十一亮不亮", True), ("走廊灯12亮没亮", True),
    ("二号走廊灯的读数", True), ("走廊灯一怎么样", False), ("1号走廊灯的状态", False),
    ("昨天十一点走廊灯1开着吗", False), ("那盏灯呢", False),
    ("走廊灯1两盏", False), ("走廊灯一两盏", False), ("走廊灯两百一", True),
    ("走廊灯两", True), ("走廊灯1一", True), ("两百一号走廊灯", True),
])
def test_numeric_check_only_uses_complete_adjacent_identifiers(raw, conflict):
    assert lamp_number_conflicts(raw, LAMPS, "a") is conflict


def test_numbered_registry_and_gateway_names_can_have_different_numbers():
    lamps = [{**LAMPS[0], "label": "设备2"}, {**LAMPS[1], "label": "设备3"}]
    assert not lamp_number_conflicts("设备3的状态", lamps, "设备3")
    assert not lamp_number_conflicts("走廊灯二亮着没", lamps, "设备3")
    assert lamp_number_conflicts("设备2亮不亮", lamps, "设备3")
    assert lamp_number_conflicts("十二号设备现在开着吗", lamps, "设备2")
    ambiguous = [lamps[0], {**lamps[1], "display_name": "设备2"}]
    assert lamp_number_conflicts("设备2的状态", ambiguous, "设备2")


@pytest.mark.parametrize("raw", ["我只想打开走廊灯1跟走廊灯2两盏", "请把两盏走廊灯一起关上", "别动台灯，剩下的灯全关", "关走廊灯一和二号走廊灯"])
def test_group_vote_can_only_keep_the_existing_plan(raw):
    start = raw.find("一起")
    offsets = [(start, start + 2)] if start >= 0 else []
    tokenizer = Mock(is_fast=True, return_value={"offset_mapping": offsets})
    result, called = run(PAIR, ["many", "direct"], raw=raw, tokenizer=tokenizer)
    if start >= 0:
        tokenizer.assert_called_once_with(raw, add_special_tokens=False, return_offsets_mapping=True)
    assert called and result == {**PAIR, "inference_ms": 30}
    questions = lamp_reference_review(raw, LAMPS, group=True)
    assert questions[0][0]["登记灯组"]["全部走廊灯"] == ["走廊灯1", "走廊灯2"]
    assert run(PAIR, ["one", "direct"], raw=raw)[0]["action"] == "clarify"
    assert run(PAIR, ["many", "relate"], raw=raw)[0]["action"] == "clarify"


@pytest.mark.parametrize("raw", ["关走廊灯一", "关十一号走廊灯", "关走廊灯2", "关一号走廊灯，别动台灯"])
def test_identifiers_cannot_expand_to_a_numbered_family(raw):
    assert lamp_group_conflicts(raw, LAMPS, {"a", "b"})
    assert run(PAIR, ["many", "direct"], raw=raw)[0]["action"] == "clarify"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sibling", ["l1", "l2"])
def test_an_unnumbered_group_cannot_be_split_by_inventory_order(reverse, sibling):
    lamps = [{"label": k, "product_type": 3, "display_name": name}
             for k, name in zip(("l1", "t", "l2", "f"), ("吊灯1", "台灯", "吊灯2", "落地灯"), strict=True)]
    if reverse:
        lamps.reverse()
    original = "吊灯别动，其他灯都关了"
    wrong = {**PAIR, "members": ["t", "f", sibling]}
    result, called = run(wrong, ["many", "direct"], room={"devices": lamps}, raw=original)
    assert called and result["action"] == "clarify" and "members" not in result and not result["executed"]
    right = {**PAIR, "members": ["t", "f"]}
    assert run(right, ["many", "direct"], room={"devices": lamps}, raw=original)[0] == {
        **right, "inference_ms": 30}


@pytest.mark.parametrize("name", ["走廊灯1", "一号走廊灯", "走廊灯一"])
def test_excluding_an_identified_sibling_still_allows_the_rest(name):
    raw = f"{name}不动，其他灯打开"
    assert not lamp_group_conflicts(raw, LAMPS, {"b", "c"})
    assert lamp_group_conflicts(raw, LAMPS, {"a", "c"})


def test_one_name_cannot_be_used_to_pick_one_of_two_unnamed_siblings():
    lamps = [*LAMPS, {"label": "d", "display_name": "走廊灯3", "product_type": 3}]
    assert lamp_group_conflicts("除了走廊灯1其他都关了", lamps, {"b", "c"})
    assert not lamp_group_conflicts("除了走廊灯1其他都关了", lamps, {"b", "c", "d"})
    assert not lamp_group_conflicts("走廊灯1和走廊灯2别动，其他灯都关了", lamps, {"c", "d"})


def test_compound_word_after_arabic_suffix_does_not_extend_a_registered_id():
    for text, conflict in (("走廊灯1和走廊灯2一块儿关掉", False), ("走廊灯1和走廊灯22一块儿关掉", True),
                           ("把走廊灯2一块儿关掉", True), ("走廊灯1和走廊灯十一块儿关掉", True)):
        start = text.index("一块")
        tokenizer = Mock(is_fast=True, return_value={"offset_mapping": [(start, start + 2)]})
        assert lamp_group_conflicts(text, LAMPS, {"a", "b"}, tokenizer=tokenizer) is conflict


def test_single_named_member_or_explicit_ordinal_cannot_expand_even_with_compound_token():
    assert lamp_group_conflicts("关闭台灯", LAMPS, {"a", "c"})
    assert lamp_group_conflicts("关闭办公室演示灯", LAMPS, {"b", "c"})
    tokenizer = Mock(is_fast=True, return_value={"offset_mapping": [(3, 5)]})
    assert lamp_group_conflicts("走廊灯一号", LAMPS, {"a", "b"}, tokenizer=tokenizer)
    assert lamp_group_conflicts("一号走廊灯", LAMPS, {"a", "b"}, tokenizer=tokenizer)
    tokenizer.assert_not_called()


@pytest.mark.parametrize("raw", ["色温设备3的状态", "三号色温设备亮着吗", "色温设备十一的状态"])
def test_registry_query_exposes_all_bindings_without_selecting_the_answer(raw):
    lamps = [{**LAMPS[0], "label": "色温设备2"}, {**LAMPS[1], "label": "色温设备3"}]
    state, _, opts = lamp_reference_review(raw, lamps, read_only=True)[0]
    assert state["员工原话"] == raw
    assert state["登记灯名与别名"] == {"色温设备2": "走廊灯1（一号走廊灯、走廊灯一）", "色温设备3": "走廊灯2（二号走廊灯、走廊灯二）"}
    assert opts == {"色温设备2": "色温设备2", "色温设备3": "色温设备3", None: "没有对应的灯"}
    assert isinstance(lamp_reference_review("走廊灯一的状态", lamps, read_only=True)[0][0]["登记灯名与别名"], list)


def test_read_review_cannot_rescue_or_substitute_an_identifier():
    scorer = object.__new__(hp.Scorer)
    scorer.option_votes = Mock(return_value=(["a"], 21))
    advice = {**ADVICE, "action": "read"}
    result = scorer.review_lamp_reference("走廊灯十一现在亮吗", ROOM, advice)
    assert result["action"] == "clarify" and result["target"] is None
    questions, role = scorer.option_votes.call_args.args
    assert len(questions) == 1 and questions[0][0]["员工原话"] == "走廊灯十一现在亮吗"
    assert role == "purpose"
    scorer.option_votes.return_value = ([None], 17)
    result = scorer.review_lamp_reference("一号走廊灯状态", ROOM, advice)
    assert result["action"] == "clarify" and result["target"] is None


@pytest.mark.parametrize("enabled,prior,expected,called", [
    (False, "turn_off", "turn_off", False),
    (True, "hold", "hold", False),
    (True, "turn_off", "clarify", True),
])
def test_provider_keeps_prior_veto_and_respects_flag(monkeypatch, enabled, prior, expected, called):
    import home_power_veto
    import home_room_request_purpose

    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, review_lamp_reference=enabled)
    scorer.power_veto = object()
    scorer.option_votes = Mock(return_value=(["relate", "a", "relate"], 19))
    selection = Mock(return_value={"target": "a", "action": "turn_off", "inference_ms": 11})
    monkeypatch.setattr(home_room_request_purpose, "select_purpose_action", selection)
    monkeypatch.setattr(home_power_veto, "review_power", lambda plan, *_: {**plan, "action": prior})
    result = scorer.observed_room(TEXT, {**ROOM, "observed_at": ADVICE["observed_at"],
                                         "completed_power_changes": [], "latest_change": None})
    assert selection.call_args.args[0] == TEXT
    assert result["action"] == expected and result["executed"] is False
    assert result["inference_ms"] == (30 if called else 11)
    assert scorer.option_votes.called == called
