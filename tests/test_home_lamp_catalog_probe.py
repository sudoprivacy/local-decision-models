import sys
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_lamp_catalog_probe import contrasts, delegated_and_direct, families, questions
from home_room_selection import lamp_relation_vote, review_whole_scope, select_power_group, verify_family


def test_catalog_options_are_prompt_independent_and_have_the_same_domain():
    names = ["甲灯-1", "乙灯2", "甲灯-2", "乙灯1"]
    assert families(names) == {"甲灯": ("甲灯-1", "甲灯-2"), "乙灯": ("乙灯1", "乙灯2")}
    raw = "把不存在的灯也放到范围内"
    left, right = questions(raw, names)
    assert set(left[2]) == set(right[2]) == {(), tuple(sorted(names)), *families(names).values()}
    assert list(left[2])[0] == list(right[2])[-1] == tuple(sorted(names))
    assert left[0]["员工原话"] == right[0]["员工原话"] == raw
    assert [s[2] for s in questions("打开所有灯", names)] == [left[2], right[2]]


@pytest.mark.parametrize("names", [[], ["同名", "同名"], ["", "灯甲"], [None]])
def test_ambiguous_catalog_is_rejected(names):
    with pytest.raises(ValueError):
        questions("开灯", names)


def test_no_family_contrast_and_excess_options():
    for names in (["灯甲", "灯乙"], ["壁灯1", "壁灯2"], [f"灯{n}组{i}" for n in range(15) for i in (1, 2)]):
        assert not questions("全开", names)


def test_holdout_includes_both_orders_and_all_scope_labels():
    records = list(contrasts())
    assert len(records) == 144
    # Five utterances are shared by all three rooms. The other 19 per room use its names.
    assert len({text for _, text, _ in records}) == 5 + 19 * 3
    for names, text, expected in records:
        assert (names[::-1], text, expected) in records
        assert expected in ("family", "room", "other")
        assert len(questions(text, names)) == 2


NAMES = ["吊灯1", "桌灯", "吊灯2", "壁灯"]
FAMILY = ("吊灯1", "吊灯2")
ALL = tuple(sorted(NAMES))


@pytest.mark.parametrize("ref,agree,first,second,expected,cost", [
    (FAMILY, True, FAMILY, FAMILY, FAMILY, 13),
    (FAMILY, False, FAMILY, FAMILY, (), 0),
    (FAMILY, True, FAMILY, ALL, (), 13),
    (FAMILY, True, ALL, ALL, (), 13),
    (FAMILY, True, (), FAMILY, (), 13),
    (("吊灯1", "桌灯"), True, FAMILY, FAMILY, None, 0),
    (("桌灯",), True, FAMILY, FAMILY, None, 0),
])
def test_only_an_independent_same_class_vote_can_narrow_all(ref, agree, first, second, expected, cost):
    raw = "  请把所有吊灯都关一下。  "
    consensus = Mock(return_value=agree)
    paired = Mock(return_value=(iter([first, second]), 13))
    assert verify_family(raw, NAMES, ref, "turn_off", consensus, paired) == (expected, cost)
    if cost:
        paired.assert_called_once_with(*questions(raw, NAMES))
    else:
        paired.assert_not_called()
    if ref == FAMILY:
        consensus.assert_called_once_with("turn_off")
    else:
        consensus.assert_not_called()


@pytest.mark.parametrize("direction", ["turn_on", "turn_off"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("final", ["different", "exact"])
def test_reconciled_family_requires_unchanged_scope_review_and_direction(direction, reverse, final):
    raw = "用户原话未经改写"
    names = NAMES[::-1] if reverse else NAMES
    room = {"devices": [{"label": name + "标签", "product_type": 3, "display_name": name} for name in names]}
    def members(text, catalog, *, direction):
        review = partial(verify_family, agree=lambda _: True, paired=lambda *_: (iter([FAMILY, FAMILY]), 13))
        return lamp_relation_vote(text, catalog, lambda _: (iter(["all", FAMILY]), 5),
                                  lambda *_: (direction(), 0), review_family=review)

    def check(state, _, options):
        assert state["员工原话"] == raw and set(options) == {"exact", "different"}
        assert set(state["将被操作的全部设备"]) == set(FAMILY)
        assert set(state["其余会保持原状的灯"]) == set(NAMES) - set(FAMILY)
        return final, 7

    plan = select_power_group(raw, room, check, member_batch=members, use_member_direction=True,
                              direction_pair=lambda *_: (iter(["lamp", direction]), 11))
    assert plan["inference_ms"] == 36
    if final == "different":
        assert plan["action"] == "clarify" and "members" not in plan
    else:
        assert plan["action"] == direction and plan["target"] == "group"
        assert set(plan["members"]) == {n + "标签" for n in FAMILY}


@pytest.mark.parametrize("relation,ref", [("none", FAMILY), ("only", FAMILY), ("except", FAMILY)])
def test_no_conflict_does_not_consume_an_extra_review(relation, ref):
    def baseline(_):
        return iter([relation, ref]), 3

    review = Mock(side_effect=AssertionError("not a class ambiguity"))

    def choose(*_):
        return "turn_off", 4

    expected = lamp_relation_vote("原话", NAMES, baseline, choose)
    result = lamp_relation_vote("原话", NAMES, baseline, choose, review_family=review)
    assert result == expected
    review.assert_not_called()


def test_delegation_holdout_has_matched_targets_and_directions():
    from collections import Counter

    rows = list(delegated_and_direct())
    assert len(rows) == len({text for _, text in rows}) == 96
    assert Counter(tag for tag, _ in rows) == {"no": 64, "strip_on": 8, "strip_off": 8, "all_on": 8, "all_off": 8}
    for block in range(0, len(rows), 24):
        assert len({tag for tag, _ in rows[block:block + 8]}) == 1
        assert all(tag == "no" for tag, _ in rows[block + 8:block + 24])


@pytest.mark.parametrize("answers,reference,expected,ms", [
    (["yes", "yes", "yes", "family"], FAMILY, FAMILY, 23),
    (["yes", "yes", "yes", "room"], (), None, 10),
    (["yes", "yes", "yes", "family"], (), (), 10),
    (["yes", "yes", "yes", "family"], ("吊灯1",), (), 10),
    (["yes", "yes", "yes", "room"], FAMILY, (), 10),
    (["yes", "yes", "yes", "unknown"], (), (), 10),
    (["no", "yes", "yes", "family"], FAMILY, (), 10),
    (["yes", "no", "yes", "family"], FAMILY, (), 10),
    (["yes", "yes", "relay", "room"], (), (), 10),
])
def test_review_constrains_scope_and_direct_intent(answers, reference, expected, ms):
    raw = "  任意原话  "

    def purpose(specs):
        assert len(specs) == 4 and all(q[0] == {"员工原话": raw} for q in specs)
        assert specs[-1][2]["family"] == "吊灯"
        return iter(answers), 10

    paired = Mock(return_value=(iter([FAMILY, FAMILY]), 13))
    actual = review_whole_scope(raw, NAMES, reference, "turn_on", intent_votes=purpose,
                                agree=lambda _: True, paired=paired)
    assert actual == (expected, ms)
    assert paired.call_count == int(ms == 23)


def test_all_without_reference_cannot_ignore_a_class_conflict():
    called = Mock(return_value=((), 10))
    result = lamp_relation_vote("原话", NAMES, lambda _: (iter(["all", ()]), 5), lambda *_: ("turn_on", 4),
                                review_family=called)
    assert result == (["unclear"] * 4, 19)
    called.assert_called_once_with("原话", NAMES, (), "turn_on")


def test_no_named_subset_does_not_run_the_actor_head():
    unexpected = Mock(side_effect=AssertionError("no registered family to review"))
    assert review_whole_scope("打开所有灯", ["窗边灯", "阅读灯"], (), "turn_on",
                              intent_votes=unexpected, agree=unexpected, paired=unexpected) == (None, 0)
    unexpected.assert_not_called()


def test_deferred_reference_never_triggers_the_new_check():
    unexpected = Mock(side_effect=AssertionError("no reference computed"))
    chosen, elapsed = lamp_relation_vote(
        "原话", NAMES, lambda questions: (iter(["all"]), 5), lambda *_: ("turn_off", 4),
        defer_reference=True, review_family=unexpected,
    )
    assert chosen == ["turn_off"] * 4
    assert elapsed == 9
    unexpected.assert_not_called()


def test_family_actor_vote_cannot_create_a_new_reference():
    wrong = Mock(return_value=(("桌灯", "壁灯"), 10))
    chosen, elapsed = lamp_relation_vote(
        "原话", NAMES, lambda _: (iter(["all", FAMILY]), 5), lambda *_: ("turn_on", 4),
        review_family=wrong,
    )
    assert chosen == ["unclear"] * 4
    assert elapsed == 19
