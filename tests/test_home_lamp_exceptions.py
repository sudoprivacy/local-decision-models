"""Independent exception review may narrow a group but cannot add devices to it."""

from functools import partial
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_room_selection import exception_questions, lamp_relation_vote, review_exception_reference, select_power_group

NAMES = ["轨道灯1", "镜前灯", "轨道灯2", "夜灯"]
ONE = ("镜前灯",)
PAIR = tuple(sorted((*ONE, "夜灯")))
OTHER = tuple(sorted((NAMES[0], NAMES[2])))


def test_choices_depend_on_catalog_not_utterance():
    raw = " 保留的是什么？ "
    a = exception_questions(raw, NAMES)
    b = exception_questions("房间外的灯请保持", NAMES)
    assert [row[2] for row in a] == [row[2] for row in b]
    assert len(a[1][2]) == 7 and set(a[1][2]) >= {PAIR, OTHER, ()}
    assert all(row[0] == {"员工原话": raw, "已登记灯具": NAMES} for row in a)
    with pytest.raises(ValueError):
        exception_questions(raw, list("一二三四五六七"))


@pytest.mark.parametrize("original,vote,check,want,ms", [
    (ONE, ["one"], None, ONE, 12),
    (ONE, ["two", ()], None, (), 12),
    (ONE, ["two", OTHER], None, (), 12),
    (ONE, ["two", ("镜前灯", "未知")], None, (), 12),
    (ONE, ["two", PAIR], OTHER, (), 19),
    (ONE, ["two", PAIR], (), (), 19),
    (ONE, ["two", PAIR], PAIR, PAIR, 19),
    (PAIR, ["two", PAIR], None, PAIR, 12),
    (PAIR, ["one"], None, (), 12),
    (PAIR, ["other"], None, (), 12),
    ((), [], None, (), 0),
])
def test_never_discard_an_original_exception(original, vote, check, want, ms):
    member = Mock(return_value=(iter(vote), 12))
    purpose = Mock(return_value=(iter([check]), 7))
    assert review_exception_reference("原话", NAMES, original, member_votes=member,
                                      purpose_votes=purpose) == (want, ms)
    assert member.call_count == int(ms > 0)
    assert purpose.call_count == int(ms > 12)


@pytest.mark.parametrize("order", [NAMES, NAMES[::-1]])
@pytest.mark.parametrize("operation", ["turn_on", "turn_off"])
@pytest.mark.parametrize("verdict", ["exact", "different"])
def test_repaired_reference_goes_through_final_exact_review(order, operation, verdict):
    source = "完整原话"
    room = {"devices": [{"label": "设备" + s, "product_type": 3, "display_name": s} for s in order]}

    def members(raw, names, *, direction):
        verify = partial(review_exception_reference, member_votes=lambda _: (iter(["two", PAIR]), 12),
                         purpose_votes=lambda _: (iter([PAIR]), 7))
        return lamp_relation_vote(raw, names, lambda _: (iter(["except", ONE]), 5),
                                  lambda *_: (direction(), 0), review_exceptions=verify)

    def final(state, _, options):
        assert set(options) == {"exact", "different"}
        assert state["员工原话"] == source
        assert set(state["将被操作的全部设备"]) == set(OTHER)
        assert set(state["其余会保持原状的灯"]) == set(PAIR)
        return verdict, 17

    plan = select_power_group(source, room, final, member_batch=members, use_member_direction=True,
                              direction_pair=lambda *_: (iter(["lamp", operation]), 9))
    assert plan["inference_ms"] == 50
    if verdict == "exact":
        assert plan["action"] == operation and set(plan["members"]) == {"设备" + n for n in OTHER}
    else:
        assert plan["action"] == "clarify" and "members" not in plan


def test_callback_cannot_replace_one_exception_with_another():
    result = lamp_relation_vote("原话", NAMES, lambda _: (iter(["except", ONE]), 5),
                                Mock(side_effect=AssertionError("no direction needed")),
                                review_exceptions=lambda *_: (OTHER, 9))
    assert result == (["unclear"] * 4, 14)


@pytest.mark.parametrize("group_first", [True, False])
@pytest.mark.parametrize("agree", [True, False])
def test_scorer_checks_exceptions_after_either_group_or_single_route(monkeypatch, group_first, agree):
    from types import SimpleNamespace
    import home_decision_provider as provider
    import home_power_veto
    import home_room_request_purpose

    scorer = object.__new__(provider.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, relation_members=True, member_adapter="member",
                                  purpose_adapter="purpose", review_named_family=True)
    scorer.power_veto, scorer.utterance_readouts = object(), (object(), object())
    scorer.choose = Mock(return_value=("turn_on", 2))
    scorer.option_votes = Mock(side_effect=[
        (iter(["except", ONE]), 3),
        (iter(["two", PAIR]), 5),
        (iter([PAIR if agree else OTHER]), 7),
    ])
    monkeypatch.setattr(home_power_veto, "review_power", lambda advice, *_: advice)

    def route(text, *_, member_batch, **kwargs):
        options = {"direction": lambda: "turn_on"} if group_first else {}
        roles, cost = member_batch(text, NAMES, **options)
        if agree:
            assert roles == ["turn_on", "preserve", "turn_on", "preserve"]
        else:
            assert roles == ["unclear"] * 4
        return {"action": "clarify", "target": None, "inference_ms": cost}

    monkeypatch.setattr(home_room_request_purpose, "select_purpose_action", route)
    result = scorer.observed_room("完整原话", {"observed_at": "2026-12-16T08:00:00Z", "devices": [],
                                             "completed_power_changes": [], "latest_change": None})
    assert [c.args[1] for c in scorer.option_votes.call_args_list] == ["member", "member", "purpose"]
    assert result["executed"] is False
