"""Offline member review must never infer an action from punctuation."""

import home_base_member_review as study
import pytest

ROOM = {"灯带1": False, "筒灯": True, "射灯": False, "灯带2": True}
AB = ("灯带1", "筒灯")
RAW = "  甲灯带1 ， 乙筒灯！"
PARTS = dict(zip(AB, ("  甲灯带1 ", " 乙筒灯！"), strict=True))


def reader(actions, *, text=RAW, patch=None):
    calls = []

    def ask(n, before, raw):
        assert before is ROOM[n]
        if raw != text:
            assert raw == PARTS[n]
        calls.append((n, raw))
        i = (0 if raw == text else 2) + AB.index(n)
        response = dict(
            model="home-decision-9b",
            mode="advice",
            executed=False,
            inference_ms=51,
            lamp_name=n,
            power_before=before,
            model_action=actions[i],
        )
        return response if patch is None else response | patch(i)

    return ask, calls


@pytest.mark.parametrize(
    "raw",
    [
        "灯带1和筒灯",
        "灯带1，灯带1",
        "筒灯，灯带1灯带1",
        "灯带1，筒灯，射灯",
        "灯带1,射灯筒灯",
        "灯带1，\n筒灯",
        "灯带1；筒灯",
        "灯带1。别动，筒灯",
        "甲，筒灯",
        "灯带1，筒灯？",
        "灯带1，筒灯。下一句",
        "灯带1，筒灯!!",
        "灯带1，筒灯" + (" " * 520),
        1,
    ],
)
def test_require_exactly_one_distinct_mention_per_side(raw):
    assert not study.excerpts(raw, ROOM)


def test_ambiguous_registered_names_do_not_get_guessed():
    assert study.excerpts(RAW, ROOM) == PARTS
    assert study.excerpts(RAW.replace("，", ","), ROOM) == PARTS
    assert not study.excerpts(RAW, (*ROOM, "灯带"))
    assert not study.excerpts("哈哈，筒灯", ("哈哈", "哈", "筒灯"))
    assert not study.excerpts(RAW, (*ROOM, " ， "))
    assert not study.excerpts(RAW, (*ROOM, "筒灯"))
    assert not study.excerpts(RAW, (*ROOM, ""))


@pytest.mark.parametrize("order", [AB, AB[::-1]])
def test_pair_order_and_unused_targets_supply_no_answer(order):
    ask, calls = reader(["unsupported", "turn_off", "turn_on", "turn_off"])
    result = study.compare(RAW, dict(reversed(list(ROOM.items()))), order, ask)
    assert result.source == "both_quotes"
    assert calls == [(n, RAW) for n in order] + [(n, PARTS[n]) for n in order]
    for name in order:
        assert result.opinion(name) == result.quotes[name] and result.opinion(name) is not result.quotes[name]
    assert result.whole[AB[0]]["model_action"] == "unsupported"


@pytest.mark.parametrize("v", ["turn_on", "turn_off", "keep"])
def test_no_fishing_for_a_better_answer_after_concrete_votes(v):
    ask, calls = reader([v, "turn_on"])
    result = study.compare(RAW, ROOM, AB, ask)
    assert result.source == "whole"
    assert result.opinion(AB[0])["model_action"] == v
    assert len(calls) == 2


@pytest.mark.parametrize(
    "actions,reason",
    [
        (["clarify", "unsupported"], "clarify"),
        (["unsupported", "clarify"], "clarify"),
        (["turn_off", "unsupported", "turn_on", "turn_off"], "conflict"),
        (["unsupported", "keep", "turn_on", "turn_off"], "conflict"),
        (["keep", "unsupported", "turn_on", "turn_off"], "conflict"),
        (["unsupported", "unsupported", "unsupported", "turn_off"], "incomplete"),
        (["unsupported", "turn_on", "turn_on", "clarify"], "incomplete"),
    ],
)
def test_cannot_overrule_a_conflict_clarification_or_missing_evidence(actions, reason):
    ask, _ = reader(actions)
    result = study.compare(RAW, ROOM, AB, ask)
    assert result.source == reason
    for n in AB:
        with pytest.raises(ValueError, match="unresolved"):
            result.opinion(n)


def test_excerpts_never_nominate_the_pair():
    text = "灯带1，射灯"
    ask, calls = reader(["unsupported", "keep"], text=text)
    assert study.compare(text, ROOM, AB, ask).source == "ambiguous"
    assert len(calls) == 2


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize(
    "bad",
    [
        dict(model="dev"),
        dict(lamp_name="other"),
        dict(mode="write"),
        dict(executed=0),
        dict(inference_ms=True),
        dict(inference_ms=-1),
        dict(inference_ms=15001),
        dict(power_before=1),
        dict(model_action="go"),
        dict(other="extra"),
    ],
)
def test_reject_malformed_whole_and_excerpt_recordings(position, bad):
    ask, _ = reader(
        ["unsupported", "turn_off", "turn_on", "turn_off"], patch=lambda i: bad if i == position else {}
    )
    with pytest.raises(ValueError, match="invalid_member_recording"):
        study.compare(RAW, ROOM, AB, ask)


@pytest.mark.parametrize("members", [AB[:1], AB + AB[:1], ("bad", "筒灯"), ("筒灯", "筒灯")])
def test_context_must_be_independently_known(members):
    ask, calls = reader([])
    with pytest.raises(ValueError, match="context"):
        study.compare(RAW, ROOM, members, ask)
    assert not calls
