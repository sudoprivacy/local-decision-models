"""Opt-in scene nomination and purpose stay advisory and keep the employee's original text."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp

SCENES = [
    {"id": "late", "name": "晚间闭馆", "description": "闭馆之后关闭灯光"},
    {"id": "open", "name": "早上开门", "description": "营业前打开灯光"},
]
CAT = {"revision": "3" * 64, "scenes": SCENES}
RAW = "  咱们晚间闭馆吧  "


def parse(raw=RAW, catalog=CAT, prefix=hp.SCENE_TURN_PREFIX):
    return hp.read_observation([
        {"role": "system", "content": prefix + json.dumps(catalog)},
        {"role": "user", "content": raw},
    ])


def test_new_selection_is_versioned_without_changing_old_frame():
    assert parse() == {"scene_turn": CAT}
    assert parse(prefix=hp.SCENE_CATALOG_PREFIX) == CAT


@pytest.mark.parametrize("bad", [
    {**CAT, "approval": True}, {**CAT, "revision": "other"}, {**CAT, "scenes": SCENES * 2},
    {**CAT, "scenes": [{**SCENES[0], "members": []}]},
])
def test_invalid_scene_observation_rejected(bad):
    with pytest.raises(ValueError):
        parse(catalog=bad)


def evaluate(raw=RAW, *, received=True, first="late", subject="scene", identities=(0, 0, 0),
             initial="operate", follow=("operate", "now", "self", "now"), suffix=("same", "end", "base"),
             resolve=("me", "now", "run"), tie_at=0, veto=False):
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture", purpose_adapter="fixture")
    calls = []

    def vote(specs, role):
        assert all(raw in state.values() for state, _, _ in specs)
        calls.append((role, len(specs)))
        choices = specs[0][2]
        if role == "scene_intent":
            values = [received]
        elif role == "purpose":
            if len(specs) == 1:
                values = [initial]
            elif len(specs) == 4:
                values = follow
            else:
                values = suffix if "same" in choices else resolve
        elif "late" in choices:
            values = [first]
        elif "devices" in choices:
            values = [subject]
        else:
            before = list(identities) if -1 in choices else []
            values = before + ["relate" if veto else "direct", "晚间闭馆", "run", "plain"][:len(specs) - len(before)]
        assert all(answer in options for answer, (_, _, options) in zip(values, specs, strict=True))

        def stream():
            if len(calls) == tie_at:
                raise hp.TiedDecision(0)
            yield from values

        return stream(), 3

    scorer.option_votes = vote
    scorer.request_purpose = lambda _: {"purpose": "operate", "inference_ms": 0}
    out = scorer.scene_turn(raw, parse(raw)["scene_turn"])
    assert out["mode"] == "advice" and not out["executed"] and out["revision"] == CAT["revision"]
    assert out["inference_ms"] == 3 * len(calls)
    return (out["action"], out["scene_id"], out["purpose"]), calls


def test_no_renomination_after_veto_or_device_delegation():
    assert evaluate(received=False) == (("delegate", None, None), [("scene_intent", 1)])
    assert evaluate(first=None, subject="devices")[0] == ("delegate", None, None)
    result, calls = evaluate(veto=True)
    assert result == ("clarify_scene", None, None)
    assert calls == [("scene_intent", 1), ("default", 1), ("default", 4)]
    assert evaluate(raw="晚间闭馆")[0] == ("run_scene", "late", "title")


def test_one_name_missing_preserves_original_purpose_separately():
    result, calls = evaluate(first=None)
    assert result == ("run_scene", "late", "operate")
    assert calls == [("scene_intent", 1), ("default", 1), ("default", 1), ("default", 7),
                     ("purpose", 1), ("purpose", 4), ("purpose", 3)]


@pytest.mark.parametrize("kwargs", [
    {"identities": (0, -1, 0)}, {"identities": (1, 1, 1)}, {"identities": (0, 0, -1)},
    {"veto": True}, {"raw": "先开晚间闭馆再运行早上开门"}, {"raw": "没有这个名字"},
    {"raw": "晚间闭馆和晚间闭馆"}, {"subject": "unclear"}, {"suffix": ("same", "end", "derived")},
    {"follow": ("operate", "wait", "self", "now")}, {"follow": ("operate", "now", "relay", "now")},
    {"follow": ("operate", "now", "self", "later")}, {"initial": "undo_latest"},
    {"initial": "rule", "resolve": ("me", "future", "rule")}, {"initial": "hold", "resolve": ("me", "now", "run"),
                                                              "follow": ("hold", "now", "self", "now")},
    *[{"tie_at": n} for n in range(1, 8)],
])
def test_ambiguous_or_non_executing_turns_cannot_recover_an_action(kwargs):
    assert evaluate(first=None, **kwargs)[0] == ("clarify_scene", None, None)


@pytest.mark.parametrize("kind", ["help", "read", "text"])
def test_passive_turn_retains_its_purpose(kind):
    result, calls = evaluate(initial=kind)
    assert result == ("run_scene", "late", kind)
    assert calls[-1] == ("purpose", 1)


def test_future_time_keeps_a_separate_purpose():
    assert evaluate(initial="rule", follow=("rule", "wait", "self", "later"))[0] == ("run_scene", "late", "rule")


@pytest.mark.parametrize("prior,delivery,expected", [
    (True, ["me", "future", "rule"], "rule"),
    (True, ["empty", "future", "run"], "rule"),
    (True, ["empty", "future", "other"], "rule"),
    (True, ["person", "future", "rule"], None),
    (True, ["me", "now", "run"], None),
    (True, ["me", "none", "run"], None),
    (False, ["me", "future", "rule"], None),
    (True, ["me", "future"], None),
    (True, ["unknown", "future", "rule"], None),
    (True, None, None),
])
def test_deferred_vote_can_only_reach_booking_after_the_old_speaker_review(prior, delivery, expected):
    raw = "明天晚上八点执行晚间闭馆"
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture", purpose_adapter="fixture")
    calls = []

    def vote(specs, role):
        calls.append((role, len(specs)))
        assert all(raw in state.values() for state, _, _ in specs)
        if role == "scene_intent":
            values = [True]
        elif role == "default":
            values = ["late"] if len(specs) == 1 else ["other", "晚间闭馆", "run"]
        elif len(specs) == 2:
            values = ["rule", "other" if prior else "relate"]
        else:
            assert len(specs) == 3
            values = delivery

        def stream():
            if values is None:
                raise hp.TiedDecision(0)
            yield from values

        return stream(), 2

    scorer.option_votes = vote
    scorer.request_purpose = lambda _: {"purpose": "rule", "inference_ms": 5}
    out = scorer.scene_turn(raw, parse(raw)["scene_turn"])
    assert out["purpose"] == expected and out["executed"] is False
    assert out["action"] == ("run_scene" if expected else "clarify_scene")
    assert out["inference_ms"] == 2 * len(calls) + 5
    assert (("purpose", 3) in calls) is prior


def test_turn_routing_keeps_released_member_prompts_and_raw_input():
    from home_registered_scene import scene_step_options, validate_scene_steps

    frame = {"revision": CAT["revision"], "scene": SCENES[0], "observed_at": "2026-12-17T00:00:00Z",
             "steps": [
                 dict(label="灯", property="power", channel=None, before=True, goal=False),
                 dict(label="窗帘", property="position_percent", channel=None, before=50, goal=0),
                 dict(label="开关", property="channel_power", channel=2, before=True, goal=False),
             ]}
    validate_scene_steps(frame)
    specs = scene_step_options(RAW, frame)
    for (state, question, choices), step, expected in zip(specs, frame["steps"], [
        {"turn_on": "开灯", "turn_off": "关灯"}, {"position": "移动至0%"},
        {"close_contact": "闭合", "open_contact": "断开"},
    ], strict=True):
        assert state["用户原话"] == RAW
        assert state["本步骤设备"] == step["label"]
        assert state["登记目标值"] == step["goal"]
        assert question == "用户明确要求现在运行整套场景时才选目标动作；有例外或非执行请求则澄清。本步怎么做？"
        assert list(choices.items()) == list(dict(expected, keep="保持", clarify="原话不支持，澄清").items())
