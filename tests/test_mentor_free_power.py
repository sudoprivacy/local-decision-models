"""Scope-only trials use actual user wording, never a reference action from the UI."""

import json
from dataclasses import replace

import pytest

from ldm.mentor.nine_wire import LAMPS, MODEL
from ldm.mentor.power_review import power_check
from ldm.mentor.power_trial import FreeInput, PowerScope, PowerTrial, Snapshot
from ldm.mentor.session import worker

PERMIT = PowerScope(frozenset({("筒灯", True), ("射灯", False)}))
OFF = Snapshot("room", "a", 99, ((False, 70, 3500),) * 4, "digest", True)


class Probe:
    def __init__(self, text, target="筒灯", action="turn_on", decision=None):
        self.text = text
        self.target = target
        self.action = action
        self.vote = decision or {"target": target, "power": action == "turn_on"}
        self.reviews = 0

    def __call__(self, kind, text):
        assert kind == "nine" and text == self.text
        return dict(
            result={"action": self.action, "target": LAMPS[self.target]},
            model=MODEL,
            executed=False,
            elapsed_ms=5,
        )

    def review_power(self, raw):
        assert raw == self.text
        self.reviews += 1
        return self.vote


def offer(probe, *, scope=PERMIT, first=OFF, second=None):
    trial = PowerTrial(FreeInput(probe.text, scope))
    frames = iter((first, second or replace(first, read_id="b", observed=99.5)))
    return trial.prepare(read=lambda: next(frames), probe_for_frame=lambda _: probe, clock=lambda: 100)


@pytest.mark.parametrize("text", ["请开筒灯吧", "麻烦点亮筒灯", " 让筒灯亮一下吧。 "])
def test_open_vocabulary_bound_to_plan_and_second_read(text):
    probe = Probe(text)
    result = offer(probe)
    assert result.independently_reviewed and probe.reviews == 1
    assert (result.command, result.restore) == ("打开筒灯", "关闭筒灯")
    assert result.power and not result.teacher and not result.preserve


def test_target_is_not_filled_in_from_the_first_granted_device():
    frame = replace(OFF, lamps=OFF.lamps[:3] + ((True, 40, 4200),))
    result = offer(Probe("关射灯吧", "射灯", "turn_off"), first=frame)
    assert (result.target, result.command, result.restore, result.power) == (
        "射灯",
        "关闭射灯",
        "打开射灯",
        False,
    )


def test_preservation_is_explicit_and_reviewer_gets_the_original():
    class Pair(Probe):
        def paired(self, text, review):
            assert text == self.text
            other, lamp = review["targets"]
            return self("nine", text), json.dumps(
                dict(
                    request_id=review["request_id"],
                    steps=[dict(action="on", value=None, target=lamp)],
                    preserve=[other],
                )
            )

    goal = offer(Pair("保持射灯不变，开一下筒灯", "筒灯", "clarify", {"power": True, "target": "筒灯"}))
    assert goal.teacher and goal.independently_reviewed
    assert goal.preserve == {"射灯"} and goal.command == "打开筒灯"


@pytest.mark.parametrize(
    "vote",
    [
        None,
        False,
        {"power": 1, "target": "筒灯"},
        {"power": False, "target": "筒灯"},
        {"power": True, "target": "灯带1"},
        {"power": True, "target": "筒灯", "extra": 1},
    ],
)
def test_cannot_turn_a_partial_plan_into_an_immediate_command(vote):
    probe = Probe("请打开筒灯再关掉")
    probe.vote = vote
    with pytest.raises(ValueError, match="independent_disagreement"):
        offer(probe)


def test_no_scope_expansion_or_changed_frame():
    forbidden = Probe("打开灯带2", "灯带2")
    with pytest.raises(ValueError, match="outside_scope"):
        offer(forbidden)
    assert forbidden.reviews == 0
    with pytest.raises(ValueError, match="room_changed"):
        offer(Probe("打开筒灯"), second=replace(OFF, read_id="b", observed=99.5, other_state="changed"))
    with pytest.raises(ValueError, match="already_at_goal"):
        offer(Probe("关射灯", "射灯", "turn_off"))


@pytest.mark.parametrize(
    "scope", [set(), frozenset(), frozenset({("筒灯", 1)}), frozenset({("门锁", False)})]
)
def test_power_window_comes_only_from_a_bounded_site_scope(scope):
    with pytest.raises(ValueError):
        PowerScope(scope)


def test_judge_sees_full_catalog_and_raw_text_only():
    def answer(system, data, schema, limit):
        assert json.loads(data) == {"登记灯具": list(LAMPS), "原话": "帮我开筒灯"}
        assert schema["additionalProperties"] is False
        assert len(schema["properties"]["决定"]["enum"]) == 2 * len(LAMPS) + 1
        return '{"涉及设备":["筒灯"],"请求类型":"立即单灯开关","决定":"立即开启筒灯"}'

    assert power_check("帮我开筒灯", LAMPS, answer) == {"target": "筒灯", "power": True}
    assert 'methods["power_check"]' not in worker()
    assert 'methods["power_check"]' in worker(observed=True)


@pytest.mark.parametrize(
    "raw",
    [
        '{"涉及设备":["筒灯"],"请求类型":"多项操作","决定":"立即开启筒灯"}',
        '{"涉及设备":["筒灯"],"请求类型":"有条件或定时","决定":"立即开启筒灯"}',
        '{"涉及设备":["筒灯"],"请求类型":"立即单灯开关","决定":"不执行"}',
    ],
)
def test_reviewer_cannot_upgrade_non_immediate_requests(raw):
    assert power_check("开筒灯再关", LAMPS, lambda *_: raw) is None


@pytest.mark.parametrize(
    "bad",
    [
        "null",
        "{}",
        '[["请求类型","立即单灯开关"],["决定","立即开启筒灯"]]',
        '{"决定":"立即开启筒灯","决定":"立即开启筒灯"}',
        '{"涉及设备":["筒灯"],"请求类型":"立即单灯开关","决定":"立即开启门锁"}',
        '{"涉及设备":["筒灯"],"请求类型":"立即单灯开关","请求类型":"立即单灯开关","决定":"立即开启筒灯"}',
        '{"涉及设备":"筒灯","请求类型":"立即单灯开关","决定":"立即开启筒灯"}',
    ],
)
def test_bad_local_vote_does_not_produce_a_goal(bad):
    with pytest.raises(ValueError):
        power_check("开筒灯", LAMPS, lambda *_: bad)


@pytest.mark.parametrize(
    "utterance,names",
    [
        ("开筒灯和吊灯", ["筒灯", "吊灯"]),
        ("射灯不变，开筒灯", ["筒灯"]),
        ("关掉射灯", ["射灯"]),
        ("打开筒灯", ["筒灯", "筒灯"]),
        ("打开筒灯", []),
    ],
)
def test_unknown_extra_missing_or_repeated_device_blocks_the_step(utterance, names):
    answer = json.dumps({"涉及设备": names, "请求类型": "立即单灯开关", "决定": "立即开启筒灯"})
    assert power_check(utterance, LAMPS, lambda *_: answer) is None
