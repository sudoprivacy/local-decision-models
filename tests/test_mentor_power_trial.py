import json
from dataclasses import replace

import pytest

from ldm.mentor.nine_wire import LAMPS, MODEL
from ldm.mentor.power_trial import PowerTrial, ReviewedGoal, Snapshot

GOAL = ReviewedGoal("打开筒灯，射灯保持不变", "筒灯", frozenset({"射灯"}), True)
BEFORE = Snapshot("a1", "r1", 100.0, ((False, 70, 3500),) * 4, "m1", True)
AFTER = replace(BEFORE, read_id="r2", observed=101.0)


class Probe:
    def __init__(self, action="clarify", target=None, altered=False):
        self.action, self.target, self.altered = action, target, altered

    def __call__(self, kind, raw):
        assert kind == "nine"
        return dict(
            result=dict(action=self.action, target=self.target),
            model=MODEL,
            executed=False,
            elapsed_ms=2,
        )

    def paired(self, raw, payload):
        assert raw == GOAL.utterance
        a, b = payload["targets"]
        if self.altered:
            a, b = b, a
        return self("nine", raw), json.dumps(
            dict(
                request_id=payload["request_id"],
                steps=[dict(action="on", target=a, value=None)],
                preserve=[b],
            )
        )


def prepare(*, before=BEFORE, after=AFTER, probe=None, trial=None):
    frames = iter([before, after])

    def make_probe(frame):
        assert frame is before
        return probe or Probe()

    return (trial or PowerTrial(GOAL)).prepare(
        read=lambda: next(frames), probe_for_frame=make_probe, clock=lambda: 102
    )


def test_complete_reviewed_handoff_only_once():
    trial = PowerTrial(GOAL)
    offer = prepare(trial=trial)
    assert (offer.command, offer.restore, offer.teacher) == ("打开筒灯", "关闭筒灯", True)
    with pytest.raises(ValueError, match="consumed"):
        prepare(trial=trial)


def test_invitation_closing_while_models_run_stops_the_handoff():
    checks = iter([True, False])

    def check():
        if not next(checks):
            raise ValueError("expired")

    trial = PowerTrial(GOAL, check_invitation=check)
    with pytest.raises(ValueError, match="expired"):
        prepare(trial=trial)
    with pytest.raises(ValueError, match="consumed"):
        prepare(trial=trial)


def test_single_lamp_without_teacher():
    goal = ReviewedGoal("关闭筒灯", "筒灯", frozenset(), False)
    lamps = ((True, 70, 3500),) * 4
    offer = prepare(
        before=replace(BEFORE, lamps=lamps),
        after=replace(AFTER, lamps=lamps),
        trial=PowerTrial(goal),
        probe=Probe("turn_off", LAMPS["筒灯"]),
    )
    assert (offer.command, offer.restore, offer.teacher) == ("关闭筒灯", "打开筒灯", False)


@pytest.mark.parametrize(
    "probe",
    [
        Probe("hold"),
        Probe("turn_on", LAMPS["射灯"]),
        Probe("turn_off", LAMPS["筒灯"]),
        Probe("future_rule"),
        Probe("help_request"),
        Probe("text_request"),
        Probe(altered=True),
    ],
)
def test_cannot_overrule_disagreement_or_change_target(probe):
    with pytest.raises(ValueError):
        prepare(probe=probe)


@pytest.mark.parametrize(
    "changes",
    [
        dict(ready=False),
        dict(ready=1),
        dict(scope="a2"),
        dict(read_id="r1"),
        dict(observed=100.0),
        dict(observed=70.0),
        dict(observed=float("nan")),
        dict(observed=104.0),
        dict(other_state="m2"),
        dict(lamps=BEFORE.lamps[:-1]),
        dict(lamps=BEFORE.lamps[:-1] + ((True, 70, 3500),)),
        dict(lamps=BEFORE.lamps[:-1] + ((False, 71, 3500),)),
        dict(lamps=((0, 70, 3500),) * 4),
    ],
)
def test_reject_unverified_new_or_stale_room(changes):
    with pytest.raises(ValueError):
        prepare(after=replace(AFTER, **changes))


def test_never_plan_against_current_goal_or_retry_after_transport_failure():
    with pytest.raises(ValueError, match="already_at_goal"):
        prepare(before=replace(BEFORE, lamps=((True, 70, 3500),) * 4))
    trial = PowerTrial(GOAL)
    with pytest.raises(TimeoutError):
        trial.prepare(read=lambda: (_ for _ in ()).throw(TimeoutError()), probe_for_frame=None)
    with pytest.raises(ValueError, match="consumed"):
        prepare(trial=trial)


def test_unreviewed_target_or_missing_preserve_refused():
    with pytest.raises(ValueError):
        replace(GOAL, target="未知")
    with pytest.raises(ValueError):
        replace(GOAL, preserve=frozenset())
