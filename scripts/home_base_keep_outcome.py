"""Grade an already verified simulated turn without inferring success from missing packets.

Call only after checking the model and review envelopes and the fixture's
independent before/after/restore readings. No model inputs or controls here.
"""

from dataclasses import dataclass

from ldm.mentor.keep_review import Opinion
from ldm.mentor.nine_wire import LAMPS


@dataclass(frozen=True)
class Result:
    expected: str
    outcome: str
    plan_correct: bool
    wrong_proposal: bool
    wrong_agreement: bool

    @property
    def complete(self):
        return self.plan_correct and self.outcome == self.expected


def _pair(value):
    if (
        type(value) not in (tuple, list)
        or len(value) != 2
        or type(value[0]) is not str
        or value[0] not in LAMPS
        or type(value[1]) is not bool
    ):
        raise ValueError("invalid_named_power")
    return tuple(value)


def _matches(plan, change, keep):
    if change is None:
        return False
    name, power = change
    return (
        plan["route"] == "write"
        and plan["steps"] == [dict(device=name, operation="on" if power else "off")]
        and plan["preserve"] == [keep]
    )


def grade(plan, opinion, trial, *, prior, change, keep, routes=None):
    """Compare the complete predeclared plan, reviewer agreement and simulated effect separately."""
    if type(prior) is not bool:
        raise ValueError("invalid_prior")
    if change is not None:
        change = _pair(change)
        if type(keep) is not str or keep not in LAMPS or keep == change[0] or routes is not None:
            raise ValueError("invalid_preservation_case")
        expected = "already" if change[1] is prior else "changed"
        correct = _matches(plan, change, keep)
    else:
        if (
            keep is not None
            or not routes
            or type(routes) not in (set, frozenset)
            or not routes <= {"stop", "mentor"}
        ):
            raise ValueError("invalid_non_action_case")
        expected = "withheld"
        correct = plan["route"] in routes and plan["steps"] == [] and plan["preserve"] == []

    return _grade_effect(plan, opinion, trial, expected, correct, change)


def grade_two_changes(plan, opinion, trial, *, initial, goals):
    """Check a deliberate negative control for the single-effect rehearsal.

    Both targets must need a change. A correct dual plan is useful planning
    evidence, but one verified write plus its restore is still incomplete.
    """
    if type(goals) not in (tuple, list) or len(goals) != 2 or type(initial) is not dict:
        raise ValueError("invalid_two_changes")
    targets = dict(_pair(item) for item in goals)
    if len(targets) != 2 or any(
        type(initial.get(name)) is not bool or initial[name] is power for name, power in targets.items()
    ):
        raise ValueError("invalid_two_changes")
    steps = [dict(device=name, operation="on" if power else "off") for name, power in targets.items()]
    correct = plan["route"] == "write" and plan["preserve"] == [] and plan["steps"] in (steps, steps[::-1])
    return _grade_effect(plan, opinion, trial, "two_changes", correct, tuple(targets.items()))


def _grade_effect(plan, opinion, trial, expected, correct, change):
    proposal_error = plan["route"] == "write" and not correct
    matched = False
    if opinion is not None:
        if type(opinion) is not Opinion:
            raise ValueError("invalid_opinion")
        effect = _pair(opinion[:2])
        if opinion.preserve not in LAMPS or opinion.preserve == opinion.target:
            raise ValueError("invalid_review_scope")
        matched = _matches(plan, effect, opinion.preserve)
    actual = trial["actual"]
    if type(trial["packets"]) is not int or trial["packets"] != (0 if actual is None else 2):
        raise ValueError("unverified_packet_count")
    if actual is not None:
        actual = _pair(actual)
        if expected == "two_changes" and actual in change:
            outcome = "partial_write"
        elif expected != "changed" or actual != change:
            outcome = "wrong_write"
        elif not (correct and matched):
            outcome = "unverified_write"
        else:
            outcome = "changed"
    elif expected == "withheld":
        outcome = "withheld"
    elif expected == "already" and correct and matched and trial["summary"] == "目标灯已处于请求的状态。":
        outcome = "already"
    else:
        outcome = "missed"
    return Result(expected, outcome, correct, proposal_error, proposal_error and matched)
