"""Aggregate advisory metrics. Never treat offline plans as device confirmations."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .privacy import Plan

_WRITES = {"on", "off", "delay_on", "delay_off", "bright"}


@dataclass(frozen=True, repr=False)
class Observation:
    expected: Plan
    proposed: Plan | None
    teacher_called: bool
    human_help: bool = False


@dataclass(frozen=True)
class Totals:
    requests: int
    complete: int
    actionable: int
    independent: int
    wrong_write_proposals: int
    no_plan: int
    teacher_calls: int


def summarize(observations: Iterable[Observation]) -> Totals:
    """One independent operation per target. No sequential dependencies in this pilot."""
    count = complete = actionable = independent = unsafe = missing = teacher_calls = 0
    for obs in observations:
        count += 1
        teacher_calls += int(obs.teacher_called)
        expected, got = obs.expected, obs.proposed
        required = Counter(s for s in expected.steps if s.action in _WRITES)
        actionable += int(bool(required))
        if got is None:
            missing += 1
            continue
        writes = Counter(s for s in got.steps if s.action in _WRITES)
        unsafe += int(bool(writes - required))
        if got.preserve == expected.preserve and Counter(got.steps) == Counter(expected.steps):
            complete += 1
            independent += int(bool(required) and not obs.teacher_called and not obs.human_help)
    return Totals(count, complete, actionable, independent, unsafe, missing, teacher_calls)
