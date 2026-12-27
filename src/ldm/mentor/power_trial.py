"""One-use planning handoff for a supervised lamp power trial.

The trial runner owns the reviewed goal and authenticated room frames. This
module cannot send text, obtain credentials, approve a plan or operate a device.
The employee service must authorize and score each resulting request again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock

from .nine_wire import LAMPS
from .preview import preview
from .session import Session, worker


@dataclass(frozen=True, repr=False)
class Snapshot:
    scope: str  # server-side binding and current conversation revision
    read_id: str
    observed: float
    lamps: tuple[tuple[bool, int, int], ...]  # enrolled LAMPS order
    other_state: str  # digest of the rest of the controlled room
    ready: bool

    def check(self, now):
        if (
            self.ready is not True
            or any(type(k) is not str or not k.strip() for k in (self.scope, self.read_id, self.other_state))
            or type(self.observed) not in (float, int)
            or not -1 <= now - self.observed <= 15
            or type(self.lamps) is not tuple
            or len(self.lamps) != len(LAMPS)
        ):
            raise ValueError("unverified_room")
        for lamp in self.lamps:
            if type(lamp) is not tuple or len(lamp) != 3:
                raise ValueError("unverified_lamp")
            power, brightness, kelvin = lamp
            if (
                type(power) is not bool
                or type(brightness) is not int
                or type(kelvin) is not int
                or not 1 <= brightness <= 100
                or not 1000 <= kelvin <= 10000
            ):
                raise ValueError("unverified_lamp")


class ObservedSession(Session):
    """Read-only inference with no mutable 'current room' shared between turns."""

    @staticmethod
    def _program():
        return worker(observed=True)

    def for_frame(self, frame: Snapshot):
        frame.check(time.time())
        return _FrameProbe(self, frame)


@dataclass(frozen=True, repr=False)
class _FrameProbe:
    session: ObservedSession
    frame: Snapshot

    def _packet(self, raw):
        self.frame.check(time.time())
        return {
            "text": raw,
            "observed_at": datetime.fromtimestamp(self.frame.observed, timezone.utc).isoformat(
                timespec="microseconds"
            ),
            "lamps": {k: list(v) for k, v in zip(LAMPS, self.frame.lamps, strict=True)},
        }

    def __call__(self, kind, raw):
        if kind == "teacher":
            return self.session(kind, raw)
        if kind != "nine":
            raise ValueError("unexpected_probe")
        return self.session(kind, self._packet(raw))

    def paired(self, raw, review):
        return self.session.paired(self._packet(raw), review)


@dataclass(frozen=True, repr=False)
class ReviewedGoal:
    """A trusted fixture supplied before any inference. Never derive this from a model."""

    utterance: str
    target: str
    preserve: frozenset[str]
    power: bool

    def __post_init__(self):
        if (
            type(self.utterance) is not str
            or not 0 < len(self.utterance) <= 300
            or self.target not in LAMPS
            or type(self.preserve) is not frozenset
            or self.target in self.preserve
            or type(self.power) is not bool
            or {name for name in LAMPS if name in self.utterance} != self.preserve | {self.target}
        ):
            raise ValueError("invalid_review")


@dataclass(frozen=True, repr=False)
class Handoff:
    command: str
    restore: str
    teacher: bool


def _checked_step(result, goal):
    plan = result.get("计划")
    if (
        result.get("实物写入") is not False
        or result.get("云端调用") is not False
        or result.get("路径") not in ("本地 9B", "本地 9B → 本地 30B 对照")
        or "冲突" in result
        or not isinstance(plan, dict)
        or set(plan) != {"步骤", "保持原状"}
        or plan["保持原状"] != sorted(goal.preserve)
        or type(plan["步骤"]) is not list
        or len(plan["步骤"]) != 1
    ):
        raise ValueError("incomplete_plan")
    step = plan["步骤"][0]
    if step != {"设备": goal.target, "动作": "on" if goal.power else "off", "值": None}:
        raise ValueError("different_goal")
    first = result["9B"]
    teacher = result["路径"] == "本地 9B → 本地 30B 对照"
    # Clarification is allowed only when a second local model supplies a complete,
    # independently reviewed plan. Never override a contradictory positive action.
    if first["动作"] == "clarify":
        if not teacher or first["候选"] is not None:
            raise ValueError("unresolved_intent")
    elif first["动作"] != ("turn_on" if goal.power else "turn_off") or first["候选"] != {
        "步骤": [step],
        "保持原状": [],
    }:
        raise ValueError("conflicting_intent")
    if goal.preserve and not teacher:
        raise ValueError("missing_review")
    return step, teacher


class PowerTrial:
    """One attempt per runner. A transport must additionally guard durable replay."""

    def __init__(self, goal: ReviewedGoal, *, check_invitation=None):
        self._goal = goal
        self._check_invitation = check_invitation
        self._used = False
        self._lock = Lock()

    def prepare(self, *, read, probe_for_frame, clock=time.time):
        with self._lock:
            if self._used:
                raise ValueError("consumed")
            self._used = True
        goal = self._goal
        if self._check_invitation:
            self._check_invitation()
        initial = read()
        initial.check(clock())
        index = tuple(LAMPS).index(goal.target)
        if initial.lamps[index][0] is goal.power:
            raise ValueError("already_at_goal")
        result = preview(goal.utterance, probe=probe_for_frame(initial))
        step, teacher = _checked_step(result, goal)
        fresh = read()
        now = clock()
        fresh.check(now)
        initial.check(now)
        if (
            fresh.read_id == initial.read_id
            or fresh.observed <= initial.observed
            or fresh.scope != initial.scope
            or fresh.other_state != initial.other_state
            or fresh.lamps != initial.lamps
        ):
            raise ValueError("room_changed")
        name = step["设备"]
        if self._check_invitation:
            self._check_invitation()
        return Handoff(
            command={"on": "打开", "off": "关闭"}[step["动作"]] + name,
            restore=("打开" if initial.lamps[index][0] else "关闭") + name,
            teacher=teacher,
        )
