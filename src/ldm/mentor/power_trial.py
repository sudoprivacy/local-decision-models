"""One-use planning handoff for a supervised lamp power trial.

The trial runner owns the reviewed goal and authenticated room frames. This
module cannot send text, obtain credentials, approve a plan or operate a device.
The employee service must authorize and score each resulting request again.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock

from .nine_wire import LAMPS
from .power_selection import checked_step, review_single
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

    def review_power(self, raw):
        self.frame.check(time.time())
        return self.session("power_check", raw)


@dataclass(frozen=True, repr=False)
class PowerScope:
    """Site-supplied trial bounds. Never parse this from a chat message.

    Each allowed initial change includes the obligation to restore the
    previous state. Both requests still require independent site approval.
    """

    changes: frozenset[tuple[str, bool]]

    def __post_init__(self):
        if (
            type(self.changes) is not frozenset
            or not self.changes
            or any(
                type(pair) is not tuple or len(pair) != 2 or pair[0] not in LAMPS or type(pair[1]) is not bool
                for pair in self.changes
            )
        ):
            raise ValueError("invalid_scope")


@dataclass(frozen=True, repr=False)
class FreeInput:
    """An untrusted utterance, with no expected action and no answer key."""

    utterance: str
    scope: PowerScope

    def __post_init__(self):
        if (
            type(self.utterance) is not str
            or not self.utterance.strip()
            or len(self.utterance) > 300
            or type(self.scope) is not PowerScope
        ):
            raise ValueError("invalid_turn")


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
    target: str
    power: bool
    preserve: frozenset[str]
    independently_reviewed: bool


class PowerTrial:
    """One attempt per runner. A transport must additionally guard durable replay."""

    def __init__(self, goal: ReviewedGoal | FreeInput, *, check_invitation=None):
        if type(goal) not in (ReviewedGoal, FreeInput):
            raise ValueError("invalid_turn")
        self._goal = goal
        self._check_invitation = check_invitation
        self._used = False
        self._lock = Lock()

    def prepare_native(self, *, read, exchange, clock=time.time):
        """One authenticated DGX exchange. Never retry via the other path."""
        if type(self._goal) is not FreeInput or not callable(exchange):
            raise ValueError("native_requires_free_input")
        return self._prepare(read, None, exchange, clock)

    def prepare(self, *, read, probe_for_frame, clock=time.time):
        return self._prepare(read, probe_for_frame, None, clock)

    def _prepare(self, read, probe_for_frame, exchange, clock):
        with self._lock:
            if self._used:
                raise ValueError("consumed")
            self._used = True
        goal = self._goal
        if self._check_invitation:
            self._check_invitation()
        initial = read()
        initial.check(clock())
        reviewed = type(goal) is ReviewedGoal
        if reviewed and initial.lamps[tuple(LAMPS).index(goal.target)][0] is goal.power:
            raise ValueError("already_at_goal")
        if exchange is not None:
            from .native_power import checked_reply, packet

            ref = uuid.uuid4().hex
            response = exchange(packet(goal.utterance, initial, ref))
            # Reconstruct from immutable input rather than trusting a mutable
            # request dictionary after a transport call.
            step, teacher, preserve = checked_reply(
                packet(goal.utterance, initial, ref), response, allowed=goal.scope.changes
            )
        else:
            probe = probe_for_frame(initial)
            result = preview(goal.utterance, probe=probe)
            if reviewed:
                preserve = goal.preserve
                step, teacher = checked_step(result, goal.target, goal.power, preserve)
            else:
                step, teacher, preserve = review_single(
                    result, goal.utterance, probe.review_power, allowed=goal.scope.changes
                )
        name = step["设备"]
        index = tuple(LAMPS).index(name)
        power = step["动作"] == "on"
        if initial.lamps[index][0] is power:
            raise ValueError("already_at_goal")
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
        if self._check_invitation:
            self._check_invitation()
        return Handoff(
            command={"on": "打开", "off": "关闭"}[step["动作"]] + name,
            restore=("打开" if initial.lamps[index][0] else "关闭") + name,
            teacher=teacher,
            target=name,
            power=power,
            preserve=preserve,
            independently_reviewed=not reviewed,
        )
