"""Offline, receipt-gated rehearsal for one brightness goal and a distinct power goal.

Only project agreed synthetic frames. Never sign, issue, or retry device commands.
The order follows the two original proposal steps. A timeout or a changed room
invalidates the continuation, even if the first property was acknowledged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from home_base_lamp_bridge import compare
from home_base_office_power import Frame, baseline, frame


@dataclass(frozen=True, repr=False)
class Change:
    name: str
    wire: str
    old: bool | int
    goal: bool | int
    before: Frame
    after: Frame

    def inverse(self):
        return Change(self.name, self.wire, self.goal, self.old, self.after, self.before)


@dataclass(frozen=True)
class MixedCase:
    status: str
    changes: tuple[Change, ...] = field(default=(), repr=False)


def mixed_case(room, text, plan, req, reply, *, registered_rooms=(), counted_review=None):
    result = compare(
        room, text, plan, req, reply, registered_rooms=registered_rooms, counted_review=counted_review
    )
    current = frame(req["lamps"])
    if current != baseline():
        raise ValueError("not_the_synthetic_baseline")
    if result.agreement != "equal" or result.shape != "level_power":
        return MixedCase("ineligible")
    if result.dark_level_target:
        return MixedCase("level_requires_power")
    goals = []
    for step in plan["steps"]:
        name = step["device"]
        if step["operation"] == "brightness":
            wire, goal = "l", step["value"]
        else:
            wire, goal = "p", {"on": True, "off": False}[step["operation"]]
        goals.append((name, wire, goal))
    return stages(current, goals)


def stages(current, goals):
    """Expand a checked level/power combination, retaining the original order."""
    state = {n: [p, level, k] for n, p, level, k in current}
    if (
        len(goals) != 2
        or {w for _, w, _ in goals} != {"p", "l"}
        or len({n for n, _, _ in goals}) != 2
        or frame(state) != current
    ):
        raise ValueError("invalid_mixed_goals")
    changes = []
    for name, wire, goal in goals:
        index = int(wire == "l")
        if name not in state or (index and not state[name][0]):
            raise ValueError("invalid_mixed_target")
        if type(goal) is not type(state[name][index]):
            raise ValueError("invalid_mixed_value")
        old = state[name][index]
        if old == goal:
            continue
        state[name][index] = goal
        following = frame(state)
        changes.append(Change(name, wire, old, goal, current, following))
        current = following
    return MixedCase("staged" if changes else "already_at_goal", tuple(changes))


def verify(change, message, receipt, *, label, handle):
    """Verify normalized receipts from the two independent fixture clients."""
    if not (
        type(receipt) is dict
        and receipt.get("environment") == "fixture"
        and type(message) is str
        and message
        and receipt.get("message") == message
        and receipt.get("executed") is True
        and receipt.get("gateway_ack") is True
    ):
        raise ValueError("missing_execution_evidence")
    if change.wire == "l":
        ok = (
            receipt.get("status") == "property_observed"
            and receipt.get("property") == "brightness_percent"
            and receipt.get("label") == label
            and receipt.get("other_properties_unchanged") is True
            and all(
                type(receipt.get(k)) is int and receipt[k] == v
                for k, v in (
                    ("requested_value", change.goal),
                    ("property_before", change.old),
                    ("property_after", change.goal),
                )
            )
        )
    elif change.wire == "p":
        ok = (
            receipt.get("status") == "power_observed"
            and receipt.get("requested_power") is change.goal
            and receipt.get("power_after") is change.goal
            and receipt.get("lamp_name") == change.name
            and receipt.get("target_handle") == handle
        )
    else:
        ok = False
    if not ok:
        raise ValueError("unverified_member")


class Sequence:
    """A single attempt. Recovery in the simulator is a distinct, independently read operation."""

    def __init__(self, changes):
        if not 1 <= len(changes) <= 2 or len({step.name for step in changes}) != len(changes):
            raise ValueError("invalid_stage_count")
        if any(a.after != b.before for a, b in zip(changes, changes[1:])):
            raise ValueError("noncontiguous_frames")
        self._steps = tuple(changes)
        self._position = 0
        self._pending = None
        self._seen = set()
        self.state = "ready"

    def begin(self, observation, message):
        if self.state != "ready":
            raise ValueError("cannot_start_stage")
        self.state = "requires_review"
        change = self._steps[self._position]
        if (
            type(message) is not str
            or not message
            or message in self._seen
            or frame(observation) != change.before
        ):
            raise ValueError("unverified_precondition")
        self._seen.add(message)
        self._pending = message
        self.state = "awaiting_readback"
        return change

    def finish(self, receipt, observation, *, label, handle):
        if self.state != "awaiting_readback":
            raise ValueError("no_outstanding_stage")
        self.state = "requires_review"
        change = self._steps[self._position]
        verify(change, self._pending, receipt, label=label, handle=handle)
        if frame(observation) != change.after:
            raise ValueError("unverified_room")
        self._position += 1
        self._pending = None
        self.state = "done" if self._position == len(self._steps) else "ready"
