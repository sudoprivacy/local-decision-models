"""Translate reviewed two-lamp experiments into test cases for the packaged power service.

Never reduce an unsupported combination to the subset that the service can express.
No network, signature, grant, real identity or dispatch is available in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from home_base_lamp_bridge import compare

from ldm.mentor.nine_wire import LAMPS, synthetic_room

# The caller must independently re-read all four simulated lamps at both boundaries.
Frame = tuple[tuple[str, bool, int, int], ...]


def frame(sample: dict) -> Frame:
    """Reject partial, mistyped or stale fixture data, including bool/int aliases."""
    if type(sample) is not dict or sample.keys() != LAMPS.keys():
        raise ValueError("incomplete_lamp_frame")
    rows = []
    for name in LAMPS:
        state = sample[name]
        if (
            type(state) is not list
            or len(state) != 3
            or type(state[0]) is not bool
            or type(state[1]) is not int
            or not 1 <= state[1] <= 100
            or type(state[2]) is not int
            or not 2700 <= state[2] <= 6500
        ):
            raise ValueError("invalid_lamp_frame")
        rows.append((name, *state))
    return tuple(rows)


def baseline() -> Frame:
    props = ("power", "brightness_percent", "color_temperature_kelvin")
    return frame(
        {row["display_name"]: [row["state"][k] for k in props] for row in synthetic_room("")["devices"]}
    )


@dataclass(frozen=True)
class PowerCase:
    status: str
    members: tuple[tuple[str, bool], ...] = field(default=(), repr=False)
    before: Frame = field(default_factory=baseline, repr=False)

    @property
    def after(self) -> Frame:
        goals = dict(self.members)
        return tuple((n, goals.get(n, p), level, kelvin) for n, p, level, kelvin in self.before)

    def check(self, sample, *, finished: bool):
        if frame(sample) != (self.after if finished else self.before):
            raise ValueError("unexpected_readback" if finished else "changed_precondition")


def project(room, text, plan, req, reply, *, registered_rooms=(), counted_review=None) -> PowerCase:
    """Keep every explicit power goal, including unchanged members of a group.

    This is downstream of agreement. It never decides an intent, adds power to
    a brightness change, or treats a preserved lamp as a second power target.
    """
    result = compare(
        room, text, plan, req, reply, registered_rooms=registered_rooms, counted_review=counted_review
    )
    before = frame(req["lamps"])
    if before != baseline():
        raise ValueError("not_the_synthetic_baseline")
    if result.agreement != "equal":
        return PowerCase("withheld")
    if result.dark_level_target:
        return PowerCase("level_requires_power")
    if result.shape in {"level_keep", "level_power"}:
        return PowerCase("unsupported_property")
    if result.shape not in {"power_keep", "opposed_power", "parallel_power"}:
        raise ValueError("unexpected_pair_shape")
    members = tuple((s["device"], {"on": True, "off": False}[s["operation"]]) for s in plan["steps"])
    if all(req["lamps"][n][0] is goal for n, goal in members):
        return PowerCase("already_at_goal")
    return PowerCase(result.shape, members, before)
