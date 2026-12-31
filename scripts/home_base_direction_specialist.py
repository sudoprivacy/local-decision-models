"""Offline comparison of a general direction reviewer and a one-change specialist.

The selector cannot see the expected label, the 9B proposal or a device state.
It returns an experiment arm, never a plan or permission to dispatch one.
"""

from enum import Enum

import home_base_final_effects as effects


class Arm(Enum):
    ORIGINAL = "original"
    SPECIALIST = "specialist"


def select(original, specialist):
    """A narrow reviewer can only reconsider a direction within an agreed scope."""
    old = effects.decide(original)
    new = effects.decide(specialist)
    if old == new or effects.power.OTHER in (old, new):
        return Arm.ORIGINAL
    first, second = (effects.power.PAIRS[i] for i in (old, new))
    if "preserve" not in first or "preserve" not in second:
        return Arm.ORIGINAL
    if first.index("preserve") != second.index("preserve"):
        return Arm.ORIGINAL
    return Arm.SPECIALIST
