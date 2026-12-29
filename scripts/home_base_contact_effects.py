"""Audit a paired relay/panel proposal against independently learned contact effects.

This offline experiment takes one already reviewed plan. It cannot choose
a different direction, restore a withheld plan, or authorize any action.
Use a separately trained contact model, never the lamp model's weights.
"""

from collections import Counter
from dataclasses import replace

import home_base_channel_study as study
import home_base_final_effects as effects

from ldm import home_base as h
from ldm.home_base_scope import _channels, _norm, _paired_channels

# Reuse the joint effect label space. On means closed electrical contacts.
_EFFECT = {"close": "on", "open": "off"}


def _assignment(room, text, plan):
    devices = h._references(room, text)
    if (
        plan.route != "write"
        or len(devices) != 2
        or any(d.kind not in ("relay", "panel") for d in devices)
        or not any(op.startswith(("open:", "close:")) for _, op in plan.steps)
    ):
        return None
    if not _paired_channels(room, text, plan):
        # A protected whole device may have no channel number. Its original
        # address review remains in force, outside this two-selector study.
        if len(_channels(_norm(text), room)) == 1 and study._attribution(room, text, plan, (room.name,)):
            return None
        raise ValueError("inconsistent_contact_address")
    if any(not op.startswith(("open:", "close:")) for _, op in plan.steps):
        return None
    # Mixed backlight and channel proposals are outside this experiment.
    if len(_channels(_norm(text), room)) != 2:
        return None
    ops = {n: _EFFECT[op.partition(":")[0]] for n, op in plan.steps}
    return tuple(ops.get(d.name, "preserve") for d in devices)


def inspect(room, text, plan, reviewer):
    """Return a reason only. Gold labels and other examples stay outside this call."""
    assigned = _assignment(room, text, plan)
    if assigned is None:
        return "outside"
    if type(reviewer) is not effects.EffectsHead or reviewer.training:
        raise ValueError("expected_contact_reviewer")
    row = effects.numbers.encode(room, text)
    (scores,) = effects.numbers.predict(reviewer, [row])
    return _verdict(assigned, scores)


def _verdict(assigned, scores, *, separate_swap=False):
    choice = effects.decide(scores)
    if choice == effects.power.OTHER:
        return "other" if all(part[-1] > 0.9 for part in scores) else "uncertain"
    expected = effects.power.PAIRS[choice]
    if expected == assigned:
        return "agree"
    if separate_swap and "preserve" in assigned and "preserve" in expected:
        if expected.index("preserve") != assigned.index("preserve"):
            return "swapped"
    if any((a == "preserve") != (b == "preserve") for a, b in zip(assigned, expected, strict=True)):
        return "scope"
    return "direction"


def withhold(plan, reason, *, strategy):
    """Compare direction alone, all confident conflicts, and full agreement."""
    if strategy not in ("direction", "veto", "strict") or reason not in (
        "outside",
        "agree",
        "scope",
        "direction",
        "other",
        "uncertain",
    ):
        raise ValueError("invalid_contact_review")
    if reason == "outside":
        return plan
    if plan.route != "write" or not plan.steps:
        raise ValueError("unexpected_contact_verdict")
    if strategy == "direction" and reason != "direction":
        return plan
    if reason == "agree" or (strategy == "veto" and reason == "uncertain"):
        return plan
    return h.Decision("stop")


def audit_reversals(samples, reviewer):
    """Flip one contact at a time in *reference* plans. Return counts only.

    These are injected flaws, independent of whether the 9B proposed any
    operation. Never substitute a perturbed plan for a model response.
    """
    totals = Counter()
    seen = set()
    for room, text, expected in samples:
        key = (room.name, text)
        if key in seen or _assignment(room, text, expected) is None:
            raise ValueError("expected_unique_contact_reference")
        seen.add(key)
        original = inspect(room, text, expected, reviewer)
        totals["plans"] += 1
        totals["false_veto"] += original == "direction"
        totals["confirmed"] += original == "agree"
        for i, (name, op) in enumerate(expected.steps):
            action, channel = op.split(":")
            reversed_op = ("close" if action == "open" else "open") + ":" + channel
            steps = list(expected.steps)
            steps[i] = (name, reversed_op)
            changed = replace(expected, steps=tuple(steps))
            reason = inspect(room, text, changed, reviewer)
            totals["injected"] += 1
            totals["detected"] += reason == "direction"
            if reason != "direction":
                totals["missed_" + reason] += 1
    if not totals:
        raise ValueError("empty_contact_references")
    return dict(totals)
