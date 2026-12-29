"""Final local cross-check of the *direction* of a two-lamp proposal.

Experimental, offline and veto-only. Apply to an existing contrast preview,
not to a live device path. The auxiliary model never sees the primary plan.
"""

from __future__ import annotations

import time
from copy import deepcopy

import home_base_contrast_preview as prior
import home_base_final_effects as effects
from home_base_prepare import encoded, sha

from ldm import home_base as h

VERSION = "home.offline.direction-preview.v1"
VETO_VERSION = "home.offline.direction-veto.v1"


def audit_votes(mask, scope_votes, *, direction, support=None):
    """Classify an archived proposal, without producing a decision or accepting a request.

    Bits in mask correspond to the two mentions. Supply three independently
    trained scope distributions. For pure lamp power, support is the weakest
    original 9B probability of an action actually present in the proposal.
    Neither the verdict nor any of these scores authorizes dispatch.
    """
    if (
        type(mask) is not int
        or mask not in (1, 2, 3)
        or type(scope_votes) is not tuple
        or len(scope_votes) != 3
    ):
        raise ValueError("invalid_scope_trial")
    if direction not in (
        "not_applicable",
        "direction_conflict",
        "unconfirmed",
        "scope_conflict",
        "agree",
        "other_effect",
    ):
        raise ValueError("invalid_power_verdict")
    if direction == "not_applicable":
        if support is not None:
            raise ValueError("unexpected_power_support")
    elif type(support) not in (float, int) or not 0 <= support <= 1:
        raise ValueError("invalid_power_support")
    confident = [effects.roles.choice(row) for row in scope_votes]
    winners = [row.index(max(row)) if row.count(max(row)) == 1 else None for row in scope_votes]
    if winners.count(0) >= 2 and 0 in confident:
        return "cancel"
    if len(set(winners)) == 1 and winners[0] not in (None, mask) and winners[0] in confident:
        return "scope"
    if direction == "direction_conflict":
        return "opposite"
    if support is not None and support <= 0.5:
        return "low"
    return "no_objection"


def eligible(room, text, d):
    """Exactly two named lamps and fully accounted power-only goals."""
    if d.route != "write" or not d.steps or any(op not in ("on", "off") for _, op in d.steps):
        return False
    names = h._references(room, text)
    if len(names) != 2 or any(dev.kind != "lamp" for dev in names):
        return False
    if set(dict(d.steps)) - {dev.name for dev in names}:
        # A room or group proposal is evaluated separately.
        return False
    if effects.power.label(room, text, d) == effects.power.OTHER:
        raise ValueError("incomplete_named_lamp_goals")
    return True


def compare(room, text, d, scores):
    """Reject unconfirmed directions even when both models chose the same lamp."""
    if not eligible(room, text, d):
        raise ValueError("not_named_lamp_power")
    code = effects.decide(scores)
    if code == effects.power.OTHER:
        # The existing decoder maps low scores, inconsistent predictions and
        # a clear "other" to the same non-action. Separate them for auditing.
        if all(row[-1] > 0.9 for row in scores):
            return "other_effect"
        return "unconfirmed"
    if code == effects.power.label(room, text, d):
        return "agree"
    actual = dict(d.steps)
    opinion = dict(zip(effects.power._targets(room, text), effects.power.PAIRS[code], strict=True))
    if set(actual) != {k for k, v in opinion.items() if v != "preserve"}:
        return "scope_conflict"
    return "direction_conflict"


def check_model(reviewer):
    if (
        type(reviewer) is not effects.EffectsHead
        or reviewer.training
        or not set("零一二三四五六七八九") <= reviewer.lookup.keys()
    ):
        raise ValueError("expected_complete_effects_model")


def build(preview, reviewer, *, veto_only=False):
    """Wrap a frozen offline preview, preserving all earlier stops without retrying."""
    if type(veto_only) is not bool:
        raise ValueError("invalid_direction_trial")
    check_model(reviewer)

    def submit(record):
        src = deepcopy(record)
        room = prior.place.channel._input(src)
        text = src["text"]
        key = prior.place.channel.turn.binding(room, text)
        fingerprint = sha(encoded(src))
        out = preview(src)
        plan = out["plan"]
        if (
            out["trial"] != prior.VERSION
            or out["record"] != fingerprint
            or plan["request_binding"] != key
            or sha(encoded(src)) != fingerprint
            or sha(encoded(record)) != fingerprint
        ):
            raise ValueError("mismatched_direction_record")
        d = prior.channel._decision(plan)
        verdict = "not_applicable"
        ms = 0.0
        if eligible(room, text, d):
            start = time.monotonic_ns()
            (scores,) = effects.numbers.predict(reviewer, [effects.encode(room, text)])
            verdict = compare(room, text, d, scores)
            ms = (time.monotonic_ns() - start) / 1e6
            if verdict != "agree" and not (veto_only and verdict == "unconfirmed"):
                plan = plan | dict(route="stop", steps=[], preserve=[], abstained="power_" + verdict)
        return out | dict(
            trial=VETO_VERSION if veto_only else VERSION, plan=plan, power_verdict=verdict, power_ms=ms
        )

    return submit
