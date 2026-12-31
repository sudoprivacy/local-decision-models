"""Offline comparison of a total cancellation against one surviving lamp request.

The candidates differ only in the two lamp-specific scope reviewers. Select a
complete reviewer package before replaying the plan. Never edit a model's
output, retry a stopped plan, or authorize an action.
"""

from enum import Enum
from itertools import combinations

import home_base_contrast_preview as contrast
import home_base_direction_preview as direction
import home_base_role_numbers as numbers
import home_base_room_trial as trial
import home_base_values as values
from home_base_room_variant import _changed

VERSION = "home.offline.scope-specialist.v1"


class Arm(Enum):
    ORIGINAL = "original"
    SPECIALIST = "specialist"


def select(mask, original, revised):
    """Only revisit a cancellation when both new votes identify the same survivor."""
    if type(mask) is not int or mask not in (1, 2):
        raise ValueError("expected_one_lamp_mask")
    if type(revised) is not tuple or len(revised) != 2:
        raise ValueError("expected_two_revised_scopes")
    reason = direction.audit_votes(mask, original, direction="not_applicable")
    votes = tuple(numbers.roles.choice(v) for v in revised)
    if reason == "cancel" and votes == (mask, mask):
        return Arm.SPECIALIST
    return Arm.ORIGINAL


def build(original, specialist, training, *, scope_only=False, contrast_power=None):
    """Compare fixed (bytes, digest) pairs. Scope-only is a negative control.

    An optional third bundle supplies only the direction opinion for selection.
    The actual planner always uses the original direction weights.
    """
    if type(scope_only) is not bool or (scope_only and contrast_power is not None):
        raise ValueError("invalid_scope_experiment")
    before, after = (
        trial.kit.restore(raw, digest, training)["models"] for raw, digest in (original, specialist)
    )
    a, b = before["scope"], after["scope"]
    power = before["power"]
    if contrast_power is not None:
        raw, digest = contrast_power
        power = trial.kit.restore(raw, digest, training)["models"]["power"]
        if _changed(original[0], raw) != ["power"]:
            raise ValueError("expected_only_direction_change")
    direction.check_model(power)
    if _changed(original[0], specialist[0]) != ["scope_1", "scope_2"]:
        raise ValueError("expected_two_lamp_scope_changes")
    # The shared reviewer, model identities and other heads must stay frozen.
    for first, second in combinations((*a, *b[1:]), 2):
        contrast._check_models(first, second)

    def choose(record, trace):
        audit = trial.audit
        room, text = audit.coverage._input(record), record["text"]
        refs = audit.home._reference_spans(room.devices, text)
        if (
            len(refs) != 2
            or refs[0][2] == refs[1][2]
            or any(device.kind != "lamp" for _, _, device in refs)
            or values._sources(room, text) != []
        ):
            return Arm.ORIGINAL
        votes, draft = audit.checked_power_draft(room, text, trace, final_state=True)
        if (
            votes[0] != "one"
            or votes[-1] != "named_now"
            or draft.route != "write"
            or len(draft.steps) != 1
            or len(draft.preserve) != 1
        ):
            return Arm.ORIGINAL
        action, op = draft.steps[0]
        mask = 1 if refs[0][2].name == action else 2
        if (
            op not in ("on", "off")
            or votes[mask] != op
            or votes[3 - mask] != "preserve"
            or refs[mask - 1][2].name != action
            or draft.preserve != (refs[2 - mask][2].name,)
        ):
            return Arm.ORIGINAL
        row = numbers.encode(room, text)
        prior = tuple(numbers.predict(model, [row])[0] for model in a)
        if direction.audit_votes(mask, prior, direction="not_applicable") != "cancel":
            return Arm.ORIGINAL
        refined = tuple(numbers.predict(model, [row])[0] for model in b[1:])
        arm = select(mask, prior, refined)
        if arm is Arm.ORIGINAL or scope_only:
            return arm
        # A reviewer naming the correct lamp says nothing about on versus off.
        # Require the unchanged direction model to support the entire pair.
        effect = direction.effects.encode(room, text)
        scores = numbers.predict(power, [effect])[0]
        if direction.compare(room, text, draft, scores) != "agree":
            return Arm.ORIGINAL
        return arm

    return choose
