"""Experimental, offline corroboration of a single target in a two-contact plan.

Apply only after the complete paired-contact review. The two additional heads
were trained on contrastive instructions. No new 9B pass, no plan generation
and no recovery of rejected actions. A supporting vote is not authorization.
"""

from itertools import combinations
from time import monotonic_ns

import home_base_contact_preview as paired
import home_base_contrast_preview as contrast
import home_base_role_numbers as numbers
from home_base_channel_review import _decision
from home_base_prepare import encoded, sha

VERSION = "home.offline.contact-confirmation.v1"


def verdict(target, distributions):
    """Require positive evidence without a majority for any competing role."""
    if type(target) is not int or target not in (1, 2):
        raise ValueError("invalid_single_target")
    if type(distributions) is not tuple or len(distributions) != 3:
        raise ValueError("expected_three_roles")
    votes = tuple(numbers.roles.choice(row) for row in distributions)
    if any(votes.count(other) >= 2 for other in (0, 1, 2, 3) if other != target):
        return "conflict"
    return "supported" if target in votes else "unsupported"


def _check(room, text, plan, panel):
    if plan.route != "write" or len(plan.steps) != 1 or len(plan.preserve) != 1:
        return "outside"
    assigned = paired.contacts._assignment(room, text, plan)
    if assigned is None:
        return "outside"
    # An assignment is ordered by mention, never by the catalog or the channel number.
    target = 2 - assigned.index("preserve")
    row = numbers.encode(room, text)
    return verdict(target, tuple(numbers.predict(model, [row])[0] for model in panel))


def build(score, *, confirmation, **options):
    """Retain all original vetoes and apply the extra panel only to eligible advice."""
    current = options.get("contact_scope")
    if any(type(pair) is not tuple or len(pair) != 2 for pair in (current, confirmation)):
        raise ValueError("expected_contact_scope_and_confirmation_pairs")
    broad = options["models"]["scope"][0]
    for a, b in combinations((broad, *current, *confirmation), 2):
        contrast._check_models(a, b)
    panel = (broad, *confirmation)
    original = paired.build(score, **options)

    def preview(record):
        result = original(record)
        start = monotonic_ns()
        plan = result["plan"]
        room = paired.base.review.place.channel._input(record)
        text = record["text"]
        eligible = paired.eligible(room, text)
        if (
            result["trial"] != paired.SCOPE_VERSION
            or result["paired_contacts"] is not eligible
            or result["record"] != sha(encoded(record))
            or plan["request_binding"] != paired.base.turn.binding(room, text)
        ):
            raise ValueError("mismatched_original_review")
        proposal = _decision(plan)
        reason = _check(room, text, proposal, panel) if eligible else "outside"
        if reason in ("unsupported", "conflict"):
            plan = dict(plan, route="stop", steps=[], preserve=[])
        return dict(
            result,
            trial=VERSION,
            target_check=reason,
            plan=plan,
            review_ms=result["review_ms"] + (monotonic_ns() - start) / 1e6,
        )

    return preview
