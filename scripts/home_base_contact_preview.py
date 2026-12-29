"""Single-batch offline preview with a specialist for two addressed contacts.

Select reviewers from the local catalog and channel selectors before scoring.
Never choose the more permissive of two answers. A disagreement on direction
can withhold an entire proposal, but cannot replace an action.
"""

from __future__ import annotations

from copy import deepcopy
from time import monotonic_ns

import home_base_contact_effects as contacts
import home_base_direction_preview as direction
import home_base_reviewed_preview as base
import home_base_target_spans as spans
import torch
from home_base_channel_review import _decision
from home_base_prepare import encoded, sha

from ldm import home_base as h
from ldm.home_base_scope import _channels, _norm

VERSION = "home.offline.paired-contact-preview.v1"
SCOPE_VERSION = "home.offline.paired-contact-preview.v2"


def eligible(room, text):
    refs = h._references(room, text)
    return (
        len(refs) == 2
        and all(d.kind in ("relay", "panel") for d in refs)
        and len(_channels(_norm(text), room)) == 2
    )


def build(score, models, *, omission, paired_place, contact_effects, contact_scope=None):
    """Take verified local models. Keep the lamp and contact weights separate."""
    if type(omission) is not spans.Tagger or omission.training:
        raise ValueError("expected_frozen_span_model")
    direction.check_model(contact_effects)
    power = models["power"]
    direction.check_model(power)
    if contact_effects.lookup == power.lookup and all(
        torch.equal(a, b) for a, b in zip(contact_effects.parameters(), power.parameters(), strict=True)
    ):
        raise ValueError("expected_distinct_contact_model")
    original = base.build(score, **models)
    options = models | dict(heads=models["heads"] | dict(omission=omission), paired_place=paired_place)
    if contact_scope is not None:
        if type(contact_scope) is not tuple or len(contact_scope) != 2:
            raise ValueError("expected_contact_scope_pair")
        # Retain the broad reviewer and the original three-vote rule.
        options["scope"] = (models["scope"][0], *contact_scope)
    specialized = base.build(score, **options)

    def preview(record):
        start = monotonic_ns()
        source = deepcopy(record)
        room = base.review.place.channel._input(source)
        text = source["text"]
        paired = eligible(room, text)
        selected = specialized if paired else original
        before = monotonic_ns()
        result = selected(source)
        after = monotonic_ns()
        plan = result["plan"]
        if (
            result["trial"] != base.VERSION
            or result["record"] != sha(encoded(record))
            or source != record
            or plan["request_binding"] != base.turn.binding(room, text)
        ):
            raise ValueError("mismatched_contact_trace")
        act = _decision(plan)
        reason = "outside"
        if paired:
            reason = contacts.inspect(room, text, act, contact_effects)
            kept = contacts.withhold(act, reason, strategy="direction")
            if kept != act:
                if kept != base.review.STOP:
                    raise ValueError("unexpected_contact_replacement")
                plan = dict(plan, route="stop", steps=[], preserve=[])
        elapsed = (before - start + monotonic_ns() - after) / 1e6
        return dict(
            result,
            trial=VERSION if contact_scope is None else SCOPE_VERSION,
            plan=plan,
            review_ms=result["review_ms"] + elapsed,
            paired_contacts=paired,
            direction_check=reason,
        )

    return preview
