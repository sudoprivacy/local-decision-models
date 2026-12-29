"""One offline, non-dispatching preview with matched and mixed scope reviews."""

from __future__ import annotations

import time
from copy import deepcopy

import home_base_action_contrasts as contrasts
import home_base_channel_review as channel
import home_base_place_preview as place
import torch
from home_base_prepare import encoded, sha

from ldm.home_base import Decision

VERSION = "home.offline.contrast-preview.v1"


def _check_models(a, b):
    for model in (a, b):
        if (
            type(model) is not contrasts.roles.RoleHead
            or model.training
            or getattr(model, "revision_only", False)
            or not set("零一二三四五六七八九") <= model.lookup.keys()
        ):
            raise ValueError("expected_frozen_general_scope_model")
    if a is b or (
        a.lookup == b.lookup
        and all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    ):
        raise ValueError("repeated_contrast_model")


def build(score, heads, referee, location, *, matched, mixed):
    """Use already verified local models. No keys, service URLs or control requests."""
    _check_models(matched, mixed)

    def preview(record):
        source = deepcopy(record)
        room = place.channel._input(source)
        text = source["text"]
        key = place.channel.turn.binding(room, text)
        digest = sha(encoded(source))
        result = place.submit(source, score, heads, referee, location)
        plan = result["plan"]
        if (
            result["trial"] != place.VERSION
            or result["record"] != digest
            or sha(encoded(source)) != digest
            or sha(encoded(record)) != digest
            or plan["request_binding"] != key
            or plan["mode"] != "advice"
            or plan["executed"] is not False
        ):
            raise ValueError("mismatched_contrast_input")
        prior = channel._decision(plan)
        start = time.monotonic_ns()
        checked = contrasts.review(room, text, prior, matched, second=mixed)
        elapsed = (time.monotonic_ns() - start) / 1e6
        withheld = checked != prior
        if withheld:
            if prior.route != "write" or checked != Decision("stop"):
                raise ValueError("unexpected_contrast_action")
            plan = plan | dict(route="stop", steps=[], preserve=[], abstained="scope_disagreement")
        return result | dict(trial=VERSION, plan=plan, scope_withheld=withheld, scope_ms=elapsed)

    return preview
