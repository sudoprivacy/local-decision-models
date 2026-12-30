"""Offline check for a stopped dual-lamp vote recovered as one power change.

Use the first scoring batch of this invocation only. A later time check is
not evidence of device scope. Never supply actions from the discarded votes.
"""

from contextvars import ContextVar
from copy import deepcopy
from time import monotonic_ns

import home_base_contact_preview as contact
import home_base_duration as duration
import home_base_withdrawal_review as withdrawal
from home_base_channel_referee import _input
from home_base_channel_review import _decision
from home_base_grade import _evaluate
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as h

turn = withdrawal.turn
VERSION = "home.offline.power-consistency.v1"


def _check(record, source, trace):
    """Check the trusted withdrawal result against its original, unmodified 9B votes."""
    start = monotonic_ns()
    room = _input(record)
    text = record["text"]
    plan = source["plan"]
    if (
        source["trial"] != withdrawal.PREVIEW_VERSION
        or source["record"] != sha(encoded(record))
        or plan["request_binding"] != turn.binding(room, text)
        or plan["schema"] != turn.VERSION
    ):
        raise ValueError("mismatched_power_review")
    proposal = _decision(plan)
    explicit, withdrawn = source["explicit_preserve"], source["withdrawn"]
    if (
        type(explicit) is not list
        or type(withdrawn) is not list
        or explicit + withdrawn != list(proposal.preserve)
        or len(set(proposal.preserve)) != len(proposal.preserve)
    ):
        raise ValueError("inconsistent_power_protection")
    batch = turn.questions(room, text)
    raw = _evaluate(room, text, batch, trace, interface=turn)
    result = deepcopy(source)
    result["trial"] = VERSION
    # A partial recovery is ambiguous if both devices independently got
    # power goals. Only the upstream unanimous withdrawal review distinguishes
    # an explicit retraction from a keep manufactured during recovery.
    if (
        proposal.route == "write"
        and len(proposal.steps) == 1
        and raw == h.Decision("stop")
        and len(batch) == 4
        and all(device.kind == "lamp" for device in h._references(room, text))
    ):
        votes = [v for v, _ in trace["votes"]]
        if all(v in ("on", "off") for v in votes[1:3]):
            names = [q["state"]["指定对象"] for q in batch[1:3]]
            name, action = proposal.steps[0]
            if (
                name not in names
                or action != votes[1 + names.index(name)]
                or proposal.preserve != tuple(n for n in names if n != name)
                or votes[-1] != "named_now"
            ):
                raise ValueError("inconsistent_power_recovery")
            if not withdrawn:
                result["plan"].update(
                    route="stop", steps=[], preserve=[], abstained="inconsistent_power_scope"
                )
                result.update(explicit_preserve=[], withdrawn=[])
    result["review_ms"] += (monotonic_ns() - start) / 1e6
    return result


def build(score, settings, *, order, kind_panel, direction_panel):
    """Use frozen local reviewers. No second model inference for this check."""
    active = ContextVar("first_power_batch", default=None)

    def primary(batch):
        captures = active.get()
        if captures is None or captures:
            raise ValueError("unexpected_primary_score")
        before = encoded(batch)
        values, ms = score(batch)
        if encoded(batch) != before:
            raise ValueError("changed_primary_input")
        captures.append((before, deepcopy(values), ms))
        return values, ms

    base = contact.build(primary, **settings)
    reviewed = withdrawal.protect(
        duration.protect(base, score), order, kind_panel=kind_panel, direction_panel=direction_panel
    )

    def propose(record):
        captures = []
        token = active.set(captures)
        try:
            result = reviewed(record)
        finally:
            active.reset(token)
        if len(captures) != 1:
            raise ValueError("missing_primary_score")
        before, values, ms = captures[0]

        def replay(batch):
            if encoded(batch) != before:
                raise ValueError("mismatched_primary_batch")
            return values, ms

        questions = turn.questions(_input(record), record["text"])
        trace = score_batch(questions, replay, turn_review=True)
        return _check(record, result, trace)

    return propose
