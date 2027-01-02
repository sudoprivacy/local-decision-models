"""Audit an offline power proposal against the unchanged two-lamp vetoes.

Replay only. Report the first disagreement without issuing or repairing a plan.
"""

from __future__ import annotations

from dataclasses import astuple

import home_base_content_plan as content
import home_base_report_adoption as speech
from home_base_prepare import encoded, sha


def disposition(
    room,
    text,
    prediction,
    *,
    contract,
    reading,
    design,
    opinion,
    expected,
    vote,
    language,
    specialist,
    specialist_contract,
):
    """Return a diagnostic category. Even agreement carries no execution authority."""
    example = speech.layout.identify(room, text)
    decision = content.resolve(room, text, prediction, contract=contract)
    if decision.route in ("stop", "mentor"):
        return "no_plan"
    if decision.route != "write" or any(op not in ("on", "off") for _, op in decision.steps):
        raise ValueError("not_a_power_replay")
    if example.binding != prediction.binding:
        raise ValueError("changed_power_prompt")
    # No model forward in this replay. Never include this in latency statistics.
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=0,
        request_binding=sha(encoded([contract, example.binding, astuple(decision)])),
        steps=[dict(device=name, operation=op) for name, op in decision.steps],
        preserve=list(decision.preserve),
        route=decision.route,
    )
    if not speech.review_opposed(
        plan,
        example,
        reading,
        design=design,
        opinion=opinion,
        expected=expected,
        vote=vote,
        contract=language,
        specialist=specialist,
        specialist_contract=specialist_contract,
    ):
        return "agreed"
    if speech.edits.would_withhold(plan, example, reading, design=design):
        return "task" if reading.task != "now" else "members"
    if speech.edits.review_intent(plan, example, reading, design=design, opinion=opinion, expected=expected):
        return "intent"
    if speech._objection(example, vote, language):
        return "speech"
    return "opposed"
