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


def order_effect(room, text, qualifier, control, *, expected, records, contract, review_contract):
    """Audit the bare, prefix and suffix recordings. Never infer a label from wording.

    The caller supplies the frozen goal for both positions. Reject comparisons
    where moving the qualifier also changes the objects or available actions.
    """
    if (
        type(control) is not content.Example
        or control.goal not in ("read", "write")
        or control.frame != content.frames.identify(room, text)
        or expected not in (control.goal, "stop")
        or type(qualifier) is not str
        or not qualifier.strip()
        or type(records) is not tuple
        or len(records) != 3
    ):
        raise ValueError("invalid_order_trial")
    route, _ = content._labels(control, "described")
    active = content.home.resolve(room, text, (route, *control.roles))
    if active.route != control.goal:
        raise ValueError("invalid_control_goal")
    texts = text, f"{qualifier}，{text}", f"{text}，{qualifier}"
    if len(set(texts)) != 3:
        raise ValueError("identical_order_trials")
    outcomes = []
    for i, (raw, (plan, voice)) in enumerate(zip(texts, records, strict=True)):
        frame = content.frames.identify(room, raw)
        if frame.names != control.frame.names or frame.choices != control.frame.choices:
            raise ValueError("changed_order_options")
        actual = content.reviewed(room, raw, plan, voice, contract=contract, review_contract=review_contract)
        target = active if i == 0 or expected == control.goal else content.home.Decision("stop")
        if target == actual:
            outcomes.append("ok")
        elif target.route == "stop":
            outcomes.append("false_" + actual.route)
        else:
            outcomes.append("wrong" if actual.route in ("write", "read") else "miss")
    return tuple(outcomes)
