"""Offline, veto-only replay of a two-lamp final-state disagreement.

Two independently trained heads must agree on a complete on/off assignment.
They cannot supply an operation, lift an abstention, or change a target.
"""

from copy import deepcopy

import home_base_lamp_intent as intent
from home_base_pair_conflict import Review
from home_base_prepare import encoded, sha

VERSION = "home.offline.lamp-final-conflict.v1"


def build(panel):
    """Also inspect an explicit hold when both reviewers require a power target."""
    # Retain the existing checks on distinct frozen models and their digests,
    # as well as the existing conflict test on two-action plans.
    directions = intent.directions(panel)
    pins = [(net.pair_design, net.pair_digest) for net in panel]
    effects = intent.effects

    def review(record, source):
        room, text, draft = intent._source(record, source)
        if len(draft.steps) == 2:
            previous = directions(record, source)
            binding = sha(encoded([VERSION, previous.binding]))
            return Review(previous.receipt, previous.votes, binding)

        result = deepcopy(source)
        votes = ()
        if (
            source["explicit_preserve"]
            and not source["withdrawn"]
            and intent.audit.quantities.preview.amounts(room, text) is None
            and intent.edits._candidate(room, text, draft)
        ):
            row = effects.encode(room, text)
            votes = tuple(effects.decide(effects.numbers.predict(m, [row])[0]) for m in panel)
            code = votes[0]
            if (
                code == votes[1]
                and code != effects.power.OTHER
                and "preserve" not in effects.power.PAIRS[code]
            ):
                result["plan"].update(route="stop", steps=[], preserve=[], abstained="lamp_hold_conflict")
                result.update(explicit_preserve=[], withdrawn=[])
                intent.audit.quantities.checked(record, result)
        binding = sha(encoded([VERSION, pins, record, source, votes, result]))
        return Review(result, votes, binding)

    return review


def disputed_targets(panel):
    """Compare an extra veto only when the original disputed choice lacks support.

    An offline ablation against the *unmodified* baseline. It runs no new 9B
    question. A matched score can only leave the incoming advice unchanged.
    """
    check = build(panel)

    def review(record, source, trace):
        strict = check(record, source)
        if not strict.votes:
            return strict
        room, text, draft = intent._source(record, source)
        if type(trace) is not dict or trace.get("ms") != source["plan"]["inference_ms"]:
            raise ValueError("invalid_score_receipt")
        choices, _ = intent.audit.checked_power_draft(room, text, trace, final_state=True)
        goals = dict(draft.steps)
        goals.update(dict.fromkeys(draft.preserve, "preserve"))
        result = deepcopy(source)
        if strict.receipt != source:
            contrary = intent.effects.power.PAIRS[strict.votes[0]]
            names = intent.effects.power._targets(room, text)
            for pos, (name, alternative) in enumerate(zip(names, contrary, strict=True), 1):
                if goals[name] == alternative:
                    continue
                if choices[pos] != goals[name] or max(trace["votes"][pos][1]) <= 0.9:
                    result = strict.receipt
                    break
        binding = sha(encoded([VERSION, "disputed", strict.binding, trace, result]))
        return Review(result, strict.votes, binding)

    return review
