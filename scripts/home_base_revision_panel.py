"""Offline evaluation of partial withdrawals, with exactly one primary score.

Select an entire frozen review configuration before scoring. Both configurations
ask the identical questions. None of the local votes is an operation, a reason
to retry a stopped plan, or an authorization to dispatch.
"""

from dataclasses import replace
from itertools import combinations

import home_base_contrast_preview as contrast
import home_base_pair_review as pair
import home_base_purpose_panel as purpose
from home_base_prepare import encoded, sha

VERSION = "home.offline.revision-panel.v1"


def _consensus(record, revision, scopes, effects):
    """Require two separate lamp names, a single survivor and a matching direction."""
    room = pair.audit.coverage._input(record)
    text = record["text"]
    refs = pair.home._reference_spans(room.devices, text)
    if (
        len(refs) != 2
        or refs[0][2] == refs[1][2]
        or any(dev.kind != "lamp" for _, _, dev in refs)
        or pair.values._sources(room, text) != []
    ):
        return None
    row = pair.direction.effects.encode(room, text)
    mask = pair._role(revision, row)
    if mask not in (1, 2):
        return None
    left, right = scopes
    if any(pair._role(m, row) != mask for m in (left, right)):
        return None
    joint = pair.direction.effects
    code = joint.decide(pair.numbers.predict(effects, [row])[0])
    if code == joint.power.OTHER:
        return None
    ops = joint.power.PAIRS[code]
    if ops[2 - mask] != "preserve" or ops[mask - 1] not in ("on", "off"):
        return None
    return code


def _consistent(record, plan, code):
    if plan["route"] != "write":
        return True
    if len(plan["steps"]) != 1 or len(plan["preserve"]) != 1:
        return False
    item = plan["steps"][0]
    if set(item) != {"device", "operation"} or item["operation"] not in ("on", "off"):
        return False
    room = pair.audit.coverage._input(record)
    decision = pair.home.Decision("write", ((item["device"], item["operation"]),), tuple(plan["preserve"]))
    return pair.direction.effects.power.label(room, record["text"], decision) == code


def _combine(pin, consensus, original, candidate):
    def factory(score):
        before, after = original(score), candidate(score)

        def review(record):
            code = consensus(record)
            if code is None:
                return before(record)
            result = after(record)
            receipt = pair.cli._checked(record, result)
            plan = receipt["plan"]
            if not _consistent(record, plan, code):
                stop = dict(
                    plan, route="stop", steps=[], preserve=[], abstained="revision_consensus_conflict"
                )
                receipt = dict(receipt, plan=stop, explicit_preserve=[], withdrawn=[])
            binding = sha(encoded([pin, result.binding, code, receipt]))
            final = replace(result, receipt=receipt, binding=binding)
            pair.cli._checked(record, final)
            return final

        return review

    return factory


def experiment(
    parent,
    select,
    opts,
    edits,
    previous,
    guard,
    address,
    *,
    scope,
    effects,
    revision_effects,
    reviewers,
    checks,
):
    """Supply pinned raw head pairs and three verified purpose checkpoints."""
    models = opts["models"]
    revision = models["heads"]["revision"]
    if getattr(revision, "revision_only", None) is not True or revision.training:
        raise ValueError("expected_revision_model")
    if type(reviewers) is not tuple or len(reviewers) != 2 or reviewers[0][1] == reviewers[1][1]:
        raise ValueError("expected_two_scope_updates")
    revised = tuple(pair._restore(m, *item) for m, item in zip(models["scope"][:2], reviewers, strict=True))
    for a, b in combinations((*models["scope"], *revised), 2):
        contrast._check_models(a, b)
    final = pair._restore(models["power"], *revision_effects)
    pair.direction.check_model(final)
    check = purpose.build(checks)
    base, normal = pair.experiment(
        parent, select, opts, edits, previous, guard, address, scope=scope, effects=effects
    )
    pin = sha(
        encoded(
            [
                VERSION,
                base,
                [x[1] for x in reviewers],
                revision_effects[1],
                [(x.design, x.digest) for x in checks],
            ]
        )
    )

    def choose(record, trace):
        prev, arms = select(record, trace)
        chosen = prev["models"]
        return dict(prev, models=dict(chosen, scope=(*revised, chosen["scope"][2]))), arms

    _, candidate = pair.experiment(
        pin, choose, opts, edits, check, guard, address, scope=scope, effects=revision_effects
    )

    def consensus(record):
        return _consensus(record, revision, revised, final)

    return pin, _combine(pin, consensus, normal, candidate)
