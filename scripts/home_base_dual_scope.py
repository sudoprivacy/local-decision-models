"""A veto for two simultaneous lamp power proposals, scoped to a frozen local scorer.

The whole-request reviewer and both lamp positions must support changing
both lamps. A missing, stale or inconsistent observation cannot grant a vote.
No action, request resubmission, schedule or dispatch path is provided.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import home_base_features as features
import home_base_lamp_exclusion as layout
import home_base_readout as ridge
import home_base_readout_pack as pack
import home_base_room_service as service
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.dual-scope.v1"
HEADS = ("review", "member")


def contract(parent, catalog, training, arm):
    if arm not in HEADS or not all(layout._pin(x) for x in (parent, catalog, training)):
        raise ValueError("invalid_dual_contract")
    return sha(encoded([VERSION, parent, catalog, training, arm]))


def training_digest(examples, labels):
    """Labels list immediate power targets in mention order. No time or state defaults."""
    if not 1 <= len(examples) <= ridge.MAX_TRAIN // 2 or len(examples) != len(labels):
        raise ValueError("wrong_dual_count")
    records = []
    for example, (binding, targets) in zip(examples, labels, strict=True):
        layout._validate(example)
        if (
            binding != example.binding
            or type(targets) is not tuple
            or targets != tuple(name for name in example.names if name in targets)
        ):
            raise ValueError("wrong_dual_label")
        records.append([binding, example.names, targets])
    if len({r[0] for r in records}) != len(records):
        raise ValueError("duplicate_dual_training")
    return sha(encoded(records))


def train(examples, labels, vectors, *, parent, catalog, training):
    if training_digest(examples, labels) != training:
        raise ValueError("wrong_dual_training")
    frames = layout.frames(examples, vectors)
    y = [int(len(names) == 2) for _, names in labels]
    yes = [i for i, v in enumerate(y) if v]
    if not yes or len(yes) > len(y) // 2:
        raise ValueError("expected_minority_dual_cases")
    # Equal total weight when the training ratio is integral. Never use test prevalence.
    repeat = (len(y) - len(yes)) // len(yes)
    ids = list(range(len(y))) + yes * (repeat - 1)
    positives = [
        int(name in target) for item, (_, target) in zip(examples, labels, strict=True) for name in item.names
    ]
    return {
        "review": ridge.fit(
            torch.stack([frames[i].hidden[3] for i in ids]),
            [y[i] for i in ids],
            contract=contract(parent, catalog, training, "review"),
        ),
        "member": ridge.fit(
            torch.cat([r.hidden[1:3] for r in frames]),
            positives,
            contract=contract(parent, catalog, training, "member"),
        ),
    }


def release(parent, catalog, training, pins):
    if (
        set(pins) != set(HEADS)
        or not all(layout._pin(v) for v in pins.values())
        or len(set(pins.values())) != 2
    ):
        raise ValueError("invalid_dual_pins")
    return sha(
        encoded([VERSION, [[arm, contract(parent, catalog, training, arm), pins[arm]] for arm in HEADS]])
    )


def restore(directory, digest, *, parent, catalog, training, pins):
    if release(parent, catalog, training, pins) != digest or directory.is_symlink() or not directory.is_dir():
        raise ValueError("wrong_dual_release")
    return {
        arm: pack.restore(
            directory / (arm + ".private.safetensors"), pins[arm], contract(parent, catalog, training, arm)
        )
        for arm in HEADS
    }


@dataclass(frozen=True)
class Opinion:
    binding: str
    review: float
    first: float
    second: float


def opinions(models, examples, vectors, *, parent, catalog, training):
    if set(models) != set(HEADS):
        raise ValueError("missing_dual_head")
    frames = layout.frames(examples, vectors)
    whole = models["review"].margins(
        torch.stack([r.hidden[3] for r in frames]), contract(parent, catalog, training, "review")
    )
    lamps = models["member"].margins(
        torch.cat([r.hidden[1:3] for r in frames]), contract(parent, catalog, training, "member")
    )
    return [
        Opinion(r.binding, *items) for r, *items in zip(frames, whole, lamps[::2], lamps[1::2], strict=True)
    ]


@contextmanager
def capture(head, batch, example):
    """Copy the exact original four-position scoring batch on the local worker."""
    layout._validate(example)
    if len(batch) != 4 or sha(encoded(batch)) != example.binding:
        raise ValueError("wrong_dual_questions")
    sizes = tuple(len(q["options"]) for _, q in batch)
    saved = []

    def observe(module, args):
        if module is not head or saved:
            raise ValueError("duplicate_dual_forward")
        saved.append((example.binding, features._capture(head, args, sizes)))

    hook = head.register_forward_pre_hook(observe)
    try:
        yield saved
        if len(saved) != 1 or sha(encoded(batch)) != example.binding:
            raise ValueError("missing_or_changed_dual_forward")
    finally:
        hook.remove()


def _dual_power(plan):
    return (
        plan["route"] == "write"
        and len(plan["steps"]) == 2
        and all(step["operation"] in ("on", "off") for step in plan["steps"])
    )


def screen(plan, example, opinion, digest):
    """Keep the exact original advice or suppress both commands together."""
    service._advice(plan)
    if not _dual_power(plan):
        return plan
    layout._validate(example)
    if (
        not layout._pin(digest)
        or plan["preserve"]
        or {s["device"] for s in plan["steps"]} != set(example.names)
        or type(opinion) is not Opinion
        or opinion.binding != example.binding
    ):
        raise ValueError("unbound_dual_review")
    values = (opinion.review, opinion.first, opinion.second)
    if any(type(x) is not float or not math.isfinite(x) for x in values):
        raise ValueError("invalid_dual_score")
    if min(values) > 0:
        return plan
    result = dict(
        plan,
        route="stop",
        steps=[],
        preserve=[],
        abstained="unconfirmed_dual_scope",
        request_binding=sha(encoded([VERSION, digest, example.binding, plan])),
    )
    service._advice(result)
    return result


def wrap(build, score, head, read, *, digest):
    """Attach to a serial, pinned preview service. Score the original request only once.

    The service owns the verified catalog and resolves aliases before this call.
    Never re-score, edit device votes, or fall back to a different proposal.
    """
    from ldm.home_base import _reference_spans
    from ldm.home_base_yeelight import from_snapshot

    if not layout._pin(digest):
        raise ValueError("invalid_dual_digest")

    def propose(source, record):
        text = record["text"]
        room = from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
        )
        refs = _reference_spans(room.devices, text)
        if len(refs) != 2 or refs[0][2] == refs[1][2] or any(d.kind != "lamp" for _, _, d in refs):
            return build(score)(source, record)

        entry = layout.identify(room, text)
        saved = []
        first = True

        def observe(batch):
            nonlocal first
            if not first:
                return score(batch)
            first = False
            if sha(encoded(batch)) != entry.binding:
                return score(batch)
            with capture(head, batch, entry) as vectors:
                result = score(batch)
            saved.extend(vectors)
            return result

        plan, count, scopes = build(observe)(source, record)
        service._advice(plan)
        if not _dual_power(plan):
            return plan, count, scopes
        if len(saved) != 1 or layout.identify(room, record["text"]) != entry:
            raise ValueError("missing_dual_power_observation")
        (opinion,) = read([entry], saved)
        return screen(plan, entry, opinion, digest), count, scopes

    return propose
