"""Offline task-purpose readout for two named lamps with opposite power goals.

Reuse the first and final positions of one frozen room scoring batch. Training
pairs contrast immediate delegation with speech about the same operation.
There is no hardware capability and no way to introduce a new proposal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import home_base_dual_scope as dual
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.paired-delegation.v1"
POSITIONS = {"intent": (0,), "review": (3,), "joint": (0, 3)}


def freeze(pairs, reserved):
    """Bind ordered (do, discuss) pairs and an unlabeled, disjoint evaluation set."""
    if not 1 <= len(pairs) <= dual.ridge.MAX_TRAIN // 2 or not 1 <= len(reserved) <= dual.ridge.MAX_ROWS:
        raise ValueError("invalid_delegation_split")
    seen = set()
    families = {}

    def checked(item):
        dual.layout._validate(item)
        if item.binding in seen:
            raise ValueError("repeated_delegation_example")
        seen.add(item.binding)
        return [item.binding, item.names, item.family]

    training = []
    for direct, indirect in pairs:
        training.append([checked(direct), checked(indirect)])
        if direct.names != indirect.names:
            raise ValueError("different_delegation_devices")
        for entry, label in ((direct, True), (indirect, False)):
            if families.setdefault(entry.family, label) != label:
                raise ValueError("contradictory_delegation_family")
    held = [checked(item) for item in reserved]
    if any(item.family in families for item in reserved):
        raise ValueError("overlapping_delegation_family")
    return sha(encoded([VERSION, training, held]))


def contract(parent, catalog, split, arm):
    if arm not in POSITIONS or not all(dual.layout._pin(d) for d in (parent, catalog, split)):
        raise ValueError("invalid_delegation_contract")
    return sha(encoded([VERSION, parent, catalog, split, arm, POSITIONS[arm]]))


def _inputs(frames, arm):
    return torch.stack([torch.cat([frame.hidden[i] for i in POSITIONS[arm]]) for frame in frames])


def train(pairs, reserved, vectors, *, parent, catalog, split, arm="joint"):
    """Only training vectors are accepted, interleaved in the frozen pair order."""
    expected = contract(parent, catalog, split, arm)
    if freeze(pairs, reserved) != split:
        raise ValueError("changed_delegation_split")
    frames = dual.layout.frames([r for pair in pairs for r in pair], vectors)
    return dual.ridge.fit(_inputs(frames, arm), [1, 0] * len(pairs), contract=expected)


@dataclass(frozen=True)
class Opinion:
    binding: str
    contract: str
    margin: float


def opinions(model, examples, vectors, *, parent, catalog, split, arm="joint"):
    expected = contract(parent, catalog, split, arm)
    frames = dual.layout.frames(examples, vectors)
    values = model.margins(_inputs(frames, arm), expected)
    return [Opinion(r.binding, expected, v) for r, v in zip(frames, values, strict=True)]


def would_withhold(plan, example, opinion, expected):
    """Only veto a complete, opposed proposal for these lamps. False is not authorization."""
    dual.service._advice(plan)
    if (
        plan["route"] != "write"
        or len(plan["steps"]) != 2
        or {s["operation"] for s in plan["steps"]} != {"on", "off"}
    ):
        return False
    dual.layout._validate(example)
    if (
        plan["preserve"]
        or {s["device"] for s in plan["steps"]} != set(example.names)
        or not dual.layout._pin(expected)
        or type(opinion) is not Opinion
        or opinion.contract != expected
        or opinion.binding != example.binding
        or type(opinion.margin) is not float
        or not math.isfinite(opinion.margin)
    ):
        raise ValueError("unbound_delegation_review")
    return opinion.margin <= 0


def review_recording(model, vector, request, answer, text, source, *, parent, catalog, split, arm="joint"):
    """Join one private capture to its checked room response without another forward.

    This study uses canonical, named lamps only. Refuse aliases and alternate
    scoring layouts rather than borrowing an opinion from another spelling.
    """
    import home_base_mixed_provider as provider

    from ldm.home_base_yeelight import from_snapshot

    doc, plan = provider.office.session_advice(
        request, answer, text, source, catalog, parent, **provider.FLAGS
    )
    if answer["batches"] != 1 or answer["scope_batches"] != 0:
        raise ValueError("unexpected_delegation_layout")
    room = from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    example = dual.layout.identify(room, text)
    settings = dict(parent=parent, catalog=catalog, split=split, arm=arm)
    (opinion,) = opinions(model, [example], [vector], **settings)
    return opinion, would_withhold(plan, example, opinion, contract(**settings))
