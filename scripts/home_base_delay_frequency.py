"""Offline frequency check for proposed *single relative delays*.

This head uses existing whole-turn features. Its only possible effect is to
withhold an otherwise eligible preview. A declined single delay stays with
the planner: it is not an instruction to cancel a schedule or stop a device.
Do not return the vectors or margins in a worker or web response.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager

import home_base_features as features
import home_base_readout as readout
import torch
from home_base_prepare import encoded, sha
from home_base_turn import review_question

VERSION = "single_or_repeated.v1"
ARMS = ("intent", "review")


def contract(parent, update, catalog, arm, training):
    """Bind to the exact catalog, room stack, readout position and training split."""
    if arm not in ARMS or any(
        type(p) is not str or not re.fullmatch("[0-9a-f]{64}", p) for p in (parent, update, catalog, training)
    ):
        raise ValueError("invalid_frequency_contract")
    return sha(encoded([VERSION, parent, update, catalog, arm, training]))


@contextmanager
def capture(head, rows, text):
    """Observe the first full, unmodified room batch, never a later timing batch."""
    if not 3 <= len(rows) <= 4:
        raise ValueError("wrong_frequency_batch")
    state, last = rows[-1]
    if (
        type(text) is not str
        or not text.strip()
        or state.get("用户原话") != text
        or any(r.get("用户原话") != text for r, _ in rows)
        or last != review_question(state)["question"]
    ):
        raise ValueError("wrong_frequency_question")
    sizes = tuple(len(question["options"]) for _, question in rows)
    before = sha(encoded(rows))
    copies = []

    def sample(module, args):
        if copies or module is not head:
            raise ValueError("unexpected_frequency_forward")
        vector = features._capture(module, args, sizes)
        copies.append(vector[[0, -1]].clone())

    handle = head.register_forward_pre_hook(sample)
    try:
        yield copies
        if len(copies) != 1 or sha(encoded(rows)) != before:
            raise ValueError("missing_or_mutated_frequency_input")
    finally:
        handle.remove()


def _select(values, arm):
    if (
        arm not in ARMS
        or not isinstance(values, torch.Tensor)
        or values.ndim != 3
        or values.shape[1] != len(ARMS)
        or values.layout != torch.strided
        or values.device.type != "cpu"
        or not values.is_floating_point()
        or not torch.isfinite(values).all().item()
    ):
        raise ValueError("invalid_frequency_features")
    return values[:, ARMS.index(arm), :]


def train(features, examples, *, parent, update, catalog, arm):
    """Examples contain synthetic text, a one-off flag and a template family identifier."""
    if not isinstance(examples, list) or not examples:
        raise ValueError("empty_frequency_training")
    seen = set()
    pairs = {}
    for split, text, label, family in examples:
        if (
            split != "train"
            or type(text) is not str
            or not text.strip()
            or text in seen
            or type(family) is not int
            or family < 0
            or type(label) is not int
            or label not in (0, 1)
        ):
            raise ValueError("invalid_frequency_training")
        seen.add(text)
        pair = pairs.setdefault(family, [0, 0])
        pair[label] += 1
    if any(a != b for a, b in pairs.values()):
        raise ValueError("unpaired_frequency_family")
    key = contract(parent, update, catalog, arm, sha(encoded(examples)))
    return readout.fit(_select(features, arm), [row[2] for row in examples], contract=key)


def margins(model, features, *, parent, update, catalog, arm, training):
    key = contract(parent, update, catalog, arm, training)
    return model.margins(_select(features, arm), key)


def screen(proposal, margin):
    """Keep a verified relative delay as-is or withhold it. Never create a plan."""
    if type(margin) not in (float, int) or not math.isfinite(margin):
        raise ValueError("invalid_frequency_margin")
    if proposal is None:
        return None
    from ldm.mentor.privacy import Plan, Step

    if not isinstance(proposal, Plan) or len(proposal.steps) != 1:
        raise ValueError("not_a_single_delay")
    (step,) = proposal.steps
    if (
        not isinstance(step, Step)
        or step.action not in ("delay_on", "delay_off")
        or type(step.value) is not int
        or not 1 <= step.value <= 86400
        or len(proposal.preserve) > 1
        or step.target in proposal.preserve
    ):
        raise ValueError("not_a_single_delay")
    return proposal if margin > 0 else None
