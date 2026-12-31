"""Learn the original operation of a named reservation from paired wording.

This is an offline ablation. Registered lamp names are replaced by one slot
before learning. The vocabulary contains only grams that change within at
least one training triple. The 9B supplies intent, reference, order and timing.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_cancel_reference as reference
import home_base_cancel_review as review
import home_base_readout as ridge
import torch
from home_base_cancel import _check
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.cancel.slot.v1"
CLASSES = ("none", "on", "off")


def mask(room, text):
    home._text(text, 300)
    _check(type(room) is home.Room)
    spans = home._reference_spans(room.devices, text)
    if len(spans) != 1 or spans[0][2].kind != "lamp":
        return None
    left, right, _ = spans[0]
    return text[:left] + "\0" + text[right:]


def _grams(masked):
    _check(type(masked) is str and 1 <= len(masked) <= 300 and masked.count("\0") == 1)
    return {masked[i : i + n] for n in (1, 2, 3) for i in range(len(masked) - n + 1)}


def _matrix(rows, vocabulary):
    _check(0 < len(rows) <= ridge.MAX_ROWS and 0 < len(vocabulary) <= ridge.MAX_WIDTH)
    return torch.tensor([[int(g in row) for g in vocabulary] for row in rows], dtype=torch.float64)


def contract(training, vocabulary, kind):
    _check(kind in CLASSES and type(vocabulary) is tuple and vocabulary == tuple(sorted(set(vocabulary))))
    return sha(encoded([VERSION, CLASSES, training, vocabulary, kind]))


@dataclass(frozen=True, repr=False)
class Context:
    models: tuple
    vocabulary: tuple
    training: str

    def direction(self, masked):
        _check(len(self.models) == len(CLASSES))
        x = _matrix([_grams(masked)], self.vocabulary)
        values = [
            m.margins(x, contract(self.training, self.vocabulary, k))[0]
            for m, k in zip(self.models, CLASSES, strict=True)
        ]
        best = max(values)
        if values.count(best) != 1:
            return None
        return CLASSES[values.index(best)]


def fit(triples, *, held, training):
    """Use only matched, distinct phrases. Never look up words in an action dictionary."""
    _check(
        type(triples) is list
        and 1 <= len(triples) <= ridge.MAX_TRAIN // 3
        and sha(encoded(triples)) == training
    )
    _check(type(held) in (set, frozenset) and held)
    used = set()
    varying = set()
    rows = []
    for group in triples:
        _check(type(group) is list and len(group) == 3)
        grams = [_grams(s) for s in group]
        _check(len(set(group)) == 3 and not used.intersection(group) and not held.intersection(group))
        used.update(group)
        varying.update(set.union(*grams) - set.intersection(*grams))
        rows.extend(grams)
    vocab = tuple(sorted(varying))
    x = _matrix(rows, vocab)
    models = tuple(
        ridge.fit(
            x, [int(k == label) for _ in triples for label in CLASSES], contract=contract(training, vocab, k)
        )
        for k in CLASSES
    )
    return Context(models, vocab, training)


def compare(text, tasks, room, probabilities, learned, context):
    """An auxiliary direction may narrow a missing field. It cannot change a direction."""
    result = review.compare(text, tasks, room, probabilities, learned)
    masked = mask(room, text)
    if masked is None:
        return dict(result, context=result["veto"])
    base = reference.compare(text, tasks, probabilities, room)
    direction = context.direction(masked)
    if (
        learned.cancel <= 0
        or direction is None
        or base["power"] not in ("none", direction)
        or base["reference"] != "name"
    ):
        return dict(result, context=0)
    votes = [base["intent"], base["order"], base["reference"], direction, base["timing"]]
    item = reference._resolve(text, tasks, votes, room)["proposal"]
    return dict(result, context=item if base["proposal"] in (0, item) else 0)
