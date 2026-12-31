"""Single-forward cancellation trial for an isolated 9B scorer.

The caller provides a complete, current pending history in creation order.
No IDs, permissions, timers, side effects, hidden states or raw margins cross
this boundary. A nonzero position is a proposal about this snapshot only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import home_base_cancel_context as context
import home_base_cancel_learn as learned
import home_base_cancel_reference as reference
import home_base_features as features
import home_base_readout_pack as pack
from home_base_cancel import _check
from home_base_prepare import encoded, private_path, sha


@dataclass(frozen=True)
class Advice:
    position: int
    scoring_ms: int

    @property
    def executed(self):
        return False


@dataclass(frozen=True, repr=False)
class Trial:
    parent: str
    training: str
    models: dict
    wording: context.Context

    def advise(self, text, tasks, room, *, head, score):
        """Use a dedicated, nonconcurrent engine with a single question batch."""
        rows = reference.batch(text, tasks)
        sizes = tuple(len(q["question"]["options"]) for q in rows)
        copies = []

        def capture(module, args):
            _check(module is head and not copies)
            copies.append(features._capture(module, args, sizes))

        hook = head.register_forward_pre_hook(capture)
        try:
            probabilities, ms = score([(q["state"], q["question"]) for q in rows])
        finally:
            hook.remove()
        _check(len(copies) == 1 and type(ms) in (int, float) and math.isfinite(ms) and 0 <= ms <= 120000)
        (review,) = learned.evaluate(
            self.models,
            copies[0].unsqueeze(0),
            [sha(encoded(rows))],
            parent=self.parent,
            training=self.training,
        )
        result = context.compare(text, tasks, room, probabilities, review, self.wording)
        return Advice(result["context"], round(ms))


def load(directory: Path, *, parent, training, heads, wording_digest):
    """Validate all six private readouts by digest and feature contract."""
    _check(not directory.is_symlink() and directory.is_dir())
    private_path(directory)
    _check(type(heads) is dict and heads.keys() == learned.FACES.keys())
    models = {
        name: pack.restore(
            directory / f"role-{name}.private.safetensors",
            heads[name],
            learned.contract(parent, training, name),
        )
        for name in learned.FACES
    }
    path = directory / "heads.private.json"
    _check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 200000)
    payload = path.read_bytes()
    _check(sha(payload) == wording_digest)
    pin, grams, pins = json.loads(payload)
    _check(learned._digest(pin) and type(grams) is list and 0 < len(grams) <= 8192)
    _check(all(type(g) is str and 1 <= len(g) <= 3 for g in grams))
    _check(type(pins) is list and len(pins) == len(context.CLASSES))
    vocab = tuple(grams)
    net = tuple(
        pack.restore(directory / f"{name}.private.safetensors", digest, context.contract(pin, vocab, name))
        for name, digest in zip(context.CLASSES, pins, strict=True)
    )
    return Trial(parent, training, models, context.Context(net, vocab, pin))
