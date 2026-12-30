"""Compare three frozen sentence classifiers against the same private offline advice.

Any disagreement of all three is unresolved. This experiment cannot revive
stops or transfer decisions and has no hardware or credential interface.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import monotonic_ns

import home_base_request_purpose as purpose
import home_base_span_replay as weights
import torch
from home_base_prepare import private_path
from safetensors import safe_open


@dataclass(frozen=True, repr=False)
class Checkpoint:
    path: Path
    digest: str
    design: str
    chars: tuple[str, ...]


def restore(item):
    """Verify the vocabulary, training design and bytes before loading fixed CPU tensors."""
    if type(item) is not Checkpoint:
        raise ValueError("invalid_purpose_receipt")
    path = private_path(Path(item.path))
    expected = dict(weights._metadata(item.design, item.chars), version=purpose.VERSION)
    weights._verify(path, item.digest)
    with torch.random.fork_rng(devices=[]):
        model = purpose.Purpose(item.chars)
    reference = model.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != expected or set(f.keys()) != set(reference):
            raise ValueError("mismatched_purpose_receipt")
        state = {}
        for key, target in reference.items():
            t = f.get_tensor(key)
            if t.shape != target.shape or t.dtype != target.dtype or not torch.isfinite(t).all():
                raise ValueError("invalid_purpose_weights")
            state[key] = t
        model.load_state_dict(state, strict=True)
    weights._verify(path, item.digest)
    return model.eval().requires_grad_(False)


def majority(votes):
    if (
        type(votes) is not tuple
        or len(votes) != 3
        or any(v not in (*purpose.ROLES, "undecided") for v in votes)
    ):
        raise ValueError("invalid_purpose_votes")
    a, b, c = votes
    return a if a == b or a == c else b if b == c else "undecided"


def build(checkpoints):
    """Return a private trace reviewer. Stick to one fixed panel for an entire export."""
    if type(checkpoints) is not tuple or len(checkpoints) != 3:
        raise ValueError("expected_three_purpose_models")
    panel = tuple(restore(c) for c in checkpoints)
    if len({c.design for c in checkpoints}) != 3:
        raise ValueError("duplicate_purpose_design")
    for left, right in combinations(panel, 2):
        if left.lookup == right.lookup and all(
            torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters(), strict=True)
        ):
            raise ValueError("duplicate_purpose_model")

    def check(record, receipt):
        start = monotonic_ns()
        first, vote = purpose.review(record, receipt, panel[0])
        if vote == "not_applicable":
            return first, (), (monotonic_ns() - start) / 1e6
        room = purpose.coverage._input(record)
        row = purpose.spans.encode(room, record["text"])
        votes = (vote, *(model.predict([row])[0] for model in panel[1:]))
        reason = majority(votes)
        reviewed = deepcopy(receipt)
        if reason != purpose.ROLES[purpose.NEUTRAL]:
            reviewed["plan"].update(route="stop", steps=[], preserve=[], abstained=reason)
            reviewed.update(explicit_preserve=[], withdrawn=[])
        return reviewed, votes, (monotonic_ns() - start) / 1e6

    return check
