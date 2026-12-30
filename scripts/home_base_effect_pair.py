"""Two independent effect checks on a complete, unmodified offline plan.

For a single contact, require *both* models to support its proposed direction.
For other writes test a joint language-task objection, in addition to (never
instead of) the existing purpose, scope, quantity and revision checks.
No authority, message submission or actuation interface.
"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

import home_base_effect_guard as guard
import home_base_span_replay as weights
import torch
from home_base_prepare import encoded, private_path, sha
from home_base_purpose_panel import Checkpoint
from safetensors import safe_open

VERSION = "home.offline.effect-pair.v1"
_DIRECTION = {"agree", "effect_uncertain", "effect_opposite"}
_LANGUAGE = {"effect_withheld", "no_objection"}


@dataclass(frozen=True, repr=False)
class Review:
    receipt: dict
    findings: tuple[str, ...]
    binding: str
    elapsed_ms: float


def _restore(item):
    if type(item) is not Checkpoint:
        raise ValueError("invalid_effect_checkpoint")
    path = private_path(Path(item.path))
    metadata = dict(weights._metadata(item.design, item.chars), version=guard.VERSION)
    weights._verify(path, item.digest)
    with torch.random.fork_rng(devices=[]):
        model = guard.Effect(item.chars)
    expected = model.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != metadata or set(f.keys()) != set(expected):
            raise ValueError("mismatched_effect_checkpoint")
        state = {key: f.get_tensor(key) for key in expected}
        for key, tensor in state.items():
            target = expected[key]
            if (
                tensor.shape != target.shape
                or tensor.dtype != target.dtype
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("invalid_effect_tensor")
        model.load_state_dict(state, strict=True)
    weights._verify(path, item.digest)
    return model.eval().requires_grad_(False)


def _reason(findings):
    if len(findings) == 2 and set(findings) <= _DIRECTION:
        return None if findings == ("agree", "agree") else "contact_effect_conflict"
    if len(findings) == 2 and set(findings) <= _LANGUAGE:
        return "language_effect_conflict" if findings == ("effect_withheld", "effect_withheld") else None
    raise ValueError("inconsistent_effect_reviews")


def build(checkpoints):
    """Load once. Caller supplies independently verified upstream proposals."""
    if type(checkpoints) is not tuple or len(checkpoints) != 2:
        raise ValueError("expected_two_effect_models")
    left, right = models = tuple(_restore(c) for c in checkpoints)
    if checkpoints[0].design == checkpoints[1].design or (
        left.lookup == right.lookup
        and all(torch.equal(a, b) for a, b in zip(left.parameters(), right.parameters(), strict=True))
    ):
        raise ValueError("duplicate_effect_model")
    pins = [(c.design, c.digest) for c in checkpoints]

    def check(record, receipt):
        start = monotonic_ns()
        decision = guard.audit.checked(record, receipt)
        result = deepcopy(receipt)
        findings = ()
        if decision.route == "write":
            findings = tuple(guard.review(record, receipt, model)[1] for model in models)
            reason = _reason(findings)
            if reason:
                result["plan"].update(route="stop", steps=[], preserve=[], abstained=reason)
                result.update(explicit_preserve=[], withdrawn=[])
                guard.audit.checked(record, result)
        binding = sha(encoded([VERSION, pins, receipt, findings, result]))
        return Review(result, findings, binding, (monotonic_ns() - start) / 1e6)

    return check


def wrap(propose, checkpoints):
    """Evaluate the parent once and veto at most the entire proposed write."""
    check = build(checkpoints)

    def run(record):
        source = deepcopy(record)
        parent = propose(source)
        if encoded(record) != encoded(source):
            raise ValueError("changed_effect_request")
        return check(record, parent)

    return run
