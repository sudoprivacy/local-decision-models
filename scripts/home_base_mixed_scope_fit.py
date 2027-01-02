"""Bounded tuning for first-mention scope on mixed lighting requests. Offline only."""

import random
import time
from copy import deepcopy

import home_base_active_roles as roles
import home_base_contrast_preview as contrast
import home_base_request_purpose as purpose
import torch
from home_base_prepare import encoded, sha

VERSION = "home.mixed.scope.fit.v1"


def fingerprint(row):
    """Ignore device identity, ordinal digits, spacing and punctuation for exclusions."""
    if type(row) is not roles.Input:
        raise ValueError("invalid_scope_input")
    return tuple(
        roles.spans.DIGIT if token in tuple("零一二三四五六七八九") else token
        for token in purpose.pattern(row.sequence)
    )


def fit(parent, samples, held, *, seed, steps, size, seconds):
    """Preserve the parent vocabulary so the same upstream validation can be used."""
    if type(parent) is not roles.RoleHead or parent.training or getattr(parent, "revision_only", False):
        raise ValueError("expected_frozen_scope")
    if (
        torch.get_num_threads() != 1
        or any(type(x) is not int for x in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1000
        or not 1 <= size <= roles.spans.MAX_BATCH
        or not 1 <= seconds <= 180
        or not 1 <= len(samples) <= roles.spans.MAX_ROWS
        or not 1 <= len(held) <= roles.spans.MAX_ROWS
    ):
        raise ValueError("invalid_scope_limits")
    excluded = {fingerprint(row) for row in held}
    seen = {}
    for row, label in samples:
        key = fingerprint(row)
        if key in excluded or key in seen or type(label) is not int or label not in range(4):
            raise ValueError("invalid_or_repeated_scope_sample")
        seen[key] = label
    if set(seen.values()) != set(range(4)):
        raise ValueError("incomplete_scope_training")
    deadline = time.monotonic() + seconds
    rng = random.Random(seed)
    model = deepcopy(parent).train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("mixed_scope_deadline")
            batch = rng.choices(samples, k=size)
            idx, lengths, positions = roles._inputs([r for r, _ in batch], model.lookup)
            idx.masked_fill_(
                (idx >= roles.spans.FIRST) & (torch.rand(idx.shape, device="cpu") < 0.05), roles.spans.UNKNOWN
            )
            logits = model(idx, lengths, positions)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor([y for _, y in batch], device="cpu")
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_scope_loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    if time.monotonic() >= deadline:
        raise TimeoutError("mixed_scope_deadline")
    model.eval().requires_grad_(False)
    contrast._check_models(parent, model)
    design = sha(
        encoded(
            [
                VERSION,
                seed,
                steps,
                size,
                seconds,
                [(r.sequence.symbols, r.first, r.second, y) for r, y in samples],
            ]
        )
    )
    return model, design
