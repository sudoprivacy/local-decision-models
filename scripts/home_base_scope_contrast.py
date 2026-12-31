"""Offline continuation of the local scope models on matched scope contrasts.

The primary 9B and the separate revision model remain frozen. No parsing of
user wording, training material, ground truth or devices at inference time.
"""

import random
import time
from copy import deepcopy

import home_base_effects_contrast as contrast
import home_base_role_numbers as numbers
import torch
from torch.nn import functional as F

roles = numbers.roles
VERSION = "home.offline.scope-contrast.v1"
# Both requested (plain, restrictive negation in each order, omission negation),
# only the first, only the second, cancellation, and no actionable pair.
LABELS = (roles.BOTH,) * 4 + (roles.FIRST_ONLY, roles.SECOND_ONLY, roles.NEITHER, roles.NEITHER)
NEW, OLD = 32, 32


def _require(ok):
    if not ok:
        raise ValueError("invalid_scope_contrast")


def _validate(anchors, contrasts, held):
    limit = numbers.spans.MAX_ROWS
    _require(OLD <= len(anchors) <= limit and 0 < len(held) <= limit)
    _require(0 < len(contrasts) <= limit and len(contrasts) % NEW == 0)
    exclude = {contrast._key(row) for row in held}
    seen = set()
    for rows in (anchors, contrasts):
        for i, (row, label) in enumerate(rows):
            key = contrast._key(row)
            _require(type(label) is int and 0 <= label < 4 and key not in exclude)
            if rows is contrasts:
                _require(label == LABELS[i % len(LABELS)] and key not in seen)
            seen.add(key)


def fit(parent, anchors, contrasts, held, *, seed, epochs, seconds):
    """Train a copy on single-thread CPU, with old supervision and teacher logits."""
    _require(torch.get_num_threads() == 1)
    _require(type(parent) is roles.RoleHead and not parent.training)
    _require(not getattr(parent, "revision_only", False))
    _require(all(x.device.type == "cpu" and torch.isfinite(x).all().item() for x in parent.parameters()))
    _require(all(type(x) is int for x in (epochs, seconds, seed)))
    _require(1 <= epochs <= 8 and 1 <= seconds <= 300 and 0 <= seed < 2**31)
    _require(len(contrasts) * epochs <= 1200 * NEW)
    deadline = time.monotonic() + seconds
    _validate(anchors, contrasts, held)
    model = deepcopy(parent).train().requires_grad_(True)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.001)
    for _ in range(epochs):
        ordered = rng.sample(contrasts, len(contrasts))
        for start in range(0, len(ordered), NEW):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            rows, values = zip(*(rng.sample(anchors, OLD) + ordered[start : start + NEW]), strict=True)
            x = roles._inputs(rows, model.lookup)
            y = torch.tensor(values, dtype=torch.long, device="cpu")
            with torch.no_grad():
                teacher = parent(*roles._inputs(rows[:OLD], parent.lookup))
            logits = model(*x)
            prior = F.kl_div(
                (logits[:OLD] / 2).log_softmax(-1), (teacher / 2).softmax(-1), reduction="batchmean"
            )
            loss = (
                F.cross_entropy(logits[OLD:], y[OLD:])
                + 0.55 * F.cross_entropy(logits[:OLD], y[:OLD])
                + 0.45 * prior
            )
            _require(torch.isfinite(loss).item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    _require(all(torch.isfinite(x).all().item() for x in model.parameters()))
    if time.monotonic() >= deadline:
        raise TimeoutError("training_deadline")
    return model.eval().requires_grad_(False)
