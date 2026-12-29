"""Local character n-gram comparison for the offline request-scope experiment.

Vocabulary entries can contain fragments of private requests. Keep them and the
weights together outside Git. No word list, action mapping or device execution.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from itertools import chain

import home_base_active_roles as roles
import home_base_target_spans as spans
import torch
from torch import nn

VERSION = "home.request.scope.linear.v1"
MAX_TERMS = 50_000


def _windows(row):
    if type(row) is not roles.Input or not 1 <= len(row.sequence.symbols) <= 300:
        raise ValueError("invalid_scope_input")
    # Character tokens are one character. Keep numeric role markers disjoint
    # from literal digits and use separate sentence boundaries.
    body = tuple(c if type(c) is str else f"#{c}" for c in row.sequence.symbols)
    keys = ("^BEGIN", *body, "^END")
    for width in range(1, 6):
        for i in range(len(keys) - width + 1):
            yield keys[i : i + width]


def _check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("training_deadline")


def _vocabulary(records, deadline):
    counts = Counter()
    for row, _ in records:
        _check_time(deadline)
        # Count support in distinct examples. Repeating a phrase in one
        # request should not add it to the vocabulary.
        counts.update(set(_windows(row)))
        if len(counts) > 10 * MAX_TERMS:
            raise ValueError("too_many_candidate_terms")
    return tuple(sorted(key for key, count in counts.items() if count >= 3))


class Classifier(nn.Module):
    def __init__(self, terms):
        super().__init__()
        if not 1 <= len(terms) <= MAX_TERMS or any(
            type(term) not in (tuple, list)
            or not 1 <= len(term) <= 5
            or any(type(t) is not str or not t for t in term)
            for term in terms
        ):
            raise ValueError("invalid_scope_vocabulary")
        self.lookup = {tuple(term): i for i, term in enumerate(terms)}
        if len(self.lookup) != len(terms):
            raise ValueError("duplicate_scope_terms")
        self.projection = nn.EmbeddingBag(len(terms), 4, mode="sum", device="cpu")
        nn.init.zeros_(self.projection.weight)
        self.bias = nn.Parameter(torch.zeros(4, device="cpu"))

    def _indices(self, row):
        return [self.lookup[k] for k in _windows(row) if k in self.lookup]

    def forward(self, rows):
        ids = torch.tensor(list(chain.from_iterable(rows)), dtype=torch.long, device="cpu")
        lengths = torch.tensor([len(row) for row in rows], dtype=torch.long, device="cpu")
        offsets = lengths.cumsum(0) - lengths
        scale = lengths.clamp_min(1).float().sqrt()[:, None]
        return self.projection(ids, offsets) / scale + self.bias

    @torch.inference_mode()
    def predict(self, rows):
        if self.training:
            raise ValueError("evaluation_mode_required")
        if not 1 <= len(rows) <= spans.MAX_BATCH:
            raise ValueError("invalid_batch")
        probs = self([self._indices(row) for row in rows]).softmax(-1)
        if not probs.isfinite().all().item():
            raise ValueError("invalid_role_scores")
        return [tuple(scores) for scores in probs.tolist()]


def fit(records, *, seed, steps, size, seconds):
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        not 1 <= len(records) <= spans.MAX_ROWS
        or any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 1 <= size <= spans.MAX_BATCH
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_limits")
    if any(type(y) is not int for _, y in records) or {y for _, y in records} != set(range(4)):
        raise ValueError("invalid_role_supervision")
    deadline = time.monotonic() + seconds
    terms = _vocabulary(records, deadline)
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Classifier(terms)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.06, weight_decay=0.02)
        loss_fn = nn.CrossEntropyLoss()
        encoded = []
        for row, y in records:
            _check_time(deadline)
            encoded.append((model._indices(row), y))
        for _ in range(steps):
            _check_time(deadline)
            sample = rng.choices(encoded, k=size)
            logits = model([x for x, _ in sample])
            loss = loss_fn(logits, torch.tensor([y for _, y in sample], dtype=torch.long, device="cpu"))
            if not torch.isfinite(loss):
                raise ValueError("invalid_role_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        _check_time(deadline)
    return model.eval(), terms
