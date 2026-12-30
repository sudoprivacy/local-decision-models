"""Offline contrast training for a named request that may still be outstanding.

Each family changes the status of one or two unregistered mentions. The
context comes from labelled text, never a runtime verb or device allowlist.
Only the existing three token labels are learned. Inference is unchanged.
"""

from __future__ import annotations

import random
import time
from itertools import product

import home_base_span_continue as replay
import home_base_target_spans as spans
import torch
from torch.nn import functional as F


def _example(row, annotations):
    if type(row) is not spans.Row or not 1 <= len(row.symbols) <= 300 or len(row.symbols) != len(row.offsets):
        raise ValueError("invalid_span_row")
    cursor = 0
    for token, (start, end) in zip(row.symbols, row.offsets, strict=True):
        if (
            type(start) is not int
            or type(end) is not int
            or start != cursor
            or not start < end <= 300
            or (not spans._known(token) and end != start + 1)
        ):
            raise ValueError("invalid_span_offsets")
        cursor = end
    return row, spans.labels(row, annotations)


def _family(records):
    """Return matched rows and per-position indices for the two sides of each edit."""
    if len(records) not in (2, 4):
        raise ValueError("incomplete_span_family")
    width = len(records) // 2
    examples = []
    states = {}
    shape = None
    for row, marks in records:
        examples.append(_example(row, marks))
        if len(marks) != width:
            raise ValueError("expected_mark_for_each_target")
        state = tuple(m[2] for m in marks)
        names = tuple(t for t in row.symbols if spans._known(t))
        selected = []
        for lo, hi, _ in marks:
            selected.append(tuple(i for i, (a, b) in enumerate(row.offsets) if lo <= a and b <= hi))
        surfaces = tuple(tuple(row.symbols[i] for i in group) for group in selected)
        if not all(surfaces) or (shape is not None and shape != (names, surfaces)):
            raise ValueError("unmatched_span_targets")
        shape = (names, surfaces)
        states[state] = (len(examples) - 1, selected)
    if set(states) != set(product((spans.EXTRA, spans.CONTEXT), repeat=width)):
        raise ValueError("missing_target_contrast")
    edges = []
    for state, (first, positive) in states.items():
        for k, label in enumerate(state):
            if label == spans.EXTRA:
                other = state[:k] + (spans.CONTEXT,) + state[k + 1 :]
                second, negative = states[other]
                edges.extend((first, i, second, j) for i, j in zip(positive[k], negative[k], strict=True))
    return examples, edges


def _prepare(previous, families, held):
    n = len(previous) + sum(len(group) for group in families)
    if not previous or not families or not 1 <= n <= spans.MAX_ROWS or not held:
        raise ValueError("invalid_span_training_split")
    prior = [_example(*record) for record in previous]
    if {tag for _, y in prior for tag in y} != {spans.PLAIN, spans.EXTRA, spans.CONTEXT}:
        raise ValueError("incomplete_span_replay")
    from home_base_request_purpose import pattern

    forbidden = {pattern(row) for row in held}
    if any(pattern(row) in forbidden for row, _ in prior):
        raise ValueError("held_request_in_replay")
    seen = {pattern(row) for row, _ in prior}
    matched = []
    for group in families:
        entry = _family(group)
        for row, _ in entry[0]:
            key = pattern(row)
            if key in forbidden or key in seen:
                raise ValueError("repeated_span_contrast")
            seen.add(key)
        matched.append(entry)
    return prior, matched


def _contrast(logits, edges):
    # Compare the same character against its cancelled counterpart, keeping
    # the state of the other target fixed. No padded position participates.
    ids = torch.tensor(edges, dtype=torch.long, device="cpu")
    pos = logits[ids[:, 0], ids[:, 1]]
    neg = logits[ids[:, 2], ids[:, 3]]

    def evidence(x):
        return x[:, spans.EXTRA] - x[:, [spans.PLAIN, spans.CONTEXT]].logsumexp(-1)

    return F.softplus(2 - (evidence(pos) - evidence(neg))).mean()


def refine(parent, previous, families, *, held, seed, steps, size, seconds):
    """Learn on complete status sets, replaying the frozen parent's old labels."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not spans.Tagger
        or parent.training
        or parent.lookup != spans.table(tuple(parent.lookup))
        or any(
            v.device.type != "cpu" or v.dtype != torch.float32 or not torch.isfinite(v).all()
            for v in parent.parameters()
        )
    ):
        raise ValueError("invalid_span_parent")
    if (
        any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 8 <= size <= spans.MAX_BATCH
        or size % 8
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_limits")
    deadline = time.monotonic() + seconds
    old, groups = _prepare(previous, families, held)
    chars = tuple(
        sorted(
            set(parent.lookup)
            | set(spans.vocabulary([r for r, _ in old] + [r for group, _ in groups for r, _ in group]))
        )
    )
    rng = random.Random(seed)
    halves = [group for group in groups if len(group[0]) == 2]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = replay._copy(parent, chars)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01)
        weights = torch.tensor([1.0, 3.0, 3.0], device="cpu")
        mid = size // 2
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            examples = rng.choices(old, k=mid)
            edges = []
            while len(examples) < size:
                group, links = rng.choice(halves if size - len(examples) == 2 else groups)
                base = len(examples)
                edges.extend((a + base, i, b + base, j) for a, i, b, j in links)
                examples.extend(group)
            x, lengths = spans.batch([r for r, _ in examples], model.lookup)
            labels = torch.tensor(
                [list(y) + [-100] * (x.size(1) - len(y)) for _, y in examples], device="cpu"
            )
            extra = x[mid:]
            extra.masked_fill_(
                (extra >= spans.FIRST) & (torch.rand(extra.shape, device="cpu") < 0.10), spans.UNKNOWN
            )
            with torch.no_grad():
                scores = parent(*spans.batch([r for r, _ in examples[:mid]], parent.lookup))
            result = model(x, lengths)
            loss = F.cross_entropy(result.transpose(1, 2), labels, weight=weights)
            loss = loss + 0.12 * _contrast(result, edges)
            loss = loss + 2 * replay._anchor(
                result[:mid, : scores.size(1)],
                scores,
                labels[:mid, : scores.size(1)],
                torch.ones(mid, dtype=torch.bool, device="cpu"),
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_span_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("invalid_span_weights")
    return model.eval(), chars
