"""Continue the private catalog tagger with labelled replay and a frozen reference."""

from __future__ import annotations

import random
import time

import torch
from home_base_span_train import prepare
from home_base_target_spans import FIRST, MAX_BATCH, UNKNOWN, Tagger, batch, table, vocabulary
from torch.nn import functional as F


def _copy(parent, chars):
    model = Tagger(chars)
    state = parent.state_dict()
    ids = list(range(FIRST)) + [parent.lookup.get(c, UNKNOWN) for c in chars]
    state["embed.weight"] = state["embed.weight"][ids]
    model.load_state_dict(state, strict=True)
    return model


def _anchor(logits, teacher, targets, replay):
    # Keep the previous distribution only for correctly classified replay tokens.
    # A previous error cannot vote against the supplied annotation.
    mask = replay[:, None] & (teacher.argmax(-1) == targets)
    divergence = F.kl_div(logits.log_softmax(-1), teacher.softmax(-1), reduction="none").sum(-1)
    return divergence.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def continue_fit(parent, previous, additions, *, seed, steps, size, seconds):
    """Train a separate tagger. Both partitions are training data, never evaluation cases."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not Tagger
        or parent.training
        or parent.lookup != table(tuple(sorted(parent.lookup)))
        or any(
            p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all()
            for p in parent.parameters()
        )
    ):
        raise ValueError("invalid_span_parent")
    if (
        type(seed) is not int
        or not 0 <= seed < 2**31
        or type(steps) is not int
        or not 1 <= steps <= 1200
        or type(size) is not int
        or not 2 <= size <= MAX_BATCH
        or type(seconds) is not int
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_limits")
    if not previous or not additions:
        raise ValueError("missing_training_partition")
    deadline = time.monotonic() + seconds
    rows, targets = prepare([*previous, *additions])
    chars = tuple(sorted(parent.lookup.keys() | set(vocabulary(rows))))
    n = len(previous)
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _copy(parent, chars)
        optim = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01)
        weights = torch.tensor([1.0, 3.0, 3.0], device="cpu")
        replay = torch.arange(size, device="cpu") < size // 2
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            pick = rng.choices(range(n), k=size // 2) + rng.choices(range(n, len(rows)), k=size - size // 2)
            selected = [rows[i] for i in pick]
            x, lens = batch(selected, model.lookup)
            y = torch.tensor(
                [list(targets[i]) + [-100] * (x.size(1) - len(targets[i])) for i in pick], dtype=torch.long
            )
            # Anchor on the same, uncorrupted replay input. Mask new examples only.
            x.masked_fill_((~replay[:, None]) & (x >= FIRST) & (torch.rand(x.shape) < 0.1), UNKNOWN)
            with torch.no_grad():
                teacher = parent(*batch(selected, parent.lookup))
            optim.zero_grad(set_to_none=True)
            scores = model(x, lens)
            loss = F.cross_entropy(scores.transpose(1, 2), y, weight=weights)
            loss = loss + _anchor(scores, teacher, y, replay)
            if not torch.isfinite(loss):
                raise ValueError("invalid_loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
        if not all(p.isfinite().all() for p in model.parameters()):
            raise ValueError("invalid_span_weights")
    return model.eval(), chars
