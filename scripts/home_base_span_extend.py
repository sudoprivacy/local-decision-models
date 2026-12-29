"""Learn only new character embeddings for the offline catalog omission tagger."""

from __future__ import annotations

import random
import time

import torch
from home_base_span_train import prepare
from home_base_target_spans import FIRST, MAX_BATCH, UNKNOWN, Tagger, batch, table, vocabulary


def fit_added_symbols(parent, records, *, seed, steps, size, seconds):
    """Freeze the existing vocabulary and classifier, including the unknown embedding.

    Every new embedding starts at the old unknown vector. Reindex the frozen rows
    by symbol since the vocabulary is sorted. Never train on a test-time request.
    """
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
        or not 1 <= size <= MAX_BATCH
        or type(seconds) is not int
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_limits")
    deadline = time.monotonic() + seconds
    rows, targets = prepare(records)
    chars = tuple(sorted(parent.lookup.keys() | set(vocabulary(rows))))
    if len(chars) == len(parent.lookup):
        raise ValueError("no_new_symbols")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Tagger(chars).requires_grad_(False)
        state = parent.state_dict()
        # Special and device IDs have a fixed prefix. No vocabulary remapping there.
        old_ids = list(range(FIRST)) + [parent.lookup.get(c, UNKNOWN) for c in chars]
        state["embed.weight"] = state["embed.weight"][old_ids]
        model.load_state_dict(state, strict=True)
        ids = torch.tensor([model.lookup[c] for c in chars if c not in parent.lookup], dtype=torch.long)
        learned = torch.nn.Parameter(model.embed.weight.index_select(0, ids))
        optimizer = torch.optim.Adam([learned], lr=0.08)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0, 3.0]), ignore_index=-100)
        choose = random.Random(seed)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            pick = choose.choices(range(len(rows)), k=size)
            x, lens = batch([rows[i] for i in pick], model.lookup)
            y = torch.tensor(
                [list(targets[i]) + [-100] * (x.size(1) - len(targets[i])) for i in pick], dtype=torch.long
            )
            optimizer.zero_grad(set_to_none=True)
            weight = model.embed.weight.index_copy(0, ids, learned)
            scores = torch.func.functional_call(model, {"embed.weight": weight}, (x, lens))
            loss = loss_fn(scores.transpose(1, 2), y)
            if not torch.isfinite(loss):
                raise ValueError("invalid_loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([learned], 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
        with torch.no_grad():
            if not torch.isfinite(learned).all():
                raise ValueError("invalid_span_weights")
            model.embed.weight.index_copy_(0, ids, learned)
        return model.eval(), chars
