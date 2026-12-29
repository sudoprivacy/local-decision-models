"""Bounded offline adaptation of a frozen per-mention location reviewer.

Train the same model shape on matched in-room / remote examples, with
distillation on the original training distribution. Never use a correction
as an instruction to authorize, select, or restore an action.
"""

from __future__ import annotations

import random
import time
from collections import Counter

import home_base_place_targets as place
import home_base_target_spans as spans
import torch
from torch.nn import functional as F

VERSION = "home.place.contrasts.v1"


def _paired(examples, pairs):
    if not examples or not pairs or len(examples) + 2 * len(pairs) > spans.MAX_ROWS:
        raise ValueError("invalid_contrast_size")
    seen = set()

    def convert(item):
        row, tags, whole = item
        targets = place.labels(row, tags, whole)
        if row.sequence.symbols in seen:
            raise ValueError("duplicate_place_example")
        seen.add(row.sequence.symbols)
        return row, targets

    old = [convert(x) for x in examples]
    if {v for _, y in old for v in y if v != place._IGNORE} != {place.HERE, place.OTHER, place.EXCLUDED}:
        raise ValueError("incomplete_place_replay")
    new = []
    for local, remote in pairs:
        left, right = convert(local), convert(remote)
        if (
            local[2] != place.HERE
            or remote[2] != place.OTHER
            or not local[1]
            or len(local[1]) != len(remote[1])
            or place.OTHER not in remote[1]
        ):
            raise ValueError("invalid_place_contrast")
        new.append((left, right))
    return old, new


def _initialize(parent, chars):
    """Extend vocabulary without moving any learned symbol to the wrong index."""
    model = spans.Tagger(chars)
    model.context.load_state_dict(parent.context.state_dict())
    model.project.load_state_dict(parent.project.state_dict())
    with torch.no_grad():
        prior = parent.embed.weight
        ids = list(range(spans.FIRST)) + [parent.lookup.get(ch, spans.UNKNOWN) for ch in chars]
        model.embed.weight.copy_(prior[ids])
    return model


def _rare_rows(model, replay, paired):
    """Choose trainable embeddings by document frequency, without any runtime rule."""
    common = Counter(ch for row, _ in replay for ch in set(row.sequence.symbols))
    changed = Counter()
    for (left, _), (right, _) in paired:
        changed.update(set(left.sequence.symbols) ^ set(right.sequence.symbols))
    keep = torch.zeros_like(model.embed.weight[:, :1], dtype=torch.bool)
    for ch, idx in model.lookup.items():
        if common[ch] * 100 < len(replay) and changed[ch] * 50 >= len(paired):
            keep[idx] = True
    if not keep.any():
        raise ValueError("no_contrasting_embeddings")
    return keep


def refine(parent, examples, pairs, *, seed, steps, size, seconds, rare_only=False):
    """Half a batch is original data, the rest consists of intact contrast pairs."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not spans.Tagger
        or parent.training
        or parent.lookup != spans.table(tuple(parent.lookup))
    ):
        raise ValueError("frozen_place_parent_required")
    if (
        type(rare_only) is not bool
        or any(type(x) is not int for x in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 4 <= size <= spans.MAX_BATCH
        or size % 4
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_contrast_limits")
    end = time.monotonic() + seconds
    replay, paired = _paired(examples, pairs)
    extra = spans.vocabulary([row.sequence for group in paired for row, _ in group])
    chars = tuple(sorted(set(parent.lookup).union(extra)))
    gen = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _initialize(parent, chars)
        if rare_only:
            allowed = _rare_rows(model, replay, paired)
            model.context.requires_grad_(False)
            model.project.requires_grad_(False)
            # No weight decay: zero-gradient rows must stay bitwise unchanged.
            opt = torch.optim.Adam([model.embed.weight], lr=0.025)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= end:
                raise TimeoutError("place_refine_deadline")
            old = gen.choices(replay, k=size // 2)
            rows = old + [x for pair in gen.choices(paired, k=size // 4) for x in pair]
            inputs, lengths = place._batch([r for r, _ in rows], model.lookup)
            labels = torch.tensor(
                [list(y) + [place._IGNORE] * (inputs.shape[1] - len(y)) for _, y in rows],
                device="cpu",
            )
            logits = model(inputs, lengths)
            loss = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=place._IGNORE)
            with torch.no_grad():
                teacher = parent(*place._batch([r for r, _ in old], parent.lookup))
            mask = labels[: len(old), : teacher.size(1)] != place._IGNORE
            old_logits = logits[: len(old), : teacher.size(1)][mask]
            loss = loss + F.kl_div(
                F.log_softmax(old_logits, dim=-1), F.softmax(teacher[mask], dim=-1), reduction="batchmean"
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_contrast_loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if rare_only:
                model.embed.weight.grad.masked_fill_(~allowed, 0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if time.monotonic() >= end:
            raise TimeoutError("place_refine_deadline")
    return model.eval(), chars
