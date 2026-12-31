"""Offline continuation of the two-lamp direction reviewer on synthetic corrections.

No gateway, decision rule or action is available here. Preserve the parent for
paired comparisons. Only supply training partitions to continue_fit.
"""

import random
import time

import home_base_final_effects as effects
import home_base_target_spans as spans
import torch
from torch.nn import functional as F


def pattern(row):
    """Ignore offsets, spaces and punctuation, but preserve mention identity and order."""
    if type(row) is not effects.roles.Input or type(row.sequence) is not spans.Row:
        raise ValueError("invalid_effect_input")
    symbols = row.sequence.symbols
    if (
        type(symbols) is not tuple
        or not 2 <= len(symbols) <= 300
        or any(type(n) is not int for n in (row.first, row.second))
        or any(
            not (
                (type(x) is int and x in (spans.PUNCT, spans.SPACE, 5, 6))
                or (type(x) is str and len(x) == 1 and spans._symbol(x) == x)
            )
            for x in symbols
        )
        or 5 not in symbols
        or 6 not in symbols
        or not row.first == symbols.index(5) < row.second == symbols.index(6)
    ):
        raise ValueError("invalid_effect_mentions")
    return tuple(x for x in symbols if x not in (spans.SPACE, spans.PUNCT))


def _records(records, seen):
    if not 1 <= len(records) <= spans.MAX_ROWS:
        raise ValueError("invalid_effect_partition")
    result = []
    for row, code in records:
        key = pattern(row)
        if key in seen:
            raise ValueError("duplicate_effect_pattern")
        seen.add(key)
        result.append((row, effects.labels(code)))
    return result


def _copy(parent, additions):
    chars = tuple(sorted(set(parent.lookup).union(spans.vocabulary([r.sequence for r, _ in additions]))))
    model = effects.EffectsHead(chars)
    state = parent.state_dict()
    indices = [*range(spans.FIRST), *(parent.lookup.get(c, spans.UNKNOWN) for c in chars)]
    state["embed.weight"] = state["embed.weight"][indices]
    model.load_state_dict(state, strict=True)
    return model


def _anchor(current, prior, labels):
    # Only retain an old distribution where its most likely answer was correct.
    mask = prior.argmax(-1) == labels
    losses = F.kl_div(current.log_softmax(-1), prior.softmax(-1), reduction="none").sum(-1)
    return losses.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def continue_fit(parent, replay, additions, *, seed, steps, size, seconds):
    """Mix equal numbers of previous and new examples. Keep the decision threshold unchanged."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not effects.EffectsHead
        or any(m.training for m in parent.modules())
        or parent.lookup != spans.table(tuple(sorted(parent.lookup)))
        or any(
            p.device.type != "cpu" or p.dtype != torch.float32 or not p.isfinite().all()
            for p in parent.parameters()
        )
    ):
        raise ValueError("invalid_effect_parent")
    if (
        any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 2 <= size <= spans.MAX_BATCH
        or size % 2
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_effect_bounds")
    deadline = time.monotonic() + seconds
    seen = set()
    old = _records(replay, seen)
    new = _records(additions, seen)
    if {v[0] for _, v in old} != set(range(effects.power.COUNT)):
        raise ValueError("incomplete_effect_replay")
    rng = random.Random(seed)
    n = size // 2
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _copy(parent, new)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            batch = rng.choices(old, k=n) + rng.choices(new, k=n)
            rows = [r for r, _ in batch]
            targets = torch.tensor([y for _, y in batch], dtype=torch.long, device="cpu")
            with torch.no_grad():
                teacher = parent.heads(rows[:n])
            x, lengths, positions = effects.roles._inputs(rows, model.lookup)
            # Never corrupt an old example used as a soft target or a name marker.
            block = x[n:]
            block.masked_fill_(
                (block >= spans.FIRST) & (torch.rand(block.shape, device="cpu") < 0.08), spans.UNKNOWN
            )
            heads = model(x, lengths, positions).split(
                (effects.power.COUNT, effects.EACH, effects.EACH), dim=1
            )
            loss = sum(
                w * (F.cross_entropy(h, targets[:, i]) + _anchor(h[:n], t, targets[:n, i]))
                for i, (w, h, t) in enumerate(zip((1.0, 0.5, 0.5), heads, teacher, strict=True))
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_effect_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
        if not all(p.isfinite().all() for p in model.parameters()):
            raise ValueError("invalid_effect_weights")
    return model.eval()
