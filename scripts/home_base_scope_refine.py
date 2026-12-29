"""Bounded offline transfer of two-mention scope, separate from action scoring."""

import random
import time

import home_base_role_numbers as numbers
import torch
from torch.nn import functional as F

roles = numbers.roles
spans = numbers.spans


def _prepare(replay, contrasts, held_symbols):
    if not replay or not contrasts or len(replay) + len(contrasts) > spans.MAX_ROWS:
        raise ValueError("invalid_scope_training_size")
    used = set(held_symbols)
    if not used:
        raise ValueError("missing_held_scope_inputs")
    for part in (replay, contrasts):
        seen = set()
        for row, target in part:
            if type(row) is not roles.Input or type(target) is not int or target not in range(4):
                raise ValueError("invalid_scope_record")
            symbols = row.sequence.symbols
            if (
                not 0 <= row.first < row.second < len(symbols) <= 300
                or len(row.sequence.offsets) != len(symbols)
                or symbols[row.first] != 5
                or symbols[row.second] != 6
            ):
                raise ValueError("invalid_scope_positions")
            if symbols in used:
                raise ValueError("duplicate_or_held_scope_input")
            seen.add(target)
            used.add(symbols)
        if seen != set(range(4)):
            raise ValueError("incomplete_scope_classes")


def refine(parent, replay, contrasts, *, held_symbols, seed, steps, size, seconds):
    """Keep the parent frozen. Rehearse older examples with soft and hard labels.

    Both sets contain (numbers.encode(room, text), active_mask). The caller
    excludes held encodings before sampling and supplies them for verification.
    """
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not roles.RoleHead
        or parent.training
        or getattr(parent, "revision_only", False)
        or not set("零一二三四五六七八九") <= parent.lookup.keys()
        or any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 2 <= size <= spans.MAX_BATCH
        or size % 2
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_scope_refinement")
    until = time.monotonic() + seconds
    _prepare(replay, contrasts, held_symbols)
    extra = spans.vocabulary([r.sequence for r, _ in (*replay, *contrasts)])
    chars = tuple(sorted(set(parent.lookup) | set(extra)))
    rng = random.Random(seed)
    half = size // 2
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = roles.RoleHead(chars)
        model.gru.load_state_dict(parent.gru.state_dict())
        model.choice.load_state_dict(parent.choice.state_dict())
        with torch.no_grad():
            ix = list(range(spans.FIRST)) + [parent.lookup.get(c, spans.UNKNOWN) for c in chars]
            model.embed.weight.copy_(parent.embed.weight[ix])
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= until:
                raise TimeoutError("scope_training_deadline")
            sample = rng.choices(replay, k=half) + rng.choices(contrasts, k=half)
            rows = [row for row, _ in sample]
            with torch.no_grad():
                old = parent(*roles._inputs(rows[:half], parent.lookup))
            logits = model(*roles._inputs(rows, model.lookup))
            loss = F.cross_entropy(logits, torch.tensor([label for _, label in sample], device="cpu"))
            loss = loss + 2 * F.kl_div(
                (logits[:half] / 2).log_softmax(-1), (old / 2).softmax(-1), reduction="batchmean"
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_scope_loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if time.monotonic() >= until:
            raise TimeoutError("scope_training_deadline")
    return model.eval(), chars
