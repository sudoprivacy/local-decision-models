"""Offline vocabulary adaptation of a frozen unregistered-target tagger.

Only character embeddings may change. The recurrent layers, classifier, unknown
token, positional symbols and registered-device rows keep their exact values.
The result is an experimental model, never a device approval.
"""

from __future__ import annotations

import random
import time

import home_base_span_contrasts as paired
import home_base_target_spans as sp
import torch
from torch.nn import functional as F


def refine(parent, replay, pairs, *, seed, steps, size, seconds):
    """Use whole labelled pairs, preserving the reference distribution on replay."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        type(parent) is not sp.Tagger
        or parent.training
        or parent.lookup != sp.table(tuple(parent.lookup))
        or any(
            p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all()
            for p in parent.parameters()
        )
    ):
        raise ValueError("frozen_span_parent_required")
    if (
        any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 4 <= size <= sp.MAX_BATCH
        or size % 4
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_span_embedding_limits")
    end = time.monotonic() + seconds
    prior, new = paired._prepare(replay, pairs)
    vocab = sp.vocabulary([x for pair in new for x, _ in pair])
    chars = tuple(sorted(set(parent.lookup).union(vocab)))
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = paired._initialize(parent, chars).requires_grad_(False)
        weight = model.embed.weight.requires_grad_(True)
        trainable = torch.zeros(len(weight), 1, dtype=torch.bool, device="cpu")
        trainable[[model.lookup[ch] for ch in vocab]] = True
        anchor = weight.detach().clone()
        opt = torch.optim.Adam([weight], lr=0.009)
        half = size // 2
        for _ in range(steps):
            if time.monotonic() >= end:
                raise TimeoutError("span_embedding_deadline")
            old = rng.choices(prior, k=half)
            selected = old + [sample for pair in rng.choices(new, k=half // 2) for sample in pair]
            ids, lengths = sp.batch([r for r, _ in selected], model.lookup)
            targets = torch.tensor(
                [list(y) + [-100] * (ids.shape[1] - len(y)) for _, y in selected],
                device="cpu",
                dtype=torch.long,
            )
            output = model(ids, lengths)
            with torch.no_grad():
                expected = parent(*sp.batch([r for r, _ in old], parent.lookup))
            keep = targets[:half, : expected.shape[1]].ne(-100)
            values = output[:half, : expected.shape[1]][keep]
            retain = F.kl_div(values.log_softmax(-1), expected[keep].softmax(-1), reduction="batchmean")
            loss = (
                F.cross_entropy(
                    output[half:].transpose(1, 2), targets[half:], weight=output.new_tensor([1.0, 3.0, 3.0])
                )
                + 4 * retain
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_span_embedding_loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            weight.grad.masked_fill_(~trainable, 0)
            torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
            opt.step()
        if time.monotonic() >= end:
            raise TimeoutError("span_embedding_deadline")
        if not torch.isfinite(weight).all() or not torch.equal(
            weight[~trainable[:, 0]], anchor[~trainable[:, 0]]
        ):
            raise ValueError("invalid_span_embedding_update")
    return model.requires_grad_(False).eval(), chars


def calibrate(parent, tuned, pairs, *, percent, min_errors, protected=()):
    """Keep updates to new or repeatedly mislabelled characters, using training pairs.

    A calibration row must be a known clean request the parent accepted. Revert
    one embedding only if it is the unique change that removes the new alarm.
    Any unresolved or ambiguous case rejects the candidate. The returned model
    must still pass an independent test including genuine extra devices.
    """
    from collections import Counter
    from copy import deepcopy

    if (
        torch.get_num_threads() != 1
        or type(percent) is not int
        or not 1 <= percent <= 100
        or type(min_errors) is not int
        or not 1 <= min_errors <= sp.MAX_ROWS
        or not 1 <= len(pairs) <= sp.MAX_ROWS // 2
        or len(protected) > sp.MAX_ROWS
    ):
        raise ValueError("invalid_calibration_limits")
    for model in (parent, tuned):
        if (
            type(model) is not sp.Tagger
            or model.training
            or model.lookup != sp.table(tuple(model.lookup))
            or any(
                p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all()
                for p in model.parameters()
            )
        ):
            raise ValueError("frozen_span_parent_required")
    if not parent.lookup.keys() <= tuned.lookup.keys():
        raise ValueError("missing_span_vocabulary")
    inputs = []
    seen = set()
    for (left, clean), (right, added) in pairs:
        lhs, rhs = sp.labels(left, clean), sp.labels(right, added)
        devices = tuple(v for v in left.symbols if sp._known(v))
        if (
            sp.EXTRA in lhs
            or sp.EXTRA not in rhs
            or not devices
            or devices != tuple(v for v in right.symbols if sp._known(v))
            or left.symbols == right.symbols
            or left.symbols in seen
            or right.symbols in seen
        ):
            raise ValueError("invalid_calibration_pair")
        inputs.append(left)
        seen.update((left.symbols, right.symbols))
    for row in protected:
        if row.symbols in seen or parent.predict([row])[0]:
            raise ValueError("expected_separate_clean_row")
        seen.add(row.symbols)
    errors = Counter()
    for start in range(0, len(inputs), 48):
        group = inputs[start : start + 48]
        for row, hits in zip(group, parent.predict(group), strict=True):
            for token, (lo, hi) in zip(row.symbols, row.offsets, strict=True):
                if type(token) is str and any(a <= lo < b for a, b in hits):
                    errors[token] += 1
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        base = paired._initialize(parent, tuple(tuned.lookup)).eval().requires_grad_(False)
        if not all(
            torch.equal(value, base.state_dict()[k])
            for k, value in tuned.state_dict().items()
            if k != "embed.weight"
        ) or not torch.equal(base.embed.weight[: sp.FIRST], tuned.embed.weight[: sp.FIRST]):
            raise ValueError("unexpected_nonlexical_update")
        candidate = deepcopy(base)
        for ch, idx in candidate.lookup.items():
            if ch not in parent.lookup or errors[ch] >= min_errors:
                candidate.embed.weight[idx].lerp_(tuned.embed.weight[idx], percent / 100)
        revert = set()
        for row in protected:
            if not candidate.predict([row])[0]:
                continue
            fixes = []
            for ch in set(row.symbols):
                if ch not in candidate.lookup:
                    continue
                idx = candidate.lookup[ch]
                vec = candidate.embed.weight[idx]
                if torch.equal(vec, base.embed.weight[idx]):
                    continue
                buf = vec.clone()
                vec.copy_(base.embed.weight[idx])
                if not candidate.predict([row])[0]:
                    fixes.append(idx)
                vec.copy_(buf)
            if len(fixes) != 1:
                raise ValueError("ambiguous_span_rollback")
            revert.update(fixes)
        for idx in revert:
            candidate.embed.weight[idx].copy_(base.embed.weight[idx])
        if any(candidate.predict([row])[0] for row in protected):
            raise ValueError("unresolved_span_rollback")
        return candidate, len(revert)
