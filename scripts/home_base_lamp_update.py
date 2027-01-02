"""Bounded offline updates to the frozen 9B room readouts, without a second pass.

Only training activations enter fit(). Held-out rooms supply unlabelled frames
for overlap checks. A new checkpoint has the ordinary shadow package format.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import home_base_registered_lamp as lamp
import torch
from home_base_prepare import encoded, private_path, sha

shadow, plans = lamp.shadow, lamp.plans
ridge = plans.ridge
VERSION = "home.offline.lamp-margin.v1"
PASSES, MARGIN, LIMIT = 8, 0.32, 0.4


def frame(room, text):
    """Use the exact question hash seen by each readout in bind_room."""
    src = lamp.frames.identify(room, text)
    if src.kinds == ("lamp",):
        return replace(src, binding=sha(encoded(lamp.questions(room, text, arm="context"))))
    if src.kinds != ("lamp", "lamp"):
        raise ValueError("expected_lamp_frame")
    return src


def freeze(examples, tasks, held, *, parent, margin=MARGIN):
    if type(margin) is not float or margin not in (MARGIN, 1.0):
        raise ValueError("invalid_lamp_margin")
    split = plans.freeze(examples, held, parent=parent, arm="described")
    if type(tasks) is not tuple or len(tasks) != len(examples):
        raise ValueError("missing_lamp_task")
    for e, task in zip(examples, tasks, strict=True):
        if (
            e.frame.kinds not in (("lamp",), ("lamp", "lamp"))
            or task not in plans.TASKS
            or (task in shadow.speaker.ACTIVE) != (e.goal in ("read", "write"))
            or (task == "later") != (e.goal == "mentor")
        ):
            raise ValueError("wrong_lamp_task")
    if not {"direct", "report", "cancel", "later"} <= set(tasks):
        raise ValueError("missing_lamp_contrast")
    return sha(encoded([VERSION, PASSES, margin, LIMIT, split, tasks]))


def _correct(bank, raw, targets, deadline, *, margin=MARGIN):
    """Minimum-norm margin corrections, capped per row. Keep the original bias and center."""
    keys = tuple(bank)
    binary = keys == ("combined",)
    center = bank[keys[0]].center
    if any(not torch.equal(h.center, center) for h in bank.values()):
        raise ValueError("inconsistent_lamp_centers")
    x = ridge._normalize(ridge._matrix(raw, ridge.MAX_TRAIN, len(center)), center)
    w = torch.stack([h.weight for h in bank.values()])
    bias = x.new_tensor([h.intercept for h in bank.values()])
    if len(targets) != len(x) or len(set(targets)) < 2:
        raise ValueError("missing_lamp_contrast")
    # Use a local seed per pass. The frozen contract also pins training order.
    for epoch in range(PASSES):
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1305 + epoch))
        for i in order.tolist():
            if time.monotonic() > deadline:
                raise TimeoutError("lamp_fit_budget")
            scores = w @ x[i] + bias
            if binary:
                sign = targets[i]
                gap = margin - sign * float(scores[0])
                if gap > 0:
                    w[0].add_(x[i], alpha=sign * min(gap, LIMIT))
            else:
                k = keys.index(targets[i])
                value = float(scores[k])
                scores[k] = -torch.inf
                j = int(scores.argmax())
                gap = margin - value + float(scores[j])
                if gap > 0:
                    step = min(gap / 2, LIMIT)
                    w[k].add_(x[i], alpha=step)
                    w[j].add_(x[i], alpha=-step)
    if not w.isfinite().all().item():
        raise ValueError("nonfinite_lamp_weights")
    return {name: replace(bank[name], weight=w[i].clone()) for i, name in enumerate(keys)}


def fit(candidate, examples, tasks, held, vectors, *, contract, margin=MARGIN):
    """Return new keys and banks. Existing weights and all action checks remain intact."""
    if (
        torch.get_num_threads() != 1
        or type(candidate) is not shadow.Candidate
        or freeze(examples, tasks, held, parent=candidate.digest, margin=margin) != contract
    ):
        raise ValueError("unbound_lamp_training")
    deadline = time.monotonic() + 60
    frames = tuple(e.frame for e in examples)
    whole, slots = plans._matrices(frames, vectors)
    initial, final = whole.chunk(2, dim=1)
    routes, roles = zip(*(plans._labels(e, "described") for e in examples), strict=True)
    speech = shadow.speaker._features(frames, vectors, "combined")
    ids = shadow.speaker._selection(
        tuple((f.binding, t) for f, t in zip(frames, tasks, strict=True)), "combined"
    )
    banks = list(candidate.banks)
    for i, rows, labels in (
        (1, slots, [item for pair in roles for item in pair]),
        (2, initial, tasks),
        (3, final, ["now" if t in shadow.speaker.ACTIVE else "wait" for t in tasks]),
        (4, whole, routes),
        (6, speech[ids], [1 if tasks[j] in shadow.speaker.ACTIVE else -1 for j in ids]),
    ):
        banks[i] = _correct(banks[i], rows, labels, deadline, margin=margin)
    keys = replace(
        candidate.keys,
        **{k: sha(encoded([contract, k])) for k in ("plan", "purpose", "scope", "speech")},
    )
    result = tuple({} for _ in banks)
    for i, name, _, key in shadow._schema(keys):
        result[i][name] = replace(banks[i][name], contract=key)
    return keys, result


def export(destination: Path, keys, banks):
    """Seal a new full package using the existing checkpoint verifier."""
    private_path(destination)
    if type(banks) is not tuple or len(banks) != len(shadow.LAYOUT):
        raise ValueError("invalid_lamp_banks")
    sources = tuple({} for _ in banks)
    with TemporaryDirectory(dir=destination.parent) as work:
        for i, name, fn, key in shadow._schema(keys):
            head = banks[i][name]
            if head.contract != key:
                raise ValueError("wrong_lamp_readout")
            path = Path(work) / fn
            data = shadow.pack.serialize(head)
            with path.open("xb") as f:
                f.write(data)
            sources[i][name] = path, sha(data)
        return shadow.export(destination, keys, sources)
