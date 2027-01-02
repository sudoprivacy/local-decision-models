"""A local check for an unrepresented room or duration, never an action selector."""

from __future__ import annotations

from pathlib import Path

import home_base_purpose_panel as panel
import home_base_request_purpose as purpose
import home_base_room_spans as spans
import torch
from home_base_prepare import encoded, sha
from safetensors import safe_open
from safetensors.torch import save

VERSION = "home.catalog.constraints.v1"
NONACTION = "home.catalog.nonaction.v1"
PAIR = "home.catalog.pair-extent.v1"
LABELS = ("neutral", "elsewhere", "lasting")
PURPOSES = ("neutral", "hold", "discussion")
EXTENTS = ("both", "keep_first", "keep_second")


def _labels(version):
    if version == VERSION:
        return LABELS
    if version == NONACTION:
        return PURPOSES
    if version == PAIR:
        return EXTENTS
    raise ValueError("invalid_constraint_version")


def fit(samples, *, held, seed, steps, size, seconds, version=VERSION):
    """Reuse the bounded CPU trainer, with independent labels and checkpoint metadata."""
    _labels(version)
    config = dict(seed=seed, steps=steps, size=size)
    net, chars = purpose.fit(samples, held=held, seconds=seconds, **config)
    design = sha(encoded([version, config, [(row.symbols, label) for row, label in samples]]))
    meta = dict(panel.weights._metadata(design, chars), version=version)
    data = save(net.state_dict(), metadata=meta)
    return data, [sha(data), design, list(chars)]


def load(path: Path, entry, *, version=VERSION):
    labels = _labels(version)
    if type(entry) is not list or len(entry) != 3 or type(entry[2]) is not list:
        raise ValueError("invalid_catalog_constraints")
    digest, design, chars = entry
    # Keep the existing room kit and its purpose checkpoint loader byte-stable.
    path = panel.private_path(path)
    chars = tuple(chars)
    expected = dict(panel.weights._metadata(design, chars), version=version)
    panel.weights._verify(path, digest)
    with torch.random.fork_rng(devices=[]):
        net = purpose.Purpose(chars)
    reference = net.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != expected or set(f.keys()) != set(reference):
            raise ValueError("mismatched_constraint_receipt")
        state = {k: f.get_tensor(k) for k in reference}
    for name, t in state.items():
        if (
            t.shape != reference[name].shape
            or t.dtype != reference[name].dtype
            or not torch.isfinite(t).all()
        ):
            raise ValueError("invalid_constraint_weights")
    panel.weights._verify(path, digest)
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False)

    @torch.inference_mode()
    def assess(room, text):
        row = spans.encode(room, text)
        scores = net(*purpose.spans.batch([row], net.lookup))
        if scores.shape != (1, len(labels)) or not torch.isfinite(scores).all():
            raise ValueError("invalid_constraint_scores")
        probabilities = scores.softmax(dim=-1)[0].tolist()
        best = max(probabilities)
        return labels[probabilities.index(best)] if best > 0.5 else "uncertain"

    return assess
