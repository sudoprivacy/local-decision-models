"""Reproducible private training for the paired, veto-only handoff heads.

The signed-off split is independent of the feature producer. Pass training
features only. Held-out inputs have neither a label nor a feature slot here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import home_base_handoff_fit as fit
import home_base_handoff_release as release
import torch
from home_base_pack import _write
from home_base_prepare import _key, encoded, private_path, sha

VERSION = "home.handoff.training.v1"


def _identity(binding, text):
    if type(text) is not str or not text or len(text) > 4096:
        raise ValueError("invalid_handoff_text")
    if type(binding) is not str or len(binding) != 64 or any(c not in "0123456789abcdef" for c in binding):
        raise ValueError("invalid_handoff_binding")
    return binding, sha(_key(text).encode())


def _split(parent, labels, holdout):
    fit.contract(parent, "0" * 64, "intent")
    if (
        type(labels) is not list
        or not 1 <= len(labels) <= fit.ridge.MAX_TRAIN // 2
        or type(holdout) is not list
        or not 1 <= len(holdout) <= fit.ridge.MAX_ROWS
    ):
        raise ValueError("invalid_handoff_split")
    reserved = [_identity(*row) for row in holdout]
    keys, texts = map(set, zip(*reserved, strict=True))
    records, examples = [], []
    for binding, text, pair, route in labels:
        key, token = _identity(binding, text)
        if key in keys or token in texts:
            raise ValueError("handoff_split_overlap")
        if route not in ("mentor", "stop"):
            raise ValueError("invalid_handoff_route")
        records.append([key, pair, int(route == "mentor")])
        examples.append(token)
    fit.pairs._order(records, [row[0] for row in records])
    digest = sha(encoded([VERSION, parent, records, examples, reserved]))
    return digest, records


def freeze(parent, labels, holdout):
    """Pin ordered (batch digest, text, pair id, route) rows and held-out (digest, text) rows."""
    return _split(parent, labels, holdout)[0]


def _matrix(features, records):
    if type(features) is not list or len(features) != len(records):
        raise ValueError("wrong_handoff_count")
    if sys.byteorder != "little":
        raise ValueError("unsupported_feature_storage")
    for (binding, value), row in zip(features, records, strict=True):
        if (
            binding != row[0]
            or type(binding) is not str
            or not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.dtype != torch.float32
            or value.shape != (2, release._WIDTH)
        ):
            raise ValueError("wrong_handoff_capture")
    return torch.stack([value.detach() for _, value in features])


def train(parent, labels, holdout, *, split, features, output: Path):
    """Fit, verify and export a new pair. The caller checks the original capture archive digest."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if private_path(output).is_symlink() or output.exists():
        raise ValueError("new_handoff_directory_required")
    digest, records = _split(parent, labels, holdout)
    if digest != split:
        raise ValueError("wrong_handoff_split")
    matrix = _matrix(features, records)
    context = dict(parent=parent, training=sha(encoded(records)))
    models = fit.fit(matrix, records, [key for key, _ in features], **context)
    blobs = {arm: fit.pack.serialize(model) for arm, model in models.items()}
    pins = {arm: sha(blob) for arm, blob in blobs.items()}
    spec = dict(context, pins=pins)
    output.mkdir(mode=0o700)
    for arm, blob in blobs.items():
        _write(output / release._filename(arm), blob)
    restored = release._heads(output, **spec)
    if fit.margins(restored, matrix, **context) != fit.margins(models, matrix, **context):
        raise ValueError("handoff_checkpoint_changed")
    evidence = dict(version=VERSION, split=split, features=sha(matrix.numpy().tobytes()), rows=len(records))
    _write(output / "training.private.json", encoded(evidence))
    _write(output / "checkpoint.private.json", encoded(spec))
    return spec
