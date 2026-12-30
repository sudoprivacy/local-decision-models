"""Portable private reviewers for an already verified, local 9B candidate.

The SHA-256 of this single safetensors file must be pinned separately.
Weights, vocabularies and training receipts are private. Never deserialize
Python objects, import code from a kit, or expose a query or control server.
"""

from pathlib import Path

import home_base_active_roles as roles
import home_base_final_effects as effects
import home_base_replay as replay
import home_base_reviewed_preview as preview
import home_base_target_spans as spans
import torch
from home_base_prepare import encoded, private_path, sha
from safetensors.torch import load, save

VERSION = "home.offline.review-weights.v1"
_LIMIT = 24 * 1024 * 1024
_HEADS = {"scope": roles.RoleHead, "revision": roles.RoleHead, "omission": spans.Tagger}
_PANELS = {"original_place": spans.Tagger, "paired_place": spans.Tagger, "scope": roles.RoleHead}
_TYPES = {
    **_HEADS,
    "referee": roles.RoleHead,
    "power": effects.EffectsHead,
    **{f"{key}_{i}": cls for key, cls in _PANELS.items() for i in range(3)},
}


def _binding(receipt):
    replay.check_schema(receipt, lamp_groups=True, turn_review=True)
    weights = receipt.get("candidate")
    if (
        type(weights) is not dict
        or set(weights) != set(replay.FILES)
        or any(
            type(val) is not str or len(val) != 64 or set(val) - set("0123456789abcdef")
            for val in weights.values()
        )
    ):
        raise ValueError("invalid_review_adapter")
    record = [
        VERSION,
        preview.VERSION,
        preview.turn.VERSION,
        [(name, weights[name]) for name in replay.FILES],
    ]
    return torch.tensor(list(bytes.fromhex(sha(encoded(record)))), dtype=torch.uint8)


def _frozen_layer(tensors, name, cls):
    """Decode just the vocabulary and learned tensors. The caller checks the label space."""
    prefix = name + "."
    chars = tensors.pop(prefix + "vocab", None)
    if (
        chars is None
        or chars.dtype != torch.int32
        or chars.ndim != 1
        or not 0 < len(chars) <= spans.MAX_VOCAB
    ):
        raise ValueError("invalid_review_vocabulary")
    model = cls(tuple(chr(i) for i in chars.tolist()))
    for key, ref in model.state_dict().items():
        value = tensors.pop(prefix + key, None)
        if (
            value is None
            or value.shape != ref.shape
            or value.dtype != ref.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError("invalid_review_layer")
        ref.copy_(value)
    return model.eval()


def _decode(tensors, classes, binding):
    bound = tensors.pop("binding", None)
    if bound is None or bound.dtype != torch.uint8 or not torch.equal(bound, binding):
        raise ValueError("unmatched_review_weights")
    models = {}
    with torch.random.fork_rng(devices=[]):
        for name, cls in classes.items():
            model = _frozen_layer(tensors, name, cls)
            if cls is roles.RoleHead:
                if not set("零一二三四五六七八九") <= model.lookup.keys():
                    raise ValueError("incomplete_review_vocabulary")
                model.revision_only = name == "revision"
            models[name] = model
    if tensors:
        raise ValueError("unexpected_review_layer")
    return models


def _options(models):
    options = dict(
        heads={name: models[name] for name in _HEADS},
        referee=models["referee"],
        power=models["power"],
        **{k: tuple(models[f"{k}_{i}"] for i in range(3)) for k in _PANELS},
    )
    preview.review.build(**options, check_opposite=True)
    return options


def _unpack(tensors, receipt):
    return _options(_decode(tensors, _TYPES, _binding(receipt)))


def _inventory(*, heads, referee, power, **panels):
    if (
        type(heads) is not dict
        or set(heads) != set(_HEADS)
        or set(panels) != set(_PANELS)
        or any(type(p) is not tuple or len(p) != 3 for p in panels.values())
    ):
        raise ValueError("invalid_review_inventory")
    models = dict(**heads, referee=referee, power=power)
    models.update({f"{k}_{i}": net for k, p in panels.items() for i, net in enumerate(p)})
    return models


def _encode(models, classes, binding):
    if set(models) != set(classes):
        raise ValueError("invalid_review_inventory")
    tensors = {"binding": binding}
    for name, cls in classes.items():
        model = models[name]
        if (
            type(model) is not cls
            or model.training
            or getattr(model, "revision_only", False) is not (name == "revision")
            or spans.table(tuple(model.lookup)) != model.lookup
        ):
            raise ValueError("invalid_frozen_reviewer")
        tensors[name + ".vocab"] = torch.tensor(list(map(ord, model.lookup)), dtype=torch.int32)
        for key, value in model.state_dict().items():
            tensors[name + "." + key] = value.detach().cpu().contiguous().clone()
    return tensors


def _serialize(tensors):
    raw = save(tensors)
    if len(raw) > _LIMIT:
        raise ValueError("oversize_review_weights")
    return raw


def pack(receipt, *, heads, referee, power, **panels):
    """Bundle only verified, frozen training outputs for the declared adapter."""
    models = _inventory(heads=heads, referee=referee, power=power, **panels)
    tensors = _encode(models, _TYPES, _binding(receipt))
    _unpack(tensors.copy(), receipt)
    return _serialize(tensors)


def restore(raw, digest, receipt):
    """Verify the exact byte string that will be decoded. No path is reopened."""
    if type(raw) is not bytes or not 0 < len(raw) <= _LIMIT or sha(raw) != digest:
        raise ValueError("untrusted_review_weights")
    return _unpack(load(raw), receipt)


def local(model, adapter, receipt, raw, digest):
    """Run the bound 9B model from the trusted offline installation."""
    options = restore(raw, digest, receipt)
    model, adapter = map(private_path, (Path(model), Path(adapter)))
    return preview.build(replay.runtime(model, adapter, receipt), **options)
