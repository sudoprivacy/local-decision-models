"""A single pinned, private weight file for the offline contact preview.

No model selection by answer quality. The binding covers the adapter and
both preview versions. The v1 base kit remains a distinct format.
"""

from pathlib import Path

import home_base_contact_preview as preview
import home_base_review_kit as base
import torch
from home_base_prepare import encoded, private_path, sha
from safetensors.torch import load

VERSION = "home.offline.contact-weights.v1"
_TYPES = {
    **base._TYPES,
    "channel_omission": base.spans.Tagger,
    "channel_direction": base.effects.EffectsHead,
    **{f"channel_scope_{i}": base.roles.RoleHead for i in range(2)},
    **{f"channel_place_{i}": base.spans.Tagger for i in range(3)},
}


def _binding(receipt):
    root = bytes(base._binding(receipt).tolist()).hex()
    identity = sha(encoded([VERSION, preview.SCOPE_VERSION, root]))
    return torch.tensor(list(bytes.fromhex(identity)), dtype=torch.uint8)


def _unpack(tensors, receipt):
    decoded = base._decode(tensors, _TYPES, _binding(receipt))
    options = dict(
        models=base._options(decoded),
        omission=decoded["channel_omission"],
        paired_place=tuple(decoded[f"channel_place_{i}"] for i in range(3)),
        contact_effects=decoded["channel_direction"],
        contact_scope=tuple(decoded[f"channel_scope_{i}"] for i in range(2)),
    )
    # Validate both paths and reject lamp weights reused for contact checks.
    preview.build(None, **options)
    return options


def pack(receipt, models, *, omission, paired_place, contact_effects, contact_scope):
    """Bundle the original panel and the seven specialist models together."""
    if (
        type(models) is not dict
        or type(paired_place) is not tuple
        or len(paired_place) != 3
        or type(contact_scope) is not tuple
        or len(contact_scope) != 2
    ):
        raise ValueError("invalid_contact_inventory")
    flat = base._inventory(**models)
    flat.update(channel_omission=omission, channel_direction=contact_effects)
    flat.update({f"channel_place_{i}": model for i, model in enumerate(paired_place)})
    flat.update({f"channel_scope_{i}": model for i, model in enumerate(contact_scope)})
    tensors = base._encode(flat, _TYPES, _binding(receipt))
    _unpack(tensors.copy(), receipt)
    return base._serialize(tensors)


def restore(raw, digest, receipt):
    """Bind verified, immutable bytes to the same declared decision adapter."""
    if type(raw) is not bytes or not 0 < len(raw) <= base._LIMIT or sha(raw) != digest:
        raise ValueError("untrusted_contact_weights")
    return _unpack(load(raw), receipt)


def local(model, adapter, receipt, raw, digest):
    """Validate the review package before allocating the local 9B runtime."""
    options = restore(raw, digest, receipt)
    model, adapter = map(private_path, (Path(model), Path(adapter)))
    return preview.build(base.replay.runtime(model, adapter, receipt), **options)
