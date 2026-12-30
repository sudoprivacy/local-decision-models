"""Private, offline bundle for two-lamp power and withdrawal previews.

The caller pins the base model, tokenizer, two feature contracts and file
digest independently. No pickles, dynamic class imports, or sample text.
"""

import home_base_pair_edit_review as review
import home_base_readout_pack as linear
import home_base_review_kit as kit
import torch
from home_base_prepare import encoded, sha
from safetensors.torch import load

VERSION = "home.offline.pair-kit.v1"
_LIMIT = 8 * 1024 * 1024
_PANELS = {"kinds": review.review.KIND_VERSION, "orders": review.review.VERSION}
_ROLES = {f"{name}_{i}": kit.roles.RoleHead for name in _PANELS for i in range(3)}
_TYPES = {**_ROLES, "omission": kit.spans.Tagger}


def _key(hex_digest):
    return torch.tensor(list(bytes.fromhex(review.edits.ridge._pin(hex_digest))), dtype=torch.uint8)


def _binding(contract, presence_contract):
    check = review.edits.ridge._pin
    return _key(
        sha(
            encoded(
                [
                    VERSION,
                    review.SELECTIVE_VERSION,
                    review.edits.VERSION,
                    list(_PANELS.items()),
                    check(contract),
                    check(presence_contract),
                ]
            )
        )
    )


def _read_key(tensors, name):
    value = tensors.pop(name, None)
    if value is None or value.dtype != torch.uint8 or value.shape != (32,):
        raise ValueError("invalid_pair_key")
    return bytes(value.tolist()).hex()


def restore(raw, *, digest, contract, presence_contract):
    """Verify the entire byte string before reading any tensor."""
    if type(raw) is not bytes or not 0 < len(raw) <= _LIMIT or sha(raw) != review.edits.ridge._pin(digest):
        raise ValueError("untrusted_pair_archive")
    state = load(raw)
    if _read_key(state, "binding") != bytes(_binding(contract, presence_contract).tolist()).hex():
        raise ValueError("wrong_pair_contract")
    weights = state.pop("edits", None)
    if weights is None or weights.dtype != torch.uint8 or weights.ndim != 1:
        raise ValueError("missing_edit_model")
    buf = weights.numpy().tobytes()
    model = review.edits.restore(buf, digest=sha(buf), contract=contract)
    values = {
        name: state.pop("presence." + name)
        for name in ("center", "weight", "intercept")
        if "presence." + name in state
    }
    linear._validate(values)
    presence = linear.Readout(
        values["center"], values["weight"], values["intercept"].item(), presence_contract
    )
    # Withdrawal specialists have their own vocabularies. Keep the exact
    # symbol indices and independently validate the two different label sets.
    panels = {}
    with torch.random.fork_rng(devices=[]):
        for name, version in _PANELS.items():
            members = []
            for i in range(3):
                key = f"{name}_{i}"
                head = kit._frozen_layer(state, key, _ROLES[key])
                head.withdrawal_design = _read_key(state, key + ".design")
                head.withdrawal_version = version
                members.append(head)
            panels[name] = tuple(members)
        omission = kit._frozen_layer(state, "omission", kit.spans.Tagger)
    if state:
        raise ValueError("unexpected_pair_layers")
    return review.SelectiveReviewer(review.Reviewer(model, **panels), presence, omission)


def pack(engine):
    """Return a validated inference-only archive for private storage."""
    if type(engine) is not review.SelectiveReviewer:
        raise ValueError("invalid_pair_reviewer")
    caller, presence = engine.reviewer, engine.presence
    for name, version in _PANELS.items():
        review.review._check(getattr(caller, name), version)
    models = {f"{name}_{i}": model for name in _PANELS for i, model in enumerate(getattr(caller, name))}
    tokens = _binding(caller.model.contract, presence.contract)
    state = kit._encode(dict(models, omission=engine.omission), _TYPES, tokens)
    for key, model in models.items():
        state[key + ".design"] = _key(model.withdrawal_design)
    state["edits"] = torch.frombuffer(bytearray(review.edits.pack(caller.model)), dtype=torch.uint8)
    state.update({"presence." + k: v for k, v in load(linear.serialize(presence)).items()})
    raw = kit._serialize(state)
    restore(raw, digest=sha(raw), contract=caller.model.contract, presence_contract=presence.contract)
    return raw
