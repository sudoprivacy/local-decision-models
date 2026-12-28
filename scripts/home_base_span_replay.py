"""Local catalog review for archived proposals only. No provider or device connection."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import home_base_missing as missing
import home_base_target_spans as spans
import torch
from home_base_prepare import encoded, private_path, sha
from home_base_replay import replay
from safetensors import safe_open
from safetensors.torch import save

from ldm import home_base as h
from ldm.home_base_yeelight import from_snapshot

_MAX_BYTES = 1_600_000


def _metadata(design, chars):
    spans.table(chars)
    if type(design) is not str or len(design) != 64 or any(c not in "0123456789abcdef" for c in design):
        raise ValueError("invalid_design")
    return dict(design=design, version=spans.VERSION, vocab=sha(encoded(chars)))


def _check_weights(state, chars):
    with torch.random.fork_rng(devices=[]):
        model = spans.Tagger(chars)
    reference = model.state_dict()
    if state.keys() != reference.keys() or any(
        t.device.type != "cpu"
        or t.dtype != torch.float32
        or t.shape != reference[k].shape
        or not torch.isfinite(t).all().item()
        for k, t in state.items()
    ):
        raise ValueError("invalid_span_weights")
    model.load_state_dict(state, strict=True)
    return model.eval()


def serialize(model, *, design, chars):
    """Return private safetensors bytes. Keep the receipt and vocabulary outside Git too."""
    meta = _metadata(design, chars)
    if type(model) is not spans.Tagger or model.lookup != spans.table(chars) or model.training:
        raise ValueError("invalid_span_model")
    state = model.state_dict()
    _check_weights(state, chars)
    return save(state, metadata=meta)


def _verify(path, digest):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= _MAX_BYTES:
        raise ValueError("invalid_checkpoint")
    with path.open("rb") as src:
        raw = src.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES or sha(raw) != digest:
        raise ValueError("checkpoint_mismatch")


def restore(path, *, digest, design, chars):
    """Only reconstruct the fixed CPU architecture from a previously frozen receipt."""
    path = private_path(Path(path))
    meta = _metadata(design, chars)
    _verify(path, digest)
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != meta:
            raise ValueError("mismatched_span_receipt")
        model = _check_weights({k: f.get_tensor(k) for k in f.keys()}, chars)
    _verify(path, digest)
    return model


def _arbitrate(room, text, archived):
    """An offline specialist can break a tie only for exactly the question recorded."""
    names = [d.name for d in h._references(room, text)]
    if type(archived) is not dict or set(archived) != {"question", "answer"}:
        return "unverified_catalog_review"
    try:
        if archived["question"] != sha(encoded(missing.request(text, names))):
            return "unverified_catalog_review"
        extra = missing.extract(text, names, archived["answer"])
    except ValueError:
        return "unverified_catalog_review"
    return "possible_unregistered_target" if extra else None


def review(record, score, primary, *, second=None, archived=None, lamp_groups=False, turn_review=False):
    """Run one native replay. Only retain the original result or withhold the whole write."""
    record = deepcopy(record)
    result = replay(record, score, lamp_groups=lamp_groups, turn_review=turn_review)
    if result["route"] != "write":
        return result
    room = from_snapshot(
        record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", []))
    )
    text = record["text"]
    row = spans.encode(room, text)
    flagged = bool(primary.predict([row])[0])
    if second is not None and flagged != bool(second.predict([row])[0]):
        reason = _arbitrate(room, text, archived)
    else:
        reason = "possible_unregistered_target" if flagged else None
    if reason:
        return dict(result, route="stop", steps=[], preserve=[], abstained=reason)
    return result
