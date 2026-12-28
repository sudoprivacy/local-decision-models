"""Private tensor checkpoint for the experimental whole-request readout."""

from __future__ import annotations

from pathlib import Path

import torch
from home_base_prepare import private_path, sha
from home_base_readout import MAX_WIDTH, Readout
from safetensors import safe_open
from safetensors.torch import save

VERSION = "home.frozen.review.v1"


def serialize(model):
    if not isinstance(model, Readout):
        raise ValueError("unknown_readout")
    state = {
        "center": model.center,
        "weight": model.weight,
        "intercept": torch.tensor(model.intercept, dtype=torch.float64),
    }
    _validate(state)
    return save(state, metadata={"version": VERSION, "contract": model.contract})


def _validate(state):
    if (
        set(state) != {"center", "weight", "intercept"}
        or state["center"].ndim != 1
        or not 1 <= state["center"].numel() <= MAX_WIDTH
        or state["center"].shape != state["weight"].shape
        or state["intercept"].ndim != 0
        or not all(x.dtype == torch.float64 and x.isfinite().all().item() for x in state.values())
    ):
        raise ValueError("invalid_checkpoint")


def restore(path: Path, digest: str, contract: str):
    private_path(path)
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 200_000
        or sha(path.read_bytes()) != digest
    ):
        raise ValueError("wrong_readout_digest")
    with safe_open(path, framework="pt", device="cpu") as source:
        if source.metadata() != {"version": VERSION, "contract": contract}:
            raise ValueError("wrong_feature_contract")
        state = {name: source.get_tensor(name) for name in source.keys()}
    _validate(state)
    if sha(path.read_bytes()) != digest:
        raise ValueError("readout_changed")
    return Readout(state["center"], state["weight"], state["intercept"].item(), contract)
