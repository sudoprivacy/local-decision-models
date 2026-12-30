"""Transfer one changed reviewer between two pinned offline home planner kits.

Inputs and output stay in a private working directory. A delta never selects
the adapter, the baseline, or its own expected output digest. No network I/O.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import home_base_contact_kit as kit
import home_base_pack as pack
import torch
from home_base_bundle import _unique
from home_base_prepare import private_path, sha
from safetensors import SafetensorError
from safetensors.torch import load


def _open(raw, pin, receipt):
    kit.restore(raw, pin, receipt)
    return load(raw)


def _keys(tensors, name):
    if name not in kit._TYPES:
        raise ValueError("unknown_reviewer")
    return {k for k in tensors if k.startswith(name + ".")}


def make(parent, parent_pin, updated, updated_pin, receipt, *, name):
    """Send the full named head including its vocabulary, never a mixed set of tensors."""
    before = _open(parent, parent_pin, receipt)
    after = _open(updated, updated_pin, receipt)
    keys = _keys(before, name)
    if before.keys() != after.keys() or any(
        not torch.equal(before[k], after[k]) for k in before.keys() - keys
    ):
        raise ValueError("changed_other_reviewer")
    delta = kit.base._serialize({k: after[k] for k in keys})
    if apply(parent, parent_pin, delta, sha(delta), updated_pin, receipt, name=name) != updated:
        raise ValueError("unreproducible_delta")
    return delta


def apply(parent, parent_pin, delta, delta_pin, updated_pin, receipt, *, name):
    """Reconstruct exactly the independently approved full artifact or fail closed."""
    if (
        type(delta) is not bytes
        or not 0 < len(delta) <= kit.base._LIMIT
        or sha(delta) != delta_pin
        or parent_pin == updated_pin
    ):
        raise ValueError("invalid_review_delta")
    tensors = _open(parent, parent_pin, receipt)
    keys = _keys(tensors, name)
    subset = load(delta)
    if subset.keys() != keys:
        raise ValueError("wrong_delta_members")
    tensors.update(subset)
    result = kit.base._serialize(tensors)
    kit.restore(result, updated_pin, receipt)
    return result


def verify_revision_successor(parent, parent_pin, receipt, updated, updated_pin, successor):
    """Audit a trained child adapter and one replacement revision reviewer.

    This does not rebind weights or approve an artifact. Both kits and both
    receipts must already have independent trusted digests. Ordinary deltas
    continue to require a single adapter throughout.
    """
    before = _open(parent, parent_pin, receipt)
    after = _open(updated, updated_pin, successor)
    if successor.get("parent") != receipt["candidate"]:
        raise ValueError("wrong_revision_parent")
    for field in ("model_config_sha256", "plugin_sha256"):
        digest = receipt.get("inputs", {}).get(field)
        if (
            type(digest) is not str
            or len(digest) != 64
            or set(digest) - set("0123456789abcdef")
            or digest != successor.get("inputs", {}).get(field)
        ):
            raise ValueError("revision_training_environment_changed")
    for key in ("adapter_model.safetensors", "scoring_head.safetensors"):
        if successor["candidate"][key] == receipt["candidate"][key]:
            raise ValueError("expected_joint_adapter_update")
    keys = _keys(before, "revision")
    if before.keys() != after.keys() or any(
        not torch.equal(before[k], after[k]) for k in before.keys() - keys - {"binding"}
    ):
        raise ValueError("changed_other_reviewer")
    if all(torch.equal(before[k], after[k]) for k in keys - {"revision.vocab"}):
        raise ValueError("unchanged_revision_model")
    return {"unchanged_reviewers": len(kit._TYPES) - 1, "updated_reviewer": "revision", "device_commands": 0}


def _read(path, limit):
    private_path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("invalid_input")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("invalid_input")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("make", "apply"))
    parser.add_argument("--name", choices=sorted(kit._TYPES), required=True)
    for key in ("receipt", "parent", "input", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("receipt", "parent", "updated"):
        parser.add_argument("--" + key + "-sha256", required=True)
    parser.add_argument("--delta-sha256")
    args = parser.parse_args()
    if (args.mode == "apply") != (args.delta_sha256 is not None):
        parser.error("--delta-sha256 is required only for apply")
    try:
        torch.set_num_threads(1)
        raw = _read(args.receipt, 2**20)
        if sha(raw) != args.receipt_sha256:
            raise ValueError("untrusted_training_receipt")
        receipt = json.loads(raw, object_pairs_hook=_unique)
        parent = _read(args.parent, kit.base._LIMIT)
        data = _read(args.input, kit.base._LIMIT)
        if args.mode == "make":
            out = make(parent, args.parent_sha256, data, args.updated_sha256, receipt, name=args.name)
        else:
            out = apply(
                parent,
                args.parent_sha256,
                data,
                args.delta_sha256,
                args.updated_sha256,
                receipt,
                name=args.name,
            )
        pack._write(private_path(args.output), out)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RuntimeError,
        SafetensorError,
    ):
        parser.error("Cannot verify or write the private review artifact.")
    print(json.dumps(dict(mode=args.mode, bytes=len(out), sha256=sha(out), device_commands=0)))


if __name__ == "__main__":
    main()
