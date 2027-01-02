"""Opt-in, offline paired lamp calibration using a single frozen 9B forward.

The registered single-lamp fit deliberately keeps the paired member bank
unchanged. This experiment fits that bank on active requests only. The other
arms also learn how many devices should change and the purpose of the turn.
There is no command, scheduler or gateway interface here.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import home_base_lamp_update as update
import torch
from home_base_prepare import encoded, private_path, sha

shadow, plans = update.shadow, update.plans
members = shadow.eq.lamps
VERSION = "home.offline.paired-lamp-margin.v1"
ARMS = {
    "members": ("lamps",),
    "extent": ("lamps", "scope"),
    "purpose": ("lamps", "scope", "purpose", "speech"),
}
GROUPS = ("plan", "plan", "purpose", "purpose", "scope", "lamps", "speech")


def freeze(examples, tasks, held, *, parent, arm, margin=1.0):
    """Bind labels and disjoint, unlabelled rooms and wording families before training."""
    if type(arm) is not str or arm not in ARMS:
        raise ValueError("unknown_paired_update_arm")
    split = update.freeze(examples, tasks, held, parent=parent, margin=margin)
    layout = members.freeze(examples, held, parent=parent)
    active = [e.roles for e in examples if e.goal == "write"]
    if not any("preserve" not in row for row in active) or any(
        set(col) != set(members.ROLES) for col in zip(*active, strict=True)
    ):
        raise ValueError("missing_paired_action_contrast")
    return sha(encoded([VERSION, arm, ARMS[arm], margin, split, layout]))


def _keys(parent, contract, arm):
    if (
        type(parent) is not shadow.Candidate
        or not plans._pin(parent.digest)
        or not plans._pin(contract)
        or type(arm) is not str
        or arm not in ARMS
    ):
        raise ValueError("invalid_paired_parent")
    fields = {k: sha(encoded([VERSION, parent.digest, contract, arm, k])) for k in ARMS[arm]}
    return replace(parent.keys, **fields)


def fit(parent, examples, tasks, held, vectors, *, contract, arm, margin=1.0):
    """Correct existing heads with identical subject/peer ordering to live scoring."""
    keys = _keys(parent, contract, arm)
    if torch.get_num_threads() != 1 or contract != freeze(
        examples, tasks, held, parent=parent.digest, arm=arm, margin=margin
    ):
        raise ValueError("unbound_paired_training")
    deadline = time.monotonic() + 60
    frames = tuple(e.frame for e in examples)
    whole, _ = plans._matrices(frames, vectors)
    paired = shadow.eq._matrix(frames, vectors, "context")
    indices = [2 * i + j for i, e in enumerate(examples) if e.goal == "write" for j in range(2)]
    roles = [v for e in examples if e.goal == "write" for v in e.roles]
    banks = list(parent.banks)

    def correct(index, x, labels):
        banks[index] = update._correct(banks[index], x, labels, deadline, margin=margin)

    correct(5, paired[indices], roles)
    if "scope" in ARMS[arm]:
        correct(4, whole, [plans._labels(e, "described")[0] for e in examples])
    if "purpose" in ARMS[arm]:
        initial, final = whole.chunk(2, dim=1)
        active = shadow.speaker.ACTIVE
        correct(2, initial, tasks)
        correct(3, final, ["now" if t in active else "wait" for t in tasks])
        selected = shadow.speaker._selection(
            tuple((f.binding, t) for f, t in zip(frames, tasks, strict=True)), "combined"
        )
        speech = shadow.speaker._features(frames, vectors, "combined")
        correct(6, speech[selected], [1 if tasks[i] in active else -1 for i in selected])
    result = tuple({} for _ in banks)
    for i, name, _, key in shadow._schema(keys):
        result[i][name] = replace(banks[i][name], contract=key)
    return keys, result


def export(destination, keys, banks):
    """Order the serializer's metadata before hashing, then use normal verified export."""
    private_path(destination)
    if type(banks) is not tuple or len(banks) != len(shadow.LAYOUT):
        raise ValueError("invalid_paired_banks")
    sources = tuple({} for _ in banks)
    with TemporaryDirectory(dir=destination.parent) as work:
        for i, name, filename, key in shadow._schema(keys):
            h = banks[i][name]
            if h.contract != key:
                raise ValueError("wrong_paired_contract")
            raw = shadow.pack.serialize(h)
            end = 8 + int.from_bytes(raw[:8], "little")
            # Offsets in the header are relative to the tensor block. Keep
            # that block intact and only canonicalize the generated JSON.
            header = json.dumps(json.loads(raw[8:end]), sort_keys=True, separators=(",", ":")).encode()
            header += b" " * (-len(header) % 8)
            data = len(header).to_bytes(8, "little") + header + raw[end:]
            path = Path(work) / filename
            with path.open("xb") as f:
                f.write(data)
            sources[i][name] = path, sha(data)
        return shadow.export(destination, keys, sources)


def load(path, digest, *, parent, contract, arm):
    """Check the complete child and the unchanged parts of the specific parent."""
    expected = _keys(parent, contract, arm)
    child = shadow.load(path, digest=digest, base_digest=parent.keys.base)
    if child.keys != expected:
        raise ValueError("wrong_paired_keys")
    for i, role, _, _ in shadow._schema(expected):
        old, new = parent.banks[i][role], child.banks[i][role]
        if (
            not torch.equal(old.center, new.center)
            or old.intercept != new.intercept
            or (GROUPS[i] not in ARMS[arm] and not torch.equal(old.weight, new.weight))
        ):
            raise ValueError("wrong_paired_parent")
    return child
