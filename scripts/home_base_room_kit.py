"""A portable, offline room planner. No dispatch, scheduler, or credentials.

Wrap one sealed request kit with the numeric, effect, paired power and
withdrawal reviews. The caller must pin the returned digest independently.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import home_base_duration as duration
import home_base_effect_pair as effects
import home_base_quantity_preview as amounts
import home_base_room_trial as room
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha

VERSION = "home.offline.room-kit.v1"
_MARKER = "room.json"
_MEMBERS = ("effect0.safetensors", "effect1.safetensors")


def _layout(root, *, sealed):
    private_path(root)
    names = {"request"}
    if sealed:
        names.update((_MARKER, *_MEMBERS))
    if (
        root.is_symlink()
        or not root.is_dir()
        or {p.name for p in root.iterdir()} != names
        or any((root / name).is_symlink() for name in names)
    ):
        raise ValueError("invalid_room_inventory")


def _manifest(parent, members):
    files = (
        __file__,
        room.__file__,
        room.replay.__file__,
        room.audit.__file__,
        room.intent.__file__,
        room.omission.__file__,
        room.audit.quantities.__file__,
        effects.__file__,
        effects.guard.__file__,
    )
    return encoded(
        dict(
            version=VERSION,
            mode="advice",
            parent=parent,
            amount=amounts.digest(parent),
            effects=members,
            runtime={Path(f).name: sha(Path(f).read_bytes()) for f in files},
        )
    )


def _load_effects(root, members):
    if type(members) is not list or len(members) != 2:
        raise ValueError("invalid_room_effects")
    items = []
    for name, rec in zip(_MEMBERS, members, strict=True):
        if (
            type(rec) is not dict
            or set(rec) != {"digest", "design", "chars"}
            or type(rec["chars"]) is not list
        ):
            raise ValueError("invalid_room_effects")
        items.append(effects.Checkpoint(root / name, rec["digest"], rec["design"], tuple(rec["chars"])))
    return effects.build(tuple(items))


def seal(model, root, parent, checkpoints):
    """Require a verified request/ underneath a new private directory."""
    _layout(root, sealed=False)
    if type(checkpoints) is not tuple or len(checkpoints) != 2:
        raise ValueError("invalid_room_effects")
    members = []
    effects.build(checkpoints)
    for item in checkpoints:
        members.append(dict(digest=item.digest, design=item.design, chars=list(item.chars)))
    raw = _manifest(parent, members)
    if len(raw) > 1024 * 1024:
        raise ValueError("oversize_room_marker")
    _, _, _, edits, _ = amounts._verified(model, root / "request", parent, amounts.digest(parent))
    room._checks(edits)
    for name, item in zip(_MEMBERS, checkpoints, strict=True):
        data = Path(item.path).read_bytes()
        if sha(data) != item.digest:
            raise ValueError("changed_room_effect")
        _write(root / name, data)
    _load_effects(root, members)
    _write(root / _MARKER, raw)
    return sha(raw)


def _checked(model, root, pin):
    _layout(root, sealed=True)
    marker = root / _MARKER
    if not marker.is_file() or marker.stat().st_size > 1024 * 1024:
        raise ValueError("invalid_room_marker")
    raw = marker.read_bytes()
    if sha(raw) != amounts.kit.edits._pin(pin):
        raise ValueError("room_digest_mismatch")
    meta = json.loads(raw, object_pairs_hook=amounts.kit.edits.core._unique)
    if (
        type(meta) is not dict
        or not {"parent", "effects"} <= meta.keys()
        or raw != _manifest(meta["parent"], meta["effects"])
    ):
        raise ValueError("room_runtime_mismatch")
    guard = _load_effects(root, meta["effects"])
    info, receipt, opts, edits, purpose = amounts._verified(
        model, root / "request", meta["parent"], meta["amount"]
    )
    room._checks(edits)
    return (
        dict(info, format=VERSION, parent=meta["parent"], digest=pin, effect_reviewers=2),
        receipt,
        opts,
        edits,
        purpose,
        guard,
    )


def verify(model, root, pin):
    """Recheck every model, runtime and manifest without allocating 9B."""
    return _checked(model, root, pin)[0]


@dataclass(frozen=True, repr=False)
class Review:
    receipt: dict
    binding: str
    trace: dict
    timing: dict | None


def _reviewer(pin, score, opts, edits, purpose, guard):
    veto, annotate = room._checks(edits)

    def review(record):
        source = deepcopy(record)
        original, batch = room.replay._batches(source, True)
        trace = room.score_batch(batch, score, turn_review=True)
        calls = 0
        timing = None

        def answer(rows):
            nonlocal calls, timing
            calls += 1
            if calls == 1:
                if rows != [(q["state"], q["question"]) for q in original]:
                    raise ValueError("unexpected_room_questions")
                return deepcopy([p for _, p in trace["votes"]]), trace["ms"]
            if calls != 2:
                raise ValueError("unexpected_room_retry")

            def checked(second):
                nonlocal timing
                if second != rows or timing is not None:
                    raise ValueError("unexpected_room_retry")
                values, ms = score(second)
                timing = deepcopy(dict(questions=second, values=values, ms=ms))
                return values, ms

            duration.timing_vote(amounts._input(source), source["text"], checked)
            return deepcopy(timing["values"]), timing["ms"]

        base = amounts.build(answer, opts, edits, purpose)(source)
        checked = guard(source, base)
        kept = veto(source, checked.receipt)
        result = annotate(source, kept.receipt)
        receipt = result.receipt
        plan = receipt["plan"]
        room.audit._validate_shape(receipt)
        room.audit.quantities.checked(source, receipt)
        if (
            calls not in (1, 2)
            or (calls == 2) != (timing is not None)
            or encoded(source) != encoded(record)
            or encoded(plan) != encoded(kept.receipt["plan"])
            or plan["executed"] is not False
            or plan["mode"] != "advice"
            or plan["inference_ms"] != trace["ms"] + (timing["ms"] if timing else 0)
            or (timing and (plan["route"] not in ("mentor", "stop") or plan["steps"] or plan["preserve"]))
        ):
            raise ValueError("inconsistent_room_advice")
        binding = sha(
            encoded(
                [VERSION, pin, source, trace, timing, checked.binding, kept.binding, result.binding, receipt]
            )
        )
        return Review(receipt, binding, trace, timing)

    return review


def load(model, root, pin):
    """Load the frozen kit once. Keep each result and its score traces private."""
    _, training, opts, edits, purpose, guard = _checked(model, root, pin)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = amounts.kit.edits.core.contact.base.replay.runtime(
        model, root / "request" / "planner" / "core" / "adapter", training
    )
    return _reviewer(pin, score, opts, edits, purpose, guard)
