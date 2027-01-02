"""Offline recognition of one immediate power change with another lamp excluded.

The question layout is the exact four-row layout of the frozen room scorer.
Model inputs never contain labels. This experiment neither edits a scored
trace nor converts a withheld proposal to permission to operate a device.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import home_base_delay_roles as roles
import home_base_pair_review as pair
import home_base_readout_pack as pack
import home_base_release_audit as audit
import torch
from home_base_pack import _write
from home_base_prepare import _key, encoded, private_path, sha

from ldm import home_base as home

VERSION = "home.offline.lamp-exclusion.v1"
WIDTH = 4096


@dataclass(frozen=True)
class Example:
    binding: str
    names: tuple[str, str]
    family: str


def identify(room, text):
    """Bind to the actual final-state options, device order and location context."""
    home._text(text, 300)
    refs = home._reference_spans(room.devices, text)
    if len(refs) != 2 or refs[0][2] == refs[1][2] or any(d.kind != "lamp" for _, _, d in refs):
        raise ValueError("two_lamps_required")
    rows = audit.final_state_questions(room, text)
    batch = pair._context([(r["state"], r["question"]) for r in rows], room, text)
    names = tuple(device.name for _, _, device in refs)
    if tuple(state["指定对象"] for state, _ in batch[1:3]) != names:
        raise ValueError("unexpected_lamp_order")
    # Collapse both names to the same marker so swapping the lamps cannot leak a template.
    parts = []
    start = 0
    for lo, hi, _ in refs:
        parts.append(text[start:lo])
        start = hi
    parts.append(text[start:])
    masked = _key(" 物件 ".join(parts))
    return Example(sha(encoded(batch)), names, sha(masked.encode()))


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate(entry):
    if (
        type(entry) is not Example
        or not _pin(entry.binding)
        or not _pin(entry.family)
        or type(entry.names) is not tuple
        or len(entry.names) != 2
        or any(type(n) is not str or not n.strip() for n in entry.names)
        or entry.names[0] == entry.names[1]
    ):
        raise ValueError("invalid_exclusion_sample")


def freeze(parent, catalog, examples, labels, reserved):
    """Bind an ordered, family-disjoint manifest. No held-out label is accepted."""
    if not _pin(parent) or not _pin(catalog) or not 1 <= len(examples) <= roles.ridge.MAX_TRAIN // 2:
        raise ValueError("invalid_exclusion_parent_or_count")
    if len(examples) != len(labels) or not 1 <= len(reserved) <= roles.ridge.MAX_ROWS:
        raise ValueError("incomplete_exclusion_split")
    for item in (*examples, *reserved):
        _validate(item)
    if len({r.binding for r in (*examples, *reserved)}) != len(examples) + len(reserved):
        raise ValueError("duplicate_exclusion_example")
    if {r.family for r in examples} & {r.family for r in reserved}:
        raise ValueError("exclusion_template_overlap")
    cases = []
    for r, y in zip(examples, labels, strict=True):
        if (
            type(y) is not roles.Label
            or y.binding != r.binding
            or (
                y != roles.Label(r.binding, "", "decline")
                and (
                    y.target not in r.names
                    or y.action not in ("on", "off")
                    or y.preserve != tuple(n for n in r.names if n != y.target)
                )
            )
        ):
            raise ValueError("invalid_exclusion_label")
        cases.append([r.binding, r.names, r.family, y.target, y.action, y.preserve])
    return sha(encoded([VERSION, parent, catalog, cases, [[e.binding, e.names, e.family] for e in reserved]]))


def frames(examples, features):
    """Bind private vectors to their original request before either fit or evaluation."""
    if not examples or len(features) != len(examples):
        raise ValueError("wrong_exclusion_count")
    result = []
    for example, (binding, matrix) in zip(examples, features, strict=True):
        _validate(example)
        if (
            example.binding != binding
            or not isinstance(matrix, torch.Tensor)
            or matrix.layout != torch.strided
            or matrix.device.type != "cpu"
            or matrix.dtype != torch.float32
            or matrix.shape != (4, WIDTH)
            or not matrix.isfinite().all().item()
        ):
            raise ValueError("wrong_exclusion_capture")
        result.append(roles.Frame(binding, example.names, matrix.detach()))
    return result


def _config(split, training, face):
    if not _pin(split) or not _pin(training):
        raise ValueError("invalid_exclusion_contract")
    return dict(parent=sha(encoded([VERSION, split])), training=training, face=face)


def _name(face, head):
    return f"{face}-{head}.private.safetensors"


def restore(directory, digest, split):
    import json

    private_path(directory)
    manifest = directory / "checkpoint.private.json"
    if directory.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("missing_exclusion_directory")
    raw = manifest.read_bytes()
    if sha(raw) != digest:
        raise ValueError("wrong_exclusion_digest")
    doc = json.loads(raw)
    if (
        set(doc) != {"version", "split", "training", "pins"}
        or doc["version"] != VERSION
        or doc["split"] != split
        or set(doc["pins"]) != {_name(f, h) for f in roles.FACES for h in roles.HEADS}
    ):
        raise ValueError("wrong_exclusion_manifest")
    sets = {}
    for face in roles.FACES:
        cfg = _config(split, doc["training"], face)
        models = {}
        for head in roles.HEADS:
            name = _name(face, head)
            models[head] = pack.restore(directory / name, doc["pins"][name], roles.contract(**cfg, head=head))
            expected = WIDTH * (2 if face == "joint" and head != "member" else 1)
            if models[head].weight.numel() != expected:
                raise ValueError("wrong_exclusion_width")
        sets[face] = (models, cfg)
    return sets


def train(parent, catalog, examples, labels, reserved, *, split, features, output):
    """Train three predeclared comparisons on the training slice only."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if private_path(output).is_symlink() or output.exists():
        raise ValueError("fresh_exclusion_output_required")
    if freeze(parent, catalog, examples, labels, reserved) != split:
        raise ValueError("wrong_exclusion_split")
    train_rows = frames(examples, features)
    training = roles.training_digest(train_rows, labels)
    sets, files = {}, {}
    for face in roles.FACES:
        cfg = _config(split, training, face)
        models = roles.train(train_rows, labels, **cfg)
        sets[face] = (models, cfg)
        for head in roles.HEADS:
            files[_name(face, head)] = pack.serialize(models[head])
    doc = encoded(
        dict(version=VERSION, split=split, training=training, pins={k: sha(v) for k, v in files.items()})
    )
    output.mkdir(mode=0o700)
    for name, raw in files.items():
        _write(output / name, raw)
    _write(output / "checkpoint.private.json", doc)
    reloaded = restore(output, sha(doc), split)
    for face, (models, cfg) in sets.items():
        if roles.predict(models, train_rows, **cfg) != roles.predict(reloaded[face][0], train_rows, **cfg):
            raise ValueError("exclusion_reload_changed")
    return sha(doc)


def compare(sets, examples, features):
    """Three fits and a strict agreement comparison. Return only offline role labels."""
    if set(sets) != set(roles.FACES):
        raise ValueError("incomplete_exclusion_comparison")
    _, reference = sets[roles.FACES[0]]
    rows = frames(examples, features)
    answers = {}
    for face in roles.FACES:
        models, cfg = sets[face]
        if cfg != dict(reference, face=face):
            raise ValueError("mixed_exclusion_checkpoints")
        votes = roles.predict(models, rows, **cfg)
        for rule in ("agree", "member", "position"):
            answers[face, rule] = [roles.pick(v, target_rule=rule) for v in votes]
    for rule in ("agree", "member", "position"):
        answers["unanimous", rule] = [
            a if a == b == c else None
            for a, b, c in zip(*(answers[face, rule] for face in roles.FACES), strict=True)
        ]
    return answers


def evaluate(examples, labels, proposed):
    """Count exact roles, withheld positives, and offers on ineligible turns separately.

    Decline means outside this one-change task. It does not imply that
    a two-change request, a future task, or an observation should be cancelled.
    """
    if not examples or len(examples) != len(labels) or len(examples) != len(proposed):
        raise ValueError("incomplete_exclusion_evaluation")
    counts = dict(correct=0, withheld=0, wrong_lamp=0, wrong_power=0, false_offer=0, declined=0)
    for row, label, guess in zip(examples, labels, proposed, strict=True):
        _validate(row)
        if type(label) is not roles.Label or row.binding != label.binding:
            raise ValueError("misbound_exclusion_truth")
        if guess is not None and (
            type(guess) is not tuple
            or len(guess) != 2
            or type(guess[0]) is not int
            or guess[0] not in (0, 1)
            or guess[1] not in ("on", "off")
        ):
            raise ValueError("invalid_exclusion_prediction")
        if label == roles.Label(row.binding, "", "decline"):
            key = "declined" if guess is None else "false_offer"
        elif (
            label.target not in row.names
            or label.action not in ("on", "off")
            or label.preserve != tuple(n for n in row.names if n != label.target)
        ):
            raise ValueError("invalid_exclusion_truth")
        elif guess is None:
            key = "withheld"
        elif row.names[guess[0]] != label.target:
            key = "wrong_lamp"
        elif guess[1] != label.action:
            key = "wrong_power"
        else:
            key = "correct"
        counts[key] += 1
    return counts
