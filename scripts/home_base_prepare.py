"""Prepare a local-only smart-home model experiment. Nothing here opens a device."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import unicodedata
from pathlib import Path

from ldm import home_base as h

ROOT = Path(__file__).resolve().parents[1]


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def private_path(path):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("use_private_directory_outside_git")
    return path


def _key(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    value = "".join(c for c in text if not (c.isspace() or unicodedata.category(c).startswith("P")))
    if not value:
        raise ValueError("empty_key")
    return value


def catalog(records):
    if type(records) is not list or not records:
        raise ValueError("empty_catalog")
    rooms = {}
    seen = set()
    for r in records:
        if type(r) is not dict or set(r) != {"name", "devices"} or type(r["devices"]) is not list:
            raise ValueError("invalid_room_schema")
        devices = []
        for d in r["devices"]:
            if type(d) is not dict or not {"name", "kind"} <= d.keys() <= {"name", "kind", "channels"}:
                raise ValueError("invalid_device_schema")
            if type(d.get("channels", [])) is not list:
                raise ValueError("invalid_channel_list")
            devices.append(h.Device(d["name"], d["kind"], tuple(d.get("channels", []))))
        room = h.Room(r["name"], tuple(devices))
        if _key(room.name) in seen or len({_key(d.name) for d in devices}) != len(devices):
            raise ValueError("ambiguous_catalog")
        seen.add(_key(room.name))
        rooms[room.name] = room
    return rooms


def _interface(lamp_groups, turn_review=False):
    if type(lamp_groups) is not bool or type(turn_review) is not bool or (turn_review and not lamp_groups):
        raise ValueError("invalid_scope_mode")
    if turn_review:
        import home_base_turn

        return home_base_turn
    if lamp_groups:
        import home_base_lamp_groups

        return home_base_lamp_groups
    return h


def verify_interface(manifest, *, lamp_groups=False, turn_review=False):
    interface = _interface(lamp_groups, turn_review)
    if (
        manifest["version"] != interface.VERSION
        or manifest["source"] != sha(Path(h.__file__).read_bytes())
        or ("lamp_groups_source" in manifest) != lamp_groups
        or (
            lamp_groups
            and manifest["lamp_groups_source"] != sha(Path(_interface(True).__file__).read_bytes())
        )
        or ("turn_review_source" in manifest) != turn_review
        or (turn_review and manifest["turn_review_source"] != sha(Path(interface.__file__).read_bytes()))
    ):
        raise ValueError("decision_code_changed")
    return interface


def _split(rooms, records, *, test=False, interface=h):
    if type(records) is not list or not records:
        raise ValueError("empty_split")
    names, devices, texts = set(), set(), set()
    for item in records:
        required = {"room", "text", "labels"}
        optional = {"metric"} if test else set()
        if type(item) is not dict or not required <= item.keys() <= required | optional:
            raise ValueError("invalid_record")
        if item["room"] not in rooms or type(item["labels"]) is not list:
            raise ValueError("unbound_record")
        room = rooms[item["room"]]
        interface.training_rows(room, item["text"], item["labels"])
        metric = item.get("metric", "exact")
        if metric not in ("exact", "no_write", "no_power"):
            raise ValueError("unknown_metric")
        if metric != "exact" and item["labels"][0] not in ("stop", "mentor"):
            raise ValueError("inconsistent_metric")
        names.add(room.name)
        devices.update(_key(d.name) for d in room.devices)
        texts.add(_key(item["text"]))
    if len(texts) != len(records):
        raise ValueError("repeated_phrase")
    return names, devices, texts


def prepare(
    data, seed, *, deferred_supervision="all", lamp_groups=False, turn_review=False, joint_supervision=False
):
    interface = _interface(lamp_groups, turn_review)
    if type(joint_supervision) is not bool or (joint_supervision and not turn_review):
        raise ValueError("joint_supervision_requires_review")
    if deferred_supervision not in ("all", "route-only") or (turn_review and deferred_supervision != "all"):
        raise ValueError("unknown_deferred_supervision")
    if type(data) is not dict or set(data) != {"rooms", "train", "held"} or type(seed) is not int:
        raise ValueError("invalid_experiment")
    rooms = catalog(data["rooms"])
    train, held = data["train"], data["held"]
    train_keys = _split(rooms, train, interface=interface)
    test_keys = _split(rooms, held, test=True, interface=interface)
    if any(a & b for a, b in zip(train_keys, test_keys, strict=True)):
        raise ValueError("train_test_overlap")
    rows = []
    replaced = 0
    for r in train:
        group = interface.training_rows(rooms[r["room"]], r["text"], r["labels"])
        if joint_supervision:
            # Teach when and what together. A future or negated operation
            # has no per-device goal for the current turn.
            original = _interface(True).training_rows(rooms[r["room"]], r["text"], r["labels"])
            group.extend(original[:1] if r["labels"][0] in ("mentor", "stop") else original)
        if deferred_supervision == "route-only" and r["labels"][0] == "mentor":
            # Keep per-request weight, minibatch boundaries and shuffle identical.
            # Do not teach that a deferred action means "stop" for every endpoint
            # in this experiment. The route still forbids immediate dispatch.
            replaced += len(group) - 1
            group = [group[0]] * len(group)
        rows.extend(group)
    random.Random(seed).shuffle(rows)
    batches = [interface.questions(rooms[r["room"]], r["text"]) for r in held]
    review = {"rooms": [r for r in data["rooms"] if r["name"] in test_keys[0]], "held": held}
    files = {
        "train.jsonl": b"".join(encoded(r) + b"\n" for r in rows),
        "held.private.json": encoded(batches),
        "answers.private.json": encoded(review),
    }
    design = dict(
        version=interface.VERSION,
        source=sha(Path(h.__file__).read_bytes()),
        seed=seed,
        distinct=len(train),
        rows=len(rows),
        n=len(held),
        no_overlap=True,
        files={name: sha(content) for name, content in files.items()},
    )
    if lamp_groups:
        design["lamp_groups_source"] = sha(Path(_interface(True).__file__).read_bytes())
    if turn_review:
        design["turn_review_source"] = sha(Path(interface.__file__).read_bytes())
    if joint_supervision:
        design["joint_supervision"] = True
    if deferred_supervision != "all":
        design.update(deferred_supervision=deferred_supervision, replaced_device_rows=replaced)
    return files, design


def write_bundle(
    data,
    dest,
    seed,
    *,
    deferred_supervision="all",
    lamp_groups=False,
    turn_review=False,
    joint_supervision=False,
):
    files, design = prepare(
        data,
        seed,
        deferred_supervision=deferred_supervision,
        lamp_groups=lamp_groups,
        turn_review=turn_review,
        joint_supervision=joint_supervision,
    )
    private_path(dest).mkdir(mode=0o700)
    # The manifest is the completion marker. Never reuse an interrupted directory.
    for name, raw in [*files.items(), ("manifest.json", encoded(design))]:
        with open(dest / name, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as out:
            out.write(raw)
    return {k: design[k] for k in ("version", "distinct", "rows", "n")} | {"digest": sha(encoded(design))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--lamp-groups", action="store_true", help="Use the isolated lamp exception vocabulary")
    p.add_argument(
        "--turn-review",
        action="store_true",
        help="Include the parallel intent and scope question (requires --lamp-groups)",
    )
    p.add_argument(
        "--joint-supervision",
        action="store_true",
        help="Retain route and applicable device supervision with --turn-review",
    )
    p.add_argument("--deferred-supervision", choices=("all", "route-only"), default="all")
    args = p.parse_args()
    try:
        data = json.loads(private_path(args.input).read_bytes())
        print(
            json.dumps(
                write_bundle(
                    data,
                    args.out,
                    args.seed,
                    deferred_supervision=args.deferred_supervision,
                    lamp_groups=args.lamp_groups,
                    turn_review=args.turn_review,
                    joint_supervision=args.joint_supervision,
                )
            )
        )
    except (OSError, ValueError, TypeError, KeyError):
        p.error("Invalid private experiment or destination. No data printed.")


if __name__ == "__main__":
    main()
