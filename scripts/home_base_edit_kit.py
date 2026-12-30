"""Pin an offline edit review to one planner. Never dispatch device commands."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from time import monotonic_ns

import home_base_bundle as core
import home_base_withdrawal_review as review
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha

VERSION = "home.offline.edit-review.v1"
_GROUPS = {
    "order": review.VERSION,
    "kind": review.KIND_VERSION,
    "direction": review.DIRECTION_VERSION,
}
_UPDATES = ("order0", "order2", "kind1", "kind2")
_SLOTS = {f"{name}{i}": v for name, v in _GROUPS.items() for i in range(3)}
_SLOTS.update({"intent_" + name: _SLOTS[name] for name in _UPDATES})


def _pin(value):
    if type(value) is not str or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("invalid_edit_pin")
    return value


def _manifest(pin, records):
    return encoded(
        dict(
            format=VERSION,
            core=_pin(pin),
            preview=review.PREVIEW_VERSION,
            runtime=[sha(Path(f).read_bytes()) for f in (__file__, review.__file__)],
            heads=records,
        )
    )


def _reviewers(folder, records):
    if type(records) is not dict or set(records) != set(_SLOTS):
        raise ValueError("invalid_edit_inventory")
    models = {}
    designs = set()
    for key, version in _SLOTS.items():
        item = records[key]
        if (
            type(item) is not dict
            or set(item) != {"digest", "design", "chars"}
            or type(item["chars"]) is not list
        ):
            raise ValueError("invalid_edit_record")
        ident = _pin(item["design"])
        if ident in designs:
            raise ValueError("duplicate_edit_design")
        designs.add(ident)
        model = review.restore(
            folder / (key + ".safetensors"),
            digest=item["digest"],
            design=ident,
            chars=tuple(item["chars"]),
            version=version,
        )
        if any(
            model.lookup == other.lookup
            and all(torch.equal(x, y) for x, y in zip(model.parameters(), other.parameters(), strict=True))
            for other in models.values()
        ):
            raise ValueError("duplicate_edit_model")
        models[key] = model
    return models


def pack(folder, pin, entries):
    """Copy reviewed private inputs into a new directory. Commit the marker last.

    entries maps each fixed slot to (path, weight digest, design digest, vocabulary).
    Verify the individual training artifacts before supplying their pins.
    """
    private_path(folder)
    if folder.exists() or folder.is_symlink() or set(entries) != set(_SLOTS):
        raise ValueError("new_edit_kit_required")
    _pin(pin)
    folder.mkdir(mode=0o700)
    records = {}
    for key in _SLOTS:
        path, digest, design, chars = entries[key]
        path = private_path(Path(path))
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 1_600_000:
            raise ValueError("invalid_edit_source")
        raw = path.read_bytes()
        if sha(raw) != _pin(digest):
            raise ValueError("edit_source_mismatch")
        _write(folder / (key + ".safetensors"), raw)
        records[key] = dict(digest=digest, design=design, chars=list(chars))
    _reviewers(folder, records)
    payload = _manifest(pin, records)
    if len(payload) > 1024 * 1024:
        raise ValueError("oversize_edit_marker")
    _write(folder / "edits.json", payload)
    return sha(payload)


def restore(folder, pin, expected):
    private_path(folder)
    marker = folder / "edits.json"
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {p.name for p in folder.iterdir()} != {"edits.json", *(key + ".safetensors" for key in _SLOTS)}
        or marker.is_symlink()
        or not marker.is_file()
        or marker.stat().st_size > 1024 * 1024
    ):
        raise ValueError("invalid_edit_kit")
    raw = marker.read_bytes()
    if sha(raw) != _pin(expected):
        raise ValueError("edit_digest_mismatch")
    records = json.loads(raw, object_pairs_hook=core._unique)["heads"]
    if raw != _manifest(pin, records):
        raise ValueError("mismatched_edit_runtime")
    return _reviewers(folder, records)


def _wrap(submit, models):
    def group(name, updated=False):
        keys = [f"{name}{i}" for i in range(3)]
        return tuple(models["intent_" + k if updated and k in _UPDATES else k] for k in keys)

    directions = group("direction")
    original = group("order")
    kinds = group("kind")
    review.build(original, kind_panel=kinds, direction_panel=directions)
    interpret = review.build(group("order", True), kind_panel=group("kind", True), direction_panel=directions)

    def propose(record):
        private = deepcopy(record)
        source = submit(private)
        if encoded(private) != encoded(record):
            raise ValueError("changed_edit_input")
        protect = review.protect(lambda _: source, original, kind_panel=kinds, direction_panel=directions)
        result = protect(record)
        plan = result["plan"]
        if (
            plan["mode"] != "advice"
            or plan["executed"] is not False
            or result["trial"] != review.PREVIEW_VERSION
            or result["record"] != sha(encoded(record))
            or plan["preserve"] != result["explicit_preserve"] + result["withdrawn"]
        ):
            raise ValueError("invalid_edit_result")
        if plan["route"] != "write" or result["withdrawn"] or not plan["preserve"]:
            return result
        # A second opinion can describe an existing protection only. It cannot
        # remove that protection, veto a step, or revive a stopped proposal.
        start = monotonic_ns()
        frozen = review._decision(plan)
        view = interpret(record, source)
        if view.guarded == frozen and view.withdrawn:
            if (
                view.intent.steps != frozen.steps
                or view.intent.route != frozen.route
                or view.intent.preserve + view.withdrawn != frozen.preserve
            ):
                raise ValueError("inconsistent_edit_annotation")
            result = dict(
                result, explicit_preserve=list(view.intent.preserve), withdrawn=list(view.withdrawn)
            )
        return dict(result, review_ms=result["review_ms"] + (monotonic_ns() - start) / 1e6)

    return propose


def load(model, bundle, pin, edits, expected):
    models = restore(edits, pin, expected)
    return _wrap(core.load(model, bundle, pin), models)


def verify(model, bundle, pin, edits, expected):
    models = restore(edits, pin, expected)
    _wrap(None, models)
    return dict(
        core.verify(model, bundle, pin),
        edits=expected,
        edit_reviewers=len(models),
        preview=review.PREVIEW_VERSION,
    )


def replay(model, bundle, pin, edits, expected, source, output):
    """Load once. No output is created until every private example has passed."""
    private_path(output)
    private_path(source)
    if (
        output.exists()
        or output.is_symlink()
        or any(output.resolve().is_relative_to(p.resolve()) for p in (bundle, model, edits))
    ):
        raise ValueError("new_private_result_required")
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("invalid_private_batch")
    rows = source.read_bytes().splitlines()
    if not 1 <= len(rows) <= 4096 or any(not row or len(row) > 262144 for row in rows):
        raise ValueError("invalid_private_batch")
    propose = load(model, bundle, pin, edits, expected)
    results = [encoded(propose(json.loads(row, object_pairs_hook=core._unique))) + b"\n" for row in rows]
    _write(output, b"".join(results))
    return dict(
        format=VERSION, digest=pin, edits=expected, mode="advice", proposals=len(rows), device_commands=0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check, run = (commands.add_parser(name) for name in ("verify", "replay"))
    for cmd in check, run:
        for name in ("model", "bundle", "edits"):
            cmd.add_argument("--" + name, required=True, type=Path)
        cmd.add_argument("--digest", dest="pin", required=True)
        cmd.add_argument("--edits-sha256", dest="expected", required=True)
    run.add_argument("--input", dest="source", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        report = {"verify": verify, "replay": replay}[command](**args)
    except Exception:
        parser.error("Offline edit review failed. Check private inputs, digests and runtime.")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
