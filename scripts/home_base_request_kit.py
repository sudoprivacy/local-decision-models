"""Seal a local planner, revision checks and request reviewers under one offline digest.

Build the existing planner/ and edits/ inside a new private directory first.
This kit has no cloud, scheduling or hardware interface. A valid digest
identifies the evaluated candidate; it is not permission to operate devices.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import home_base_edit_kit as edits
import home_base_purpose_panel as panel
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha

VERSION = "home.offline.request-kit.v1"
_MARKER = "request.json"
_MEMBERS = tuple(f"purpose{i}.safetensors" for i in range(3))


def _manifest(core, revision, members, count):
    if type(count) is not bool:
        raise ValueError("invalid_scope_option")
    runtime = (__file__, panel.__file__, panel.purpose.__file__, panel.purpose.coverage.__file__)
    return encoded(
        dict(
            version=VERSION,
            mode="advice",
            planner=edits._pin(core),
            edits=edits._pin(revision),
            check_count=count,
            members=members,
            runtime={Path(f).name: sha(Path(f).read_bytes()) for f in runtime},
        )
    )


def _layout(root, *, sealed):
    names = {"planner", "edits"}
    if sealed:
        names.update((_MARKER, *_MEMBERS))
    private_path(root)
    if (
        root.is_symlink()
        or not root.is_dir()
        or {p.name for p in root.iterdir()} != names
        or any((root / name).is_symlink() for name in names)
    ):
        raise ValueError("invalid_request_inventory")


def _reviewers(root, members):
    if type(members) is not list or len(members) != 3:
        raise ValueError("invalid_request_inventory")
    items = []
    for name, rec in zip(_MEMBERS, members, strict=True):
        if (
            type(rec) is not dict
            or set(rec) != {"digest", "design", "chars"}
            or type(rec["chars"]) is not list
        ):
            raise ValueError("invalid_request_member")
        items.append(panel.Checkpoint(root / name, rec["digest"], rec["design"], tuple(rec["chars"])))
    return panel.build(tuple(items))


def seal(model, root, planner_pin, edits_pin, checkpoints, *, check_count):
    """Verify the two existing kits and commit the combined marker last."""
    _layout(root, sealed=False)
    if type(checkpoints) is not tuple or len(checkpoints) != 3:
        raise ValueError("expected_three_purpose_models")
    members = []
    for item in checkpoints:
        if type(item) is not panel.Checkpoint or type(item.chars) is not tuple:
            raise ValueError("invalid_request_member")
        members.append(dict(digest=item.digest, design=item.design, chars=list(item.chars)))
    raw = _manifest(planner_pin, edits_pin, members, check_count)
    if len(raw) > 1024 * 1024:
        raise ValueError("oversize_request_marker")
    edits.verify(model, root / "planner", planner_pin, root / "edits", edits_pin)
    for name, item in zip(_MEMBERS, checkpoints, strict=True):
        src = private_path(Path(item.path))
        panel.weights._verify(src, item.digest)
        data = src.read_bytes()
        if sha(data) != item.digest:
            raise ValueError("changed_request_member")
        _write(root / name, data)
    _reviewers(root, members)
    _write(root / _MARKER, raw)
    return sha(raw)


def _checked(model, root, pin):
    _layout(root, sealed=True)
    marker = root / _MARKER
    if not marker.is_file() or marker.stat().st_size > 1024 * 1024:
        raise ValueError("invalid_request_marker")
    raw = marker.read_bytes()
    if sha(raw) != edits._pin(pin):
        raise ValueError("request_digest_mismatch")
    data = json.loads(raw, object_pairs_hook=edits.core._unique)
    if type(data) is not dict or not {"planner", "edits", "members", "check_count"} <= data.keys():
        raise ValueError("invalid_request_marker")
    previous = data["planner"]
    count = data["check_count"]
    if raw != _manifest(previous, data["edits"], data["members"], count):
        raise ValueError("request_runtime_mismatch")
    check = _reviewers(root, data["members"])
    revision = edits.restore(root / "edits", previous, data["edits"])
    stats, receipt, options = edits.core._checked(model, root / "planner", previous)
    options["models"]["check_count"] = count
    edits.core.contact.preview.build(None, **options)
    edits._wrap(None, revision)
    report = dict(
        format=VERSION,
        digest=pin,
        mode="advice",
        planner=previous,
        edits=data["edits"],
        check_count=count,
        reviewers=stats["reviewers"],
        edit_reviewers=len(revision),
        purpose_reviewers=len(_MEMBERS),
        device_commands=0,
    )
    return report, receipt, options, revision, check


def verify(model, root, pin):
    return _checked(model, root, pin)[0]


def _load(model, root, pin):
    info, receipt, options, revision, check = _checked(model, root, pin)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    core = edits.core
    score = core.contact.base.replay.runtime(model, root / "planner" / "core" / "adapter", receipt)
    base = core.duration.protect(core.contact.preview.build(score, **options), score)
    submit = edits._wrap(base, revision)

    def propose(record):
        result, _, elapsed = check(record, submit(record))
        return dict(result, review_ms=result["review_ms"] + elapsed)

    return info, propose


def load(model, root, pin):
    """Verify every component before allocating one scorer for all requests."""
    return _load(model, root, pin)[1]


def replay(model, root, pin, source, output):
    private_path(source)
    private_path(output)
    if (
        output.exists()
        or output.is_symlink()
        or any(output.resolve().is_relative_to(p.resolve()) for p in (root, model))
    ):
        raise ValueError("new_private_result_required")
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("invalid_private_batch")
    rows = source.read_bytes().splitlines()
    if not 1 <= len(rows) <= 4096 or any(not row or len(row) > 262144 for row in rows):
        raise ValueError("invalid_private_batch")
    requests = [json.loads(row, object_pairs_hook=edits.core._unique) for row in rows]
    for record in requests:
        panel.purpose.coverage._input(record)
    report, propose = _load(model, root, pin)
    results = b"".join(encoded(propose(record)) + b"\n" for record in requests)
    _write(output, results)
    return dict(
        report, proposals=len(requests), input_digest=sha(encoded(requests)), output_digest=sha(results)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "replay"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--digest", dest="pin", required=True)
        if name == "replay":
            command.add_argument("--input", dest="source", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("command")
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        result = {"verify": verify, "replay": replay}[action](**args)
    except Exception:
        parser.error("Offline request kit failed. Check source, model, digests and private paths.")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
