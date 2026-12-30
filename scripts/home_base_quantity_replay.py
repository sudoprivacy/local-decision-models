"""Verify or replay the opt-in lamp magnitude layer against an existing private request kit."""

import argparse
import json
import os
from pathlib import Path

import home_base_quantity_preview as preview
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha


def replay(model, root, parent, expected, source, output, input_digest):
    for path in (model, root, source, output):
        private_path(path)
    if (
        output.is_symlink()
        or output.exists()
        or any(output.resolve().is_relative_to(d.resolve()) for d in (root, model))
    ):
        raise ValueError("new_private_result_required")
    limit = 16 * 1024 * 1024
    if source.is_symlink() or not source.is_file() or source.stat().st_size > limit:
        raise ValueError("invalid_private_batch")
    with source.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or sha(data) != input_digest:
        raise ValueError("unexpected_input")
    lines = data.splitlines()
    if not 1 <= len(lines) <= 4096 or any(not row or len(row) > 262144 for row in lines):
        raise ValueError("invalid_private_batch")
    requests = [json.loads(row, object_pairs_hook=preview.kit.edits.core._unique) for row in lines]
    keys = []
    for record in requests:
        preview._input(record)
        keys.append(sha(encoded(record)))
    propose = preview.load(model, root, parent, expected)
    results = []
    typed = 0
    for key, record in zip(keys, requests, strict=True):
        result = propose(record)
        plan = result["plan"]
        if (
            result["record"] != key
            or key != sha(encoded(record))
            or plan["executed"] is not False
            or plan["mode"] != "advice"
        ):
            raise ValueError("invalid_local_advice")
        typed += int(result["trial"] == preview.VERSION)
        results.append(encoded(result) + b"\n")
    blob = b"".join(results)
    _write(output, blob)
    return dict(
        format=preview.VERSION,
        parent=parent,
        digest=expected,
        input_digest=input_digest,
        proposals=len(keys),
        typed=typed,
        output_digest=sha(blob),
        device_commands=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "replay"):
        action = commands.add_parser(name)
        action.add_argument("--model", type=Path, required=True)
        action.add_argument("--root", type=Path, required=True)
        action.add_argument("--parent", required=True)
        action.add_argument("--digest", dest="expected", required=True)
        if name == "replay":
            action.add_argument("--input", dest="source", type=Path, required=True)
            action.add_argument("--input-digest", required=True)
            action.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    run = preview.verify if args.pop("command") == "verify" else replay
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        info = run(**args)
    except Exception:
        parser.error("Local lamp replay failed. Check private files, release and input digests.")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
