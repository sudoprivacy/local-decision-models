"""Verify a sealed offline room kit or replay a private JSONL without dispatch."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import monotonic_ns

import home_base_release_audit as audit
import home_base_room_kit as kit
import torch
from home_base_prepare import encoded, private_path, sha


def _paths(model, bundle, source, output):
    for path in source, output:
        private_path(path)
        if path.is_symlink() or any(path.resolve().is_relative_to(p.resolve()) for p in (model, bundle)):
            raise ValueError("private_batch_outside_package_required")
    if output.exists() or not output.parent.is_dir():
        raise ValueError("new_output_required")


def _publish(output, payload):
    # Link only a complete file. Never replace a result created by another run.
    stream = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


def _checked(record, result):
    receipt = result.receipt
    audit._validate_shape(receipt)
    audit.quantities.checked(record, receipt)
    plan = receipt["plan"]
    if plan["mode"] != "advice" or plan["executed"] is not False:
        raise ValueError("advice_required")
    return receipt


def _latency(times):
    return dict(median=round(median(times), 2), p95=round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 2))


def replay(model, bundle, pin, source, input_sha256, output):
    """Validate the whole input first. Export only audited receipts, in order."""
    _paths(model, bundle, source, output)
    records = audit._read(source, input_sha256)
    for record in records:
        kit.room.replay.questions(record, final_state=True)
        encoded(record)

    review = kit.load(model, bundle, pin)
    payload = bytearray()
    routes = Counter()
    extra = 0
    elapsed, inference = [], []
    for record in records:
        request = deepcopy(record)
        start = monotonic_ns()
        result = review(request)
        elapsed.append((monotonic_ns() - start) / 1e6)
        receipt = _checked(record, result)
        line = encoded(receipt)
        if len(line) > 262144 or len(payload) + len(line) + 1 > 16 * 1024 * 1024:
            raise ValueError("oversize_audit_export")
        payload.extend(line + b"\n")
        routes[receipt["plan"]["route"]] += 1
        extra += int(result.timing is not None)
        inference.append(receipt["plan"]["inference_ms"])

    summary = dict(
        format=kit.VERSION,
        digest=pin,
        input_sha256=input_sha256,
        output_sha256=sha(payload),
        mode="advice",
        device_commands=0,
        proposals=len(records),
        routes=dict(routes),
        second_batches=extra,
        inference_ms=_latency(inference),
        planner_ms=_latency(elapsed),
    )
    _publish(output, payload)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check, run = (commands.add_parser(name) for name in ("verify", "replay"))
    for command in check, run:
        command.add_argument("--model", required=True, type=Path)
        command.add_argument("--bundle", required=True, type=Path)
        command.add_argument("--digest", dest="pin", required=True)
    run.add_argument("--input", dest="source", required=True, type=Path)
    run.add_argument("--input-sha256", required=True)
    run.add_argument("--output", required=True, type=Path)
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    torch.set_num_threads(1)
    try:
        if command == "verify":
            result = kit.verify(options["model"], options["bundle"], options["pin"])
        else:
            result = replay(**options)
    except Exception:
        parser.error("Room kit failed. Check private paths, digests, input format and runtime.")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
