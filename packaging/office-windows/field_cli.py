"""Run the native field executor from the office's separately reviewed release."""

import hashlib
import importlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


# The office gateway can acknowledge a write before its mesh reports the new power.
READBACK_OFFSETS_SECONDS = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def run(field, args):
    if not (len(args) >= 3 and args[-3] in ("apply", "restore") and args[-2] == "--confirm"):
        return field.main(args)

    read_state, exchange = field._state, field.exchange
    samples = []
    start = time.monotonic()
    before = None
    pending = None

    def record(**row):
        if len(samples) < 12:
            row["elapsed_ms"] = round((time.monotonic() - start) * 1000)
            row["at"] = datetime.now(UTC).isoformat(timespec="milliseconds")
            samples.append(row)

    def read(reader, policy):
        value = read_state(reader, policy)
        record(event="read", power=value.power, brightness_percent=value.brightness,
               color_temperature_kelvin=value.color_temperature)
        return value

    def read_after_ack(reader, policy):
        nonlocal before, pending
        value = read(reader, policy)
        if pending is None:
            before = value
            return value

        node, acknowledged_at = pending
        pending = None
        # Preserve the native full-state comparison, including real changes to
        # brightness or temperature. Extend reads only while the old state persists.
        if policy.node_id == node:
            for offset in READBACK_OFFSETS_SECONDS:
                if value != before:
                    break
                # A slow read can cover several scheduled checks. Skip missed slots.
                remaining = acknowledged_at + offset - time.monotonic()
                if remaining <= 0:
                    continue
                time.sleep(remaining)
                value = read(reader, policy)
        return value

    def send(host, port, request, timeout):
        nonlocal pending
        reply = exchange(host, port, request, timeout)
        if request.get("method") == "gateway_set.prop":
            ack = isinstance(reply, dict) and reply.get("result") == "ok"
            record(event="write_reply", ack=ack)
            nodes = request.get("nodes", [])
            if ack and len(nodes) == 1 and before is not None:
                node = nodes[0]
                target_power = node.get("set", {}).get("p")
                if node.get("nt") == 2 and type(target_power) is bool and target_power != before.power:
                    pending = node["id"], time.monotonic()
        return reply

    # One CLI process handles one confirmed operation. Native code owns authorization,
    # reservation, the write itself, readback comparison and the durable receipt.
    field._state, field.exchange = read_after_ack, send
    try:
        return field.main(args)
    finally:
        field._state, field.exchange = read_state, exchange
        if samples:
            try:
                print("LDM_LAMP_TRACE " + json.dumps(samples, separators=(",", ":")), file=sys.stderr)
            except OSError:
                pass


if __name__ == "__main__":
    archive, expected, *arguments = sys.argv[1:]
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != expected:
        raise SystemExit("Field executor digest mismatch")
    sys.path.insert(0, archive)
    raise SystemExit(run(importlib.import_module("ldm.lamp_control"), arguments))
