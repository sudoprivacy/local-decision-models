"""Run the native field executor from the office's separately reviewed release."""

import hashlib
import importlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def run(field, args):
    # This process runs exactly one native CLI command. Observe existing function
    # returns so that recording a sample never requests another read or write.
    state_code = getattr(getattr(field, "_state", None), "__code__", None)
    exchange_code = getattr(getattr(field, "exchange", None), "__code__", None)
    if not (len(args) >= 3 and args[-3] in ("apply", "restore") and args[-2] == "--confirm"
            and state_code and exchange_code and sys.getprofile() is None):
        return field.main(args)
    events = []
    start = time.perf_counter_ns()

    def record(frame, event, value):
        if event != "return" or len(events) >= 12:
            return
        if frame.f_code is state_code:
            row = {"event": "read"}
            power = getattr(value, "power", None)
            brightness = getattr(value, "brightness", None)
            kelvin = getattr(value, "color_temperature", None)
            if type(power) is bool and type(brightness) is int and type(kelvin) is int:
                row.update(power=power, brightness_percent=brightness, color_temperature_kelvin=kelvin)
        elif frame.f_code is exchange_code:
            request = frame.f_locals.get("request")
            if not isinstance(request, dict) or request.get("method") != "gateway_set.prop":
                return
            row = {"event": "write_reply", "ack": value.get("result") == "ok" if isinstance(value, dict) else None}
        else:
            return
        row["elapsed_ms"] = (time.perf_counter_ns() - start) // 1_000_000
        row["at"] = datetime.now(UTC).isoformat(timespec="milliseconds")
        events.append(row)

    sys.setprofile(record)
    try:
        return field.main(args)
    finally:
        sys.setprofile(None)
        if events:
            try:
                print("LDM_LAMP_TRACE " + json.dumps(events, separators=(",", ":")), file=sys.stderr)
            except OSError:
                pass


if __name__ == "__main__":
    archive, expected, *arguments = sys.argv[1:]
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != expected:
        raise SystemExit("Field executor digest mismatch")
    sys.path.insert(0, archive)
    raise SystemExit(run(importlib.import_module("ldm.lamp_control"), arguments))
