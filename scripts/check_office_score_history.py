"""Compare non-dispatch office scoring runs with matched preceding requests.

Use one History for each version. Record every scoring input, including
preparation, in submission order. Only generated office_turn labels may
differ. Compare answers separately with the model's existing answer checks.
The optional CLI reads a private deployment event log and emits only
aggregate timing results. Neither path contacts the model or the gateway.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

# Single lamp, lamp group, scene name, mixed, intervening probes, mixed.
_COUNTS = (28, 20, 27, 108, 346, 108)
_STAGES = ("mixed_before", "spaced_before", "mixed_after", "spaced_after")


class History:
    def __init__(self):
        self._turns = {}
        self._requests = []

    def record(self, schema, fields, text):
        if not isinstance(schema, str) or not isinstance(text, str) or not isinstance(fields, dict):
            raise ValueError("Invalid score input")
        body = fields.copy()
        if "office_turn" in body:
            turn = body["office_turn"]
            if not isinstance(turn, str) or not turn:
                raise ValueError("Invalid turn reference")
            body["office_turn"] = self._turns.setdefault(turn, len(self._turns))
        raw = json.dumps([schema, body, text], sort_keys=True, allow_nan=False, ensure_ascii=False,
                         separators=(",", ":")).encode()
        self._requests.append(hashlib.sha256(raw).digest())

    def compare(self, other):
        """Report only the first differing position, never content or hashes."""
        if self is other or not self._requests or len(self._requests) != len(other._requests):
            raise ValueError("Need two distinct, nonempty histories of equal length")
        for index, (a, b) in enumerate(zip(self._requests, other._requests, strict=True)):
            if a != b:
                raise ValueError(f"Score input mismatch at position {index + 1}")
        return len(self._requests)


def _timings(event):
    total, p90 = event.get("total"), event.get("p90")
    if (type(event.get("n")) is not int or event["n"] != 36
            or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (total, p90))
            or total < 4 * p90):
        raise ValueError("Invalid 36-command timing summary")
    return total, p90


def audit(events):
    """Verify paired summaries. This cannot override a rollback or approve deployment."""
    measured = []
    compared = False
    switched = False
    ready = False
    for index, event in enumerate(events):
        stage = event.get("stage")
        if stage == "accepted" and index != len(events) - 1:
            raise ValueError("Unexpected prior acceptance")
        if stage in ("rollback", "rollback_verified"):
            raise ValueError("Rolled back")
        if stage == "switch":
            if switched or len(measured) != 2:
                raise ValueError("Missing baseline or repeated switch")
            switched = True
        elif stage == "ready":
            if not switched or ready:
                raise ValueError("Unexpected ready event")
            ready = True
        elif stage == "measured" and event.get("kind") in _STAGES:
            i = len(measured)
            if i >= len(_STAGES) or event["kind"] != _STAGES[i] or (i >= 2) != ready:
                raise ValueError("Missing, duplicated or out-of-order measurement")
            measured.append(_timings(event))
        elif stage == "ordered_comparison":
            if (compared or len(measured) != 4 or event.get("identical") is not True
                    or type(event.get("requests")) is not int or event["requests"] != sum(_COUNTS)
                    or type(event.get("writes")) is not int or event["writes"] != 0):
                raise ValueError("Invalid input equivalence record")
            compared = True
    if (not compared or events[-1].get("stage") != "accepted"
            or type(events[-1].get("writes")) is not int or events[-1]["writes"] != 0):
        raise ValueError("No completed paired comparison")
    result = {}
    for i, label in enumerate(("mixed", "spaced")):
        (a, x), (b, y) = measured[i], measured[i + 2]
        if not (b < a * .92 and y <= x * 1.05):
            raise ValueError(f"{label} latency check failed")
        result[label] = {"total_ms": [a, b], "p90_ms": [x, y], "saved_percent": round(100 * (a - b) / a, 2)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    try:
        result = audit([json.loads(line) for line in args.events.read_bytes().splitlines()])
    except (OSError, ValueError, AttributeError, OverflowError, TypeError):
        parser.error("Could not validate the paired non-dispatch comparison")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
