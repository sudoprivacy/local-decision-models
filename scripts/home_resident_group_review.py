"""Independently score immediate uniform lamp power from the original employee message."""
import json
import socket
from datetime import datetime


SCHEMA = "residential.room.group_power_plan.v1"


def validate_inventory(frame):
    if not isinstance(frame, dict) or set(frame) != {"observed_at", "lamps"}:
        raise ValueError("Expected an observation time and the complete lamp list")
    stamp = frame["observed_at"]
    if not isinstance(stamp, str) or datetime.fromisoformat(stamp).tzinfo is None:
        raise ValueError("Missing observation time zone")
    lamps = frame["lamps"]
    if not isinstance(lamps, list) or not 2 <= len(lamps) <= 13:
        raise ValueError("Expected 2 to 13 registered lamps")
    if any(not isinstance(row, dict) or set(row) != {"label", "name"} for row in lamps):
        raise ValueError("Expected registered lamp labels and names")
    for field in ("label", "name"):
        values = [lamp[field] for lamp in lamps]
        if (any(not isinstance(v, str) or not v.strip() or len(v) > 128 or not v.isprintable() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("Ambiguous lamp inventory")


def trained_group_review(path, text, frame):
    """Ask the private trained role on this host and check its complete, correlated response."""
    payload = json.dumps({"text": text, "observation": frame}, ensure_ascii=False).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(12)
        conn.connect(str(path))
        conn.sendall(payload)
        with conn.makefile("rb") as reply:
            body = reply.readline(32769)
    if len(body) > 32768 or not body.endswith(b"\n"):
        raise ValueError("Incomplete trained group result")
    return validate_result(json.loads(body), frame)


def validate_result(result, frame):
    """Apply identical correlation and inventory checks on both transports."""
    if (not isinstance(result, dict) or result.get("schema") != SCHEMA
            or result.get("model") != "home-decision-9b" or result.get("mode") != "advice"
            or result.get("executed") is not False or result.get("observed_at") != frame["observed_at"]
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0):
        raise ValueError("Unexpected trained group result")
    goals = result.get("goals")
    if result.get("scope") == "unverified" and goals == {}:
        return result
    labels = {row["label"] for row in frame["lamps"]}
    if (result.get("scope") != "immediate" or not isinstance(goals, dict) or set(goals) != labels
            or any(value not in ("on", "off", "keep") for value in goals.values())):
        raise ValueError("Trained group result has incomplete or unknown lamp goals")
    return result
