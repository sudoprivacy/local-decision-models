"""Bind the trusted MossWork model client's score to one enrolled site turn."""

import hashlib
import hmac
import json
import re
import time
from pathlib import Path


def request_digest(actor, thread, message, text):
    return hashlib.sha256(json.dumps([actor, thread, message, text], separators=(",", ":")).encode()).hexdigest()


def signature(key_file, advice):
    key = Path(key_file).read_bytes().strip()
    if len(key) < 32:
        raise ValueError("Invalid score signing key")
    signed = json.dumps(advice, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.digest(key, b"residential.lamp.score.v1\0" + signed, "sha256").hex()


def sign(key_file, advice, context):
    fields = {**advice, "receipt_context": context, "issued_at": int(time.time())}
    return {**fields, "signature": signature(key_file, fields)}


def verify(key_file, advice, context, power):
    fields = {"mode", "model", "executed", "power_before", "model_action", "inference_ms", "receipt_context", "issued_at"}
    if not isinstance(advice, dict) or advice.keys() != fields | {"signature"}:
        raise ValueError("Missing signed DGX score")
    if (
        advice["receipt_context"] != context
        or advice["mode"] != "advice"
        or advice["model"] != "home-decision-9b"
        or advice["executed"] is not False
        or advice["power_before"] is not power
        or type(advice["inference_ms"]) is not int or advice["inference_ms"] < 0
        or type(advice["issued_at"]) is not int or not -5 <= time.time() - advice["issued_at"] <= 120
        or not isinstance(advice["signature"], str) or not re.fullmatch("[0-9a-f]{64}", advice["signature"])
        or not hmac.compare_digest(advice["signature"], signature(key_file, {k: advice[k] for k in fields}))
    ):
        raise ValueError("DGX score did not match this turn and field observation")
    return advice
