"""Bind the trusted MossWork model client's score to one enrolled site turn."""

import hashlib
import hmac
import json
import re
import time
from pathlib import Path


def request_digest(actor, thread, message, text):
    return hashlib.sha256(json.dumps([actor, thread, message, text], separators=(",", ":")).encode()).hexdigest()


LAMP = b"residential.lamp.score.v1\0"
NAMED_LAMP = b"residential.named-lamp.score.v1\0"
CURTAIN = b"residential.curtain.score.v1\0"
CHANNEL = b"residential.channel.score.v1\0"


def policy_context(actor, thread, message, text, policy_digest):
    if not isinstance(policy_digest, str) or not re.fullmatch("[0-9a-f]{64}", policy_digest):
        raise ValueError("Missing target enrollment")
    return [request_digest(actor, thread, message, text), policy_digest]


curtain_context = policy_context


def lamp_context(actor, thread, message, text, handle=None):
    if handle is None:
        return request_digest(actor, thread, message, text)
    return policy_context(actor, thread, message, text, handle)


def signature(key_file, advice, domain=LAMP):
    key = Path(key_file).read_bytes().strip()
    if len(key) < 32:
        raise ValueError("Invalid score signing key")
    signed = json.dumps(advice, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.digest(key, domain + signed, "sha256").hex()


def sign(key_file, advice, context, domain=LAMP):
    fields = {**advice, "receipt_context": context, "issued_at": int(time.time())}
    return {**fields, "signature": signature(key_file, fields, domain)}


def _verify(key_file, advice, context, device_fields, domain):
    fields = {"mode", "model", "executed", "model_action", "inference_ms", "receipt_context", "issued_at"} | device_fields
    if not isinstance(advice, dict) or advice.keys() != fields | {"signature"}:
        raise ValueError("Missing signed DGX score")
    if (
        advice["receipt_context"] != context
        or advice["mode"] != "advice"
        or advice["model"] != "home-decision-9b"
        or advice["executed"] is not False
        or type(advice["inference_ms"]) is not int or advice["inference_ms"] < 0
        or type(advice["issued_at"]) is not int or not -5 <= time.time() - advice["issued_at"] <= 120
        or not isinstance(advice["signature"], str) or not re.fullmatch("[0-9a-f]{64}", advice["signature"])
        or not hmac.compare_digest(advice["signature"], signature(key_file, {k: advice[k] for k in fields}, domain))
    ):
        raise ValueError("DGX score did not match this turn and field observation")
    return advice


def verify(key_file, advice, context, power):
    _verify(key_file, advice, context, {"power_before"}, LAMP)
    if advice["power_before"] is not power:
        raise ValueError("Score does not match the field power")
    return advice


def named_command(text):
    if not isinstance(text, str) or len(text) > 100:
        return None
    match = re.fullmatch(r"(?:请)?(打开|关闭)(?:办公室(?:的)?)?([\w -]{1,50}?)[。！!]?", text.strip())
    if match and match[2] == match[2].strip():
        return match[2], match[1] == "打开"
    return None


def verify_named(key_file, advice, context, name):
    _verify(key_file, advice, context, {"power_before", "lamp_name"}, NAMED_LAMP)
    if advice["lamp_name"] != name or type(advice["power_before"]) is not bool:
        raise ValueError("Score does not identify the named lamp")
    return advice


def verify_curtain(key_file, advice, context):
    _verify(key_file, advice, context, {"position_before", "proposed_position"}, CURTAIN)
    before, proposed = advice["position_before"], advice["proposed_position"]
    if type(before) is not int or not 0 <= before <= 100:
        raise ValueError("Invalid observed curtain position")
    if proposed is not None and (type(proposed) is not int or not 0 <= proposed <= 100):
        raise ValueError("Invalid proposed curtain position")
    return advice


def verify_channel(key_file, advice, context):
    _verify(
        key_file,
        advice,
        context,
        {"device_kind", "device_index", "channel", "online", "contact_closed"},
        CHANNEL,
    )
    limit = {"relay_channel": 2, "panel_channel": 6}.get(advice["device_kind"], 0)
    if (
        type(advice["device_index"]) is not int
        or not 1 <= advice["device_index"] <= 99
        or type(advice["channel"]) is not int
        or not 1 <= advice["channel"] <= limit
        or advice["online"] is not True
        or type(advice["contact_closed"]) is not bool
    ):
        raise ValueError("Invalid channel observation")
    return advice
