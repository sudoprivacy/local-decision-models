"""Bind the trusted MossWork model client's score to one enrolled site turn."""

import hashlib
import hmac
import json
import re
import time
import unicodedata
from decimal import Decimal
from pathlib import Path


def request_digest(actor, thread, message, text):
    return hashlib.sha256(json.dumps([actor, thread, message, text], separators=(",", ":")).encode()).hexdigest()


LAMP = b"residential.lamp.score.v1\0"
ROOM_LAMP_GROUP = b"residential.room.lamp-group.v1\0"
ROOM_LAMP_GOALS = b"residential.room.lamp-goals.v1\0"
NAMED_LAMP = b"residential.named-lamp.score.v1\0"
CURTAIN = b"residential.curtain.score.v1\0"
ROOM_CURTAIN = b"residential.room-curtain.score.v1\0"
CHANNEL = b"residential.channel.score.v1\0"
ROOM_CHANNEL = b"residential.room-channel.score.v1\0"
PROPERTY = b"residential.property.score.v1\0"
ROOM_KELVIN = b"residential.room-kelvin.score.v1\0"
ROOM_OPEN_KELVIN = b"residential.room-open-kelvin.score.v1\0"
ROOM_BRIGHTNESS = b"residential.room-brightness.score.v1\0"
ROOM_BACKLIGHT = b"residential.room-backlight.score.v1\0"


def valid_property_value(prop, value):
    if prop == "backlight_on":
        return type(value) is bool
    if prop == "brightness_percent":
        return type(value) is int and 1 <= value <= 100
    return prop == "color_temperature_kelvin" and type(value) is int and 2700 <= value <= 6500


# Extract units and numeric spans only. The room model determines their role.
_BRIGHTNESS_AMOUNT = re.compile(
    r"(?<![0-9A-Za-z.,+负−一二两三四五六七八九十百千零点\-])"
    r"([+负−\-]?(?:[0-9]+(?:[.,][0-9]+)*(?:[eE][+\-]?[0-9]+)?|[一二两三四五六七八九十百千零点]+))\s*(个百分点|个点|[%％]|成)"
)
_BRIGHTNESS_DIGITS = {v: i for i, v in enumerate("零一二三四五六七八九")} | {"两": 2}


def brightness_mentions(text):
    # Folding only these one-codepoint forms keeps offsets in the original text.
    folded = text.translate(str.maketrans("０１２３４５６７８９％．，＋－", "0123456789%.,+-"))
    values = []
    for match in _BRIGHTNESS_AMOUNT.finditer(folded):
        n, unit = match.groups()
        value = None
        if n.isascii() and n.isdigit() and len(n) <= 3:
            value = int(n)
        elif n in _BRIGHTNESS_DIGITS:
            value = _BRIGHTNESS_DIGITS[n]
        elif n == "一百":
            value = 100
        elif re.fullmatch("[一二两三四五六七八九]?十[一二三四五六七八九]?", n):
            tens, ones = n.split("十")
            value = _BRIGHTNESS_DIGITS.get(tens, 1) * 10 + _BRIGHTNESS_DIGITS.get(ones, 0)
        if value is not None and unit == "成":
            value *= 10
        literal = text[match.start():match.end()]
        values.append({"literal": literal, "value": value if value is not None and 1 <= value <= 100 else None})
    return values


def open_kelvin_command(text):
    """Both the named power request and the absolute setting must be explicit."""
    if not isinstance(text, str) or len(text) > 150:
        return None
    m = re.fullmatch(
        r"(?:请)?打开(?:办公室(?:的)?)?([\w -]{1,50}?)(?:(?:[ \t]+|[，,][ \t]*)(?:并(?:将)?)?|并(?:将)?)色温"
        r"(?:设置为|设为|调(?:整)?[为到至成])[ \t]*([0-9]{4})[ \t]*(?:[Kk]|开尔文)[。！!]?", text.strip()
    )
    if m and m[1] == m[1].strip() and valid_property_value("color_temperature_kelvin", int(m[2])):
        return m[1], "color_temperature_kelvin", int(m[2])


def property_command(text):
    """Parse one explicit, absolute device-property request, including its unit."""
    if not isinstance(text, str) or len(text) > 150:
        return None
    text = text.strip()
    compound = open_kelvin_command(text)
    if compound:
        return compound
    backlight = re.fullmatch(
        r"(?:请)?(打开|关闭)(?:办公室(?:的)?)?((?:开关面板|双路继电器)[1-9][0-9]?)(?:的)?背光[。！!]?", text
    )
    if backlight:
        return backlight[2], "backlight_on", backlight[1] == "打开"
    lamp = re.fullmatch(
        r"(?:请)?(?:把|将)?(?:办公室(?:的)?)?([\w -]{1,50}?)(?:的)?(亮度|色温)"
        r"(?:设置为|设为|调(?:整)?[为到至成])[ \t]*([0-9]{1,4})\s*([%％Kk]|开尔文)[。！!]?", text
    )
    if not lamp or lamp[1] != lamp[1].strip():
        return None
    prop = "brightness_percent" if lamp[2] == "亮度" else "color_temperature_kelvin"
    if (prop == "brightness_percent") != (lamp[4] in ("%", "％")):
        return None
    value = int(lamp[3])
    if valid_property_value(prop, value):
        return lamp[1], prop, value


def property_action(prop, before, goal):
    if not all(valid_property_value(prop, v) for v in (before, goal)):
        raise ValueError("Invalid property or requested value")
    if before == goal:
        return "keep"
    if prop == "backlight_on":
        return "backlight_on" if goal else "backlight_off"
    if prop == "brightness_percent":
        return "brighten" if goal > before else "dim"
    return "cooler" if goal > before else "warmer"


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


def verify_lamp_group(key_file, advice, context):
    mixed = isinstance(advice, dict) and advice.get("model_action") == "set_member_power"
    _verify(key_file, advice, context, {"members"}, ROOM_LAMP_GOALS if mixed else ROOM_LAMP_GROUP)
    members = advice["members"]
    if (advice["model_action"] not in ("turn_on", "turn_off", "set_member_power") or not isinstance(members, list)
            or not 2 <= len(members) <= 13):
        raise ValueError("Invalid room lamp group")
    fields = {"name", "handle", "before", "message"}
    if mixed:
        fields.add("goal")
    for member in members:
        if (not isinstance(member, dict) or set(member) != fields
                or (mixed and type(member["goal"]) is not bool)
                or not isinstance(member["name"], str) or not 1 <= len(member["name"]) <= 50
                or not member["name"].isprintable() or type(member["before"]) is not bool
                or not isinstance(member["message"], str) or not re.fullmatch("group-[0-9a-f]{64}", member["message"])
                or (member["handle"] is not None and (not isinstance(member["handle"], str)
                    or not re.fullmatch("[0-9a-f]{64}", member["handle"])))):
            raise ValueError("Invalid signed group member")
    if any(len({member[k] for member in members}) != len(members) for k in ("name", "handle", "message")):
        raise ValueError("Duplicate signed group member")
    if mixed and len({m["goal"] for m in members}) != 2:
        raise ValueError("Expected different member power goals")
    return advice


def verify_curtain(key_file, advice, context):
    _verify(key_file, advice, context, {"position_before", "proposed_position"}, CURTAIN)
    before, proposed = advice["position_before"], advice["proposed_position"]
    if type(before) is not int or not 0 <= before <= 100:
        raise ValueError("Invalid observed curtain position")
    if proposed is not None and (type(proposed) is not int or not 0 <= proposed <= 100):
        raise ValueError("Invalid proposed curtain position")
    return advice


def verify_room_curtain(key_file, advice, context, label):
    _verify(key_file, advice, context, {"target_label", "position_before", "proposed_position"}, ROOM_CURTAIN)
    before, goal = advice["position_before"], advice["proposed_position"]
    if (not isinstance(label, str) or not label or advice["target_label"] != label
            or advice["model_action"] != "set_position"
            or type(before) is not int or type(goal) is not int
            or not 0 <= before <= 100 or not 0 <= goal <= 100 or before == goal):
        raise ValueError("Room curtain decision differs from the registered motor or position")
    return advice


def verify_channel(key_file, advice, context):
    fields = {"device_kind", "device_index", "channel", "online", "contact_closed"}
    from_room = isinstance(advice, dict) and "goal_closed" in advice
    if from_room:
        fields.add("goal_closed")
    _verify(key_file, advice, context, fields, ROOM_CHANNEL if from_room else CHANNEL)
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
    if from_room:
        goal = advice["goal_closed"]
        expected = "keep" if goal is advice["contact_closed"] else ("close_contact" if goal else "open_contact")
        if type(goal) is not bool or advice["model_action"] != expected:
            raise ValueError("Contact goal differs from the room model action")
    return advice


def verify_property(key_file, advice, context, text):
    if isinstance(advice, dict) and "brightness_mode" in advice:
        _verify(key_file, advice, context, {"target", "name", "property", "before", "goal",
                                           "brightness_mode", "amount", "literal"}, ROOM_BRIGHTNESS)
        mode, amount, literal = advice["brightness_mode"], advice["amount"], advice["literal"]
        before, goal = advice["before"], advice["goal"]
        if (advice["property"] != "brightness_percent"
                or any(not isinstance(advice[k], str) or not 1 <= len(advice[k]) <= 50 for k in ("target", "name"))
                or not valid_property_value("brightness_percent", amount)
                or advice["model_action"] != property_action("brightness_percent", before, goal)):
            raise ValueError("Invalid room brightness receipt")
        if mode in ("up_default", "down_default"):
            if literal is not None or brightness_mentions(text):
                raise ValueError("Unexpected literal for a household brightness step")
        elif mode in ("up_by", "down_by", "set"):
            if {"literal": literal, "value": amount} not in brightness_mentions(text):
                raise ValueError("Selected brightness amount differs from the employee message")
        else:
            raise ValueError("Unknown brightness adjustment")
        expected = (amount if mode == "set" else min(100, before + amount) if mode in ("up_default", "up_by")
                    else max(1, before - amount))
        if expected != goal:
            raise ValueError("Brightness goal differs from signed operation")
        return advice
    if isinstance(advice, dict) and "room_backlight" in advice:
        _verify(key_file, advice, context, {"target", "name", "property", "before", "goal", "room_backlight"},
                ROOM_BACKLIGHT)
        if (advice["room_backlight"] is not True or advice["property"] != "backlight_on"
                or not isinstance(advice["target"], str) or not 1 <= len(advice["target"]) <= 50
                or advice["name"] != advice["target"] or type(advice["before"]) is not bool
                or type(advice["goal"]) is not bool or advice["before"] == advice["goal"]
                or advice["model_action"] != ("backlight_on" if advice["goal"] else "backlight_off")):
            raise ValueError("Invalid room indicator target or state")
        return advice
    if isinstance(advice, dict) and "kelvin_literal" in advice:
        return verify_room_kelvin(key_file, advice, context, text)
    _verify(key_file, advice, context, {"target", "name", "property", "before", "goal"}, PROPERTY)
    command = property_command(text)
    if (not command or (advice["name"], advice["property"], advice["goal"]) != command
            or not isinstance(advice["target"], str) or not 1 <= len(advice["target"]) <= 50
            or advice["model_action"] != property_action(advice["property"], advice["before"], advice["goal"])):
        raise ValueError("Property score differs from the request or current value")
    return advice


def verify_room_kelvin(key_file, advice, context, text):
    fields = {"target", "name", "property", "before", "goal", "kelvin_literal"}
    domain = ROOM_KELVIN
    if "same_lamp_open" in advice:
        if advice["same_lamp_open"] is not True:
            raise ValueError("Invalid compound lamp power action")
        fields.add("same_lamp_open")
        domain = ROOM_OPEN_KELVIN
    _verify(key_file, advice, context, fields, domain)
    literal = advice["kelvin_literal"]
    if (advice["property"] != "color_temperature_kelvin"
            or any(not isinstance(advice[k], str) or not 1 <= len(advice[k]) <= 50 for k in ("target", "name"))
            or not isinstance(literal, str) or not 1 <= len(literal) <= 48 or literal not in text
            or advice["model_action"] != property_action(advice["property"], advice["before"], advice["goal"])):
        raise ValueError("Invalid grounded room color temperature")
    token = unicodedata.normalize("NFKC", literal).replace("−", "-")
    match = re.fullmatch(r"([+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)\s*(?:[Kk]|开尔文)", token)
    raw = unicodedata.normalize("NFKC", text).replace("−", "-")
    whole_amount = re.search(r"(?<![0-9a-zA-Z.,+负\-])" + re.escape(token) + r"(?![A-Za-z0-9])", raw)
    if not match or not whole_amount or Decimal(match[1].replace(",", "")) != advice["goal"]:
        raise ValueError("Selected Kelvin literal differs from the signed goal")
    return advice


_BASELINE_DOMAIN = b"residential.named-lamp.baseline.v1\0"


def validate_lamp_sample(body, advice):
    from datetime import UTC, datetime

    if not isinstance(body, dict) or set(body) != {"score", "observed_at", "brightness", "kelvin"}:
        raise ValueError("Incomplete lamp baseline")
    if (body["score"] != advice["signature"] or type(body["brightness"]) is not int
            or not 1 <= body["brightness"] <= 100 or type(body["kelvin"]) is not int
            or not 2700 <= body["kelvin"] <= 6500 or not isinstance(body["observed_at"], str)):
        raise ValueError("Invalid lamp baseline")
    when = datetime.fromisoformat(body["observed_at"])
    # Both clocks are on the office host. Reject a future sample or one
    # taken after the score. The score timestamp is truncated to seconds.
    if (when.tzinfo is None or not 0 <= (datetime.now(UTC) - when).total_seconds() <= 2
            or when.timestamp() >= advice["issued_at"] + 1):
        raise ValueError("Invalid lamp observation time")


def bind_observation(key_file, room, advice):
    """Called by the trusted scorer on its original room input, never on model output fields."""
    name = advice["lamp_name"]
    context = advice["receipt_context"]
    verify_named(key_file, advice, context, name)
    binding = room["lamp_bindings"][name]
    handle = binding.get("target_handle")
    row, = [device for device in room["devices"] if device.get("display_name") == name]
    if (row["product_type"] != 3 or row["online"] is not True or binding["bound"] is not True
            or row["state"]["power"] is not advice["power_before"]
            or advice["model_action"] != ("turn_off" if advice["power_before"] else "turn_on")
            or (handle is None and (not isinstance(context, str) or row.get("demo_lamp") is not True))
            or (handle is not None and (not isinstance(context, list) or len(context) != 2 or context[1] != handle))):
        raise ValueError("Lamp does not match the scored observation")
    body = dict(score=advice["signature"], observed_at=room["observed_at"],
                brightness=row["state"]["brightness_percent"], kelvin=row["state"]["color_temperature_kelvin"])
    validate_lamp_sample(body, advice)
    return body, signature(key_file, body, _BASELINE_DOMAIN)


def verify_lamp_baseline(key_file, context, advice, signed):
    verify_named(key_file, advice, context, advice["lamp_name"])
    if not isinstance(signed, (list, tuple)) or len(signed) != 2:
        raise ValueError("Malformed lamp observation")
    body, tag = signed
    validate_lamp_sample(body, advice)
    if (not isinstance(tag, str) or not tag.isascii()
            or not hmac.compare_digest(signature(key_file, body, _BASELINE_DOMAIN), tag)):
        raise ValueError("Invalid lamp baseline signature")
    return body


_GROUP_BASELINE_DOMAIN = b"residential.lamp-group.baseline.v1\0"


def _group_fields(body, advice):
    """Check the same-turn observation independently of the model's target list."""
    if (not isinstance(body, dict) or set(body) != {"score", "observed_at", "states"}
            or not isinstance(body["states"], list) or len(body["states"]) != len(advice["members"])
            or advice["model_action"] not in ("turn_on", "turn_off")):
        raise ValueError("Incomplete group observation")
    for state in body["states"]:
        if not isinstance(state, dict) or set(state) != {"brightness", "kelvin"}:
            raise ValueError("Invalid group state")
        validate_lamp_sample(dict(state, score=body["score"], observed_at=body["observed_at"]), advice)


def bind_group_observation(key_file, room, advice, score):
    """Bind the real scorer input to the ordered, signed names, handles and power values."""
    verify_lamp_group(key_file, advice, advice["receipt_context"])
    if (room["observed_at"] != score["observed_at"] or score["action"] != advice["model_action"]
            or score["target"] != "group" or room.get("group_lamp_power") is not True):
        raise ValueError("Group score differs from the room observation")
    states = []
    for label, member in zip(score["members"], advice["members"], strict=True):
        name = member["name"]
        row, = [r for r in room["devices"] if r.get("display_name") == name]
        binding = room["lamp_bindings"][name]
        if (row["label"] != label or row["product_type"] != 3 or row["online"] is not True
                or binding["bound"] is not True or binding.get("target_handle") != member["handle"]
                or (member["handle"] is None and row.get("demo_lamp") is not True)
                or row["state"]["power"] is not member["before"]):
            raise ValueError("Group member differs from the room observation")
        states.append(dict(brightness=row["state"]["brightness_percent"],
                           kelvin=row["state"]["color_temperature_kelvin"]))
    body = dict(score=advice["signature"], observed_at=room["observed_at"], states=states)
    _group_fields(body, advice)
    return body, signature(key_file, body, _GROUP_BASELINE_DOMAIN)


def verify_group_baseline(key_file, context, advice, signed):
    verify_lamp_group(key_file, advice, context)
    if not isinstance(signed, (list, tuple)) or len(signed) != 2:
        raise ValueError("Malformed group observation")
    body, tag = signed
    _group_fields(body, advice)
    if (not isinstance(tag, str) or not tag.isascii()
            or not hmac.compare_digest(signature(key_file, body, _GROUP_BASELINE_DOMAIN), tag)):
        raise ValueError("Invalid group observation signature")
    return body["states"]
