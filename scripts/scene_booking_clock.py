"""Check ambiguous wall-clock values in an already reviewed scene booking.

The date/time recognizer supplies alternatives, never an intent or action. Only
new times in create/update proposals are checked. Multi-entity utterances are
left to semantic interpretation because source and destination may both occur.
"""
from datetime import datetime, time
import json
import re


def _clock_alternatives(text, proposed, now):
    from recognizers_date_time import recognize_datetime

    entities = recognize_datetime(text, "zh-cn", reference=now.replace(tzinfo=None),
                                  fallback_to_default_culture=False)
    relevant = [e for e in entities if e.type_name in {"datetimeV2.time", "datetimeV2.datetime"}]
    if len(relevant) != 1:
        return set()
    entity = relevant[0]
    # In this contract literal two-digit HH:MM is already a 24-hour time.
    literal = re.findall(r"(?<![0-9:])(?:[01][0-9]|2[0-3]):[0-5][0-9](?![0-9:])", entity.text)
    if len(literal) == 1:
        return {time.fromisoformat(literal[0])}
    clocks = set()
    for value in entity.resolution.get("values", []):
        try:
            if value.get("type") == "datetime":
                stamp = datetime.fromisoformat(value["value"])
                if stamp.date() == proposed.date():
                    clocks.add(stamp.time())
            elif value.get("type") == "time":
                clocks.add(time.fromisoformat(value["value"]))
        except (KeyError, TypeError, ValueError):
            continue
    # The Chinese recognizer emits both 00 and 12 for an explicitly written
    # zero hour as well as for twelve o'clock. Only the latter is ambiguous.
    if re.search(r"(?<![零〇一二两三四五六七八九十\d])(?:[零〇]|0{1,2})\s*[点时]", entity.text):
        return {clock for clock in clocks if clock.hour == 0}
    return clocks


def check_reviewed_clock(calls, text, now):
    """Replace a write only when the same raw clock supports both AM and PM."""
    if len(calls) != 1:
        return calls
    function = calls[0]["function"]
    if function["name"] not in {"create_booking", "move_booking"}:
        return calls
    proposed = datetime.fromisoformat(json.loads(function["arguments"])["local_time"])
    clock = proposed.time()
    clocks = _clock_alternatives(text, proposed, now)
    opposite = clock.replace(hour=(clock.hour + 12) % 24)
    if clocks == {clock, opposite}:
        return [{"type": "function", "function": {"name": "clarify", "arguments": json.dumps({"field": "time"})}}]
    return calls
