"""Office-local calendar evidence for a future scene run."""

import re
from datetime import datetime, time, timezone

# The recognizer can stop at 零 in 零五, or take 三十 in a minute as a day of the month.
_MINUTE = re.compile(
    r"(?<=[点时])([零〇0][零〇一二两三四五六七八九0-9]|[二三四五]十[一二三四五六七八九]?)(?![零〇一二两三四五六七八九十\d])"
)
_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_UNREAD_DIGIT = re.compile(r"\s*[零〇一二两三四五六七八九十\d]")
_INVALID_MINUTE = re.compile(r"[点时:：](?:[六七八九]十|[6-9]\d)")


def _calendar_input(text, reference):
    """Normalize only the parser input. Map each boundary back to the employee's exact text."""
    if getattr(reference.tzinfo, "key", None) == "Asia/Shanghai":
        text = text.replace("北京时间", " " * len("北京时间"))
    parts, offsets, last = [], [0], 0
    for match in _MINUTE.finditer(text):
        start, end = match.span()
        parts.append(text[last:start])
        offsets.extend(range(last + 1, start + 1))
        digits = match[0].translate(_DIGITS)
        parts.append(digits[0] + (digits[1:].replace("十", "") or "0"))
        offsets.extend((start + 1, end))
        last = end
    parts.append(text[last:])
    offsets.extend(range(last + 1, len(text) + 1))
    return "".join(parts), offsets


def _incomplete_clock(text, entity):
    if entity.type_name not in {"datetimeV2.datetime", "datetimeV2.time"}:
        return False
    # Do not accept a shorter quote when the unconsumed suffix still contains digits.
    return bool(_UNREAD_DIGIT.match(text, entity.end + 1)
                or _INVALID_MINUTE.search(text[entity.start:entity.end + 1]))


def _reference_only(entity, move_context):
    """A relative reference can describe the request, not a proposed clock time."""
    values = entity.resolution.get("values", [])
    allowed = {"PRESENT_REF", "PAST_REF"} if move_context else {"PRESENT_REF"}
    return bool(values) and all(value.get("timex") in allowed for value in values)


def calendar_matches(text, reference, *, move_context=False):
    from recognizers_date_time import recognize_datetime

    normalized, offsets = _calendar_input(text, reference)
    entities = recognize_datetime(
        normalized, "zh-cn",
        reference=reference.replace(tzinfo=None), fallback_to_default_culture=False
    )
    if any(_incomplete_clock(normalized, entity) for entity in entities):
        return []
    return [
        {
            "text": text[offsets[item.start]:offsets[item.end + 1]],
            "times": sorted(
                {
                    v["value"]
                    for v in item.resolution["values"]
                    if v.get("type") == "datetime" and isinstance(v.get("value"), str)
                }
            ),
        }
        for item in entities
        if item.type_name == "datetimeV2.datetime" and not _reference_only(item, move_context)
    ]


def _clock_alternatives(text, proposed, now, *, move_context=False):
    from recognizers_date_time import recognize_datetime

    entities = recognize_datetime(
        text, "zh-cn", reference=now.replace(tzinfo=None), fallback_to_default_culture=False
    )
    relevant = [
        e for e in entities
        if e.type_name in {"datetimeV2.time", "datetimeV2.datetime"} and not _reference_only(e, move_context)
    ]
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


def future_instant(local, now):
    """Resolve only a unique future instant on the office's civil clock."""
    if local.tzinfo is not None or now.utcoffset() is None:
        raise ValueError("expected a local wall clock and a timezone-aware reference")
    instants = set()
    for fold in (0, 1):
        instant = local.replace(tzinfo=now.tzinfo, fold=fold).astimezone(timezone.utc)
        if instant.astimezone(now.tzinfo).replace(tzinfo=None) == local:
            instants.add(instant)
    if len(instants) == 1:
        instant = instants.pop()
        if instant > now.astimezone(timezone.utc):
            return instant
    return None


def dated_times(raw, now, *, move_context=False):
    entities = calendar_matches(raw, now, move_context=move_context)
    if len(entities) != 1:
        return ()
    instants = [datetime.fromisoformat(value) for value in entities[0]["times"]]
    # Weekday expressions can resolve to both the previous week and the next.
    # The earlier date is impossible for a future run. Keep all readings on the
    # remaining date so partial AM/PM ambiguity still goes through normal checks.
    instants = [value for value in instants if value.date() >= now.date()]
    if not instants or len({v.date() for v in instants}) != 1:
        return ()
    normalized_text, _ = _calendar_input(raw, now)
    clocks = _clock_alternatives(normalized_text, instants[0], now, move_context=move_context)
    normalized = sorted({v for v in instants if v.time() in clocks})
    if not normalized or any(v.second or future_instant(v, now) is None for v in normalized):
        return ()
    if len(normalized) > 1 and (
        len(normalized) != 2 or (normalized[1] - normalized[0]).total_seconds() != 43200
    ):
        return ()
    return tuple(v.isoformat(timespec="minutes") for v in normalized)


def reply_clock_evidence(raw, now):
    """Normalize explicit date, clock and ordinal data without inferring a commission."""
    from recognizers_date_time import recognize_datetime
    from recognizers_number import recognize_ordinal

    normalized, _ = _calendar_input(raw, now)
    entities = recognize_datetime(
        normalized, "zh-cn", reference=now.replace(tzinfo=None), fallback_to_default_culture=False
    )
    if any(_incomplete_clock(normalized, entity) for entity in entities):
        return None
    facts = []
    for entity in entities:
        if entity.type_name not in {"datetimeV2.datetime", "datetimeV2.time", "datetimeV2.date"}:
            continue
        values = sorted({v["value"] for v in entity.resolution.get("values", []) if v.get("value")})
        if values:
            facts.append((entity.type_name.split(".")[-1], values))
    ordinals = recognize_ordinal(raw, "zh-cn", fallback_to_default_culture=False)
    if len(ordinals) == 1:
        facts.append(("ordinal", [str(ordinals[0].resolution.get("value"))]))
    return facts


def _consistent_times(times, facts):
    if facts is None:
        return []
    result = []
    for i, stamp in enumerate(times, 1):
        local = datetime.fromisoformat(stamp)
        fields = {
            "datetime": local.isoformat(sep=" "),
            "date": local.date().isoformat(),
            "time": local.time().isoformat(),
            "ordinal": str(i),
        }
        if all(fields.get(kind) in values for kind, values in facts):
            result.append(stamp)
    return result
