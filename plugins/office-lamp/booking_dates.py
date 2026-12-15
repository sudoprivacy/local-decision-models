"""Office-local calendar evidence for a future scene run."""

from datetime import datetime, time, timezone
import re


def office_calendar_text(text, reference):
    if getattr(reference.tzinfo, "key", None) == "Asia/Shanghai":
        # Keep offsets aligned with the employee message so quoted evidence includes the zone.
        return text.replace("北京时间", " " * len("北京时间"))
    return text


def calendar_matches(text, reference):
    from recognizers_date_time import recognize_datetime

    entities = recognize_datetime(
        office_calendar_text(text, reference), "zh-cn",
        reference=reference.replace(tzinfo=None), fallback_to_default_culture=False
    )
    return [
        {
            "text": text[item.start:item.end + 1],
            "times": sorted(
                {
                    v["value"]
                    for v in item.resolution["values"]
                    if v.get("type") == "datetime" and isinstance(v.get("value"), str)
                }
            ),
        }
        for item in entities
        if item.type_name == "datetimeV2.datetime"
    ]


def _clock_alternatives(text, proposed, now):
    from recognizers_date_time import recognize_datetime

    entities = recognize_datetime(
        text, "zh-cn", reference=now.replace(tzinfo=None), fallback_to_default_culture=False
    )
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


def dated_times(raw, now):
    entities = calendar_matches(raw, now)
    if len(entities) != 1:
        return ()
    instants = [datetime.fromisoformat(value) for value in entities[0]["times"]]
    # Weekday expressions can resolve to both the previous week and the next.
    # The earlier date is impossible for a future run. Keep all readings on the
    # remaining date so partial AM/PM ambiguity still goes through normal checks.
    instants = [value for value in instants if value.date() >= now.date()]
    if not instants or len({v.date() for v in instants}) != 1:
        return ()
    clocks = _clock_alternatives(office_calendar_text(raw, now), instants[0], now)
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

    entities = recognize_datetime(
        raw, "zh-cn", reference=now.replace(tzinfo=None), fallback_to_default_culture=False
    )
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
