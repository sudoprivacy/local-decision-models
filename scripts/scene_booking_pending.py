"""Resolve a single missing AM/PM slot without reopening the operation or target.

The caller supplies the authenticated conversation and its current catalog. This
module returns a cron proposal; only the site's scheduler can register a job.
"""
from dataclasses import dataclass
from datetime import datetime, tzinfo
import json

from home_registered_scene import scene_catalog
from home_scene_booking import future_instant
from scene_booking_mentor import native_proposal


@dataclass(frozen=True)
class PendingTime:
    owner: tuple[str, str]
    original: str
    operation: str
    target: str
    snapshot: str
    times: tuple[str, str]
    zone: tzinfo


def possible_times(raw, now):
    from home_scene_booking_training import calendar_matches
    from scene_booking_clock import _clock_alternatives

    entities = calendar_matches(raw, now)
    if len(entities) != 1 or len(entities[0]["times"]) != 2:
        return ()
    first, last = (datetime.fromisoformat(v) for v in entities[0]["times"])
    if first.date() != last.date() or (last - first).total_seconds() != 12 * 3600:
        return ()
    if any(d.second or future_instant(d, now) is None for d in (first, last)):
        return ()
    if _clock_alternatives(raw, first, now) != {first.time(), last.time()}:
        return ()
    return tuple(d.isoformat(timespec="minutes") for d in (first, last))


def _snapshot(record):
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _targets(scenes, bookings):
    catalog = scene_catalog(scenes)
    targets = {}
    for s in scenes:
        targets[("create_booking", s["id"])] = (_snapshot(s), f"新增一笔「{s['name']}」预约，保留已有任务")
    for job in bookings:
        scene = catalog.get(job["scene_id"])
        key = ("move_booking", job["id"])
        if key in targets or not scene:
            raise ValueError("invalid conversation booking directory")
        targets[key] = (_snapshot([job, scene]), f"改动原定 {job['local_time']} 的「{scene[0]}」预约")
    return targets


def bind_time(raw, owner, now, scenes, bookings, choose, *, times=None):
    """Called when one local clock from the original request has two readings."""
    if len(owner) != 2 or not all(isinstance(v, str) and v.strip() for v in owner):
        raise ValueError("missing employee or conversation")
    if not raw.strip() or now.utcoffset() is None:
        return None
    if times is None:
        times = possible_times(raw, now)
    if len(times) != 2:
        return None
    targets = _targets(scenes, bookings)
    state = {"员工原话": raw, "当地时刻": now.isoformat(timespec="minutes")}
    commissioned = choose(state, "员工是在请系统实际安排一次未来的场景执行吗？要求解释或给建议时应回答否。",
                          {True: "是，委托实际办理。", False: "否，没有委托办理。"})
    if commissioned is not True:
        return None
    moving = choose(state, "员工明确指示更改一笔已经订好的任务吗？再运行一次可以另外安排，不一定涉及更改旧任务。",
                    {True: "明确委托对原有的那一笔改期。", False: "没有要求改动任何已经订好的任务。"})
    if moving is not True and moving is not False:
        return None
    kind = "move_booking" if moving else "create_booking"
    options = {key: description for key, (_, description) in targets.items() if key[0] == kind}
    if not moving:
        options = {key: next(s["name"] for s in scenes if s["id"] == key[1]) for key in options}
    options[None] = "对象不明，无法唯一选定"
    key = choose(state, "员工点名的是哪一项？", options)
    if key not in options or key not in targets:
        return None
    return PendingTime(tuple(owner), raw, *key, targets[key][0], tuple(times), now.tzinfo)


def reply_clock_evidence(raw, now):
    """Normalize explicit date, clock and ordinal data without inferring a commission."""
    from recognizers_date_time import recognize_datetime
    from recognizers_number import recognize_ordinal

    entities = recognize_datetime(raw, "zh-cn", reference=now.replace(tzinfo=None),
                                  fallback_to_default_culture=False)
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
        fields = {"datetime": local.isoformat(sep=" "), "date": local.date().isoformat(),
                  "time": local.time().isoformat(), "ordinal": str(i)}
        if all(fields.get(kind) in values for kind, values in facts):
            result.append(stamp)
    return result


def resolve_time(raw, pending, owner, now, scenes, bookings, choose, *, clock_evidence=None):
    """Return (outcome, proposal); handoff reroutes the new raw turn, without writing."""
    if not raw.strip() or not isinstance(pending, PendingTime) or pending.owner != tuple(owner):
        return "handoff", None
    key = (pending.operation, pending.target)
    target = _targets(scenes, bookings).get(key)
    if target is None or target[0] != pending.snapshot or now.utcoffset() is None:
        return "stale", None
    local_now = now.astimezone(pending.zone)
    a, b = pending.times
    options = {
        a: f"选较早的 {a.replace('T', ' ')}，办理原来这一笔",
        b: f"选较晚的 {b.replace('T', ' ')}，办理原来这一笔",
        "handoff": "换日期、时刻、对象或业务，提出新要求、询问解释，或撤回原委托",
        "clarify": "还是不能确定选哪个时刻，需要继续询问",
    }
    state = {"原有委托": pending.original, "正在办理": target[1], "在等答复": [a, b], "员工最新原话": raw}
    if clock_evidence is None:
        clock_evidence = reply_clock_evidence(raw, local_now)
    consistent = _consistent_times(pending.times, clock_evidence)
    state["最新原话的日历数值"] = clock_evidence
    options = {k: v for k, v in options.items() if k not in pending.times or k in consistent}
    continuing = choose(state, "最新一句是在给原预约补一个确定的早晚时间吗？仅选择前一个、后一个也算。换业务、解释、犹豫或撤回不算。",
                        {True: "补充确定的早晚时段，同意继续办理原来的这笔。", False: "有其他意思，不能按原来的两选一办理。"})
    if continuing is not True or not consistent:
        return "handoff", None
    if len(consistent) == 1:
        choice = consistent[0]
    else:
        choice = choose(state, "在前一个早时刻和后一个晚时刻中，员工选哪一个？", options)
        if choice not in consistent:
            return (choice if choice in ("clarify", "handoff") else "clarify"), None
    if future_instant(datetime.fromisoformat(choice), local_now) is None:
        return "stale", None
    id_field = "scene_id" if pending.operation == "create_booking" else "booking_id"
    args = {id_field: pending.target, "local_time": choice}
    calls = [{"type": "function", "function": {"name": pending.operation, "arguments": json.dumps(args)}}]
    return "propose", native_proposal(calls, scenes, bookings, local_now)
