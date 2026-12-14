"""Resolve a proposed one-time scene reservation from residential model votes.

This is a proposal only. Neither scoring nor resolving calls the scheduler.
"""

from datetime import date, datetime, time, timedelta, timezone

from home_registered_scene import scene_catalog

REVIEW = "是否可以根据员工原话建立这里的这笔预约？"
VERDICTS = {
    False: "不能。提议有误、信息不足或没有委托新建这笔一次性预约。",
    True: "可以。原话明确要求新建，场景和未来日期、时分都完整一致。",
}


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


def booking_questions(text, scenes, now):
    if not isinstance(text, str) or not text.strip() or now.utcoffset() is None:
        raise ValueError("booking requires original text and a site-local reference time")
    directory = scene_catalog(scenes)
    if not directory:
        raise ValueError("booking requires an enrolled scene catalog")
    state = {
        "员工原话": text,
        "当地参考时刻": now.isoformat(),
        "已登记场景": [name for name, _ in directory.values()],
    }
    days = {}
    for offset in range(8):
        day = now.date() + timedelta(days=offset)
        relative = ("今天", "明天", "后天")[offset] if offset < 3 else f"{offset}天后"
        days[day.isoformat()] = f"{day.isoformat()} 星期{'一二三四五六日'[day.weekday()]}（{relative}）"
    return {
        "intent": (
            state,
            "员工要求这一次建立哪种预约？结合原话区别真正委托、改动已有预约和谈论预约。",
            {
                "create": "新建一次将来运行已登记场景的预约",
                "repeat": "建立周期性或条件触发的自动化",
                "change": "修改已有预约或其时间",
                "cancel": "取消、暂停已有预约，或明确要求不要预约",
                "other": "现在运行、问问题、举例、转述、写文字，或没有要求新建预约",
            },
        ),
        "scene": (
            state,
            "原话唯一指定的是哪一套已登记场景？",
            {
                **{key: name for key, (name, _) in directory.items()},
                None: "未点明、未登记或不唯一",
            },
        ),
        "day": (
            state,
            "按当地日历，原话选定哪一天？日期缺失、不唯一或超出选项时选无法确定。",
            {**days, None: "无法唯一确定为以上某一天"},
        ),
        "period": (
            state,
            "原话的目标时刻属于哪个半天？仅给出十二小时制的钟点且未指明早晚时，保留歧义。",
            {
                "am": "明确在午夜到中午之前（00:00 至 11:59）",
                "pm": "明确在中午到午夜之前（12:00 至 23:59）",
                None: "没有明确早晚或时刻，不猜测",
            },
        ),
        "hour": (
            state,
            "换算为十二小时制，钟面指向第几小时？零时和正午均选十二。",
            {**{i: f"{i} 点" for i in range(1, 13)}, None: "未确定具体小时"},
        ),
        "minute_tens": (
            state,
            "将约定时刻的分钟写成两位数，十位是多少？整点写 00，半点写 30。",
            {**{i: f"分钟十位为 {i}" for i in range(6)}, None: "未确定具体分钟"},
        ),
        "minute_units": (
            state,
            "将约定时刻的分钟写成两位数，个位是多少？整点或半点的个位都是零。",
            {**{i: f"分钟个位为 {i}" for i in range(10)}, None: "未确定具体分钟"},
        ),
    }


def resolve_booking(votes, scenes, now):
    """Check model output against this request's catalog and future civil times."""
    if now.utcoffset() is None:
        raise ValueError("missing site timezone")
    if votes["intent"] != "create":
        return {"action": "delegate"}
    if votes["scene"] not in scene_catalog(scenes):
        return {"action": "clarify", "field": "scene"}
    try:
        day = date.fromisoformat(votes["day"])
    except (TypeError, ValueError):
        return {"action": "clarify", "field": "day"}
    if not 0 <= (day - now.date()).days <= 7:
        return {"action": "clarify", "field": "day"}
    if votes["period"] not in ("am", "pm"):
        return {"action": "clarify", "field": "period"}
    hour, tens, units = (votes[k] for k in ("hour", "minute_tens", "minute_units"))
    if type(hour) is not int or not 1 <= hour <= 12:
        return {"action": "clarify", "field": "hour"}
    if type(tens) is not int or not 0 <= tens <= 5 or type(units) is not int or not 0 <= units <= 9:
        return {"action": "clarify", "field": "minute"}
    local = datetime.combine(day, time(hour % 12 + (12 if votes["period"] == "pm" else 0), 10 * tens + units))
    instant = future_instant(local, now)
    if instant is None:
        return {"action": "clarify", "field": "time"}
    return {"action": "propose", "scene": votes["scene"], "at": instant.isoformat()}


def calendar_choices(text, scenes, matches, now):
    """Offer calendar interpretations as data. Only the model may select a tool proposal."""
    if now.utcoffset() is None:
        raise ValueError("missing site timezone")
    directory = scene_catalog(scenes)
    choices = {
        "delegate": "没有要求新建一次已登记场景预约。包括提问、引述、现在执行、改期、取消、提醒和重复规则。",
        "clarify": "想新建一次场景预约，但对象、日期或早晚仍不确定，或选项没有完整准确的未来时间。",
    }
    proposals = {}
    for match in matches:
        for value in match["times"]:
            dt = future_instant(datetime.fromisoformat(value), now)
            if dt is None:
                continue
            for scene, (name, _) in directory.items():
                key = (scene, dt.isoformat())
                proposals[key] = {"action": "propose", "scene": scene, "at": dt.isoformat()}
                choices[key] = (
                    f"新建一次：{dt.astimezone(now.tzinfo).isoformat(timespec='minutes')}，运行「{name}」。"
                )
    state = {
        "员工原话": text,
        "当地参考时刻": now.isoformat(),
        "已登记场景": [n for n, _ in directory.values()],
        "日历识别到的原文片段": [m["text"] for m in matches],
    }
    question = (
        "按员工整句决定是否新建一次预约。核对所指场景、日期、早晚和分钟。"
        "日历给出的只是候选；忽略漏字或不准确的候选。早晚都说得通时应询问。"
    )
    if len(choices) > 26:
        raise ValueError("candidate set exceeds the decision head's single-question capacity")
    return (state, question, choices), proposals


def cron_arguments(decision, proposals, scenes, now):
    """Render an offered proposal for MossWork's cronjob_create; this never registers a job."""
    if decision.get("action") != "propose":
        return None
    if now.utcoffset() is None:
        raise ValueError("missing site timezone")
    scene, instant = decision["scene"], decision["at"]
    if proposals.get((scene, instant)) != decision:
        raise ValueError("selection does not match an offered proposal")
    return scene_cron_arguments(scene, instant, scenes, now)


def scene_cron_arguments(scene, instant, scenes, now):
    """Bind a future date to a server-owned scene and the current cron tool context."""
    catalog = scene_catalog(scenes)
    if scene not in catalog or datetime.fromisoformat(instant) <= now:
        raise ValueError("scene or execution time is no longer available")
    name = catalog[scene][0]
    return {
        "name": name[:80],
        "trigger": f"date:{instant}",
        "task_type": "agent",
        "fresh_thread": False,
        "prompt": f"现在运行已登记的「{name}」场景。",
    }
