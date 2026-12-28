"""Extra local veto for a synthetic immediate power step with an untouched lamp."""

import json
from time import perf_counter

from . import local_teacher, nine_wire

_TIMING = """你是中文时间状语抽取工具。材料中的物件名称都已替换成“物件”。问：把语句中的时间条件作为答案，最短可以抄哪几个字？只从原句原样截取，不准回答设备名或动作。不具体的时刻、时间段、以事件为参照点也要摘出。没有时间条件时仅填“无”。立即执行、客气话、并列和单独要求某一物件不变都填“无”。
说“饭前请开物件，物件照旧”填“饭前”。
说“请开物件，物件照旧”填“无”。
说“起床后物件打开”填“起床后”。
说“物件打开，到天亮”填“到天亮”。
说“明天物件保持，物件关上”填“明天”。
说“物件先不动，开物件”填“无”。
说“现在打开物件，物件保持不变”填“无”。
摘录后单独核对时机。原话没有限定时间选“默认”，明确此刻就做选“立即”，提出任何其他时间限制、涉及事件先后、截止点或等待、含义不清都选“另有要求”。不能把还未发生的事解释为此刻。"""


def _immediate(text, pair, complete):
    for name in pair:
        text = text.replace(name, "物件")
    schema = {
        "type": "object",
        "required": ["时间", "时机"],
        "additionalProperties": False,
        "properties": {
            "时间": {"type": "string"},
            "时机": {"type": "string", "enum": ["默认", "立即", "另有要求"]},
        },
    }
    raw = complete(_TIMING, json.dumps({"原句": text}, ensure_ascii=False), schema, 48)
    data = json.loads(raw, object_pairs_hook=local_teacher.unique)
    if type(data) is not dict or set(data) != {"时间", "时机"} or type(data["时间"]) is not str:
        raise ValueError("invalid_timing")
    span = data["时间"]
    if span == "无":
        return data["时机"] in ("默认", "立即")
    return bool(span.strip()) and span in text and data["时机"] == "立即"


def check(text, result, *, complete=local_teacher._complete):
    """Review both an offered change and a claim that the requested state already holds."""
    plan = result.get("计划")
    satisfied = result.get("结果") == "verified_unchanged"
    if not satisfied and not (
        plan and len(plan["步骤"]) == len(plan["保持原状"]) == 1 and plan["步骤"][0]["动作"] in {"on", "off"}
    ):
        return result
    start = perf_counter()
    pair = tuple(name for name in nine_wire.LAMPS if name in text)
    reason = None
    try:
        if len(pair) != 2:
            raise ValueError("expected_two_lamps")
        if not _immediate(text, pair, complete):
            reason = "unverified_plan"
    except (KeyError, OSError, TypeError, ValueError):
        reason = "local_review_failed"
    checked = dict(result)
    checked["总耗时毫秒"] += round(1000 * (perf_counter() - start))
    checked["路径"] += " · 30B 时间核对"
    if reason:
        checked["计划"] = None
        checked["结果"] = reason
        checked.pop("已核实灯态", None)
    return checked
