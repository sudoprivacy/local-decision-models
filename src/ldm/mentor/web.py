"""Presentation of validated, non-executing lab proposals for MossWork."""

from time import perf_counter

from .power_selection import review_single
from .preview import LAMPS, NAMES, preview


def _unchanged(result, text, step):
    # "keep" can explain a rejection in the lab. It must never produce a step.
    first = result["9B"]
    name = step["设备"]
    power = step["动作"] == "on"
    if (
        first.get("保持时灯态") is power
        and first["待确认目标"] == name
        and first["逐灯复核"] == {lamp: "keep" for lamp in LAMPS if lamp in text}
    ):
        return name, power
    return None


def _kept_pair(result, text, step):
    """Preserve the disputed goal for display checks, never as a plan."""
    name = step["设备"]
    other = [lamp for lamp in LAMPS if lamp != name and lamp in text]
    first = result["9B"]
    if (
        result["路径"] == "本地 9B → 本地 30B 对照"
        and "冲突" not in result
        and name in LAMPS
        and name in text
        and len(other) == 1
        and result["计划"]["保持原状"] == other
        and step["值"] is None
        and first["动作"] == "keep"
        and first["候选"] == {"步骤": [{"设备": name, "动作": "keep", "值": None}], "保持原状": []}
    ):
        return name, step["动作"] == "on", other[0]
    return None


def guarded_preview(text, *, probe, on_unconfirmed=None):
    """Screen a proposed single power change before display or external comparison."""
    start = perf_counter()
    result = preview(text, probe=probe)
    plan = result["计划"]
    if plan is None or len(plan["步骤"]) != 1 or plan["步骤"][0]["动作"] not in ("on", "off"):
        return result

    def check(raw):
        result["单灯复核"] = True
        reply = probe("power_check", raw)
        if reply == {"reason": "unknown_location"}:
            raise ValueError("unknown_location")
        return reply

    try:
        try:
            review_single(result, text, check)
        except ValueError as exc:
            if str(exc) != "unconfirmed_roles":
                raise
            unchanged = _unchanged(result, text, plan["步骤"][0])
            if not unchanged:
                if on_unconfirmed is not None:
                    # Offline comparisons can inspect the validated local proposal.
                    # The observer cannot change the refusal or its displayed result.
                    from copy import deepcopy

                    on_unconfirmed(deepcopy(plan))
                raise
            name, power = unchanged
            vote = check(text)
            if (
                type(vote) is not dict
                or vote.get("power") is not power
                or vote != {"target": name, "power": power}
            ):
                raise ValueError("independent_disagreement") from exc
            result["计划"] = None
            result["结果"] = "already_on" if power else "already_off"
    except ValueError as exc:
        if str(exc) == "conflicting_intent":
            kept = _kept_pair(result, text, plan["步骤"][0])
            if kept:
                result["待核实灯态"] = kept
        result["计划"] = None
        result["结果"] = {
            "independent_disagreement": "power_scope",
            "unknown_location": "unknown_location",
            "unconfirmed_roles": "unconfirmed_roles",
        }.get(str(exc), "local_review_failed" if result.get("单灯复核") else "power_conflict")
    except (OSError, KeyError, TypeError):
        result["计划"] = None
        result["结果"] = "local_review_failed"
    result["总耗时毫秒"] = round((perf_counter() - start) * 1000)
    return result


def render(result, *, handshake_ms=0):
    if result["实物写入"] is not False or result["云端调用"] is not False:
        raise ValueError("invalid_lab_receipt")
    return format_plan(result, handshake_ms)


def format_plan(result, handshake_ms):
    plan = result["计划"]
    if plan is None:
        body = {
            "local_only": "这条请求需要留在本地，未交给其他模型。",
            "unsupported_projection": "暂时无法可靠区分目标和参数。",
            "invalid_amount": "未能核对时长或亮度值。请用一个明确的时长或百分比重试。",
            "duration_unsupported": "当前预览只支持等一段时间再开关灯，暂不支持分时操作或到时自动恢复。",
            "unverified_timing": "未能确认整句话是否要求在同一个时间点操作。本次已停止。",
            "unverified_request": "没有确认你要我安排延时操作，这次没有生成计划。",
            "unverified_keep": "没有确认你要保持这盏灯的现状，这次没有生成计划。",
            "no_explicit_target": "请明确指定合成房间里的灯。",
            "unverified_plan": "动作、时间或目标未通过复核，已停止。",
            "future_vs_now": "9B 判断为以后执行，本地复核却给出了立即操作的步骤。时间要求不一致，已停止。",
            "non_action": "9B 判断为咨询或文字请求，本地复核却给出了操作步骤。意图不一致，已停止。",
            "local_failed": "暂时无法取得本地 9B 的回复。",
            "local_review_failed": "本地复核没有返回有效结果。",
            "power_conflict": "本地模型对动作或目标的判断不一致，未生成单灯操作计划。",
            "power_scope": "无法确认一次开关能满足整句话，已停止。请核对是否还有其他设备、步骤或时间条件。",
            "unknown_location": "无法确认你指的是当前房间的灯。请说明是哪间房、哪盏灯。",
            "extra_effect": "只列出灯的开关或亮度可能会漏掉其他要求。请说明还要控制什么设备、效果或时间条件。",
            "uncertain_keep": "另一盏灯要保持原样，还是要它最后亮着或关着？请明确它的目标状态。",
            "unconfirmed_roles": "模型没能逐盏核对开关和保持要求，本次没有生成计划。",
            "unverified_lamp_scope": "只列这两盏灯可能会漏掉其他灯。请说明其余灯要打开、关闭还是保持原样。",
            "already_on": "合成房间里这盏灯已经开启，无需重复开灯。",
            "already_off": "合成房间里这盏灯已经关闭，无需重复关灯。",
            "no_action_identified": "未识别出可以确认的操作。如果想调整灯光，请说明每盏灯要达到的状态。",
        }.get(result["结果"], "未取得完整且可核对的计划。")
        if result["结果"] == "verified_unchanged":
            name, power, other = result["已核实灯态"]
            if name not in LAMPS or other not in LAMPS or name == other or type(power) is not bool:
                raise ValueError("invalid_unchanged")
            body = f"合成房间里，{name}已{'开启' if power else '关闭'}，无需重复操作。{other}保持原样。"
    else:
        parts = []
        for step in plan["步骤"]:
            label, action, value = step["设备"], step["动作"], step["值"]
            if label not in NAMES.values():
                raise ValueError("unregistered_target")
            parts.append(
                {
                    "on": f"打开{label}",
                    "off": f"关闭{label}",
                    "keep": f"{label}维持现状",
                    "read": f"查看{label}的开关状态",
                    "bright": f"把{label}亮度调到 {value}%",
                    "delay_on": f"{value} 秒后打开{label}",
                    "delay_off": f"{value} 秒后关闭{label}",
                }[action]
            )
        for lamp in plan["保持原状"]:
            if lamp not in NAMES.values():
                raise ValueError("unregistered_target")
            parts.append(f"{lamp}保持不变")
        body = "，".join(parts) + "。"
        if "调光前需开灯" in result:
            dark = result["调光前需开灯"]
            if dark not in NAMES.values() or not any(
                step["设备"] == dark and step["动作"] == "bright" for step in plan["步骤"]
            ):
                raise ValueError("unmatched_brightness_warning")
            body += f"\n模拟房间里的{dark}初始为关闭状态，无法直接调光。这组操作不能按原计划执行。"
    elapsed = result["总耗时毫秒"] / 1000
    setup = f"建连 {handshake_ms / 1000:.2f} 秒 · " if handshake_ms else ""
    named = result.get("逐灯复核") or "逐灯复核" in result.get("9B", {})
    review = " · 9B 逐灯复核" if named else ""
    if result.get("单灯复核"):
        review += " · 30B 单灯复核"
    return f"**合成房间 · 仅预览**\n\n{body}\n\n{result['路径']}{review} · {setup}规划用时 {elapsed:.2f} 秒 · 未操作设备，未创建预约。"
