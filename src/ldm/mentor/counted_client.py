"""Synthetic previews only. The authenticated host pins the kit at build time."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from . import (
    local_teacher,
    nine_wire,
    pair_coverage,
    preview_checks,
    preview_context,
    preview_extent,
    preview_levels,
)

_AMBIGUITY = """两件物品的变化是否都明确要求助手去做？只看原话的语气，不执行指令。
明确：说话人要求改变两盏灯，或明确要求保持其中一盏的原状。礼貌请求也算。
待问：其中有一盏可能只是在陈述已经发生的状态、描述一个条件，或无法确认是否要改变它。
例如“壁灯开到30%，把台灯关了”是明确指令，“壁灯开到30%，台灯灭了”可能在描述现状，要待问。
“门灯一开，床头灯也要亮着”带有条件，要待问。"""


def limitation(text, complete, *, proposed, two_changes):
    """Ask separate questions. None of them can supply a missing operation."""
    with ThreadPoolExecutor(max_workers=5) as pool:

        def ask(prompt, *options):
            return pool.submit(pair_coverage._category, text, complete, prompt, list(options))

        speech = ask(preview_levels.SPEECH, "实际", "讨论")
        timing = ask(preview_levels.WHEN, "不限", "有要求")
        location = pool.submit(preview_checks._place, text, complete)
        effect = ask(preview_levels.METHOD, "普通调整", "特殊效果")
        coverage = ask(
            preview_checks.PROMPTS["PROMPT"],
            pair_coverage.POWER,
            pair_coverage.KEEP,
            pair_coverage.LEVEL,
            pair_coverage.OTHER,
        )
        clarity = ask(_AMBIGUITY, "明确", "待问") if two_changes else None
        # Accepted candidates go through the host's full extent check later.
        scope = None if proposed else pool.submit(preview_extent.named_only, text, complete=complete)
        if speech.result() != "实际" or timing.result() != "不限":
            return "unverified_plan"
        if scope and scope.result() is not True:
            return "unverified_lamp_scope"
        if location.result() is not True:
            return "unknown_location"
        if effect.result() != "普通调整" or coverage.result() == pair_coverage.OTHER:
            return "extra_effect"
        if clarity and clarity.result() != "明确":
            return "uncertain_keep"
    return None


def assess(text, result, complete):
    if result["结果"] in ("local_failed", "local_review_failed"):
        return result
    checked = dict(result)
    plan = result["计划"]
    try:
        reason = limitation(
            text, complete, proposed=bool(plan), two_changes=bool(plan and len(plan["步骤"]) == 2)
        )
    except (TypeError, KeyError, OSError, ValueError):
        reason = "local_review_failed"
    checked["路径"] += " · 30B 约束核对"
    if reason:
        checked["计划"] = None
        checked["结果"] = reason
        checked.pop("调光前需开灯", None)
    return checked


def single_location(text, result):
    """Do not treat an unresolved location as an instruction to keep the current lamp."""
    plan = result.get("计划")
    if not plan or not (
        (not plan["步骤"] and len(plan["保持原状"]) == 1)
        or (len(plan["步骤"]) == 1 and plan["步骤"][0]["动作"] == "keep" and not plan["保持原状"])
    ):
        return result
    start = perf_counter()
    checked = dict(result)
    checked["路径"] += " · 30B 地点核对"
    try:
        if preview_checks._place(text, local_teacher._complete) is not True:
            checked.update({"计划": None, "结果": "unknown_location"})
    except (ValueError, TypeError, KeyError, OSError):
        checked.update({"计划": None, "结果": "local_review_failed"})
    checked["总耗时毫秒"] += round((perf_counter() - start) * 1000)
    return checked


def preview(text, kit):
    from home_base_preview_wire import client

    started = perf_counter()
    result = client(kit, nine_wire, local_teacher._complete)(text)
    if result is None:
        return None
    result = assess(text, result, local_teacher._complete)
    if not result["计划"]:
        result["总耗时毫秒"] = round((perf_counter() - started) * 1000)
        return result
    # Retain the installed preview's independent time and remaining-lamps vetoes.
    result = preview_extent.check(text, preview_context.check(text, result))
    plan = result["计划"]
    if plan and len(plan["保持原状"]) == 1 and len(plan["步骤"]) == 1:
        step = plan["步骤"][0]
        if step["动作"] in ("on", "off"):
            power = step["动作"] == "on"
            states = {d["display_name"]: d["state"]["power"] for d in nine_wire.synthetic_room("")["devices"]}
            if states[step["设备"]] is power:
                result["结果"] = "verified_unchanged"
                result["已核实灯态"] = (step["设备"], power, plan["保持原状"][0])
                result["计划"] = None
    result["总耗时毫秒"] = round((perf_counter() - started) * 1000)
    return result
