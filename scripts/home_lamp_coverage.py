"""Model-based coverage review for candidate lamp actions, without hardware access."""

from collections import Counter


def complete_group_specs(text, state, action):
    if action not in ("turn_on", "turn_off") or state["员工原话"] != text:
        raise ValueError("Power proposal and original request required")
    targets = state["将被操作的全部设备"]
    preserve = state.get("其余会保持原状的灯", [])
    if len(targets) < 2 or len(set(targets + preserve)) != len(targets) + len(preserve):
        raise ValueError("Ambiguous lamp membership")
    verb = {"turn_on": "打开", "turn_off": "关闭"}[action]
    plan = {"员工原话": text, "准备立即执行": {verb: targets, "不动": preserve}}
    audit = (plan, "逐一比较，原话要求的动作、每一盏灯和执行时间是否和这个方案全部吻合？",
             {"exact": "现在就应按此方案操作，目标、方向都正确，所有要求完整无遗漏",
              "different": "不应执行，改错灯、改错方向、有遗漏、需要等候或根本没有委托操作"})
    table = {"员工原话": text, "房间每盏灯的拟执行动作":
             {**{name: verb for name in targets}, **{name: "保持不变" for name in preserve}}}
    contrast = (table, "根据用户要求，逐个核对本次操作。这张表有错误吗？",
                {"different": "有错误，或没有要求立即这样做",
                 "exact": "准确无误地满足了全部要求"})
    alternatives = ({**state, "统一动作": verb}, "这个方案是否完整地执行了原话要求的即时开关操作？",
                    {"exact": "应当立即执行，操作和保留的设备、开关方向都正确",
                     "different": "有设备分错、动作错误、遗漏，或者没有要现在执行"})
    return audit, contrast, alternatives


def review_group(text, state, action, roster, option_votes, *, review_effects=False):
    specs = complete_group_specs(text, state, action)
    if Counter(roster) != Counter(specs[1][0]["房间每盏灯的拟执行动作"].keys()):
        raise ValueError("Incomplete room coverage")
    if review_effects:
        from home_lamp_effects import uniform_power_spec
        specs += (uniform_power_spec(text),)
    return _review(specs, option_votes)


def _review(specs, option_votes):
    answers, cost = option_votes(specs, "default")
    votes = list(answers)
    if len(votes) != len(specs) or any(v not in spec[2] for v, spec in zip(votes, specs)):
        raise ValueError("Missing or unexpected coverage vote")
    return ("exact" if all(v == "exact" for v in votes) else "different"), cost


FIELDS = {"turn_on": "打开电源", "turn_off": "关闭电源", "brighten": "调亮", "dim": "调暗",
          "cooler": "调冷", "warmer": "调暖", "set_brightness": "设定亮度", "set_kelvin": "设定色温"}


def device_scope_spec(text):
    return ({"员工原话": text}, "请找出原话中所有要动的对象。有几种设备需要实际改变？",
         {"exact": "只有照明灯具需要变化，不必动窗帘、开关或别的设备",
          "passive": "未要求此刻执行任何操作",
          "other": "还要求控制窗帘、面板、其他设备，或者要求改变灯具以外的对象"})


def single_specs(text, name, action, *, also_on=False):
    operation = ("打开电源并" if also_on else "") + FIELDS[action]
    return (
        device_scope_spec(text),
        ({"员工原话": text, "这次只处理": name, "准备执行": operation},
         "把礼貌请求理解为委托操作。检查是否漏了另一项操作要求。只要求保持原样的对象不算遗漏。",
         {"other": "还需要实际执行别的动作，或只是转述、询问做法、明确不让执行",
          "exact": "只需把这盏灯按计划处理，已覆盖原话全部要求"}),
    )


def single_coverage(text, room, advice, option_votes, *, review_effects=False):
    action = advice["action"]
    if action not in FIELDS or advice.get("target") == "group":
        return advice
    rows = [r for r in room["devices"] if r["label"] == advice.get("target") and r["product_type"] == 3]
    if not rows:
        return advice
    if len(rows) != 1:
        raise ValueError("Duplicate lamp")
    row = rows[0]
    if review_effects:
        from home_lamp_effects import effect_specs

        try:
            specs = effect_specs(text, row, advice)
        except (KeyError, TypeError, ValueError):
            return clarify(advice, 0)
    else:
        specs = single_specs(text, row.get("display_name", row["label"]), action,
                             also_on=advice.get("same_lamp_open") is True)
    verdict, cost = _review(specs, option_votes)
    if verdict == "exact":
        return {**advice, "inference_ms": advice["inference_ms"] + cost}
    return clarify(advice, cost)


def clarify(advice, cost):
    # Drop every operation-specific field, including room_kelvin and same_lamp_open.
    return {k: advice[k] for k in ("mode", "model", "observed_at", "executed")} | {
        "target": None, "action": "clarify", "inference_ms": advice["inference_ms"] + cost}
