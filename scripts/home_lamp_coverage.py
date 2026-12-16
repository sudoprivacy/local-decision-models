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


def review_group(text, state, action, roster, option_votes):
    specs = complete_group_specs(text, state, action)
    if Counter(roster) != Counter(specs[1][0]["房间每盏灯的拟执行动作"].keys()):
        raise ValueError("Incomplete room coverage")
    return _review(specs, option_votes)


def _review(specs, option_votes):
    answers, cost = option_votes(specs, "default")
    votes = list(answers)
    if len(votes) != len(specs) or any(v not in spec[2] for v, spec in zip(votes, specs)):
        raise ValueError("Missing or unexpected coverage vote")
    return ("exact" if all(v == "exact" for v in votes) else "different"), cost


FIELDS = {"turn_on": "打开电源", "turn_off": "关闭电源", "brighten": "调亮", "dim": "调暗",
          "cooler": "调冷", "warmer": "调暖", "set_brightness": "设定亮度", "set_kelvin": "设定色温"}


def single_specs(text, name, action, *, also_on=False):
    operation = ("打开电源并" if also_on else "") + FIELDS[action]
    return (
        ({"员工原话": text}, "如果由你照办，整句话实际需要完成哪些事情？",
         {"exact": "现在只需对一盏灯进行操作，别的设备都不用动",
          "other": "还需操作别的灯、帘子或其他设备，或者有多项不同要求",
          "passive": "无需现在操作，例如询问、转述、否定、改写或等到以后"}),
        ({"员工原话": text, "这次只处理": name, "准备执行": operation},
         "假如其他所有东西都保持不变，单做这件事能完成整句要求吗？",
         {"other": "没有完成，还有别的目标或实际不应这样做",
          "exact": "能，这就是用户要求现在完成的全部操作"}),
    )


def single_coverage(text, room, advice, option_votes):
    action = advice["action"]
    if action not in FIELDS or advice.get("target") == "group":
        return advice
    rows = [r for r in room["devices"] if r["label"] == advice.get("target") and r["product_type"] == 3]
    if not rows:
        return advice
    if len(rows) != 1:
        raise ValueError("Duplicate lamp")
    row = rows[0]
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
