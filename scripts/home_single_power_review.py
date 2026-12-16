"""Review a task selected by the room model against a single registered power target."""

from home_lamp_coverage import device_scope_spec


def target_name(row):
    name = row.get("display_name", row["label"])
    if row.get("demo_lamp") is True:
        return f"{name}（办公室演示灯）"
    return name


def single_power_specs(text, name):
    state = {"员工原话": text, "这一盏灯": name}
    direction = (state, "根据原话，用户要求现在把这盏灯的电源设成什么状态？",
                 {"turn_on": "打开这盏灯", "turn_off": "关闭这盏灯",
                  "unclear": "没有明确委托现在开关这盏灯，或原话有冲突"})
    completeness = (state, "如果现在只处理这盏灯的电源，是否还遗漏了用户要求的其他操作？",
                    {"other": "另有设备、亮度、色温或后续动作需要一起处理，或没要求现在操作",
                     "exact": "只需开关这一盏灯，其他都保持原样"})
    return direction, device_scope_spec(text), completeness


def review(text, name, option_votes):
    specs = single_power_specs(text, name)
    results, ms = option_votes(specs, "default")
    row = list(results)
    if len(row) != len(specs) or any(x not in spec[2] for x, spec in zip(row, specs)):
        raise ValueError("Missing or invalid single-lamp review")
    return (row[0] if row[1:] == ["exact", "exact"] else "unclear"), ms


def confirms_power(advice, confirmation):
    if confirmation is None or advice.get("action") not in ("turn_on", "turn_off"):
        return False
    if set(advice) - {"mode", "model", "observed_at", "target", "action", "inference_ms", "executed"}:
        return False
    return (advice["target"], advice["action"]) == confirmation
