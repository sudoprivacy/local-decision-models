"""One scored intent for an already selected room light."""

QUESTION = "这句话现在是否只要求所选灯达到一个明确的电源状态？"
OPTIONS = {
    "on": "现在只要求所选灯亮着。其他灯可以明确要求保持原状。",
    "off": "现在只要求所选灯熄灭。其他灯可以明确要求保持原状。",
    "other": "需要处理其他目标或属性，或者没有要求立即改变这盏灯的电源。",
}


def question(text, lamp, current_power):
    if type(current_power) is not bool:
        raise ValueError("Expected a verified boolean power reading")
    return {"用户原话": text, "所选灯": lamp, "当前电源": current_power}, QUESTION, OPTIONS


def action_for(intent, current_power):
    if type(current_power) is not bool or intent not in OPTIONS:
        raise ValueError("Invalid lamp power decision")
    if intent == "other":
        return None
    if current_power == (intent == "on"):
        return "keep"
    return "turn_on" if intent == "on" else "turn_off"
