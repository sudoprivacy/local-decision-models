"""Classify the requested result independently of the device operation being proposed."""

MODES = {
    "turn_on": "直接开灯；只要开着即可。",
    "turn_off": "直接关灯；只要关着即可。",
    "review_restore": "立即撤销已发生的一笔操作；应查原记录决定开或关。",
    "question": "回答问题或解释例句；给出文字说明即可。",
    "hold": "等待、取消、拒绝或维持现状。",
}


def operation_question(text):
    return {"员工原话": text}, "读完这句话，对方希望你现在做什么？", MODES


def proposed_power_matches(plan, text, choose):
    if plan["action"] not in ("turn_on", "turn_off", "review_restore"):
        return plan
    intent, elapsed = choose(*operation_question(text))
    duration = plan["inference_ms"] + elapsed
    if intent == plan["action"]:
        return {**plan, "inference_ms": duration}
    action = "question" if intent == "question" else "clarify"
    return {"action": action, "target": None, "inference_ms": duration}
