"""Check whether a proposed power transition answers what the employee requested."""

PROPOSALS = {
    "turn_on": "直接把指定灯设为开，不查上一次改变。",
    "turn_off": "直接把指定灯设为关，不查上一次改变。",
    "review_restore": "查已完成的开关记录，还原那笔操作之前的状态。",
}
OUTCOMES = {
    "match": "这个处理方式就是原话要求现在执行的操作。",
    "different": "原话确实要求现在操作，但所要求的操作方式与提议不同。",
    "answer": "原话在询问、转述或举例，这一轮只需要文字答复。",
    "wait": "原话取消、否定、推迟了操作，或还没有给出决定。",
}


def proposal_question(text, action):
    state = {"员工原话": text, "待核对的处理方式": PROPOSALS[action]}
    return state, "比较原话和提议，员工这一轮要求怎样回应？", OUTCOMES


def check_power_proposal(plan, text, choose):
    """A rejected proposal cannot substitute another device operation."""
    if plan.get("action") not in PROPOSALS:
        return plan
    result, latency = choose(*proposal_question(text, plan["action"]))
    elapsed = plan["inference_ms"] + latency
    if result == "match":
        return {**plan, "inference_ms": elapsed}
    return {"target": None, "action": "question" if result == "answer" else "clarify", "inference_ms": elapsed}
