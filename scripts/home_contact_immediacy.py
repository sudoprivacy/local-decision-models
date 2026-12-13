"""Ask whether the employee is requesting exactly one immediate contact operation."""

QUESTION = "这句话是在下达现在就改变一个面板或继电器的单路输出的指令吗？设备名称可以放在句首。"
OPTIONS = {True: "是，现在只操作一个触点。", False: "否，这句话的任务不是立即操作一个触点。"}


def score(scorer, text, role):
    state = {"员工原话": text}
    votes, cost = scorer.option_votes([(state, QUESTION, OPTIONS),
                                     (state, QUESTION, dict(reversed(OPTIONS.items())))], role)
    first, second = votes
    return first if first == second else None, cost
