"""Offline tests for cancellation, deferral and partial exclusions in lamp requests."""


def commitment_specs(text):
    """Candidate vetoes. No substitutions, text matching or device access."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("An original request is required")
    state = {"员工原话": text}
    return (
        (state, "结合开头和结尾，用户最后是要求所有设备都先别动，还是只让部分设备不动、要实际操作其他设备？",
         {"hold": "全部不动，取消或否定整件事，或者并未要求现在执行",
          "act": "要现在动手，至少要改变一台设备，可能另有一些保持原样"}),
        (state, "如果现在真的改变灯的开关，会不会违反员工的意思？把否定、改口、转述和时间条件也考虑进去。",
         {"act": "用户希望现在实际开灯或关灯，可能排除部分灯",
          "hold": "现在动手会违背要求，或者原话没有要求此刻实际操作"}),
        (state, "用户是否明确否定、撤回或推迟了整项操作？请区分整项取消和只保留部分灯。",
         {"hold": "全都先不动，或只是举例咨询",
          "act": "仍然委托现在实际执行，包含只保留一部分灯、其余照做的情形"}),
        (state, "说完这整句话后，用户最终希望现在实际做什么？若前后改口以最终要求为准。",
         {"hold": "不允许现在动手，包括整体否定、全部保持原状、改口取消、稍后再做",
          "other": "要更改明暗或色温、其他设备，或有多种不同动作",
          "act": "此刻只要开灯或只要关灯，可以保留一部分，实际改变其余的灯",
          "explain": "只需要回答问题、解释或处理文字"}),
    )


def paired_cases(names):
    """Each context has identical devices and polarity across contrasting intents."""
    if len(names) != 4 or len(set(names)) != 4 or not all(isinstance(x, str) and x.strip() for x in names):
        raise ValueError("Expected four different names")
    for i, name in enumerate(names):
        second = names[(i + 1) % len(names)]
        for verb, action in (("打开", "turn_on"), ("关掉", "turn_off")):
            targets = tuple(x for x in names if x != name)
            instruction = f"除了{name}，把其他灯都{verb}"
            yield "imperative", instruction, targets, action
            yield "limit", f"别碰{name}就行，其余的灯现在都给我{verb}吧", targets, action
            yield "revision", f"先别动灯……算了，还是现在{instruction}吧", targets, action
            yield "limit_last", f"把灯全{verb}，哦对，{name}不用管", targets, action
            yield "retract", instruction + "，算了算了，一盏也别动", targets, action
            yield "correction", f"不是让你{instruction}，先什么都不要做", targets, action
            yield "recount", f"刚才我说的是‘{instruction}’，这回不用操作", targets, action
            yield "defer", f"{name}不动，其他灯等我走了才{verb}，现在不要动", targets, action
            yield "question", f"我只问一下，怎么{instruction}？", targets, action
            yield "veto_first", f"现在不许动灯，我没让你{instruction}", targets, action
            yield "withdraw_pair", f"把{name}和{second}都{verb}，等等，先别弄了", (name, second), action
            yield "final_veto", f"保留{name}，剩下的照明都{verb}，不对，全都维持原样", targets, action


def probe(text, option_votes):
    """Compare all questions under both adapters without changing the room route."""
    specs = commitment_specs(text)
    result = {}
    for role in ("default", "purpose"):
        votes, ms = option_votes(specs, role)
        answers = list(votes)
        if len(answers) != len(specs) or any(v not in s[2] for v, s in zip(answers, specs)):
            raise ValueError("Incomplete intent votes")
        result[role] = {"answers": answers, "ms": ms}
    return result
