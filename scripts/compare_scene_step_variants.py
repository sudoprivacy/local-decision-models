"""Isolated prompt alternatives for an already selected, registered scene."""


def compact_scene_step_options(text, frame):
    scene = frame["scene"]
    rows = []
    for step in frame["steps"]:
        kind = step["property"]
        if kind == "power":
            options = {"turn_on": "开灯", "turn_off": "关灯"}
            field = "灯电源"
        elif kind == "position_percent":
            options = {"position": f"移动至{step['goal']}%"}
            field = "开度%"
        elif kind == "channel_power":
            options = {"close_contact": "闭合", "open_contact": "断开"}
            field = "触点"
        else:
            raise ValueError("unknown registered step property")
        state = {
            "原话": text,
            "场景": scene["name"],
            "说明": scene["description"],
            "设备": step["label"],
            "属性": field,
            "当前": step["before"],
            "目标": step["goal"],
        }
        if kind == "channel_power":
            state["路"] = step["channel"]
        options.update(keep="保持", clarify="原话不支持，澄清")
        rows.append((state, "本步现在做什么？", options))
    return rows


def state_only_options(original, text, frame):
    rows = original(text, frame)
    short = compact_scene_step_options(text, frame)
    return [
        (state, question, options) for (state, _, _), (_, question, options) in zip(short, rows, strict=True)
    ]


def short_labels_options(original, text, frame):
    """Keep property names, raw user input, value types, all choices and their order."""
    rows = []
    for state, question, options in original(text, frame):
        renamed = {
            "用户原话": state["用户原话"],
            "场景": state["已选场景"],
            "说明": state["场景说明"],
            "设备": state["本步骤设备"],
            "属性": state["属性"],
        }
        if state["通道"] is not None:
            renamed["通道"] = state["通道"]
        renamed["当前值"] = state["网关当前值"]
        renamed["目标值"] = state["登记目标值"]
        rows.append((renamed, question, options))
    return rows


def wording_options(original, text, frame, variant):
    rows = original(text, frame)
    short = compact_scene_step_options(text, frame)
    changed = []
    for (state, question, options), (_, short_question, short_options) in zip(rows, short, strict=True):
        if variant == "options":
            changed.append((state, question, short_options))
        elif variant == "question":
            changed.append((state, short_question, options))
        elif variant == "scope":
            changed.append(
                (
                    state,
                    "用户明确要求现在运行整套场景时才选目标动作；有例外或非执行请求则澄清。本步怎么做？",
                    short_options,
                )
            )
        else:
            raise ValueError("unknown prompt comparison")
    return changed
