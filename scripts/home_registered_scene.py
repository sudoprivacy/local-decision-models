"""Propose an existing scene from a site-owned catalog using the residential scorer."""

import re


def scene_catalog(scenes):
    if not isinstance(scenes, list):
        raise ValueError("expected a registered scene list")
    catalog = {}
    names = set()
    for scene in scenes:
        if not isinstance(scene, dict) or set(scene) != {"id", "name", "description"}:
            raise ValueError("expected only registered scene metadata")
        scene_id, name, description = (scene[key] for key in ("id", "name", "description"))
        if not all(isinstance(v, str) and v and v.strip() == v and v.isprintable()
                   for v in (scene_id, name, description)):
            raise ValueError("incomplete registered scene")
        if scene_id in catalog or name.strip() in names:
            raise ValueError("duplicate registered scene")
        names.add(name.strip())
        catalog[scene_id] = (name, description)
    return catalog


def select_registered_scene(text, scenes, choose):
    """Return a site-local scene ID or None. Executing devices is the caller's job."""
    catalog = scene_catalog(scenes)
    if not catalog:
        return None, 0
    choices = {key: f"现在启动「{name}」整套场景（{description}）"
               for key, (name, description) in catalog.items()}
    choices[None] = "本次没有明确要求立即启动其中一个已登记的完整场景，交回普通请求处理。"
    state = {"用户原话": text, "任务": "从本场地已保存的场景中选择。只有要求现在运行才启动。"}
    return choose(state, "依照用户原话，这一次应该启动哪套场景？", choices)


def select_scene_by_intent_then_name(text, scenes, choose, *, choose_intent=None):
    """ID-only view used by the paired offline evaluations."""
    _, scene_id, elapsed = scene_route(text, scenes, choose, choose_intent=choose_intent)
    return scene_id, elapsed


def scene_route(text, scenes, choose, *, choose_intent=None):
    """Delegate ordinary requests. An ambiguous scene remains a clarification."""
    catalog = scene_catalog(scenes)
    if not catalog:
        return "delegate", None, 0
    names = {key: name for key, (name, _) in catalog.items()}
    intent = choose if choose_intent is None else choose_intent
    run, intent_ms = intent(
        {"用户原话": text, "可用场景名称": list(names.values())},
        "这句话是否要求立即运行一个现有的完整场景？",
        {True: "现在运行某一个现有场景的全部动作。", False: "其他请求，如问问题、普通设备命令、修改设置或以后再做。"},
    )
    if run is False:
        return "delegate", None, intent_ms
    if run is not True:
        return "clarify_scene", None, intent_ms
    names[None] = "没有唯一匹配的登记名称"
    scene_id, name_ms = choose({"用户原话": text}, "用户最终选定的是本场地哪一个现有场景？", names)
    action = "run_scene" if scene_id in catalog else "clarify_scene"
    return action, scene_id if action == "run_scene" else None, intent_ms + name_ms


def validate_scene_steps(frame):
    if (not isinstance(frame, dict) or set(frame) != {"revision", "scene", "observed_at", "steps"}
            or not isinstance(frame["revision"], str) or not re.fullmatch("[0-9a-f]{64}", frame["revision"])
            or not isinstance(frame["observed_at"], str) or not 1 <= len(frame["observed_at"]) <= 64):
        raise ValueError("Expected registered scene steps and a room sampling time")
    scene_catalog([frame["scene"]])
    steps = frame["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 78:
        raise ValueError("Expected one or more scoped device changes")
    addresses = set()
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"label", "property", "channel", "before", "goal"}:
            raise ValueError("Invalid scene step")
        label, prop, channel, before, goal = (step[k] for k in ("label", "property", "channel", "before", "goal"))
        if not isinstance(label, str) or not 1 <= len(label) <= 50 or not label.isprintable() or label.strip() != label:
            raise ValueError("Invalid device label")
        if prop not in ("power", "position_percent", "channel_power") or type(before) is not type(goal) or before == goal:
            raise ValueError("Expected an effective change")
        if prop == "position_percent":
            if type(goal) is not int or not 0 <= before <= 100 or not 0 <= goal <= 100:
                raise ValueError("Invalid position")
        elif type(goal) is not bool:
            raise ValueError("Expected a switch state")
        if prop == "channel_power":
            if type(channel) is not int or not 1 <= channel <= 6:
                raise ValueError("Invalid channel number")
        elif channel is not None:
            raise ValueError("Unexpected channel")
        key = (label, prop, channel)
        if key in addresses:
            raise ValueError("Duplicate scene step")
        addresses.add(key)


def scene_step_options(text, frame):
    """Build one scoring row per changed target, keeping the original employee turn intact."""
    result = []
    for step in frame["steps"]:
        kind = step["property"]
        options = {"turn_on": "打开这盏灯", "turn_off": "关闭这盏灯"}
        if kind == "position_percent":
            options = {"position": f"将窗帘移动到登记的目标开度 {step['goal']}%"}
        elif kind == "channel_power":
            options = {"close_contact": "闭合指定通道", "open_contact": "断开指定通道"}
        options.update(keep="保持当前状态", clarify="原话不支持执行本场景步骤，需要澄清")
        state = {"用户原话": text, "已选场景": frame["scene"]["name"], "场景说明": frame["scene"]["description"],
                 "本步骤设备": step["label"], "属性": kind, "通道": step["channel"],
                 "网关当前值": step["before"], "登记目标值": step["goal"]}
        result.append((state, "针对这个已登记场景的当前步骤，这次应采取哪个动作？", options))
    return result
