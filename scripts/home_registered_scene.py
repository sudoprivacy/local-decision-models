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


def scene_route(text, scenes, choose, *, choose_intent=None, check_identity=None):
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
    elapsed = intent_ms + name_ms
    if scene_id in catalog:
        return "run_scene", scene_id, elapsed

    # An ordinary request for a group of devices can receive a positive intent
    # vote even though the subsequent name vote cannot select a saved scene.
    subject, review_ms = choose(
        {"用户原话": text, "已登记场景名称": [name for name, _ in catalog.values()]},
        "员工要求操作的对象是哪一类？",
        {"devices": "直接指定的设备，或者同类设备的集合；按普通设备请求理解。",
         "scene": "保存好的整套场景，但要运行的是哪一套仍不确定。",
         "unclear": "无法确定所指对象，需要追问。"},
    )
    elapsed += review_ms
    if subject == "scene" and check_identity is not None:
        selected, cost = check_identity(text, scenes)
        elapsed += cost
        if selected in catalog:
            return "run_scene", selected, elapsed
    return ("delegate" if subject == "devices" else "clarify_scene"), None, elapsed


def scene_identity_questions(text, names):
    """Ask for a full registered title from two views, then an actual execution request."""
    catalog = dict(enumerate(names))
    state = {"员工原话": text, "已登记场景名称": names}
    return [
        (state, "仅辨认原话中点名的现有场景，未提供完整名称或说的是另一个版本时不选。", {**catalog, -1: "没有唯一匹配的场景"}),
        ({"用户原话": text}, "员工明确说出了以下哪个登记名称？只选择原文所指的完整场景名。", {-1: "无对应登记名称", **catalog}),
        (state, "本次员工要求助手现在执行哪个场景？若要延后、查询、转告他人或没有指明场景则不选择。", {**catalog, -1: "没有要求立即执行指定场景"}),
    ]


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
        options = {"turn_on": "开灯", "turn_off": "关灯"}
        if kind == "position_percent":
            options = {"position": f"移动至{step['goal']}%"}
        elif kind == "channel_power":
            options = {"close_contact": "闭合", "open_contact": "断开"}
        options.update(keep="保持", clarify="原话不支持，澄清")
        state = {"用户原话": text, "已选场景": frame["scene"]["name"], "场景说明": frame["scene"]["description"],
                 "本步骤设备": step["label"], "属性": kind, "通道": step["channel"],
                 "网关当前值": step["before"], "登记目标值": step["goal"]}
        question = "用户明确要求现在运行整套场景时才选目标动作；有例外或非执行请求则澄清。本步怎么做？"
        result.append((state, question, options))
    return result
