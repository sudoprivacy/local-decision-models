"""Propose an existing scene from a site-owned catalog using the residential scorer."""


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
