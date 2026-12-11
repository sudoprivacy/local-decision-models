"""Propose an existing scene from a site-owned catalog using the residential scorer."""


def select_registered_scene(text, scenes, choose):
    """Return a site-local scene ID or None. Executing devices is the caller's job."""
    choices = {}
    names = set()
    for scene in scenes:
        scene_id, name, description = (scene[key] for key in ("id", "name", "description"))
        if not all(isinstance(value, str) and value.strip() for value in (scene_id, name, description)):
            raise ValueError("incomplete registered scene")
        if scene_id in choices or name.strip() in names:
            raise ValueError("duplicate registered scene")
        names.add(name.strip())
        choices[scene_id] = f"现在启动「{name}」整套场景（{description}）"
    if not choices:
        return None, 0
    choices[None] = "本次没有明确要求立即启动其中一个已登记的完整场景，交回普通请求处理。"
    state = {"用户原话": text, "任务": "从本场地已保存的场景中选择。只有要求现在运行才启动。"}
    return choose(state, "依照用户原话，这一次应该启动哪套场景？", choices)
