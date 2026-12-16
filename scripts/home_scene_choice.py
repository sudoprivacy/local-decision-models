"""One model choice for a complete scene, a future request, a veto or a non-scene turn.

Offline candidate only. A selection never grants permission or submits a device command.
"""

from home_registered_scene import scene_catalog


def scene_choice_question(raw, scenes):
    catalog = scene_catalog(scenes)
    if not isinstance(raw, str) or not raw.strip() or not catalog:
        raise ValueError("a request and at least one registered scene are required")
    # Keep identifiers out of the prompt and separate from named non-execution choices.
    options = {("run", identifier): f"立即完整执行「{name}」" for identifier, (name, _) in catalog.items()}
    options.update({
        ("future", None): "预约或设置以后才执行的场景，现在不动设备",
        ("keep", None): "维持现状。包括不要执行、询问场景、引用、修改、部分执行或场景不确定",
        ("other", None): "普通设备操作、设备查询或其他与场景无关的任务",
    })
    return (
        {"员工原话": raw, "可用场景": [name for name, _ in catalog.values()]},
        "按这句话的完整意思，现在应如何处理？单独报出登记名可以启动，带限制或疑问不能直接执行。",
        options,
    )


def propose_scene(raw, scenes, choose):
    state, prompt, options = scene_choice_question(raw, scenes)
    vote, elapsed = choose(state, prompt, options)
    if vote not in options:
        vote = ("keep", None)
    return {"intent": vote[0], "scene_id": vote[1], "inference_ms": elapsed, "executed": False}
