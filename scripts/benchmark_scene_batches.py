"""Compare scene scoring on a single, isolated worker. No gateway or site configuration."""

from time import perf_counter


def departure():
    """A synthetic fully changed room, including both channels and single-channel panels."""
    steps = []
    expected = []

    def add(label, prop, channel, before, goal, action):
        steps.append(dict(label=label, property=prop, channel=channel, before=before, goal=goal))
        expected.append({**steps[-1], "action": action})

    for index in range(1, 5):
        add(f"色温灯{index}", "power", None, True, False, "turn_off")
    add("窗帘1", "position_percent", None, 100, 50, "position")
    for kind, channels in (("开关面板", (1, 1, 2, 2)), ("双路继电器", (2, 2))):
        for index, count in enumerate(channels, 1):
            for channel in range(1, count + 1):
                add(f"{kind}{index}", "channel_power", channel, True, False, "open_contact")
    scene = dict(id="synthetic", name="下班离场", description="关闭照明，窗帘开度设为一半，断开所有开关和继电器触点")
    return dict(revision="a" * 64, observed_at="2026-01-01T00:00:00Z", scene=scene, steps=steps), expected


def compare(engine, request, emit):
    """Time equivalent turns, alternating batch order and keeping warmups separate."""
    if engine.max_batch_size != 4:
        raise ValueError("Expected the original four-row worker")
    frame, expected = departure()
    shapes = []

    def record_shape(model, args, kwargs):
        shapes.append(tuple(kwargs["input_ids"].shape))

    hook = engine.model.register_forward_pre_hook(record_shape, with_kwargs=True)
    try:
        for iteration in range(8):
            text = ("下班离场", "今天收工啦，麻烦运行下班离场")[iteration % 2]
            batches = (4, 8, 15)
            offset = iteration % len(batches)
            baseline = None
            for batch in batches[offset:] + batches[:offset]:
                engine.max_batch_size = batch
                shapes.clear()
                start = perf_counter()
                reply = request(frame, text)
                elapsed = round((perf_counter() - start) * 1000, 1)
                if (reply.get("executed") is not False or reply["revision"] != frame["revision"]
                        or reply["observed_at"] != frame["observed_at"] or reply["scene_id"] != frame["scene"]["id"]):
                    raise ValueError("Invalid read-only scoring reply")
                if (sum(n for n, _ in shapes) != len(expected) or max(n for n, _ in shapes) != batch
                        or any(length > 512 for _, length in shapes)):
                    raise ValueError(f"Unexpected input dimensions: {shapes}")
                if baseline is None:
                    baseline = reply["steps"]
                emit(dict(iteration=iteration, batch=batch, warmup=iteration < 2, shapes=list(shapes),
                          model_ms=reply["inference_ms"], wall_ms=elapsed, correct=reply["steps"] == expected,
                          same=reply["steps"] == baseline, executed=False))
    finally:
        engine.max_batch_size = 4
        hook.remove()
