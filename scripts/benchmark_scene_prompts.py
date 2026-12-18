"""Compare scene step wording offline. Never execute or authorize a scene."""

from copy import deepcopy
from time import perf_counter

if __package__:
    from .benchmark_scene_batches import departure
    from .home_registered_scene import scene_step_options, validate_scene_steps
else:
    from benchmark_scene_batches import departure
    from home_registered_scene import scene_step_options, validate_scene_steps


def compact_steps(raw, frame):
    """Preserve each field and option order. Keep the operator's text intact."""
    validate_scene_steps(frame)
    rows = []
    for step in frame["steps"]:
        state = {
            "原话": raw, "场景": frame["scene"]["name"], "说明": frame["scene"]["description"],
            "设备": step["label"], "属性": step["property"], "通道": step["channel"],
            "当前": step["before"], "目标": step["goal"],
        }
        if step["property"] == "power":
            options = {"turn_on": "开灯", "turn_off": "关灯"}
        elif step["property"] == "position_percent":
            options = {"position": f"窗帘调至{step['goal']}%"}
        else:
            options = {"close_contact": "闭合触点", "open_contact": "断开触点"}
        options.update(keep="保持", clarify="需澄清")
        rows.append((state, "本场景此步应如何操作？", options))
    return rows


def samples():
    """Independent fixture states and non-execution controls, fixed before scoring."""
    origin, expected = departure()
    groups = {
        "all": list(range(15)), "single": [1, *range(4, 15)], "dark": list(range(4, 15)),
        "lamp": [1], "curtain": [4], "switch": [6, 9, 12], "reverse": list(reversed(range(15))),
    }
    for key, members in groups.items():
        frame = {**deepcopy(origin), "steps": [deepcopy(origin["steps"][i]) for i in members]}
        for text in ("下班离场", "今天收工啦，麻烦运行下班离场"):
            yield key, text, frame, [expected[i] for i in members]
    returning = deepcopy(origin)
    returning["scene"] = dict(id="return", name="上班到场", description="打开照明，窗帘完全打开，闭合各路触点")
    actions = {"power": "turn_on", "position_percent": "position", "channel_power": "close_contact"}
    for step in returning["steps"]:
        step["before"], step["goal"] = step["goal"], step["before"]
    for text in ("上班到场", "我到了，帮我执行上班到场吧"):
        yield "arrive", text, returning, [{**step, "action": actions[step["property"]]} for step in returning["steps"]]
    # These should have stopped before this scoring stage. Look for new loss
    # of abstention independently from the full routing and authorization path.
    for text in ("下班离场，等等别执行", "下班离场会做什么？", "明天六点再运行下班离场", "请抄写「下班离场」"):
        yield "passive", text, deepcopy(origin), None


def compare(request, emit, repeats=2):
    """Exercise the same interface with an injected prompt builder, alternating first run."""
    if type(repeats) is not int or repeats < 2 or repeats % 2:
        raise ValueError("Use an even number of measured rounds")
    for iteration in range(-1, repeats):
        for index, (group, text, frame, expected) in enumerate(samples()):
            if iteration < 0 and index not in (0, 6):
                continue
            builders = [scene_step_options, compact_steps]
            if (iteration + index) % 2:
                builders.reverse()
            answers = {}
            for builder in builders:
                slot = "old" if builder is scene_step_options else "compact"
                inputs = deepcopy(frame)
                start = perf_counter()
                reply, shapes = request(builder, text, inputs)
                wall = round((perf_counter() - start) * 1000, 2)
                if (inputs != frame or reply["executed"] is not False or reply["mode"] != "advice"
                        or reply["revision"] != frame["revision"] or reply["observed_at"] != frame["observed_at"]
                        or reply["scene_id"] != frame["scene"]["id"]):
                    raise ValueError("Invalid scene metadata")
                if (sum(n for n, _ in shapes) != len(frame["steps"])
                        or not all(1 <= n <= 4 and length > 0 for n, length in shapes)):
                    raise ValueError("Unexpected model batch shape")
                votes = reply["steps"]
                if votes and any({k: v for k, v in vote.items() if k != "action"} != orig
                                 for orig, vote in zip(frame["steps"], votes, strict=True)):
                    raise ValueError("Scorer changed a step")
                answers[slot] = {
                    "ms": reply["inference_ms"], "wall": wall, "tokens": sum(n * length for n, length in shapes),
                    "votes": [v["action"] for v in votes], "exact": votes == expected if expected else None,
                }
            emit({"round": iteration, "index": index, "group": group, "results": answers,
                  "same": answers["old"]["votes"] == answers["compact"]["votes"], "executed": False})
