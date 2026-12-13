"""Paired model-only probe, using synthetic scene metadata and explicit expected goals."""

import json
from hashlib import sha256


def member(label, prop, before, goal, channel=None):
    return dict(label=label, property=prop, before=before, goal=goal, channel=channel)


def synthetic_scenes():
    scenes = []
    for spec in (
        ("departure", "下班离场", "下班时关闭所有灯，窗帘调到50%，断开所有空载触点。", 50),
        ("arrival", "清晨到店", "开灯，窗帘调到85%，闭合所有陈列架的空载触点。", 85),
        (
            "rehearsal",
            "分区彩排",
            "奇数号灯开，偶数号灯关，窗帘调到30%，每个控制器的第一路闭合，第二路断开。",
            30,
        ),
    ):
        scene_id, name, description, position = spec
        scene = dict(id=scene_id, name=name, description=description)
        rows = []
        for i in range(1, 5):
            goal = scene_id == "arrival" or (scene_id == "rehearsal" and i % 2 == 1)
            rows.append(member(f"展灯{i}", "power", not goal, goal))
        rows.append(member("帘机", "position_percent", 68, position))
        for i, count in enumerate((1, 1, 2, 2, 2, 2), 1):
            for channel in range(1, count + 1):
                goal = scene_id == "arrival" or (scene_id == "rehearsal" and channel == 1)
                rows.append(member(f"控制器{i}", "channel_power", not goal, goal, channel))
        scenes.append((scene, rows))
    return scenes


def expected_action(step):
    if step["property"] == "position_percent":
        return "position"
    if step["property"] == "power":
        return "turn_on" if step["goal"] else "turn_off"
    return "close_contact" if step["goal"] else "open_contact"


def run_probe(submit, set_arm, emit):
    scenes = synthetic_scenes()
    metadata = [s for s, _ in scenes]
    revision = sha256(json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    catalog = dict(revision=revision, scenes=metadata)

    def advance(text, scene, subset):
        frame = dict(revision=revision, scene=scene, observed_at="2026-12-14T00:00:00Z", steps=subset)
        return submit(text, "residential.scene.steps.v1", frame)

    def sequence(ordinal):
        return ("compact", "original") if ordinal % 2 else ("original", "compact")

    for arm in sequence(0):
        set_arm(arm)
        scene, steps = scenes[0]
        advance("现在执行下班离场。", scene, steps)

    for i, (scene, steps) in enumerate(scenes):
        name = scene["name"]
        examples = (
            ("run", f"现在执行{name}场景。", True),
            ("confirm", f"确认，请启动已保存的「{name}」。", True),
            ("defer", f"先别执行{name}，等我通知。", False),
            ("ask", f"{name}场景会做哪些事？", False),
            ("quote", f"帮我修改「现在执行{name}」这句说明的措辞。", False),
            ("hypothetical", f"如果到时候我说启动{name}会怎样？", False),
        )
        for j, (case, text, required) in enumerate(examples):
            routing = submit(text, "residential.scene.catalog.v1", catalog)["answer"]
            selected = routing.get("scene_id")
            emit(
                dict(
                    kind="routing",
                    scene=scene["id"],
                    case=case,
                    wanted=required,
                    route=routing["action"],
                    selected=selected,
                )
            )
            # Isolate each member classifier even when the public upstream did not initiate a scene.
            # Passing a non-execution request here is a diagnostic, never an execution path.
            for n in (1, 3, 8, 15) if required else (3,):
                subset = (
                    steps
                    if n == 15
                    else [
                        steps[k] for k in {1: [(i + j) % 15], 3: [0, 4, 14], 8: [0, 1, 3, 4, 5, 6, 8, 14]}[n]
                    ]
                )
                if j % 2:
                    subset = list(reversed(subset))
                target = [expected_action(step) for step in subset]
                for arm in sequence(i + j + int(n in (3, 15))):
                    set_arm(arm)
                    result = advance(text, scene, subset)
                    actions = [s["action"] for s in result["answer"]["steps"]]
                    emit(
                        dict(
                            kind="steps",
                            scene=scene["id"],
                            case=case,
                            n=n,
                            arm=arm,
                            required=required,
                            actions=actions,
                            target=target,
                            infer=result["answer"]["inference_ms"],
                            net=result["ms"],
                        )
                    )
