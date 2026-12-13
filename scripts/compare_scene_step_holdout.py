"""Held-out model checks for renamed scenes, exceptions and requests about a scene."""

import json
from hashlib import sha256

from compare_scene_step_prompts import expected_action, member


def run_holdout(submit, set_arm, emit):
    definitions = (
        ("opening", "展厅迎宾", "打开展灯，纱帘完全升起，将迎宾台的各路干接点闭合。", True, 100, True),
        ("closing", "展厅清场", "关闭展灯，将纱帘完全降下，断开迎宾台全部干接点。", False, 0, False),
        ("daylight", "自然采光", "展灯熄灭，纱帘开到72%，迎宾台的干接点全部闭合。", False, 72, True),
        ("film", "短片放映", "展灯点亮，纱帘开到12%，迎宾台的干接点断开。", True, 12, False),
    )
    names = [dict(id=i, name=n, description=d) for i, n, d, *_ in definitions]
    revision = sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest()

    for i, (_, name, _, light, position, contact) in enumerate(definitions):
        all_steps = [member(f"展灯 {n}", "power", not light, light) for n in range(1, 5)]
        all_steps.append(member("西侧纱帘", "position_percent", 49, position))
        all_steps += [
            member(f"迎宾台接点 {group}", "channel_power", not contact, contact, ch)
            for group, size in [(1, 6), (2, 4)]
            for ch in range(1, size + 1)
        ]
        subset = [all_steps[k] for k in (2, 4, 10)]
        cases = (
            ("now", f"把「{name}」这套已存的设置现在跑起来。", True, all_steps),
            ("only_scene", f"其他场景别运行，只执行{name}，现在就做。", True, subset),
            ("quoted_run", f"我现在说的“执行{name}”是给你的操作指令，马上执行。", True, all_steps),
            ("no_lamps", f"运行{name}，但是所有灯都保持原状。", False, subset),
            ("curtain_only", f"{name}里面我只想动窗帘，别执行整套。", False, subset),
            ("instead", f"本来想开{name}，现在改主意了，只查询第三路。", False, subset),
            ("quote_for_notes", f"把“执行{name}”这几个字放进交接说明。", False, subset),
            ("future", f"今天不要执行{name}，明天开门以后再做。", False, subset),
            ("ask", f"我如果说执行{name}，是会动灯还是会动帘？", False, subset),
            ("wrong_scene", f"现在执行未登记的安保交接场景，别运行{name}。", False, subset),
        )
        for j, (tag, text, required, steps) in enumerate(cases):
            candidates = names if j % 2 == 0 else list(reversed(names))
            catalog = dict(revision=revision, scenes=candidates)
            route = submit(text, "residential.scene.catalog.v1", catalog)["answer"]
            chosen = route["scene_id"] if route["action"] == "run_scene" else None
            # Endpoint parity for the same candidate scene, including when upstream selects
            # a different or no scene. Only matching the actual routed scene represents a composed path.
            ordered = steps if (i + j) % 2 else list(reversed(steps))
            frame = dict(revision=revision, scene=names[i], observed_at="2026-12-14T00:25:00Z", steps=ordered)
            wanted = [expected_action(step) for step in ordered]
            arms = ("original", "compact") if (i + j) % 2 == 0 else ("compact", "original")
            for arm in arms:
                set_arm(arm)
                result = submit(text, "residential.scene.steps.v1", frame)
                actions = [s["action"] for s in result["answer"]["steps"]]
                emit(
                    dict(
                        scene=names[i]["id"],
                        case=tag,
                        required=required,
                        n=len(steps),
                        selected=chosen,
                        route=route["action"],
                        target=wanted,
                        actions=actions,
                        arm=arm,
                        ms=result["ms"],
                    )
                )
