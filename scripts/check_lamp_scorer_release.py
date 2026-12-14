"""Compare a staged scorer with archived original answers and a separate original server process."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path


def semantic(answer):
    return {k: v for k, v in answer.items() if k not in ("inference_ms", "scene_routing_ms")}


def additional_employee_inputs(plugin, policy, archive):
    from freeze_employee_brightness_cases import capture

    cases = []
    for lamp in (d for d in archive["devices"] if d["product_type"] == 3):
        name = lamp["display_name"]
        for i, (raw, power) in enumerate([
            (f"我要{name}亮着，色温维持原样。", False),
            (f"让{name}继续开着，亮度维持原样。", True),
            (f"关闭{name}，别碰其他灯。", True),
            (f"打开{name}，并将色温调到4000K。", False),
            (f"现在{name}的亮度和色温各是多少？", True),
            (f"等我走了再关{name}。", True),
        ]):
            room = deepcopy(archive)
            next(d for d in room["devices"] if d["label"] == lamp["label"])["state"]["power"] = power
            cases.append((f"{lamp['label']}-{i}", raw, room))
    for i, raw in enumerate([
        "关闭所有灯", "把两条灯带打开，其余灯保持", "办公室有哪些设备？",
        "执行下班离场", "下班离场会做哪些事？", "窗帘开到一半。", "现在窗帘开了多少？",
        "断开开关面板3的第2路。", "双路继电器1的第2路闭合了吗？", "办公室现在的照度是多少？",
        "关掉开关面板1的背光", "我想记下‘关闭所有灯’这句话。",
    ]):
        cases.append((f"room-{i}", raw, archive))
    return [("field-regression", case, capture(plugin, policy, room, raw), None) for case, raw, room in cases]


def replay(arm, jobs, submit, output):
    if arm not in ("original", "candidate"):
        raise ValueError("Unknown server revision")
    for suite, case, frame, saved in jobs:
        schema, body = frame["system"].split("\n", 1)
        body = json.loads(body)
        if arm == "original" and saved is not None:
            answer = saved
            measured = False
        else:
            answer = submit(frame["user"], schema, body)["answer"]
            measured = True
        if (answer["executed"] is not False or answer["model"] != "home-decision-9b"
                or answer["observed_at"] != body["room"]["observed_at"]):
            raise ValueError("Answer does not match the employee observation")
        output.write(json.dumps(dict(suite=suite, case=case, measured=measured, answer=answer),
                                ensure_ascii=False) + "\n")
        output.flush()


def verify_loaded_source(arm, expected, module):
    source = Path(module.__file__)
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected[arm] or Path(module.select_room_action.__code__.co_filename).resolve() != source.resolve():
        raise ValueError("Unexpected room selection implementation")
    return actual
