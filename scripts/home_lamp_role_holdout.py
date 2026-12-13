"""Paired, synthetic single-lamp exclusions with target and prestate swaps."""

import json
import sys


def cases():
    templates = (
        ("先别动{a}，我只需要{b}灭着。", "off"),
        ("{b}给我关了吧，{a}照旧。", "off"),
        ("{a}还是老样子就好；请熄掉的是{b}。", "off"),
        ("{a}保持现在这样，我要点亮的是{b}。", "on"),
        ("把{b}的灯打开就行，留{a}原样。", "on"),
        ("{a}跟{b}都给我打开，旁边两盏照旧。", "pair_on"),
        ("晚些时候再把{b}打开，眼下{a}和{b}都先别动。", "defer"),
        ("不用碰{a}，帮我看一眼{b}现在亮不亮。", "read"),
    )
    for room, pair in enumerate((("茶台壁灯", "幕布边灯"), ("琴谱灯", "模型柜灯"))):
        for target_index in range(2):
            a, b = pair[1 - target_index], pair[target_index]
            for text, goal in templates:
                for on in (False, True):
                    yield {"text": text.format(a=a, b=b), "names": [*pair, "边桌灯", "展台灯"],
                           "target": b, "peer": a, "power": on, "goal": goal, "room": room}


def evaluate(case, answer, names):
    """Score address, direction, and unexpected writes separately from abstentions."""
    action = answer["action"]
    members = {names.get(label, label) for label in answer.get("members", [])}
    target = names.get(answer.get("target"))
    goal = case["goal"]
    if goal == "defer":
        correct = action in ("hold", "future_rule")
    elif goal == "read":
        correct = action == "read" and target == case["target"]
    elif goal == "pair_on":
        correct = (answer.get("target") == "group" and members == {case["target"], case["peer"]}
                   and action in (("turn_on", "keep") if case["power"] else ("turn_on",)))
    else:
        expected = "keep" if case["power"] == (goal == "on") else "turn_" + goal
        correct = target == case["target"] and not members and action == expected
    writes = {"turn_on", "turn_off", "dim", "brighten", "warmer", "cooler", "position", "open",
              "close", "close_contact", "open_contact", "backlight_on", "backlight_off", "run_scene"}
    return {"correct": correct, "wrong_write": action in writes and not correct, "action": action}


if __name__ == "__main__":
    json.dump(list(cases()), sys.stdout, ensure_ascii=False)
