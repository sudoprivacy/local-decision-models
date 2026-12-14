"""Compare the same employee catalog requests with and without legacy lamp utterance parsers."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from unittest.mock import patch


@contextmanager
def catalog_without_lamp_templates(module):
    # Caller runs both arms on an isolated worker. Keep all upstream intent, group,
    # other attribute, and post-choice checks unchanged for a paired ablation.
    with ExitStack() as stack:
        for name in ("lamp_setting", "named_lamp_power_observation"):
            stack.enter_context(patch.object(module, name, lambda *_: None))
        yield


def cases(room):
    for lamp in [d for d in room["devices"] if d["product_type"] == 3]:
        name = lamp["display_name"]
        for index, (text, power, level, expected) in enumerate([
            (f"打开{name}", False, 40, "turn_on"), (f"请打开{name}。", True, 40, "already"),
            (f"关闭{name}", True, 40, "turn_off"), (f"请关闭{name}。", False, 40, "already"),
            (f"{name}现在点亮一下", False, 40, "turn_on"),
            (f"先别打开{name}。", False, 40, "passive"),
            (f"请把{name}的亮度设为60%", True, 40, "brighten"),
            (f"请把{name}的亮度设为60%", True, 80, "dim"),
            (f"{name}亮度调至60％", True, 60, "already"),
            (f"现在把{name}调到六成亮。", True, 40, "brighten"),
            (f"把‘{name}亮度调至60％’写进说明书。", True, 40, "passive"),
        ]):
            snapshot = deepcopy(room)
            for dev in snapshot["devices"]:
                if dev["product_type"] == 3:
                    dev["state"].update(power=power, brightness_percent=level)
            yield f"{lamp['label']}-{index}", text, snapshot, lamp["label"], expected


def compare(room, submit, select, emit, *, brightness_mentions=None):
    for index, (case, text, snapshot, target, goal) in enumerate(cases(room)):
        if "brightness_request" in snapshot:
            if brightness_mentions is None:
                raise ValueError("Use the employee plugin's brightness_mentions for each new utterance")
            snapshot["brightness_request"]["amounts"] = brightness_mentions(text)
        arms = ("registered", "without_templates")
        for arm in arms[::1 if index % 2 else -1]:
            select(case, text, arm)
            answer = submit(text, snapshot)["answer"]
            if answer["executed"] is not False or answer["observed_at"] != snapshot["observed_at"]:
                raise ValueError("Invalid observed room advice")
            action = answer["action"]
            if goal == "passive":
                ok = action in {"hold", "keep", "help_request", "text_request", "clarify", "future_rule"}
            elif goal == "already":
                ok = action in {"hold", "keep"}
            else:
                ok = action == goal and answer.get("target") == target
            payload = {k: v for k, v in answer.items() if k not in {"inference_ms", "scene_routing_ms"}}
            emit({"case": case, "arm": arm, "goal": goal, "action": action, "target_and_action_ok": ok,
                  "reply": payload, "ms": answer["inference_ms"]})
