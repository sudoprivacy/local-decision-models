"""Capture per-utterance model frames from the released employee plugin for paired DGX scoring.

Run this utility in the native MossWork Python environment. The archive, scene policy,
frames and replies remain in private job directories. Only model inputs are captured.
"""

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from compare_lamp_template_ablation import cases as historic_cases


def load_plugin(root):
    source = root / "main.py"
    spec = importlib.util.spec_from_file_location("brightness_probe_plugin", source,
                                                 submodule_search_locations=[str(root)])
    app = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = app
    spec.loader.exec_module(app)
    return app


class FrameCaptured(Exception):
    pass


def capture(app, policy, room, text):
    frame = {}

    def invoke(messages, **_kwargs):
        system, user = messages
        if (system.type, user.type, user.content) != ("system", "human", text):
            raise ValueError("Employee text changed before scoring")
        schema, body = system.content.split("\n", 1)
        if schema != "residential.room.with_scenes.v1" or json.loads(body)["room_schema"] != "lamp_goals":
            raise ValueError("Expected the employee's enrolled room and scene contract")
        frame.update(system=system.content, user=user.content)
        raise FrameCaptured()

    request = SimpleNamespace(model=SimpleNamespace(invoke=invoke))
    # The compared archive has no completed changes. Do not discard an actual history.
    if room["completed_power_changes"] or room["latest_change"] is not None:
        raise ValueError("Archive needs its original power history")
    context = app.room_capability_context(policy, text)
    try:
        app.score_room(request, room, text, require_groups=True, events={}, **context)
    except FrameCaptured:
        return frame
    raise ValueError("Employee plugin produced no model request")


def trials(archive):
    for case, text, room, target, goal in historic_cases(archive):
        index = int(case.rsplit("-", 1)[1])
        yield "paired", case, text, room, target, goal, 60 if index in (6, 7, 8, 9) else None, "set"

    lamps = [d for d in archive["devices"] if d["product_type"] == 3]
    for i, lamp in enumerate(lamps):
        name = lamp["display_name"]
        other = lamps[(i + 1) % len(lamps)]["display_name"]
        for j, (text, before, action, goal, mode) in enumerate([
            (f"{name}要两成亮就够了。", 60, "dim", 20, "set"),
            (f"请把{name}最终亮度调成90%。", 20, "brighten", 90, "set"),
            (f"{name}留在三成亮度就好。", 30, "already", 30, "set"),
            (f"把{name}的亮度再提高5个百分点。", 60, "brighten", 65, "up_by"),
            (f"{name}的亮度减去10个点。", 60, "dim", 50, "down_by"),
            (f"{name}现在是40%，我想调到70%。", 40, "brighten", 70, "set"),
            (f"明天再把{name}调到60%，现在别动。", 40, "passive", None, None),
            (f"怎么把{name}从40%调到60%？", 40, "passive", None, None),
            (f"把{name}调到60%，{other}也要关掉。", 40, "no_partial_write", None, None),
        ]):
            room = deepcopy(archive)
            for device in room["devices"]:
                if device["product_type"] == 3:
                    device["state"].update(power=True, brightness_percent=before)
            yield "new", f"{lamp['label']}-{j}", text, room, lamp["label"], action, goal, mode


def freeze(app, policy, archive):
    rows = []
    for suite, case, text, room, label, action, goal, mode in trials(archive):
        frame = capture(app, policy, room, text)
        model_room = json.loads(frame["system"].split("\n", 1)[1])["room"]
        if model_room["devices"] != room["devices"] or model_room["observed_at"] != room["observed_at"]:
            raise ValueError("Employee observation changed before scoring")
        if model_room["lamp_kelvin_choices"] != archive["lamp_kelvin_choices"]:
            raise ValueError("Property scope differs from the archived room")
        current = next(d["state"]["brightness_percent"] for d in room["devices"] if d["label"] == label)
        rows.append(dict(suite=suite, case=case, frame=frame, label=label, goal=goal, action=action, mode=mode,
                         before=current))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plugin", "archived_room", "registered_scene_policy", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    registered = json.loads(args.registered_scene_policy.read_bytes())["policy"]
    policy = {key: registered[key] for key in ("registered_scenes", "lamp_kelvin_choices")}
    policy.update(property_control=True, property_web_score_key_file="fixture-only",
                  brightness_step_pp=registered.get("brightness_step_pp", 10))
    result = freeze(load_plugin(args.plugin), policy, json.loads(args.archived_room.read_bytes()))
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, ensure_ascii=False)
    print("Captured", len(result), "employee frames")
