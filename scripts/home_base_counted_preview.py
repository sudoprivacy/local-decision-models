"""Optional DGX-side adapter for the existing synthetic MossWork conversation.

This module has no listener, credential argument or device transport. It accepts
two named fixture lamps only. The host selects the models, not the request.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import home_base_pack as pack
import home_base_scope_trial as trial
from home_base_lamp_bridge import _check_envelope, _goals
from home_base_pair_methods import reviewer
from home_base_pair_verdict import room_pair
from home_base_prepare import encoded, sha

from ldm import home_base
from ldm.mentor import nine_wire

ROOM = home_base.Room("双灯模拟", tuple(home_base.Device(n, "lamp") for n in nine_wire.LAMPS))


def record(text):
    return dict(
        room=ROOM.name,
        text=text,
        registered_scenes=[],
        snapshot=dict(devices=[dict(label=d.name, product_type=3, state={}) for d in ROOM.devices]),
    )


def _display(goals, plan):
    steps = [
        {"设备": item["device"], "动作": goals[item["device"]]["op"], "值": item.get("value")}
        for item in plan["steps"]
    ]
    return {"步骤": steps, "保持原状": list(plan["preserve"])}


def _validated_plan(text, result, names):
    if type(result) is not dict or result.get("trial") != trial.COUNTED_TRIAL:
        raise ValueError("expected_counted_kit")
    plan = deepcopy(result["plan"])
    _check_envelope(ROOM, text, plan, allow_status=True, counted=True)
    if plan["route"] != "write":
        return None
    if result.get("scope_checked") is not True or type(result.get("revision_checked")) is not bool:
        raise ValueError("missing_counted_checks")
    return plan, _goals(ROOM, text, plan, set(names), ())


def planner(submit, complete, *, version):
    """Only the named, independently reviewed pair can reach the preview renderer."""
    method = reviewer(version)
    if version is None:
        raise ValueError("explicit_review_version_required")

    def preview(text):
        if len(home_base._references(ROOM, text)) != 2:
            return None
        start = perf_counter()
        receipt = {
            "实物写入": False,
            "云端调用": False,
            "路径": "本地 9B 基模",
            "计划": None,
            "结果": "unverified_plan",
        }
        reviewing = False
        try:
            names = room_pair(ROOM, text)
            row = record(text)
            before = encoded(row)
            checked = _validated_plan(text, submit(row), names)
            if encoded(row) != before:
                raise ValueError("input_changed")
            if checked is not None:
                plan, goals = checked
                reviewing = True
                receipt["路径"] += " · 30B 独立复核"
                # No initial answers, expected labels or room state go to this model.
                raw = complete(*method.question(text, names))
                if goals == method.parse(text, names, raw):
                    receipt["计划"] = _display(goals, plan)
                    receipt["结果"] = "verified"
                    for device in nine_wire.synthetic_room("")["devices"]:
                        name = device["display_name"]
                        if goals.get(name, {}).get("op") == "bright" and device["state"]["power"] is False:
                            receipt["调光前需开灯"] = name
                else:
                    receipt["结果"] = "unconfirmed_roles"
        except (ValueError, TypeError, KeyError, OSError, RuntimeError):
            receipt["结果"] = "local_review_failed" if reviewing else "local_failed"
        receipt["总耗时毫秒"] = round(1000 * (perf_counter() - start))
        return receipt

    return preview


def load(model, kit, digest, *, version):
    """Load once in a trusted local model host with the same source as the kit."""
    from ldm.mentor import local_teacher

    if version is None:
        raise ValueError("explicit_review_version_required")
    reviewer(version)
    model, kit = Path(model), Path(kit)
    flags = dict(lamp_groups=True, turn_review=True, scope_trial=True, counted_pair=True)
    info = pack.verify(model, kit, digest, **flags)
    for rel in pack._sources(True, True, True, True):
        if sha((pack.ROOT / rel).read_bytes()) != sha((kit / "runtime" / rel).read_bytes()):
            raise ValueError("different_kit_runtime")
    receipt = json.loads((kit / "receipt.json").read_bytes())
    heads = trial.load_heads(kit / "heads", info["heads_sha256"], receipt["candidate"], counted=True)
    score = trial.runtime(model, kit / "adapter", receipt)
    if pack.verify(model, kit, digest, **flags) != info:
        raise ValueError("kit_changed_during_load")

    def submit(row):
        return trial.submit(row, score, heads, counted=True)

    return planner(submit, local_teacher._complete, version=version)
