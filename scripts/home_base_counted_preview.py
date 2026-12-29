"""Optional DGX-side adapter for the existing synthetic MossWork conversation.

This module has no listener, credential argument or device transport. It accepts
two named fixture lamps only. The host selects the models, not the request.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import home_base_pack as pack
import home_base_scope_trial as trial
from home_base_lamp_bridge import _check_envelope, _goals
from home_base_pair_methods import reviewer
from home_base_prepare import encoded, sha
from home_base_preview_wire import fixture, reviewed

from ldm.mentor import nine_wire

ROOM = fixture(nine_wire.LAMPS)


def record(text):
    return dict(
        room=ROOM.name,
        text=text,
        registered_scenes=[],
        snapshot=dict(devices=[dict(label=d.name, product_type=3, state={}) for d in ROOM.devices]),
    )


def _validated_plan(text, result, names, *, level_counts=False):
    expected = trial.LEVEL_TRIAL if level_counts else trial.COUNTED_TRIAL
    if type(result) is not dict or result.get("trial") != expected:
        raise ValueError("expected_counted_kit")
    plan = deepcopy(result["plan"])
    _check_envelope(ROOM, text, plan, allow_status=True, counted=True, level_counts=level_counts)
    if plan["route"] != "write":
        return None
    if result.get("scope_checked") is not True or type(result.get("revision_checked")) is not bool:
        raise ValueError("missing_counted_checks")
    # Two absolute levels cannot be represented by this preview protocol.
    # Decline the whole turn before serializing, without dropping either lamp.
    if level_counts and sum(step.get("operation") == "brightness" for step in plan["steps"]) > 1:
        return None
    return plan, _goals(ROOM, text, plan, set(names), ())


def propose(text, names, submit, *, level_counts=False):
    row = record(text)
    before = encoded(row)
    checked = _validated_plan(text, submit(row), names, level_counts=level_counts)
    if encoded(row) != before:
        raise ValueError("input_changed")
    if checked is None:
        return None
    plan, goals = checked
    ordered = [item["device"] for item in plan["steps"]] + plan["preserve"]
    return [[name, goals[name]["op"], goals[name]["value"]] for name in ordered]


def planner(submit, complete, *, version):
    """Only the named, independently reviewed pair can reach the preview renderer."""
    if version is None:
        raise ValueError("explicit_review_version_required")
    method = reviewer(version)

    def preview(text):
        return reviewed(
            text,
            ROOM,
            lambda t, n: propose(t, n, submit),
            complete,
            lambda: nine_wire.synthetic_room(""),
            method=method,
        )

    return preview


def load_student(model, kit, digest, *, level_counts=False):
    """Keep weights in a single, offline model process. No credentials are required."""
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
        return trial.submit(row, score, heads, counted=True, level_counts=level_counts)

    return submit


def load(model, kit, digest, *, version):
    from ldm.mentor import local_teacher

    if version is None:
        raise ValueError("explicit_review_version_required")
    reviewer(version)
    return planner(load_student(model, kit, digest), local_teacher._complete, version=version)
