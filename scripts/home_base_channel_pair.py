"""Adapt a verified channel-preview kit to the office's synthetic two-lamp protocol.

Only local trials. Never accept a command, observation, call target, or model
selection from the wire. The original host independently checks both goals.
"""

from __future__ import annotations

import math
import os
import re
from copy import deepcopy

import home_base_channel_preview as channel
from home_base_counted_preview import ROOM, record
from home_base_lamp_bridge import IncompleteValues, _catalog_goals, _check_envelope, _goals
from home_base_pair_verdict import room_pair
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm.mentor import preview

VERSION = "home.preview.channel-pair.v2"
BUNDLE_VERSION = "home.preview.bundle-pair.v1"
TIMING_VERSION = "home.preview.pair-clock.v1"
_TIMING = (
    "只根据用户原话判断。先看是否只是咨询、引述、撤销或不属于本房间，再看是否有等待、定时或要求持续一段时间。"
    "操作有时间限制应交给老师，不能选立即操作。保持原状不是一次设备操作。"
)
_WHEN = "时间限制是什么？只有从现在开始计时，等待结束后才改变一盏灯，另一盏灯明确保持原样，才选单次等待。"
_ROLES = {
    "wait": "单次等待，等够时长才开灯或关灯",
    "lasting": "要求亮着或灭着一段时间，或到时恢复",
    "deadline": "要求在一段时间内完成，或指定时刻完成",
    "other": "其他前提、多步、取消、咨询、没有明确要求执行或无法确定",
}


def identity(kit, referee):
    """Pin the protocol, kit and supplemental classifier together at both ends."""
    for value in (kit, referee):
        if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("invalid_preview_digest")
    return sha(encoded([VERSION, kit, referee]))


def bundle_identity(pin):
    """Separate the planner bundle's socket from legacy kit/referee sockets."""
    if type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("invalid_preview_digest")
    return sha(encoded([BUNDLE_VERSION, pin]))


def timing_identity(pin):
    """Do not attach a timed experiment to the previous preview socket."""
    return sha(encoded([TIMING_VERSION, bundle_identity(pin), _TIMING, _WHEN, list(_ROLES.items())]))


def timed_planner(model, bundle, pin):
    """The original 9B and both timing questions share one verified set of weights."""
    import home_base_bundle as core

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    _, receipt, options = core._checked(model, bundle, pin)
    score = core.contact.base.replay.runtime(model, bundle / "core" / "adapter", receipt)
    return core.contact.preview.build(score, **options), score


def _time_route(text, names, plan, score):
    """Only route whole turns. Neither timing question can generate a device goal."""
    if (
        len(plan["steps"]) != 1
        or len(plan["preserve"]) != 1
        or plan["steps"][0]["operation"] not in ("on", "off")
    ):
        return None
    try:
        value_text = preview._local_amount_text(text)
    except preview.Rejected:
        return None
    for name in names:
        value_text = value_text.replace(name, " ")
    amounts = preview._AMOUNTS.findall(value_text)
    if len(amounts) != 1 or amounts[0][1] not in ("秒", "分钟"):
        return None
    digits, unit = amounts[0]
    if int(digits) * (60 if unit == "分钟" else 1) > 86400 or re.search(
        r"[\d%％]|秒|分钟|小时", preview._AMOUNTS.sub("", value_text)
    ):
        return None
    # Only a complete, in-room power proposal can be superseded by a
    # *non-action* vote. Do not recover an abstention or supply a missing goal.
    _catalog_goals(ROOM, text, plan, set(names), (ROOM.name,))
    turn = channel.turn.questions(ROOM, text)[-1]
    turn["question"]["question"] = _TIMING
    when = dict(
        state=deepcopy(turn["state"]),
        question=dict(kind="choice", question=_WHEN, options=list(_ROLES.values())),
        codes=list(_ROLES),
    )
    verdict = score_batch([turn, when], score)
    if [code for code, _ in verdict["votes"]] == ["defer", "wait"]:
        return {"route": "mentor"}
    return {"declined": "invalid_amount"}


def propose(text, names, submit):
    if names != room_pair(ROOM, text):
        raise ValueError("different_preview_targets")
    row = dict(record(text), registered_rooms=[ROOM.name])
    before = encoded(row)
    result = submit(row)
    if (
        encoded(row) != before
        or type(result) is not dict
        or set(result) != {"trial", "plan", "channel_consensus"}
        or result["trial"] != channel.alternative.VERSION
        or result["channel_consensus"] is not False
    ):
        raise ValueError("wrong_channel_preview")
    return _project(text, names, deepcopy(result["plan"]))


def propose_bundle(text, names, submit, *, timing_score=None):
    """Project one verified lamp-only result without accepting a room from the host."""
    from home_base_contact_preview import SCOPE_VERSION

    if names != room_pair(ROOM, text):
        raise ValueError("different_preview_targets")
    row = dict(record(text), registered_rooms=[ROOM.name])
    before = encoded(row)
    result = submit(row)
    if (
        encoded(row) != before
        or type(result) is not dict
        or set(result) != {"trial", "plan", "record", "review_ms", "paired_contacts", "direction_check"}
        or result["trial"] != SCOPE_VERSION
        or result["record"] != sha(before)
        or result["paired_contacts"] is not False
        or result["direction_check"] != "outside"
        or type(result["review_ms"]) not in (int, float)
        or not 0 <= result["review_ms"] < math.inf
    ):
        raise ValueError("wrong_bundle_preview")
    try:
        return _project(text, names, deepcopy(result["plan"]), timing_score=timing_score, bundle=True)
    except IncompleteValues:
        # The worker did answer. Decline the complete turn instead of closing
        # its socket or displaying a partial, immediate goal.
        return {"declined": "invalid_amount"}


def _wider_power_plan(names, steps, keep):
    """Recognize a complete multi-lamp proposal the pair display cannot represent."""
    if not steps or len(steps) + len(keep) <= 2:
        return False
    if any(
        type(s) is not dict or set(s) != {"device", "operation"} or s["operation"] not in ("on", "off")
        for s in steps
    ):
        return False
    targets = [s["device"] for s in steps] + keep
    lamps = {d.name for d in ROOM.devices if d.kind == "lamp"}
    return (
        all(type(name) is str and name in lamps for name in targets)
        and len(set(targets)) == len(targets)
        and set(names) < set(targets)
    )


def _project(text, names, plan, *, timing_score=None, bundle=False):
    _check_envelope(ROOM, text, plan, allow_status=True)
    if plan["route"] == "mentor":
        # The handoff carries no proposed action, device or time. Only a host
        # built for this protocol can interpret it, using the original text.
        return {"route": "mentor"}
    if plan["route"] != "write":
        return None
    # The legacy office protocol can only display one brightness level and
    # no color changes. Never reduce a richer plan to a supported subset.
    steps = plan["steps"]
    if bundle and _wider_power_plan(names, steps, plan["preserve"]):
        # No goals cross the wire. Missing, duplicate and unknown targets
        # still fail the normal integrity checks below.
        return {"declined": "unverified_lamp_scope"}
    if any(s["operation"] not in ("on", "off", "brightness") for s in steps):
        return None
    if sum(s["operation"] == "brightness" for s in steps) > 1:
        return None
    if timing_score is not None:
        timed = _time_route(text, names, plan, timing_score)
        if timed is not None:
            return timed
    goals = _goals(ROOM, text, plan, set(names), (ROOM.name,))
    ordered = [s["device"] for s in steps] + plan["preserve"]
    return [[n, goals[n]["op"], goals[n]["value"]] for n in ordered]
