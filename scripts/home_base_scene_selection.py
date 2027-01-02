"""Opt-in, local scene selection for a frozen registered-room package.

An exact catalog reference selects a question set before inference. It never
selects an action. No scene members or authorization are carried in this layer.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import home_base_room_service as service
import home_base_turn as turn
from home_base_handoff_release import _local_handoffs
from home_base_prepare import encoded, sha

from ldm import home_base as home
from ldm import home_base_yeelight as site

VERSION = "home.offline.scene-selection.v1"


def digest(parent):
    return sha(encoded([VERSION, parent, sha(Path(__file__).read_bytes())]))


def _questions(text, names):
    state = {"用户原话": text, "可用场景名称": names}
    return [
        (
            state,
            {
                "question": "这句话是否要求立即运行一个现有的完整场景？",
                "options": [
                    "现在运行某一个现有场景的全部动作。",
                    "其他请求，如问问题、普通设备命令、修改设置或以后再做。",
                ],
            },
        ),
        (
            {"用户原话": text},
            {
                "question": "用户最终选定的是本场地哪一个现有场景？",
                "options": names + ["没有唯一匹配的登记名称"],
            },
        ),
        (
            state,
            {
                "question": "按整句话的最终目的，当前该怎么处理？转述、举例或撤回不能当作要求执行。",
                "options": [
                    "立即完整执行指定场景，包括直接呼叫场景名。",
                    "预约、等条件满足再执行，或创建、修改场景。",
                    "取消或否定、转述别人的话、处理文字、咨询，或存在歧义，不执行。",
                ],
            },
        ),
        (
            state,
            {
                "question": "这句话只是转述、引用或举例吗？",
                "options": ["是。用户没有采纳它为操作指令。", "不是。用户本人在直接点名场景或给出指令。"],
            },
        ),
    ]


def _vote(row, values):
    if (
        len(values) != len(row[1]["options"])
        or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in values)
        or not math.isclose(sum(values), 1, abs_tol=1e-4)
    ):
        raise ValueError("invalid_scene_vote")
    best = max(values)
    return values.index(best) if values.count(best) == 1 else None


def _decide(text, names, reference, score):
    if not 1 <= len(names) <= 19 or len(set(names)) != len(names) or reference not in names:
        raise ValueError("invalid_scene_names")
    rows = _questions(text, names)
    before = sha(encoded(rows))
    probabilities, elapsed = score(rows)
    if (
        before != sha(encoded(rows))
        or type(elapsed) not in (int, float)
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise ValueError("invalid_scene_inference")
    votes = [_vote(row, v) for row, v in zip(rows, probabilities, strict=True)]
    immediate, chosen, purpose, direct = votes
    decision = home.Decision("stop")
    if immediate == 0 and chosen == names.index(reference) and purpose == 0 and direct == 1:
        decision = home.Decision("write", ((reference, "run"),))
    elif immediate == 1 and purpose == 1:
        decision = home.Decision("mentor")
    return decision, elapsed, sha(encoded([before, votes]))


def _planner(parent, review, score, pin):
    def propose(source, record):
        names = list(record.get("registered_scenes", ()))
        room = site.from_snapshot(record["room"], record["snapshot"], registered_scenes=tuple(names))
        text = record["text"]
        refs = home._reference_spans(room.devices, text)
        if len(refs) != 1 or refs[0][2].kind != "scene":
            plan, batches, scopes = parent(source, record)
            service._advice(plan)
            binding = sha(encoded([pin, "parent", plan["request_binding"]]))
            return dict(plan, request_binding=binding), batches, scopes
        registry = tuple(record["registered_rooms"])
        result, ms, response = _decide(text, names, refs[0][2].name, score)
        binding = sha(encoded([pin, "scene", response, record, source]))
        plan = site._proposal(room, text, result, ms, registry, turn.VERSION, binding)
        if plan["route"] == "write" and review.alerts(room, text, registry):
            plan.update(route="stop", steps=[], preserve=[], abstained="possible_unregistered_target")
            plan["request_binding"] = sha(encoded([binding, "possible_unregistered_target"]))
        service._advice(plan)
        return plan, 1, 0

    return _local_handoffs(propose, pin)


def start(package, pin):
    """Return an advice function and its very same engine for local step review."""
    if pin != digest(package.digest):
        raise ValueError("wrong_scene_package")
    evaluators = []

    def capture(score, head):
        evaluators.append(score)
        return package.factory(score, head)

    parent = replace(package, factory=capture).start(package.digest)
    (score,) = evaluators
    return _planner(parent, package.review, score, pin), score
