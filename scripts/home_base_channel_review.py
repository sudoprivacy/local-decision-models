"""Offline full-path evaluation of the preserved-channel study.

Compare a single set of validated 9B vote tables both before and after the
separately trained scope, revision and omission checks. No device authority.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

import home_base_channel_study as study
import home_base_mixed_intent as intent
import home_base_scope_trial as trial
from home_base_grade import _evaluate

from ldm import home_base as h
from ldm.home_base_yeelight import _step, from_snapshot


def _decision(plan):
    if plan["mode"] != "advice" or plan["executed"] is not False:
        raise ValueError("expected_offline_advice")
    steps = []
    for item in plan["steps"]:
        op = item["operation"]
        for key in ("channel", "value"):
            if key in item:
                op += ":" + str(item[key])
        if _step(item["device"], op) != item:
            raise ValueError("inconsistent_action")
        steps.append((item["device"], op))
    return h.Decision(plan["route"], tuple(steps), tuple(plan["preserve"]))


def _replay(export, trace, heads):
    record = deepcopy(export)
    if set(heads) != set(trial.HEADS):
        raise ValueError("expected_original_heads")
    room = from_snapshot(
        record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
    )
    text = record["text"]
    rooms = tuple(record["registered_rooms"])
    questions = intent.turn.questions(room, text)
    raw = _evaluate(room, text, questions, trace, interface=intent.turn)
    called = False

    def replay(batch):
        nonlocal called
        if called or batch != [(x["state"], x["question"]) for x in questions]:
            raise ValueError("unexpected_replay_batch")
        called = True
        return [v[1] for v in trace["votes"]], trace["ms"]

    response = trial.submit(record, replay, heads)
    plan = response["plan"]
    key = intent.turn.binding(room, text)
    if not called or response["trial"] != trial.TRIAL or plan["request_binding"] != key:
        raise ValueError("mismatched_replay")
    base = _decision(plan)
    reason = study._attribution(room, text, raw, rooms)
    result = {"base": base, "bound": base, "agreed": base}
    if not reason or plan.get("abstained") != "channel_conflict" or base != h.Decision("stop"):
        return key, result
    # The original advice suppresses the omission result when the address
    # already failed. Check it explicitly before considering the counterfactual.
    (extra,) = heads["omission"].predict([trial.roles.spans.encode(room, text)])
    if extra:
        return key, result
    scope, scores, _ = trial.roles.compare(room, text, trace, heads["scope"])
    if scope.original != raw or scores is None or not response["scope_checked"]:
        return key, result
    result["bound"] = raw
    if scope.check_write and scope.veto == raw and scope.scope in (1, 2):
        result["agreed"] = raw
    return key, result


def audit(rows, heads):
    """Rows hold an export, a label and a validated standard trial trace.

    Caller verifies file digests and the adapter/head binding. Each label
    is consumed only by the scorer, never by proposal selection. The
    output includes no request strings, per-device data or executable plans.
    """
    counts = {}
    seen = set()
    for export, expected, trace in rows:
        if type(expected) is not h.Decision:
            raise ValueError("expected_private_answer")
        key, arms = _replay(export, trace, heads)
        if key in seen:
            raise ValueError("duplicate_channel_case")
        seen.add(key)
        for arm in ("bound", "agreed"):
            for group in ("total", expected.route):
                intent._statistics(
                    counts.setdefault(arm + "." + group, Counter()), expected, arms["base"], arms[arm]
                )
    if not seen:
        raise ValueError("empty_channel_review")
    return {k: dict(v) for k, v in counts.items()}
