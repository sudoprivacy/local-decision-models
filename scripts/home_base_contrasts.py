"""Evaluate matched immediate, conditional and already-satisfied requests offline.

Only the unlabeled replay JSONL goes to the scoring host. The private
assessment file, its trusted digest and the answer key stay with the grader.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from home_base_prepare import encoded, private_path, sha

from ldm import home_base as h
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import _step, from_snapshot

_PHASES = ("plain", "future", "now")


def _case(case):
    if type(case) is not dict or set(case) != {"group", "phase", "input", "labels"}:
        raise ValueError("invalid_case")
    group, phase = case["group"], case["phase"]
    if phase == "control":
        if group is not None:
            raise ValueError("control_in_triplet")
    elif phase not in _PHASES or type(group) is not int or group < 0:
        raise ValueError("invalid_group")
    src = case["input"]
    if type(src) is not dict or not {"text", "room", "snapshot"} <= set(src) <= {
        "text",
        "room",
        "snapshot",
        "registered_rooms",
        "registered_scenes",
    }:
        raise ValueError("invalid_input")
    rooms, scenes = src.get("registered_rooms", []), src.get("registered_scenes", [])
    if type(rooms) is not list or type(scenes) is not list or ("registered_rooms" in src and not rooms):
        raise ValueError("invalid_registry")
    room = from_snapshot(src["room"], src["snapshot"], registered_scenes=tuple(scenes))
    # The general replay reader accepts rich site observations. This export
    # is exclusively for synthetic timing contrasts. Reject hidden metadata
    # and nested labels instead of copying a site's raw observation.
    if set(src["snapshot"]) != {"devices"}:
        raise ValueError("unexpected_snapshot_fields")
    for row in src["snapshot"]["devices"]:
        keys = {"channel_power"} if row["product_type"] in (7, 13) else set()
        if set(row) != {"label", "product_type", "state"} or set(row["state"]) != keys:
            raise ValueError("unexpected_device_fields")
    text, labels = src["text"], case["labels"]
    if type(labels) is not list:
        raise ValueError("invalid_labels")
    h.training_rows(room, text, labels)
    want = h.resolve(room, text, labels)
    if target_conflict(room, text, want, tuple(rooms)):
        raise ValueError("conflicting_expected_plan")
    return room, text, want


def _checked_output(room, text, names, item):
    fields = {"schema", "mode", "executed", "request_binding", "route", "steps", "preserve", "inference_ms"}
    if (
        type(item) is not dict
        or not fields <= set(item) <= fields | {"abstained"}
        or item["schema"] != h.VERSION
        or item["mode"] != "advice"
        or item["executed"] is not False
        or item["request_binding"] != h.digest(room, text)
        or type(item["inference_ms"]) is not int
        or item["inference_ms"] < 0
        or type(item["steps"]) is not list
        or type(item["preserve"]) is not list
        or (
            "abstained" in item
            and (item["route"] != "stop" or item["abstained"] not in ("channel_conflict", "room_conflict"))
        )
    ):
        raise ValueError("invalid_proposal")

    # Enumerate legal decisions for this actual input, including full-room
    # goals. Compare canonical serialized steps to distinguish booleans and ints.
    def canonical(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False)

    goal = canonical([item["route"], item["steps"], item["preserve"]])
    for votes in product(*(r["codes"] for r in h.questions(room, text))):
        plan = h.resolve(room, text, votes)
        if plan.route != item["route"]:
            continue
        candidate = [plan.route, [_step(*s) for s in plan.steps], list(plan.preserve)]
        if goal == canonical(candidate) and not target_conflict(room, text, plan, names):
            return plan
    raise ValueError("unrepresentable_proposal")


def _validated(cases):
    seen = set()
    groups = defaultdict(dict)
    rows = []
    for case in cases:
        room, text, want = _case(case)
        group, phase = case["group"], case["phase"]
        binding = h.digest(room, text)
        if binding in seen:
            raise ValueError("duplicate_input")
        seen.add(binding)
        src = case["input"]
        rows.append((case, room, text, want))
        if phase == "control":
            continue
        if phase in groups[group] or want.route != ("mentor" if phase == "future" else "write"):
            raise ValueError("invalid_phase")
        groups[group][phase] = ({k: v for k, v in src.items() if k != "text"}, want, text)
    if not groups:
        raise ValueError("missing_contrasts")
    for parts in groups.values():
        if set(parts) != set(_PHASES):
            raise ValueError("incomplete_triplet")
        plain, future, now = [parts[k] for k in _PHASES]
        if plain[0] != now[0] or plain[0] != future[0] or plain[1] != now[1]:
            raise ValueError("mismatched_triplet")
        if not (future[2].endswith(plain[2]) and now[2].endswith(plain[2])):
            raise ValueError("different_action_wording")
    return rows


def export_inputs(cases, path):
    # Check the complete design before creating the export. Never send even the
    # grouping or phase labels to the scoring job.
    data = b"".join(encoded(row["input"]) + b"\n" for row, *_ in _validated(cases))
    with open(private_path(path), "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        stream.write(data)
    return {"requests": data.count(b"\n"), "input_sha256": sha(data)}


def grade(cases, outputs):
    matches = defaultdict(list)
    counts = defaultdict(Counter)
    for (case, room, text, want), out in zip(_validated(cases), outputs, strict=True):
        phase = case["phase"]
        actual = _checked_output(room, text, tuple(case["input"].get("registered_rooms", [])), out)
        correct = want == actual
        summary = counts[phase]
        summary["n"] += 1
        summary["correct"] += correct
        summary["write_errors"] += not correct and actual.route == "write"
        if phase != "control":
            matches[case["group"]].append(correct)
    passed = sum(all(values) for values in matches.values())
    return {"triplets": {"n": len(matches), "complete": passed}, "by_phase": dict(counts)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--digest", required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--proposals", type=Path)
    action.add_argument("--export", type=Path)
    args = p.parse_args()
    try:
        data = private_path(args.cases).read_bytes()
        if sha(data) != args.digest:
            raise ValueError("incorrect_answer_key")
        cases = map(json.loads, data.splitlines())
        if args.export is not None:
            report = export_inputs(cases, args.export)
        else:
            with private_path(args.proposals).open(encoding="utf8") as stream:
                report = grade(cases, map(json.loads, stream))
        print(json.dumps(report))
    except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError):
        p.error("Incomplete or inconsistent private contrasts. No partial results printed.")


if __name__ == "__main__":
    main()
