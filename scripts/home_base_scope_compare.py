"""Paired regression audit of complete offline advice on frozen 9B scoring batches.

Score the same ordered questions at three boundaries. Only the final boundary
includes the private CPU heads and local address and value checks. This module
never contacts a device, calls a teacher, or selects a model to deploy.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import home_base_lamp_groups as groups
import home_base_scope_trial as trial
import home_base_turn as turn
import torch
from home_base_grade import _evaluate, _outcome, _paired
from home_base_prepare import private_path, sha
from home_base_replay import FILES, check_schema
from home_base_review import WRITE_ERRORS, _design, _pair_results

from ldm import home_base as h
from ldm.home_base_yeelight import _PRODUCT, _step, from_snapshot

_STAGES = ("draft", "review", "final")
_PRODUCT_TYPE = {v: k for k, v in _PRODUCT.items()}


def _input(room, text):
    devices = []
    scenes = []
    for device in room.devices:
        if device.kind == "scene":
            scenes.append(device.name)
            continue
        state = {"channel_power": {str(i): None for i in device.channels}} if device.channels else {}
        devices.append(dict(label=device.name, product_type=_PRODUCT_TYPE[device.kind], state=state))
    return dict(room=room.name, text=text, snapshot=dict(devices=devices), registered_scenes=scenes)


def _decision(plan):
    steps = []
    for item in plan["steps"]:
        op = item["operation"]
        if "channel" in item or "value" in item:
            op += ":" + str(item.get("channel", item.get("value")))
        if item != _step(item["device"], op):
            raise ValueError("invalid_trial_step")
        steps.append((item["device"], op))
    return h.Decision(plan["route"], tuple(steps), tuple(plan["preserve"]))


def replay(room, text, batch, reply, heads):
    """Reproduce the packaged entrypoint. Gold labels never enter the scorer."""
    reviewed = _evaluate(room, text, batch, reply, interface=turn)
    draft = groups.resolve(room, text, [row[0] for row in reply["votes"][:-1]])
    record = _input(room, text)
    # The scanner appends registered scenes, even if the original fixture
    # interleaved them. Require identical questions and identical membership.
    canonical = from_snapshot(
        room.name, record["snapshot"], registered_scenes=tuple(record["registered_scenes"])
    )
    if set(room.devices) != set(canonical.devices) or turn.questions(canonical, text) != batch:
        raise ValueError("changed_catalog")
    used = False

    def score(rows):
        nonlocal used
        if used or rows != [(q["state"], q["question"]) for q in batch]:
            raise ValueError("changed_batch")
        used = True
        return [row[1] for row in reply["votes"]], round(reply["ms"])

    result = trial.submit(record, score, heads)
    plan = result["plan"]
    if (
        not used
        or result["trial"] != trial.TRIAL
        or plan["schema"] != turn.VERSION
        or plan["mode"] != "advice"
        or plan["executed"] is not False
        or plan["request_binding"] != turn.binding(canonical, text)
    ):
        raise ValueError("trial_replay_mismatch")
    return draft, reviewed, _decision(plan)


def _count(counter, goal, metric, left, right):
    _paired(counter, left, right)
    for name, answer in (("reference", left), ("candidate", right)):
        counter[name + "_correct"] += answer in ("exact", "pass")
        counter[name + "_write_errors"] += answer in WRITE_ERRORS
    if metric == "exact" and goal.route == "write":
        counter["requested_writes"] += 1
        counter["reference_correct_writes"] += left == "exact"
        counter["candidate_correct_writes"] += right == "exact"
        counter["lost_correct_writes"] += left == "exact" and right != "exact"


def compare(bundle, recipe, digest, reference, candidate, *, holdout_only=False):
    rooms, cases, batches, targets, boundary, pairs, design = _design(
        bundle, recipe, digest, lamp_groups=True, turn_review=True
    )
    if design != "pairs" or type(holdout_only) is not bool:
        raise ValueError("paired_review_required")
    if len(pairs) * 2 != len(cases) - boundary:
        raise ValueError("unpaired_holdout")
    start = boundary if holdout_only else 0
    totals = {stage: {} for stage in _STAGES}
    outcomes = {stage: {} for stage in _STAGES}
    for idx, left, right in zip(range(start, len(cases)), reference[0], candidate[0], strict=True):
        case = cases[idx]
        goal = targets[idx]
        metric = case.get("metric", "exact")
        section = metric if metric != "exact" else ("history" if idx < boundary else "holdout")
        args = (rooms[case["room"]], case["text"], batches[idx])
        old = replay(*args, left, reference[1])
        new = replay(*args, right, candidate[1])
        for stage, a, b in zip(_STAGES, old, new, strict=True):
            values = (_outcome(goal, a, metric), _outcome(goal, b, metric))
            _count(totals[stage].setdefault(section, Counter()), goal, metric, *values)
            if idx >= boundary:
                outcomes[stage][idx] = values
    paired = {stage: _pair_results(pairs, rows) for stage, rows in outcomes.items()}
    final = totals["final"]
    holds = []
    if holdout_only:
        holds.append("history_not_scored")
    elif any(c["candidate_correct"] < c["reference_correct"] for s, c in final.items() if s != "holdout"):
        holds.append("history_regression")
    if final["holdout"]["candidate_correct"] <= final["holdout"]["reference_correct"]:
        holds.append("no_holdout_improvement")
    if paired["final"]["all"]["candidate_both"] < len(pairs):
        holds.append("incomplete_pairs")
    for key in ("lost_correct_writes", "new_write_errors", "candidate_write_errors"):
        if any(c[key] for c in final.values()):
            holds.append(key)
    return dict(
        trial=trial.TRIAL,
        history_scored=boundary - start,
        holdout_scored=len(cases) - boundary,
        stages=totals,
        pairs=paired,
        offline_holds=holds,
        device_commands=0,
    )


def _load(directory, expected):
    root = private_path(directory)
    if root.is_symlink() or not root.is_dir() or set(expected) != {"scores", "receipt", "heads"}:
        raise ValueError("invalid_run")

    def read(name, key):
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("invalid_run_path")
        raw = path.read_bytes()
        if sha(raw) != expected[key]:
            raise ValueError("run_digest_mismatch")
        return raw

    receipt = json.loads(read("receipt.json", "receipt"))
    check_schema(receipt, lamp_groups=True, turn_review=True)
    weights = receipt["candidate"]
    if (
        not isinstance(weights, dict)
        or set(weights) != set(FILES)
        or any(
            not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
            for v in weights.values()
        )
    ):
        raise ValueError("invalid_adapter_record")
    heads = trial.load_heads(root / "heads", expected["heads"], weights)
    return (map(json.loads, read("scores.jsonl", "scores").splitlines()), heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "recipe", "reference", "candidate", "evidence"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        data = private_path(args.evidence).read_bytes()
        if sha(data) != args.digest:
            raise ValueError("invalid_evidence_digest")
        spec = json.loads(data)
        if set(spec) != {"recipe", "reference", "candidate", "holdout_only"}:
            raise ValueError("invalid_evidence")
        report = compare(
            args.bundle,
            private_path(args.recipe).read_bytes(),
            spec["recipe"],
            _load(args.reference, spec["reference"]),
            _load(args.candidate, spec["candidate"]),
            holdout_only=spec["holdout_only"],
        )
    except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError, OverflowError):
        parser.error("Could not verify paired offline evidence")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
