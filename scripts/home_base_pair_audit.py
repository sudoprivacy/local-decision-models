"""Compare two local omission checkpoints on identical archived dual-lamp scores.

All inputs, weights and answers are private, frozen and supplied locally. No model
service, site identity or hardware endpoint is needed. Only totals are returned.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import home_base_turn as turn
import torch
from home_base_catalog_pair import evaluate
from home_base_catalog_rehearsal import rehearse_pair
from home_base_lamp_rehearsal import _rows, _unique
from home_base_pair_omission import review_pair
from home_base_pair_targets import VERSION as REVIEW
from home_base_pair_verdict import room_pair
from home_base_prepare import encoded, private_path, sha
from home_base_scope_trial import load_heads, submit
from home_base_score import score_batch
from home_base_span_replay import restore

from ldm.home_base_yeelight import from_snapshot

VERSION = "home.catalog.omission.audit.v1"
DETECTORS = ("baseline", "candidate", "first", "second")
STREAMS = ("inputs", "scores", "reviews", "expectations")


def _bundle(root, digest):
    root = private_path(Path(root))
    manifest = root / "audit.json"
    if (
        root.is_symlink()
        or manifest.is_symlink()
        or not manifest.is_file()
        or not 0 < manifest.stat().st_size <= 500_000
    ):
        raise ValueError("invalid_audit_directory")
    raw = manifest.read_bytes()
    if sha(raw) != digest:
        raise ValueError("audit_digest_mismatch")
    spec = json.loads(raw, object_pairs_hook=_unique)
    if (
        type(spec) is not dict
        or set(spec) != {"format", "review", "adapter", "heads", "detectors", "streams"}
        or spec["format"] != VERSION
        or spec["review"] != REVIEW
        or type(spec["adapter"]) is not dict
        or not spec["adapter"]
        or type(spec["detectors"]) is not dict
        or set(spec["detectors"]) != set(DETECTORS)
        or type(spec["streams"]) is not dict
        or set(spec["streams"]) != set(STREAMS)
    ):
        raise ValueError("invalid_audit_manifest")
    heads = load_heads(root / "heads", spec["heads"], spec["adapter"])
    models = {}
    for name in DETECTORS:
        entry = spec["detectors"][name]
        if (
            type(entry) is not dict
            or set(entry) != {"design", "ckpt", "chars"}
            or type(entry["chars"]) is not list
        ):
            raise ValueError("bad_detector_metadata")
        model = restore(
            root / (name + ".safetensors"),
            digest=entry["ckpt"],
            design=entry["design"],
            chars=tuple(entry["chars"]),
        )
        if any(
            other.lookup == model.lookup
            and all(torch.equal(a, b) for a, b in zip(other.parameters(), model.parameters(), strict=True))
            for other in models.values()
        ):
            raise ValueError("repeated_audit_model")
        models[name] = model
    streams = [_rows(root / (name + ".jsonl"), spec["streams"][name]) for name in STREAMS]
    if len({len(s) for s in streams}) != 1:
        raise ValueError("incomplete_audit")
    return heads, models, zip(*streams, strict=True)


def _proposals(record, trace, heads, models):
    if type(record) is not dict or not {"room", "snapshot", "text"} <= record.keys():
        raise ValueError("invalid_audit_record")
    text = record["text"]
    room = from_snapshot(
        record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", []))
    )
    room_pair(room, text)
    batch = turn.questions(room, text)
    if (
        type(trace) is not dict
        or set(trace) != {"h", "ms", "votes"}
        or type(trace["votes"]) is not list
        or len(trace["votes"]) != len(batch)
        or any(type(v) is not list or len(v) != 2 or type(v[1]) is not list for v in trace["votes"])
    ):
        raise ValueError("invalid_audit_scores")

    def replay(inputs):
        if inputs != [(q["state"], q["question"]) for q in batch]:
            raise ValueError("different_questions")
        return [v[1] for v in trace["votes"]], trace["ms"]

    if encoded(score_batch(batch, replay, turn_review=True)) != encoded(trace):
        raise ValueError("unmatched_audit_scores")
    plans = []
    for variant in ("baseline", "candidate"):
        proposal = submit(record, replay, dict(heads, omission=models[variant]))["plan"]
        plans.append(
            review_pair(
                room,
                text,
                proposal,
                models["first"],
                models["second"],
                registered_rooms=tuple(record.get("registered_rooms", [])),
            )
        )
    return room, text, plans


def run(root, digest, *, rehearse=False):
    heads, models, rows = _bundle(root, digest)
    summary = Counter()
    seen = set()
    checked = []
    for record, trace, review, answer in rows:
        room, text, plans = _proposals(record, trace, heads, models)
        names = tuple(record.get("registered_rooms", []))
        key = turn.binding(room, text)
        if (
            key in seen
            or type(answer) is not dict
            or set(answer) != {"request_binding", "expected"}
            or answer["request_binding"] != key
        ):
            raise ValueError("unmatched_or_repeated_expectation")
        seen.add(key)
        before, after = (
            evaluate(room, text, p, review, answer["expected"], registered_rooms=names, version=REVIEW)
            for p in plans
        )
        if "missing" in (before.joint, after.joint):
            raise ValueError("missing_review")
        summary["cases"] += 1
        summary["requested_now"] += answer["expected"] is not None
        for column in ("student", "joint"):
            a, b = getattr(before, column), getattr(after, column)
            summary[column + "_baseline_correct"] += a == "correct"
            summary[column + "_candidate_correct"] += b == "correct"
            summary[column + "_gained"] += a != "correct" and b == "correct"
            summary[column + "_lost"] += a == "correct" and b != "correct"
            summary[column + "_baseline_wrong"] += a == "incorrect_write"
            summary[column + "_candidate_wrong"] += b == "incorrect_write"
            summary[column + "_new_wrong"] += a != "incorrect_write" and b == "incorrect_write"
        checked.append((room, text, plans[1], review, names, after.joint))
    counts = Counter()
    if rehearse:
        if summary["joint_candidate_wrong"] or summary["joint_lost"]:
            raise ValueError("candidate_failed_review")
        for room, text, plan, review, names, expected in checked:
            result = rehearse_pair(room, text, plan, review, version=REVIEW, registered_rooms=names)
            if result["agreement"] != (expected == "correct"):
                raise ValueError("inconsistent_rehearsal")
            counts.update(result)
    return dict(format=VERSION, totals=dict(summary), simulated=dict(counts), physical_commands_sent=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--rehearse", action="store_true")
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
