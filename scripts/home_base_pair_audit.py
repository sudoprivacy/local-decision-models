"""Compare two local omission checkpoints on identical archived dual-lamp scores.

All inputs, weights and answers are private, frozen and supplied locally. No model
service, site identity or hardware endpoint is needed. Only totals are returned.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import home_base_counted_pair as counted_pair
import home_base_turn as turn
import torch
from home_base_catalog_pair import evaluate
from home_base_catalog_rehearsal import rehearse_pair
from home_base_lamp_rehearsal import _rows, _unique
from home_base_pair_omission import review_pair
from home_base_pair_targets import VERSION as REVIEW
from home_base_pair_verdict import room_pair
from home_base_prepare import encoded, private_path, sha
from home_base_scope_trial import COUNTED_HEADS, COUNTED_TRIAL, load_heads, submit
from home_base_score import score_batch
from home_base_span_replay import restore

from ldm.home_base_yeelight import from_snapshot

VERSION = "home.catalog.omission.audit.v1"
COUNTED_AUDIT = "home.catalog.counted.audit.v1"
DETECTORS = ("baseline", "candidate", "first", "second")
STREAMS = ("inputs", "scores", "reviews", "expectations")


def _manifest(root, digest):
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
    return spec


def _bundle(root, digest):
    root = Path(root)
    spec = _manifest(root, digest)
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


def export_counted_heads(root, digest, destination):
    """Export only the five local checks from a pinned audit. No scores, answers or base weights."""
    from home_base_pack import _write

    root = private_path(Path(root))
    target = private_path(Path(destination))
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(root.resolve()):
        raise ValueError("new_separate_directory_required")
    _bundle(root, digest)
    spec = _manifest(root, digest)
    raw = (root / "heads" / "heads.json").read_bytes()
    if sha(raw) != spec["heads"]:
        raise ValueError("trial_manifest_mismatch")
    manifest = json.loads(raw, object_pairs_hook=_unique)
    manifest["format"] = COUNTED_TRIAL
    sources = {key: root / "heads" / (key + ".safetensors") for key in ("scope", "revision")}
    for key, src in (("omission", "candidate"), ("first", "first"), ("second", "second")):
        manifest["heads"][key] = spec["detectors"][src]
        sources[key] = root / (src + ".safetensors")
    payload = encoded(manifest)
    if len(payload) > 350_000:
        raise ValueError("invalid_trial_metadata")
    target.mkdir(mode=0o700)
    for key in COUNTED_HEADS:
        path = sources[key]
        expected = manifest["heads"][key]["ckpt"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid_head_source")
        data = path.read_bytes()
        if sha(data) != expected:
            raise ValueError("changed_head_source")
        output = target / (key + ".safetensors")
        _write(output, data)
        if sha(output.read_bytes()) != expected:
            raise ValueError("incomplete_head_copy")
    _write(target / "heads.json", payload)
    load_heads(target, sha(payload), spec["adapter"], counted=True)
    return dict(format=COUNTED_TRIAL, heads_sha256=sha(payload), physical_commands_sent=0)


def _proposals(record, trace, heads, models, *, counted_trace=None):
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
    # In a prompt comparison both versions must use the same omission checkpoint.
    variants = ("baseline", "candidate") if counted_trace is None else ("candidate", "candidate")
    for i, variant in enumerate(variants):
        counted = i == 1 and counted_trace is not None
        score = counted_pair.archived(room, text, counted_trace) if counted else replay
        selected = dict(heads, omission=models[variant])
        if counted:
            selected.update(first=models["first"], second=models["second"])
        proposal = submit(record, score, selected, counted=counted)["plan"]
        if counted:
            plans.append(proposal)
            continue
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


def run(root, digest, *, rehearse=False, counted_scores=None):
    heads, models, rows = _bundle(root, digest)
    counted = counted_scores is not None
    if counted:
        if type(counted_scores) not in (tuple, list) or len(counted_scores) != 2:
            raise ValueError("invalid_counted_stream")
        stream = _rows(*counted_scores)
        if any(type(t) is not dict for t in stream):
            raise ValueError("invalid_counted_record")
        pairs = zip(rows, stream, strict=True)
    else:
        pairs = ((row, None) for row in rows)
    summary = Counter()
    seen = set()
    checked = []
    for (record, trace, review, answer), counted_trace in pairs:
        room, text, plans = _proposals(record, trace, heads, models, counted_trace=counted_trace)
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
            evaluate(
                room,
                text,
                p,
                review,
                answer["expected"],
                registered_rooms=names,
                version=REVIEW,
                counted=counted and i == 1,
            )
            for i, p in enumerate(plans)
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
        if (
            summary["joint_candidate_wrong"]
            or summary["joint_lost"]
            or (counted and (summary["student_new_wrong"] or summary["student_lost"]))
        ):
            raise ValueError("candidate_failed_review")
        for room, text, plan, review, names, expected in checked:
            result = rehearse_pair(
                room, text, plan, review, version=REVIEW, registered_rooms=names, counted=counted
            )
            if result["agreement"] != (expected == "correct"):
                raise ValueError("inconsistent_rehearsal")
            counts.update(result)
    return dict(
        format=COUNTED_AUDIT if counted else VERSION,
        totals=dict(summary),
        simulated=dict(counts),
        physical_commands_sent=0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--digest", required=True)
    p.add_argument("--counted-scores", nargs=2, metavar=("PRIVATE_JSONL", "EXPECTED_SHA256"))
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--export-counted-heads", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    torch.set_num_threads(1)
    args = vars(p.parse_args())
    directory = args.pop("export_counted_heads")
    if directory is not None:
        if args["rehearse"] or args["counted_scores"] is not None:
            p.error("head export is separate from scoring and rehearsal")
        result = export_counted_heads(args["root"], args["digest"], directory)
    else:
        result = run(**args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
