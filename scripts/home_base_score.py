"""Run only the unlabeled private batches. Keep answers and grading on another host."""

import argparse
import json
import math
import os
from pathlib import Path

from home_base_prepare import encoded, private_path, sha
from home_base_replay import runtime


def score_batch(batch, score, *, turn_review=False):
    if type(turn_review) is not bool or type(batch) is not list or not 1 <= len(batch) - turn_review <= 3:
        raise ValueError("invalid_question_count")
    for row in batch:
        if (
            type(row) is not dict
            or set(row) != {"state", "question", "codes"}
            or type(row["state"]) is not dict
            or set(row["state"])
            not in ({"房间", "用户原话", "点名对象"}, {"房间", "用户原话", "点名对象", "指定对象"})
            or type(row["question"]) is not dict
            or set(row["question"]) != {"kind", "question", "options"}
            or row["question"]["kind"] != "choice"
            or type(row["codes"]) is not list
            or type(row["question"]["options"]) is not list
            or not 2 <= len(row["codes"]) <= 20
            or len(row["codes"]) != len(row["question"]["options"])
        ):
            raise ValueError("invalid_unlabeled_question")
    if turn_review:
        from home_base_turn import review_question

        if "指定对象" in batch[0]["state"] or batch[-1] != review_question(batch[0]["state"]):
            raise ValueError("invalid_turn_review")
    raw = json.dumps(batch, sort_keys=True, ensure_ascii=False).encode()
    probs, ms = score([(row["state"], row["question"]) for row in batch])
    if raw != json.dumps(batch, sort_keys=True, ensure_ascii=False).encode():
        raise ValueError("question_mutated")
    if type(ms) not in (float, int) or not math.isfinite(ms) or ms < 0:
        raise ValueError("invalid_time")
    votes = []
    for row, values in zip(batch, probs, strict=True):
        if (
            len(values) != len(row["codes"])
            or not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in values)
            or not math.isclose(sum(values), 1, abs_tol=1e-4)
        ):
            raise ValueError("invalid_probability_vector")
        best = max(values)
        votes.append([row["codes"][values.index(best)] if values.count(best) == 1 else None, values])
    return {"h": sha(raw), "votes": votes, "ms": ms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "receipt", "input", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--input-digest", required=True)
    p.add_argument("--turn-review", action="store_true")
    args = p.parse_args()
    for path in (args.model, args.adapter, args.receipt, args.input, args.output):
        private_path(path)
    raw = args.input.read_bytes()
    if sha(raw) != args.input_digest:
        p.error("held input mismatch")
    batches = json.loads(raw)
    if type(batches) is not list or not batches:
        p.error("empty or invalid input")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    score = runtime(args.model, args.adapter, json.loads(args.receipt.read_bytes()))
    with open(args.output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
        for batch in batches:
            out.write(encoded(score_batch(batch, score, turn_review=args.turn_review)) + b"\n")
    print(json.dumps({"batches": len(batches), "device_commands": 0}))


if __name__ == "__main__":
    main()
