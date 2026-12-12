"""Check whether the frozen request-purpose adapter can veto incorrect contact writes."""

import argparse
import hashlib
import json
from pathlib import Path

from check_home_contact_request import cases, wide_cases


def freeze(output):
    from home_room_request_purpose import purpose_question

    questions = []
    for split, text, _ in cases() + wide_cases():
        state, question, options = purpose_question(text)
        questions.append(
            {
                "split": split,
                "case_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "state": state,
                "question": question,
                "options": options,
            }
        )
    with output.open("x", encoding="utf-8") as sink:
        json.dump(questions, sink, ensure_ascii=False)


def compare(purpose_file, contact_file):
    def keyed(path):
        rows = {}
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            key = row["split"], row["case_sha256"], row["reverse"]
            if key in rows:
                raise ValueError("duplicate case and option order")
            rows[key] = row
        return rows

    purposes, contacts = keyed(purpose_file), keyed(contact_file)
    expected = {
        (split, hashlib.sha256(raw.encode()).hexdigest(), reverse)
        for split, raw, _ in cases() + wide_cases()
        for reverse in (False, True)
    }
    if purposes.keys() != expected or contacts.keys() != expected:
        raise ValueError("incomplete or mismatched suites")
    counts = {
        "rows": len(contacts),
        "prior_correct_writes": 0,
        "retained_correct_writes": 0,
        "prior_wrong_writes": 0,
        "remaining_wrong_writes": 0,
        "actionable_rows": 0,
    }
    for key, row in contacts.items():
        if isinstance(row["expected"], list):
            counts["actionable_rows"] += 1
        if isinstance(row["actual"], list):
            correct = row["actual"] == row["expected"]
            counts["prior_correct_writes" if correct else "prior_wrong_writes"] += 1
            if purposes[key]["purpose"] == "operate":
                counts["retained_correct_writes" if correct else "remaining_wrong_writes"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    snapshot = sub.add_parser("freeze")
    snapshot.add_argument("--output", required=True, type=Path)
    comparison = sub.add_parser("compare")
    comparison.add_argument("--purposes", required=True, type=Path)
    comparison.add_argument("--contacts", required=True, type=Path)
    scoring = sub.add_parser("score")
    scoring.add_argument("--model", required=True)
    scoring.add_argument("--adapter", required=True)
    scoring.add_argument("--questions", required=True, type=Path)
    scoring.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        print(json.dumps(compare(args.purposes, args.contacts)))
        return
    if args.mode == "freeze":
        freeze(args.output)
        return
    from home_target_score import load_engine, option_probabilities, score_option_rows

    engine = load_engine(args.model, args.adapter)
    engine.template.truncation_strategy = "raise"
    with args.output.open("x", encoding="utf-8") as sink:
        for spec in json.loads(args.questions.read_bytes()):
            state, question, options = spec["state"], spec["question"], spec["options"]
            for reverse in (False, True):
                order = list(reversed(options)) if reverse else list(options)
                responses, elapsed = score_option_rows(
                    engine, [(state, {"question": question, "options": [options[k] for k in order]})]
                )
                probabilities = option_probabilities(responses[0])
                if len(probabilities) != len(order) or not abs(sum(probabilities) - 1) < 1e-4:
                    raise ValueError("invalid purpose score")
                peak = max(probabilities)
                purpose = order[probabilities.index(peak)] if probabilities.count(peak) == 1 else "tie"
                row = {
                    "split": spec["split"],
                    "case_sha256": spec["case_sha256"],
                    "reverse": reverse,
                    "purpose": purpose,
                    "latency_ms": elapsed,
                }
                sink.write(json.dumps(row) + "\n")
                sink.flush()


if __name__ == "__main__":
    main()
