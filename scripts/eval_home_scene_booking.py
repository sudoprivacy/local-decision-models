"""Score frozen booking requests without a scheduler, gateway or model HTTP endpoint."""

import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from home_scene_booking import REVIEW, VERDICTS, booking_questions, calendar_choices, resolve_booking


def evaluate(scorer, data, output):
    from provider import TiedDecision

    now = datetime.fromisoformat(data["reference"])
    questions = []
    for example in data["cases"]:
        fields = booking_questions(example["text"], example.get("scenes", data["scenes"]), now)
        questions.append((example, fields))
    with output.open("x", encoding="utf8", buffering=1) as log:
        for example, fields in questions:
            scenes = example.get("scenes", data["scenes"])
            route = scorer.registered_scene(example["text"], {"revision": "synthetic", "scenes": scenes})
            outcomes = {}
            for flip in (False, True):
                specs = [
                    (state, q, dict(reversed(options.items())) if flip else options)
                    for state, q, options in fields.values()
                ]
                selected = {}
                total = 0
                for first in range(0, len(specs), 4):
                    batch = specs[first : first + 4]
                    # The provider's normal iterator stops on its first tied vote.
                    # Treat an undecidable group as incomplete rather than shifting its labels.
                    try:
                        votes, ms = scorer.option_votes(batch, "default")
                        total += ms
                        values = list(votes)
                    except TiedDecision:
                        values = [None] * len(batch)
                    selected.update(zip(list(fields)[first : first + len(batch)], values, strict=True))
                outcomes["reverse" if flip else "forward"] = {
                    "decision": resolve_booking(selected, scenes, now),
                    "votes": selected,
                    "ms": total,
                }
            log.write(
                json.dumps(
                    {"id": example["id"], "immediate_route": route["action"], **outcomes}, ensure_ascii=False
                )
                + "\n"
            )


def evaluate_calendar(scorer, data, output):
    from provider import TiedDecision

    def score(state, question, options, flip):
        menu = dict(reversed(options.items())) if flip else options
        votes, ms = scorer.option_votes([(state, question, menu)], "default")
        try:
            return next(votes), ms
        except TiedDecision:
            return None, ms

    now = datetime.fromisoformat(data["reference"])
    with output.open("x", encoding="utf8", buffering=1) as log:
        for example in data["cases"]:
            spec, proposals = calendar_choices(
                example["text"], example["scenes"], example["clock_matches"], now
            )
            row = {"id": example["id"], "candidate_count": len(proposals)}
            for key, flip in (("forward", False), ("reverse", True)):
                state, question, options = spec
                vote, elapsed = score(state, question, options, flip)
                decision = proposals[vote] if vote in proposals else {"action": vote or "clarify"}
                verdict = None
                if vote in proposals:
                    verify = {**state, "待核对的完整预约": options[vote]}
                    verdict, cost = score(verify, REVIEW, VERDICTS, flip)
                    elapsed += cost
                row[key] = {"decision": decision, "verified": verdict, "ms": elapsed}
            log.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--cases-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calendar", action="store_true")
    args = parser.parse_args()
    raw = args.cases.read_bytes()
    if sha256(raw).hexdigest() != args.cases_sha256:
        raise ValueError("frozen cases digest differs")

    from provider import Scorer

    config = SimpleNamespace(
        base_model=Path("/work/model"),
        adapter=Path("/fixture/adapter"),
        bundle=Path("/fixture/bundle"),
        row_id="original-null-0-0-0",
        demo_database=args.output.parent / "synthetic.sqlite",
        purpose_adapter=Path("/fixture/curtain-intent"),
        member_adapter=Path("/fixture/lamp-members"),
        scene_intent_adapter=Path("/fixture/scene-intent"),
        prefill_graph=True,
        expand_nf4=True,
        choice_readout=True,
        last_token_readout=True,
    )
    data = json.loads(raw)
    scorer = Scorer(config)
    if args.calendar:
        evaluate_calendar(scorer, data, args.output)
        evaluate(
            scorer,
            {**data, "cases": [row for row in data["cases"] if row["part"] == "fresh"]},
            args.output.with_name("fresh-fields.jsonl"),
        )
    else:
        evaluate(scorer, data, args.output)


if __name__ == "__main__":
    main()
