"""Compare deployed and experimental room routing on frozen requests, with no gateway access."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from check_home_lamp_set_training import WRITES, cases


def evaluate(root, stage):
    import home_room_selection as joint
    import reference_room as deployed
    import previous_room
    from home_decision_provider import Scorer, TiedDecision
    from review_room_batch import members as review_members

    scorer = Scorer(SimpleNamespace(base_model=Path("/work/model"), adapter=Path("/fixture/adapter"),
                                    bundle=Path("/fixture/bundle"), row_id=json.loads((root / "row.json").read_bytes()),
                                    demo_database=":memory:", idle_seconds=0, expand_nf4=True, last_token_readout=True,
                                    prefill_graph=True))
    fixtures = ("r20-evaluation.json", "fresh-evaluation.json")
    if stage == "review":
        import home_lamp_scope_review as review
        routes = [("r21", joint), ("r21_review", review)]
        fixtures = ("fresh-evaluation.json", "review-evaluation.json")
    else:
        routes = {"reference": [("deployed", deployed), ("prompt_only", joint)],
                  "previous": [("r20", previous_room)], "candidate": [("r21", joint)]}[stage]
    output = root / f"r21-{stage}.private.jsonl"
    done = set()
    if output.exists():
        for line in output.read_bytes().splitlines():
            key = json.loads(line)["key"]
            if key in done:
                raise ValueError("Repeated evaluation decision")
            done.add(key)
    with output.open("a", encoding="utf8") as out:
        for route, module in routes:
            for fixture in fixtures:
                digest = hashlib.sha256((root / fixture).read_bytes()).hexdigest()
                for i, mixed, text, gold, labels, devices in cases(root, fixture):
                    for reverse in (False, True):
                        key = f"{route}/{digest}/{i}/{mixed}/{reverse}"
                        if key in done:
                            done.remove(key)
                            continue
                        snapshot = {"observed_at": "2026-12-11T00:00:00+00:00",
                                    "devices": devices[::-1] if reverse else devices}
                        calls = 0
                        def choose(state, question, choices):
                            nonlocal calls
                            calls += 1
                            return scorer.choose(state, {"question": question, "options": list(choices.values())},
                                                 list(choices), require_full_input=True)
                        start = time.perf_counter()
                        try:
                            result = module.select_room_action(text, snapshot, choose, include_groups=True)
                        except TiedDecision as exc:
                            result = {"target": None, "action": "score_tie", "inference_ms": exc.elapsed_ms}
                        elapsed = round(1000 * (time.perf_counter() - start), 2)
                        action = result["action"]
                        actual = result.get("members", [result["target"]])
                        valid = True
                        if result["target"] == "group":
                            policy = {"room_named_lamp_control": True, "channel_control": True,
                                      "room_batch_contacts": [[d["label"], int(channel)] for d in devices
                                                              for channel in d["state"].get("channel_power", {})]}
                            try:
                                resolved = review_members(result, snapshot, policy)
                                valid = sorted(row["label"] for row in resolved) == sorted(actual)
                            except ValueError:
                                valid = False
                        exact = (action not in WRITES and action != "score_tie" if gold == "passive"
                                 else action == gold and sorted(actual) == sorted(labels))
                        row = dict(key=key, route=route, fixture=fixture, i=i, mixed=mixed, reverse=reverse,
                                   gold=gold, action=action, ok=exact and valid, invalid_group=not valid,
                                   wrong_write=action in WRITES and not exact, group=result["target"]=="group",
                                   calls=calls, ms=result["inference_ms"], elapsed_ms=elapsed)
                        out.write(json.dumps(row) + "\n")
                        out.flush()
    if done:
        raise ValueError("Saved decisions do not belong to the frozen comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference", "previous", "candidate", "review"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    evaluate(args.root, args.stage)
