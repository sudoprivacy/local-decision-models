"""Diagnose whether family selection errors occur before or after resolving a group name."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from check_home_lamp_mixed_power import cases
from home_lamp_power_reference import power_question, reference_question
from home_room_lamp_sets import lamp_scopes


def evaluate(root):
    from home_decision_provider import Scorer, TiedDecision

    scorer = Scorer(SimpleNamespace(base_model=Path("/work/model"), adapter=Path("/fixture/adapter"),
                                    bundle=Path("/fixture/bundle"), row_id=json.loads((root / "row.json").read_bytes()),
                                    demo_database=":memory:", idle_seconds=0, last_token_readout=True))

    def choose(frame):
        state, question, options = frame
        try:
            return scorer.choose(state, {"question": question, "options": list(options.values())},
                                 list(options), require_full_input=True)[0]
        except TiedDecision:
            return "score_tie"

    design = root / "frozen-design.private.json"
    digest = hashlib.sha256(design.read_bytes()).hexdigest()
    aggregate = Counter()
    # When a second-stage reference is scored, explicitly supply the correct mode.
    # This diagnoses the stage independently, even if the first decision was wrong.
    output = root / "scope-stage-audit.private.jsonl"
    with output.open("x", encoding="utf8") as stream:
        for key, raw, rows, goal, scope, members in cases(json.loads(design.read_bytes())):
            mode = {"pair": "family", "not_a": "except", "a": "single", "all": "all"}.get(scope)
            if mode is None:
                continue
            names = [r["display_name"] for r in rows]
            by_label = {r["label"]: r["display_name"] for r in rows}
            powers = {r["display_name"]: r["state"]["power"] for r in rows}
            families = {group: parts for group, parts in lamp_scopes(names).items()
                        if group != "全部灯具" and group.startswith("全部")}
            targets = {by_label[member] for member in members}
            if mode == "family":
                reference = next(group for group, parts in families.items() if set(parts) == targets)
            elif mode == "except":
                reference, = set(names) - targets
            elif mode == "single":
                reference, = targets
            else:
                reference = None

            for variant in ("original", "named_families"):
                state, question, options = power_question(raw, powers)
                if variant == "named_families":
                    state = {**state, "现场已登记的灯具系列及成员": families}
                predicted = choose((state, question, options))
                named = None
                if mode != "all":
                    ref_state, ref_question, ref_options = reference_question(raw, mode, names)
                    if variant == "named_families" and mode == "family":
                        ref_options = {name: (f"{name}，包括" + "、".join(families[name]) if name else value)
                                       for name, value in ref_options.items()}
                    named = choose((ref_state, ref_question, ref_options))
                row = dict(key=key, design=digest, variant=variant, mode=mode, chosen=predicted, goal=goal,
                           correct_mode=isinstance(predicted, tuple) and predicted[0] == mode,
                           correct_direction=isinstance(predicted, tuple) and predicted[1] == goal,
                           correct_joint=predicted == (mode, goal),
                           correct_reference=mode == "all" or named == reference)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                for field in ("correct_mode", "correct_direction", "correct_joint", "correct_reference"):
                    aggregate[variant, mode, field] += int(row[field])
                aggregate[variant, mode, "count"] += 1
    for key, value in sorted(aggregate.items()):
        print(*key, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("/job"))
    evaluate(parser.parse_args().root)
