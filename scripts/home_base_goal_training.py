"""Build an offline, paired training comparison for final-state descriptions.

Change only the per-lamp option descriptions already used by the final-state
replay. Preserve the generic held split for the original benchmark. No trial
answers or scores are inputs to this transformation.
"""

import json
from collections import Counter

import home_base_prepare as prep
import home_base_release_audit as audit
import home_base_turn as turn

from ldm import home_base as home

VERSION = "home.offline.lamp-option-training.v1"
FLAGS = dict(lamp_groups=True, turn_review=True, joint_supervision=True)


def _variants(room, text):
    refs = home._references(room, text)
    if len(refs) != 2 or any(device.kind != "lamp" for device in refs):
        return {}
    template = turn.questions(room, text)
    aligned = audit.final_state_questions(room, text)
    if len(template) != 4 or aligned[0] != template[0] or aligned[-1] != template[-1]:
        raise ValueError("unexpected_scope_or_review_change")
    changes = {}
    for original, candidate in zip(template[1:-1], aligned[1:-1], strict=True):
        codes = original["codes"]
        state = original["state"]
        x, y = original["question"], candidate["question"]
        before, after = x["options"], y["options"]
        if (
            state != candidate["state"]
            or codes != candidate["codes"]
            or x | {"options": after} != y
            or {c for c, a, b in zip(codes, before, after, strict=True) if a != b}
            != {"on", "off", "preserve"}
        ):
            raise ValueError("unexpected_lamp_option_change")
        changes[prep.encoded(state)] = (x, y)
    if len(changes) != 2:
        raise ValueError("expected_distinct_lamps")
    return changes


def prepare(data, seed):
    """Generate both arms with the same supervision, order, and grading artifacts."""
    files, manifest = prep.prepare(data, seed, **FLAGS)
    catalog = prep.catalog(data["rooms"])
    targets = {}
    for r in data["train"]:
        if r["labels"][0] not in ("stop", "mentor"):
            targets.update(_variants(catalog[r["room"]], r["text"]))
    if not targets:
        raise ValueError("no_paired_lamp_training_rows")
    pending = targets.copy()
    rows = []
    changed = Counter()
    for line in files["train.jsonl"].splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        key = prep.encoded(state)
        if key in targets:
            if key not in pending:
                raise ValueError("duplicate_lamp_training_row")
            original, aligned = pending.pop(key)
            (question,) = row["questions"]
            label = {"gold": question["gold"]}
            if question != original | label:
                raise ValueError("unexpected_training_prompt")
            row["questions"] = [aligned | label]
            changed[state["房间"]] += 1
            line = prep.encoded(row)
        rows.append(line)
    if pending:
        raise ValueError("missing_lamp_training_row")
    train = b"".join(line + b"\n" for line in rows)
    design = dict(
        manifest,
        files=manifest["files"] | {"train.jsonl": prep.sha(train)},
        lamp_options=dict(
            version=VERSION,
            original_manifest=prep.sha(prep.encoded(manifest)),
            original_train=manifest["files"]["train.jsonl"],
            device_rows=sum(changed.values()),
            rooms=len(changed),
        ),
    )
    return (files, manifest), (files | {"train.jsonl": train}, design)
