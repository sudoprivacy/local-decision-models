import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_contact_immediacy import OPTIONS, QUESTION
from home_contact_paired_training import generate, heldout, room_cases, training_pairs


def test_frozen_pairs_have_balanced_choices_and_exclude_all_reserved_phrases():
    held = heldout()
    reserved = {r["text"] for r in held} | {next(training_pairs([]))[0]}
    assert len(held) == len({r["text"] for r in held}) == 96
    pairs = list(training_pairs(reserved))
    assert len(pairs) == 80
    truth = {text: i < 2 for p in pairs for i, text in enumerate(p)}
    assert len(truth) == 320 and reserved.isdisjoint(truth)
    rows = generate(reserved)
    assert rows == generate(reserved)
    counts = Counter()
    for row in rows:
        raw = json.loads(row["state"])["员工原话"]
        (q,) = row["questions"]
        positive = truth.pop(raw)
        assert q["question"] == QUESTION and q["options"][q["gold"]] == OPTIONS[positive]
        counts[positive, q["gold"]] += 1
    assert not truth and set(counts.values()) == {80} and len(counts) == 4


def test_room_replay_preserves_frozen_speech_and_resolves_expected_registered_address():
    rows = room_cases()
    gold = {case["text"]: case["gold"] for case in heldout()}
    assert len(rows) == 128 and set(gold) == {row["text"] for row in rows}
    changes = 0
    for row in rows:
        plan = row["expected"]
        assert (plan is not None) == gold[row["text"]]
        if plan:
            (device,) = (d for d in row["snapshot"]["devices"] if d["label"] == plan["label"])
            assert device["state"]["channel_power"][str(plan["channel"])] is plan["before"]
            changes += int(plan["before"] != plan["goal"])
    assert changes == 32
