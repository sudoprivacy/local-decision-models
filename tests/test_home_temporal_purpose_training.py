import json
import random
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_temporal_purpose_training

    return home_temporal_purpose_training


def test_matched_commands_and_held_families_use_distinct_inputs(training):
    generated = list(training.commands())
    held = list(training.transfer())
    assert len(generated) == 192 and len(held) == 48
    assert len({s for _, s in generated + held}) == 240
    assert Counter(k for k, _ in generated) == {
        "operate": 48, "mixed": 48, "hold": 30, "help": 18, "text": 18, "read": 18, "rule": 12,
    }
    rng = random.Random(47)
    for label, text in generated:
        inputs, prompt, options = training.purpose_question(text, include_mixed=True)
        row = training.encode(label, text, rng)
        q, = row["questions"]
        assert json.loads(row["state"]) == inputs == {"员工原话": text}
        assert q["question"] == prompt and set(q["options"]) == set(options.values())
        assert q["options"][q["gold"]] == options[label]


def test_replay_never_consumes_holdout_or_duplicate_rows(tmp_path, training):
    rng = random.Random(28)
    raw = [f"holdout-{i}" for i in range(64)]
    exclude = next(training.transfer())[1]
    dup = next(training.commands())[1]
    inputs = raw + [raw[1], dup, exclude, "frozen"]
    (tmp_path / "parent-train.jsonl").write_text("".join(
        json.dumps(training.encode("help", text, rng)) + "\n" for text in inputs), encoding="utf8")
    (tmp_path / "held-texts.json").write_text('["frozen"]', encoding="utf8")
    training.prepare(tmp_path)
    texts = [json.loads(json.loads(line)["state"])["员工原话"] for line in
             (tmp_path / "data/train.jsonl").read_bytes().splitlines()]
    assert len(set(texts)) == len(texts) == 256
    assert not ({"frozen", exclude} & set(texts))
    assert set(raw) <= set(texts)
    assert json.loads((tmp_path / "design.json").read_bytes())["steps"] == 64


def test_overlapping_new_example_stops_preparation(tmp_path, training):
    (tmp_path / "held-texts.json").write_text(json.dumps([next(training.commands())[1]]), encoding="utf8")
    with pytest.raises(ValueError, match="overlap"):
        training.prepare(tmp_path)
    assert not (tmp_path / "data").exists()
