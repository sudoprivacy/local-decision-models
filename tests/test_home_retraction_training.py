import json
import random
from collections import Counter

import pytest

from home_retraction_training import encode, examples, prepare, unseen
from home_room_request_purpose import purpose_question


def test_distinct_goals_and_fresh_names():
    tr, val = list(examples()), list(unseen())
    assert len({txt for _, txt in tr + val}) == len(tr) + len(val) == 272
    assert Counter(k for k, _ in tr) == {
        "operate": 80, "hold": 64, "help": 16, "text": 16, "rule": 16,
    }
    for k, txt in tr + val:
        row = encode(k, txt, random.Random(89))
        state, question, options = purpose_question(txt)
        assert json.loads(row["state"]) == state
        q, = row["questions"]
        assert q["question"] == question and len(q["options"]) == 8
        assert q["options"][q["gold"]] == options[k]


def test_held_texts_excluded_even_from_rehearsal(tmp_path):
    rng = random.Random(0)
    old = [f"历史合成示例{i}" for i in range(65)]
    rows = [encode("hold", text, rng) for text in old + [next(unseen())[1], next(examples())[1]]]
    (tmp_path / "held-texts.json").write_text(json.dumps(old[:1]))
    (tmp_path / "parent-train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    prepare(tmp_path)
    texts = [json.loads(json.loads(line)["state"])["员工原话"]
             for line in (tmp_path / "data/train.jsonl").read_bytes().splitlines()]
    assert len(texts) == len(set(texts)) == 256
    assert not (set(texts) & ({old[0]} | {x[1] for x in unseen()}))
    assert json.loads((tmp_path / "design.json").read_bytes())["steps"] == 64


def test_overlap_aborts_before_creating_output(tmp_path):
    (tmp_path / "held-texts.json").write_text(json.dumps([next(examples())[1]]))
    with pytest.raises(ValueError, match="overlapping"):
        prepare(tmp_path)
    assert not (tmp_path / "data").exists()
