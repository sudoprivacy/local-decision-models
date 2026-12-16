import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_lamp_order_contrasts import freeze, order_examples, training_item
from evaluate_paired_lamp_turns import paired_questions
from joint_lamp_decision import model_request


def test_orders_retain_identity_and_direction_pairs():
    train = list(order_examples(held=False))
    assert len(train) == 320
    assert len({x["text"] for x in train}) == 160
    for x, y in zip(train[::2], train[1::2], strict=True):
        assert x["text"] == y["text"]
        assert x["names"] == y["names"][::-1]
        assert x["scope"] == y["scope"]
        assert (x["want"] or "") == (y["want"] or "")[::-1]
        if x["want"]:
            assert dict(zip(x["names"], x["want"], strict=True)) == dict(zip(y["names"], y["want"], strict=True))
    for start in range(0, len(train), 80):
        for x, y in zip(train[start:start+40], train[start+40:start+80], strict=True):
            assert x["names"] == y["names"]
            assert x["scope"] == y["scope"]
            assert (x["want"] or "").translate(str.maketrans("+-", "-+")) == (y["want"] or "")


@pytest.mark.parametrize("held,expected", [(False, {0: 192, 1: 32, 2: 64, 3: 32}),
                                            (True, {0: 48, 1: 6, 2: 18, 3: 12})])
def test_training_supervises_every_head_and_preserves_the_inference_form(held, expected):
    rows = list(order_examples(held=held))
    assert Counter(x["scope"] for x in rows) == expected
    for x in rows:
        item = training_item(x)
        bits = x["want"] or "." * len(x["names"])
        assert [q["gold"] for q in item["questions"]] == [x["scope"], *(".+-".index(c) for c in bits)]
        assert model_request(item) == paired_questions(x["text"], x["names"])[0]
        assert json.loads(item["state"])["员工原话"] == x["text"]


def test_non_immediate_supervision_never_contains_an_active_target():
    row = next(order_examples(held=False))
    for scope in (1, 2, 3, 4):
        with pytest.raises(ValueError, match="partial plan"):
            training_item(dict(row, scope=scope))


def test_frozen_split_checks_original_words_and_names(tmp_path):
    row = next(order_examples(held=False))
    dest = tmp_path / "corpus"
    with pytest.raises(ValueError, match="text overlaps"):
        freeze(dest, [dict(row, text=row["text"] + "。")])
    with pytest.raises(ValueError, match="lamps overlap"):
        freeze(dest, [dict(row, text="未在训练中出现的请求")])
    assert not dest.exists()
    spec = freeze(dest)
    assert spec["steps"] == 80 and spec["held_count"] == 84
    for f, key in (("train.jsonl", "train"), ("held.private.json", "held")):
        assert hashlib.sha256((dest / f).read_bytes()).hexdigest() == spec[key]
    assert freeze(tmp_path / "second") == spec
    with pytest.raises(FileExistsError):
        freeze(dest)
