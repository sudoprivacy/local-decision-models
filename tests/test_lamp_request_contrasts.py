"""Check the training split, coverage and complete supervision of each member group."""
import json
from collections import Counter
from hashlib import sha256

import pytest

from lamp_reference_partitions import labeled, partitions
from prepare_lamp_request_contrasts import bundle, contrasts
from prepare_lamp_partitions import examples


def test_audited_bundle_is_deterministic():
    files = bundle()
    assert files == bundle()
    metadata = json.loads(files["design.json"])
    assert metadata["train"] == sha256(files["train.jsonl"]).hexdigest()
    assert metadata["held"] == sha256(files["held.private.json"]).hexdigest()
    assert metadata["examples"] == len(files["train.jsonl"].splitlines()) == 4 * metadata["steps"] == 320
    assert json.loads(files["held.private.json"]) == list(contrasts(held=True))
    assert metadata["held_count"] == 144
    assert len(list(contrasts(held=False))) == 256


@pytest.mark.parametrize("held", [False, True])
def test_balanced_polarity_and_complete_labels(held):
    kinds, power = Counter(), Counter()
    for r in contrasts(held=held):
        kinds[r["scope"]] += 1
        questions = labeled(**r)["questions"]
        assert questions[0]["gold"] == r["scope"]
        by_name = {}
        for part, q in zip(partitions(r["text"], r["names"]), questions[1:], strict=True):
            for name in part.names:
                assert name not in by_name
                by_name[name] = ".+-"[q["gold"]]
        recovered = "".join(by_name[n] for n in r["names"])
        assert recovered == (r["want"] or "." * len(r["names"]))
        power.update(recovered)
    assert set(kinds) == {0, 1, 2, 3}
    assert power["+"] == power["-"] > 0


def test_keeps_prior_training_out_of_evaluation():
    for sample in (next(examples(False)), next(contrasts(held=False))):
        with pytest.raises(ValueError, match="Overlapping text"):
            bundle([{**sample, "text": sample["text"] + "！"}])
        with pytest.raises(ValueError, match="Overlapping lamp names"):
            bundle([{**sample, "text": "独立对照样例"}])
