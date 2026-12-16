"""Balance and split contracts for the two-view lamp continuation."""
from collections import Counter
from hashlib import sha256
import json

import pytest

from prepare_lamp_balanced import bundle, orientations, turns
from lamp_reference_partitions import score_views


def test_training_pairs_never_label_mixed_work_as_power_preservation():
    for row in [*turns(True), *turns(False)]:
        forward, reverse = orientations(row)
        data = [json.loads(q["state"]) for q in (forward, reverse)]
        assert all(s["员工原话"] == row["text"] for s in data)
        assert [s["可直接开关的房间灯具"] for s in data] == [row["names"], row["names"][::-1]]
        assert forward["questions"] == reverse["questions"]
        assert forward["questions"][0]["gold"] == row["scope"]
        if row["scope"]:
            assert len(forward["questions"]) == 1
        else:
            votes = [[dict(probs=[float(i == q["gold"]) for i in range(len(q["options"]))])
                      for q in qlist["questions"]] for qlist in (forward, reverse)]
            assert score_views(row["text"], row["names"], votes)["stable"] == row["want"]


def test_sealed_heldout_and_disjointness_guards():
    payload = bundle()
    assert payload == bundle()
    design = json.loads(payload["design.json"])
    assert (design["examples"], design["steps"], design["held_count"]) == (320, 80, 120)
    assert design["train"] == sha256(payload["train.jsonl"]).hexdigest()
    assert design["held"] == sha256(payload["held.private.json"]).hexdigest()
    assert Counter(len(q["questions"]) == 1 for q in map(json.loads, payload["train.jsonl"].splitlines())) == {
        True: 128, False: 192}
    item = next(turns(False))
    with pytest.raises(ValueError, match="text"):
        bundle([dict(text=item["text"] + "？", names=[])])
    with pytest.raises(ValueError, match="names"):
        bundle([dict(text="一条额外的对照", names=item["names"])])
