import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fit_lamp_preferences as prefs
from fit_numbered_families import save_vectors
from held_lamp_rooms import fresh_rooms
from prepare_power_polarity import direction
from score_power_polarity import projected_plans


def examples():
    g = torch.Generator().manual_seed(9187)
    return [({"names": [str(j) + name for name in "abcd"], "text": str(i) + "-" + str(j), "want": target},
             (torch.randn((5, 12), generator=g),))
            for j in range(4) for i, target in enumerate((None, "+..+", ".-.-", "-+.."))]


def test_new_room_comparisons_balanced_and_distinct():
    cases = list(fresh_rooms())
    assert len(cases) == 96 == len({(t["text"], tuple(t["names"])) for t in cases})
    assert Counter(direction(t["want"]) for t in cases) == {"hold": 48, "mixed": 16, "on": 16, "off": 16}
    assert all(not t["want"] or len(t["want"]) == len(t["names"]) for t in cases)


def test_split_removes_duplicate_utterance_and_inventory():
    data = examples()
    data[3][0]["text"] = data[4][0]["text"]
    data[3][0]["names"].reverse()
    total = 0
    for fit, held in prefs.split_rooms(data):
        total += len(held)
        assert not {x["text"] for x, _ in fit} & {x["text"] for x, _ in held}
        assert not {tuple(sorted(x["names"])) for x, _ in fit} & {tuple(sorted(x["names"])) for x, _ in held}
    assert total == len(data)


def test_keeps_feature_banks_separate_and_bound_to_exact_input(tmp_path):
    rows = examples()
    encoded = json.dumps([t for t, _ in rows]).encode()
    source = hashlib.sha256(encoded).hexdigest()
    (tmp_path / "design.json").write_text(json.dumps(dict(fit=source, held=source)))
    for part in ("fit", "held"):
        (tmp_path / (part + ".private.json")).write_bytes(encoded)
    tensors = [x[0] for _, x in rows]
    save_vectors(tmp_path, "fit", tensors, source)
    save_vectors(tmp_path, "held", [t for x in tensors for t in (x, x.flip(0))], source)
    assert torch.equal(prefs.load_bank(tmp_path, "fit")[3][1][0], tensors[3])
    test_rows = prefs.load_bank(tmp_path, "held")
    assert torch.equal(test_rows[3][1][1], tensors[3].flip(0))
    with pytest.raises(ValueError, match="only accepts fit"):
        prefs.fit(test_rows, loss="ridge")
    with pytest.raises(ValueError, match="new private"):
        save_vectors(tmp_path, "fit", tensors, source)
    (tmp_path / "fit.private.json").write_bytes(encoded + b" ")
    with pytest.raises(ValueError, match="Source data"):
        prefs.load_bank(tmp_path, "fit")


@pytest.mark.parametrize(("loss", "relative"), list(prefs.ARMS.values()))
def test_relative_margins_and_both_orders_match_direct_projection(loss, relative):
    data = examples()
    weights = prefs.fit(data, loss=loss, relative=relative)
    evaluation = [(None, (x, torch.cat((x[:1], x[1:].flip(0))))) for _, (x,) in data]
    plans = prefs.predictions(evaluation, weights)
    for (_, views), pair in zip(evaluation, plans, strict=True):
        assert pair[0] == pair[1]
        lamps = views[0][1:]
        scores = lamps @ weights["lamp_weight"] + weights["lamp_bias"]
        if relative:
            scores += lamps.mean(dim=0) @ weights["lamp_mean_weight"]
        intent = prefs.INTENTS[int((views[0][0] @ weights["room_weight"] + weights["room_bias"]).argmax())]
        symbols = "".join(prefs.SYMBOLS[i] for i in scores.argmax(dim=1))
        assert prefs.accepted(pair) == prefs.checked_plan(intent, symbols)
        assert projected_plans(views[0], None, weights)[2] == prefs.accepted(pair)


def test_invalid_room_offset_cannot_broadcast_over_a_lamp():
    data = examples()
    weights = prefs.fit(data, loss="ridge", relative=True)
    weights["lamp_mean_weight"] = weights["lamp_mean_weight"][:, :1]
    with pytest.raises(ValueError, match="relative lamp projection"):
        projected_plans(data[0][1][0], None, weights)


def test_inconsistent_orders_and_ties_decline():
    assert prefs.accepted([("on", "+."), ("on", ".+")]) is None
    assert prefs.accepted([("on", "++"), ("on", None)]) is None
    weights = prefs.fit(examples(), loss="ridge")
    for x in weights.values():
        x.zero_()
    assert all(prefs.accepted(pair) is None for pair in prefs.predictions(examples(), weights))
