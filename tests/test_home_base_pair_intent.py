"""Offline comparisons only. Labels and features in these tests are synthetic."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
import torch


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_intent

    return home_base_pair_intent


@pytest.fixture
def data(lab):
    targets = [None, *map(list, sorted(lab.TARGETS))]
    keys = [lab.sha(lab.encoded([i])) for i in range(len(targets))]
    labels = [[i, key, op] for i, (key, op) in enumerate(zip(keys, targets, strict=True))]
    rows = torch.eye(len(keys)).unsqueeze(1).repeat(1, 4, 1)
    return rows, keys, labels, dict(parent="a" * 64, training=lab.sha(lab.encoded(labels)))


@pytest.mark.parametrize("view", ["paired", "individual"])
def test_reload_and_bind_the_five_heads(lab, data, tmp_path, view):
    import home_base_readout_pack as pack

    rows, keys, labels, cfg = data
    cfg["view"] = view
    models = lab.fit(rows, keys, labels, **cfg)
    assert set(models) == {"act", "first", "both", "left", "right"}
    stored = {}
    for key, model in models.items():
        path = tmp_path / (key + ".safetensors")
        blob = pack.serialize(model)
        path.write_bytes(blob)
        stored[key] = pack.restore(path, lab.sha(blob), lab.contract(field=key, **cfg))
    out = lab.evaluate(stored, rows, keys, **cfg)
    assert out == lab.evaluate(models, rows, keys, **cfg)
    assert [row.binding for row in out] == keys
    assert [p.targets for p in out] == [None, *sorted(lab.TARGETS)]
    for kw in (
        dict(parent="b" * 64),
        dict(training="c" * 64),
        dict(view="individual" if view == "paired" else "paired"),
    ):
        with pytest.raises(ValueError):
            lab.evaluate(stored, rows, keys, **{**cfg, **kw})
    with pytest.raises(ValueError):
        lab.evaluate(dict(stored, left=stored["right"]), rows, keys, **cfg)
    with pytest.raises(ValueError):
        lab.evaluate({"act": stored["act"]}, rows, keys, **cfg)


@pytest.mark.parametrize("left,right", tuple(product(("on", "off", "preserve"), repeat=2)))
def test_conditional_supervision(lab, left, right):
    if left == right == "preserve":
        with pytest.raises(ValueError):
            lab._answers([left, right])
        assert lab._answers(None) == {"act": False}
        return
    answers = lab._answers([left, right])
    assert ("left" in answers) == (left != "preserve")
    assert ("right" in answers) == (right != "preserve")
    assert ("first" in answers) != answers["both"]
    p = lab.Prediction(
        "1" * 64,
        **{key: (1.0 if answers[key] else -1.0) if key in answers else 0.0 for key in lab.VIEWS["paired"]},
    )
    assert p.targets == (left, right)
    assert replace(p, act=-1.0).targets is None
    for key in answers:
        assert replace(p, **{key: 0.0}).targets is None
        with pytest.raises(ValueError):
            replace(p, **{key: float("nan")})


@pytest.mark.parametrize(
    "change",
    ["duplicate", "reorder", "bad_digest", "fraction", "invalid", "unknown", "partial", "no_actions"],
)
def test_refuse_invalid_training_groups(lab, data, change):
    rows, keys, labels, cfg = data
    if change == "duplicate":
        labels[1][1] = keys[1] = keys[0]
    elif change == "reorder":
        labels.reverse()
    elif change == "bad_digest":
        keys[1] = labels[1][1] = "x" * 64
    elif change == "fraction":
        labels[0][0] = False
    elif change == "invalid":
        labels[0][2] = ["off", "read"]
    elif change == "unknown":
        labels[0][2] = [None, "on"]
    elif change == "partial":
        labels[0][2] = ["on"]
    else:
        for row in labels:
            row[2] = None
    cfg["training"] = lab.sha(lab.encoded(labels))
    with pytest.raises(ValueError):
        lab.fit(rows, keys, labels, view="paired", **cfg)


def test_reject_bad_binding_and_layout(lab, data):
    rows, keys, labels, cfg = data
    cfg["view"] = "paired"
    for matrix in (rows[:, :3], rows[:, :, :0], rows.int(), rows[1:], rows * float("inf")):
        with pytest.raises(ValueError):
            lab.fit(matrix, keys, labels, **cfg)
    with pytest.raises(ValueError):
        lab.fit(rows, keys[::-1], labels, **cfg)
    with pytest.raises(ValueError):
        lab.fit(rows, keys, labels, **dict(cfg, training="e" * 64))
