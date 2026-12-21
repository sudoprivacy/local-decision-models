import hashlib
from collections import Counter

import home_lamp_layer_review as review
import home_lamp_layer_training as training
import home_numbered_lamp_study as study
import numpy as np
import pytest


def test_numbered_split_is_disjoint_and_balanced():
    fitting, checking = study.numbered_sets()
    assert len(fitting) == len(checking) == 576
    assert study.order() == "358ba6a0cdeed3a2cc93977a9e88811151bc94c660574e51a60119ff29bcab61"
    for rows in (fitting, checking):
        counts = Counter((target, d) for target, d, _ in rows)
        assert counts["hold", "hold"] == len(rows) // 2
        for label in ["named", "room", "rest"]:
            assert counts[label, "on"] == counts[label, "off"] > 0
        assert not any(name in text for _, _, text in rows for name in ("灯带1", "灯带2", "筒灯", "射灯"))
    assert not any(f"{name}3" in text for name in study.TRAIN for _, _, text in fitting)
    assert any(f"{study.CHECK[0]}3" in text for _, _, text in checking)


def test_prevent_family_leakage(monkeypatch):
    monkeypatch.setattr(study, "CHECK", (" 镜 灯",))
    with pytest.raises(ValueError, match="overlap"):
        study.numbered_sets()


def test_prevent_duplicate_check_examples(monkeypatch):
    monkeypatch.setitem(study.CHECK_CASES, "named", ("{s}{}", " {s}{} "))
    with pytest.raises(ValueError, match="unique"):
        study.numbered_sets()


def test_validate_bytes_and_row_order(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "numbered_sets", lambda: ([1], [2]))
    p = tmp_path / "views.bin"
    data = np.arange(2 * 3 * 3 * 4096, dtype="<f4").reshape(2, 3, 3, 4096)
    data.tofile(p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    np.testing.assert_array_equal(study.read_numbered(p, digest, study.order()), data)
    with pytest.raises(ValueError, match="digest"):
        study.read_numbered(p, "0" * 64, study.order())
    with pytest.raises(ValueError, match="layout"):
        study.read_numbered(p, digest, "a" * 64)
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="layout"):
        study.read_numbered(p, digest, study.order())


def test_training_excludes_both_generations_of_check_rows(tmp_path, monkeypatch):
    rows = [[("named", "on", str(i))] for i in range(6)]
    monkeypatch.setattr(study, "partitions", lambda: rows[:4])
    monkeypatch.setattr(study, "numbered_sets", lambda: rows[4:])
    x = np.broadcast_to(np.arange(6)[:, None, None, None], (6, 3, 3, 4096)).astype(np.float32)

    def fit(features, labels):
        assert labels == [("named", "on")] * 3
        assert list(features[:, 0, 0, 0]) == [0, 1, 4]
        return "fitted"

    observed = []
    monkeypatch.setattr(study, "fit_named", fit)
    monkeypatch.setattr(training, "save_review", lambda p, model: "digest")
    monkeypatch.setattr(study, "load_named", lambda p, digest: "pinned")
    monkeypatch.setattr(review, "review_layers", lambda row, model: None)

    def vote(value, row, model, *, strict):
        assert value is None and strict
        observed.append((int(row[0, 0, 0]), model))
        return "named/on" if model == "pinned" else None

    monkeypatch.setattr(study, "supplement", vote)
    report = study.evaluate(x[:4], x[4:], "base", "old", tmp_path / "model.npz")
    assert report["train"] == 3
    assert observed == [(i, model) for i in (2, 3, 5) for model in ("old", "pinned")]
    assert report["numbered_numbered"]["augmented"]["correct"] == 1
    assert report["numbered_short"]["augmented"]["correct"] == 0
    x[5, 0, 1, 3] = np.nan
    with pytest.raises(ValueError, match="features"):
        study.evaluate(x[:4], x[4:], "base", "old", tmp_path / "bad.npz")
