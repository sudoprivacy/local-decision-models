"""The paired handoff trainer never fits a holdout or resizes its inference contract."""

import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_handoff_training as trainer

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield trainer
    finally:
        torch.set_num_threads(before)


@pytest.fixture
def sample(training, tmp_path):
    parent = "f" * 64
    labels = [(f"{i:064x}", f"test {i}?", i // 2, "mentor" if i % 2 else "stop") for i in range(4)]
    holdout = [("d" * 64, "independent"), ("e" * 64, "independent")]
    values = torch.tensor([[-3, 0], [3, 1], [-2, 1], [2, 0]], dtype=torch.float32)
    features = [(row[0], torch.stack([v, -v]).repeat(1, 2048)) for row, v in zip(labels, values, strict=True)]
    return dict(
        parent=parent,
        labels=labels,
        holdout=holdout,
        split=training.freeze(parent, labels, holdout),
        features=features,
        output=tmp_path / "heads",
    )


def test_checkpoint_usable_without_training_text(training, sample):
    spec = training.train(**sample)
    output = sample["output"]
    assert json.loads((output / "checkpoint.private.json").read_bytes()) == spec
    evidence = json.loads((output / "training.private.json").read_bytes())
    assert evidence["rows"] == 4 and evidence["split"] == sample["split"]
    assert len(evidence["features"]) == 64
    assert all(b"independent" not in path.read_bytes() for path in output.iterdir())
    heads = training.release._heads(output, **spec)
    scores = training.fit.margins(
        heads,
        torch.stack([v for _, v in sample["features"]]),
        parent=spec["parent"],
        training=spec["training"],
    )
    assert [[score > 0 for score in pair] for pair in scores] == [[False] * 2, [True] * 2] * 2
    with pytest.raises(ValueError, match="new_handoff_directory"):
        training.train(**sample)


@pytest.mark.parametrize(
    "case",
    [
        "holdout_hash",
        "normalized_text",
        "stale_parent",
        "duplicate",
        "route",
        "pair",
        "swapped",
        "width",
        "nonfinite",
        "missing",
        "stale_holdout",
        "stale_text",
        "dtype",
        "label_order",
    ],
)
def test_reject_before_publication(training, sample, case):
    labels, features = sample["labels"], sample["features"]
    key, text, pair, route = labels[0]
    if case == "holdout_hash":
        sample["holdout"].append((key, "other"))
    if case == "normalized_text":
        sample["holdout"].append(("c" * 64, "ＴＥＳＴ０！"))
    if case in {"holdout_hash", "normalized_text"}:
        with pytest.raises(ValueError, match="overlap"):
            training.freeze(sample["parent"], labels, sample["holdout"])
    if case == "stale_parent":
        sample["parent"] = "1" * 64
    if case == "duplicate":
        labels[0] = labels[2]
    if case == "route":
        labels[0] = (key, text, pair, "write")
    if case == "pair":
        labels[0] = (key, text, 7, route)
    if case == "swapped":
        features.reverse()
    if case == "width":
        features[0] = (key, features[0][1][:, :-1])
    if case == "nonfinite":
        features[0][1][0, 0] = float("nan")
    if case == "missing":
        features.pop()
    if case == "stale_holdout":
        sample["holdout"].pop()
    if case == "stale_text":
        labels[0] = (key, "different", pair, route)
    if case == "dtype":
        features[0] = (key, features[0][1].double())
    if case == "label_order":
        labels.reverse()
        features.reverse()
    with pytest.raises(ValueError):
        training.train(**sample)
    assert not sample["output"].exists()


def test_interrupted_write_leaves_no_release_marker(training, sample, monkeypatch):
    def reject(*args, **kwargs):
        raise ValueError("failed_readback")

    monkeypatch.setattr(training.release, "_heads", reject)
    with pytest.raises(ValueError, match="failed_readback"):
        training.train(**sample)
    assert sample["output"].exists()
    assert not (sample["output"] / "checkpoint.private.json").exists()
