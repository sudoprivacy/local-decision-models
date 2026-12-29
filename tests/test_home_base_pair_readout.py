"""Synthetic features only. The comparison never reads a real request."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_readout as module

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield module
    finally:
        torch.set_num_threads(threads)


KEY = "a" * 64


def fixture():
    rows = torch.randn(30, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(738))
    labels = [0, 1, 1, 0, 0, 1] * 5
    return rows, labels


def test_paired_dual_agrees_with_independent_primal_and_symmetric_order(pair):
    rows, labels = fixture()
    original = rows.clone()
    model = pair.fit(rows, labels, contract=KEY)
    centered = rows - rows.mean(0)
    raw = centered / torch.linalg.vector_norm(centered, dim=1, keepdim=True)
    x = raw - raw.mean(0)
    delta = x[0::2] - x[1::2]
    y = 2 * torch.tensor(labels, dtype=torch.float64) - 1
    w = torch.linalg.solve(torch.eye(8) + x.T @ x + delta.T @ delta, x.T @ y + delta.T @ (y[0::2] - y[1::2]))
    torch.testing.assert_close(model.paired.weight, w)
    assert model.paired.intercept == pytest.approx(-float(raw.mean(0) @ w))
    swapped = torch.arange(len(rows)).view(-1, 2).flip(1).flatten()
    alt = pair.fit(rows[swapped], [labels[j] for j in swapped], contract=KEY)
    for name, head in model.models().items():
        assert head.margins(rows, KEY) == pytest.approx(alt.models()[name].margins(rows, KEY))
    assert torch.equal(rows, original)


def test_floors_fit_without_either_member_of_validation_pairs(pair, monkeypatch):
    rows, labels = fixture()
    truth = pair._both
    seen = []

    def trace(x, y, contract):
        seen.append([rows.tolist().index(r) for r in x.tolist()])
        return truth(x, y, contract)

    monkeypatch.setattr(pair, "_both", trace)
    result = pair.fit(rows, labels, contract=KEY)
    assert len(seen) == 6 and seen[-1] == list(range(30))
    floors = [0.0, 0.0]
    for k, train in enumerate(seen[:-1]):
        valid = [j for j in range(30) if j // 2 % 5 == k]
        assert train == [j for j in range(30) if j not in valid]
        positives = [j for j in valid if labels[j]]
        for i, model in enumerate(truth(rows[train], torch.tensor(labels)[train], KEY)):
            floors[i] = min(floors[i], *model.margins(rows[positives], KEY))
    assert floors == pytest.approx([result.ordinary_floor, result.paired_floor])
    assert floors[1] < 0
    assert result.models()["paired_calibrated"].margins(rows, KEY) == pytest.approx(
        [v - floors[1] for v in result.paired.margins(rows, KEY)]
    )


def test_reloaded_calibrated_model_can_only_veto(pair, tmp_path):
    from home_base_readout_pack import restore, serialize, sha

    from ldm.home_base import Decision

    x, y = fixture()
    fitted = pair.fit(x, y, contract=KEY)
    model = fitted.models()["paired_calibrated"]
    blob = serialize(model)
    path = tmp_path / "readout.safetensors"
    path.write_bytes(blob)
    loaded = restore(path, sha(blob), KEY)
    assert loaded.margins(x, KEY) == model.margins(x, KEY)
    with pytest.raises(ValueError, match="contract"):
        loaded.margins(x, "b" * 64)
    write = Decision("write", (("A", "on"),))
    assert pair.linear.reviewed(write, 0) == Decision("stop")
    assert pair.linear.reviewed(write, 1) == write
    for route in ("read", "mentor", "stop"):
        msg = Decision(route)
        for m in (-1, 1):
            assert pair.linear.reviewed(msg, m) == msg


@pytest.mark.parametrize(
    "labels", [[1, 0] * 4, [1, 1] * 5, [1, 0] * 5 + [1], [True, 0] * 5, [2, 0] * 5, [], [0, 1] * 385]
)
def test_refuse_invalid_pairs(pair, labels):
    with pytest.raises(ValueError):
        pair.fit(torch.randn(len(labels), 3), labels, contract=KEY)


def test_reject_nonfinite_rows_and_bad_contract(pair):
    x, y = fixture()
    with pytest.raises(ValueError):
        pair.fit(x, y, contract="")
    with pytest.raises(ValueError):
        pair.fit(x, y[:-1], contract=KEY)
    x[-1, 0] = float("nan")
    with pytest.raises(ValueError):
        pair.fit(x, y, contract=KEY)
