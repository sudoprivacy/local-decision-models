"""Handoff training, one-forward wiring and the non-promotion invariant."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def h(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_handoff_fit

    return home_base_handoff_fit


@pytest.fixture
def records():
    return [[f"{i:064x}", i // 2, i % 2] for i in range(4)]


@pytest.fixture
def single_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(count)


def _train(h, records):
    values = torch.tensor([[-3, 0], [3, 1], [-2, 1], [2, 0]], dtype=torch.float32)
    x = torch.stack([values, -values], dim=1)
    ctx = dict(parent="d" * 64, training=h.sha(h.encoded(records)))
    return x, [r[0] for r in records], ctx


def test_pairing_and_immutable_roles(h, records, single_thread):
    x, bindings, ctx = _train(h, records)
    heads = h.fit(x, records, bindings, **ctx)
    margins = h.margins(heads, x, **ctx)
    for (_, _, target), pair in zip(records, margins, strict=True):
        assert all((value > 0) == target for value in pair)
    with pytest.raises(ValueError, match="contract"):
        h.margins(dict(intent=heads["review"], review=heads["intent"]), x, **ctx)
    with pytest.raises(ValueError, match="contract"):
        h.margins(heads, x, **dict(ctx, parent="f" * 64))
    with pytest.raises(ValueError, match="incomplete"):
        h.margins(dict(review=heads["review"]), x, **ctx)


@pytest.mark.parametrize(
    "issue", ["same", "mutated", "missing", "permuted", "one_class", "duplicated", "nan"]
)
def test_bad_features_cannot_yield_a_model(h, records, single_thread, issue):
    if issue == "one_class":
        records[1][-1] = 0
    if issue == "duplicated":
        records[1][0] = records[0][0]
    if issue == "missing":
        records.pop()
    x, bindings, ctx = _train(h, records)
    if issue == "same":
        x[0] = x[1]
    if issue == "mutated":
        records[2][1] = 600
    if issue == "permuted":
        bindings.reverse()
    if issue == "nan":
        x[0, 1, 0] = float("nan")
    with pytest.raises(ValueError):
        h.fit(x, records, bindings, **ctx)


def _proposal(route):
    return dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=12,
        route=route,
        request_binding="0" * 64,
        steps=[dict(device="柜灯", operation="on")] if route == "write" else [],
        preserve=[],
    )


def test_checkpoint_pair_is_bound_to_one_release(h, records, single_thread, tmp_path):
    x, bindings, ctx = _train(h, records)
    heads = h.fit(x, records, bindings, **ctx)
    pins = {}
    for name, model in heads.items():
        data = h.pack.serialize(model)
        (tmp_path / (name + ".private.safetensors")).write_bytes(data)
        pins[name] = h.sha(data)
    key = h.release_key(**ctx, pins=pins)
    restored = h.restore(tmp_path, key, **ctx, pins=pins)
    assert h.margins(restored, x, **ctx) == h.margins(heads, x, **ctx)
    wrong = dict(intent=pins["review"], review=pins["intent"])
    with pytest.raises(ValueError, match="wrong_handoff_release"):
        h.restore(tmp_path, key, **ctx, pins=wrong)
    with pytest.raises(ValueError, match="invalid_handoff_files"):
        h.release_key(**ctx, pins=dict(pins, intent=pins["review"]))
    with pytest.raises(ValueError, match="wrong_handoff_release"):
        h.restore(tmp_path, key, **dict(ctx, training="7" * 64), pins=pins)
    # The live checkpoint is memory-mapped on Windows. Verify a separate bad release.
    stale = tmp_path / "stale"
    stale.mkdir()
    name = "intent.private.safetensors"
    (stale / name).write_bytes((tmp_path / name).read_bytes())
    (stale / "review.private.safetensors").write_bytes(b"stale")
    with pytest.raises(ValueError, match="wrong_readout_digest"):
        h.restore(stale, key, **ctx, pins=pins)


def test_exact_scope_of_veto(h):
    for route in ("stop", "mentor", "write", "inventory"):
        for contested in (False, True):
            for opinions in [(-1.0, 0.0), (1.0, -5.0), (-0.1, -0.9)]:
                plan = _proposal(route)
                assert h.withhold(plan, contested, opinions) == (
                    contested and route == "mentor" and max(opinions) < 0
                )
                assert plan == _proposal(route)
    for pair in ((float("nan"), -1.0), (-1.0,), (-1.0, True)):
        with pytest.raises(ValueError):
            h.withhold(_proposal("mentor"), True, pair)


class Head(torch.nn.Module):
    def forward(self, hidden, logits, metadata):
        return hidden

    def _readout_positions(self, idx, meta, n, device):
        return torch.arange(len(idx)), torch.zeros(len(idx), dtype=torch.long)


@pytest.mark.parametrize(
    ("first", "last", "route", "veto"),
    [
        ("stop", "defer", "mentor", True),
        ("stop", "defer", "stop", False),
        ("mentor", "defer", "mentor", False),
        ("stop", "hold", "stop", False),
        ("pair", "named_now", "write", False),
    ],
)
def test_reuses_existing_batch_and_drops_hook(h, first, last, route, veto):
    doc = dict(
        room="陈列室",
        snapshot=dict(
            devices=[
                dict(label="柜灯", product_type=3, state={}),
                dict(label="开关板", product_type=13, state=dict(channel_power={"1": None})),
            ]
        ),
    )
    text = "点亮柜灯，开关板背光也开。先别动"
    room = h.from_snapshot(doc["room"], doc["snapshot"])
    rows, actual = h.questions(room, text)
    head, traces, checked = Head(), [], []
    hidden = torch.arange(20, dtype=torch.float32).view(4, 1, 5)

    def score(batch):
        assert batch == actual
        traces.append(1)
        sizes = [len(r["codes"]) for r in rows]
        head(hidden, hidden, dict(record_index=list(range(4)), n_options=sizes))
        options = [[1.0] + [0.0] * (n - 1) for n in sizes]
        for i, name in ((0, first), (-1, last)):
            options[i] = [float(v == name) for v in rows[i]["codes"]]
        return options, 12

    def build(ask):
        def propose(source, record):
            ask(actual)
            return _proposal(route), 1, 0

        return propose

    def read(vector):
        checked.append(1)
        assert torch.equal(vector[0], hidden[[0, -1], 0, :])
        return (-0.5, -0.1)

    wrapped = h.wrap(build, score, head, read, release="b" * 64)
    result, n, scopes = wrapped(doc, dict(doc, text=text))
    assert (n, scopes) == (1, 0) and traces == [1] and len(checked) == int(veto)
    assert not head._forward_pre_hooks
    if veto:
        assert result["route"] == "stop" and result["abstained"] == "handoff_withheld"
        assert result["request_binding"] != "0" * 64
    else:
        assert result == _proposal(route)
