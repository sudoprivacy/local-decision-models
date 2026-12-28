"""Synthetic unit checks for the local sequence marker and its offline veto."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h

R = h.Room("样例间", (h.Device("灯1", "lamp"), h.Device("灯10", "lamp"), h.Device("西帘", "curtain")))


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_target_spans

    return home_base_target_spans


def test_offsets_preserve_all_occurrences_and_numbers(m):
    t = "灯10和灯1，灯10旁的风扇也开"
    row = m.encode(R, t)
    assert [t[a:b] for sym, (a, b) in zip(row.symbols, row.offsets, strict=True) if m._known(sym)] == [
        "灯10",
        "灯1",
        "灯10",
    ]
    assert "".join(t[a:b] for a, b in row.offsets) == t
    x = t.index("风扇")
    truth = m.labels(row, [(x, x + 2, m.EXTRA)])
    assert truth.count(m.EXTRA) == 2
    assert m.segments(row, [1.0 if tag == m.EXTRA else 0.0 for tag in truth]) == ((x, x + 2),)
    assert m.segments(row, [1.0 if m._known(s) else 0.5 for s in row.symbols]) == ()
    assert not any(m._known(sym) for sym in m.encode(R, "灯101").symbols)


def test_known_occurrences_split_predicted_ranges(m):
    row = m.encode(R, "门灯10风扇")
    assert m.segments(row, [0.6] * len(row.symbols)) == ((0, 1), (4, 6))
    assert m.labels(row, [(0, 1, m.CONTEXT), (4, 6, m.EXTRA)]) == (2, 0, 1, 1)
    for spans in [[(1, 2, m.EXTRA)], [(2, 5, m.CONTEXT)], [(0, 6, m.EXTRA)]]:
        with pytest.raises(ValueError, match="overlaps_registered_name"):
            m.labels(row, spans)


@pytest.mark.parametrize(
    "annotations",
    [
        None,
        [(1, 1, 1)],
        [(0, 9, 1)],
        [(True, 2, 1)],
        [(0, 1, False)],
        [(0, 1, 7)],
        [(1, 2, 1), (0, 1, 2)],
        [(0, 2, 1), (1, 3, 1)],
    ],
)
def test_reject_invalid_ranges(m, annotations):
    with pytest.raises(ValueError):
        m.labels(m.encode(R, "风扇开"), annotations)


def test_vocabulary_only_trained_on_supplied_characters(m):
    a = m.encode(R, "灯1调到７０%，开西帘")
    b = m.encode(R, "灯10调到40%，开西帘")
    assert a.symbols == b.symbols
    lookup = m.table(m.vocabulary([a]))
    assert set(lookup) == set("调到开")
    rows = [a, m.encode(R, "开盐泵")]
    ids, lengths = m.batch(rows, lookup)
    assert lengths.tolist() == [len(a.symbols), 3]
    assert ids[1, 1:3].tolist() == [m.UNKNOWN, m.UNKNOWN]
    assert torch.all(ids[1, 3:] == m.PAD)
    for invalid in [("关", "关"), ("!",), ("8",), ("abc",), ("关", None)]:
        with pytest.raises(ValueError):
            m.table(invalid)


def test_bounded_and_deterministic_inference(m):
    rows = [m.encode(R, t) for t in ("调亮灯10", "开灯1", "门打开了吗", "刚说的风扇别开，只打开灯1")]
    with torch.random.fork_rng(devices=[]):
        saved = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            model = m.Tagger(m.vocabulary(rows))
            with pytest.raises(ValueError, match="evaluation_mode_required"):
                model.predict(rows)
            model.eval()
            with torch.inference_mode():
                ids, lens = m.batch(rows, model.lookup)
                logits = model(ids, lens)
                for i, row in enumerate(rows):
                    torch.testing.assert_close(
                        logits[i, : len(row.symbols)], model(*m.batch([row], model.lookup))[0]
                    )
                assert model.predict(rows) == model.predict(rows[::-1])[::-1]
                model.project.weight.fill_(float("nan"))
            with pytest.raises(ValueError, match="nonfinite_scores"):
                model.predict(rows)
        finally:
            torch.set_num_threads(saved)


def test_training_contract_and_limits(m):
    import home_base_span_train as training

    rows = [
        (m.encode(R, "开灯1和小扇"), [(4, 6, m.EXTRA)]),
        (m.encode(R, "小扇旁的灯1"), [(0, 2, m.CONTEXT)]),
    ]
    assert len(training.prepare(rows)[0]) == 2
    with pytest.raises(ValueError, match="missing_span_class"):
        training.prepare(rows[:1])
    for bad in ([], [rows[0][0]] * (m.MAX_BATCH + 1)):
        with pytest.raises(ValueError):
            m.batch(bad, {})
    for limits in ({"steps": 0}, {"seconds": 301}, {"size": m.MAX_BATCH + 1}, {"seed": True}):
        with pytest.raises(ValueError):
            training.fit(rows, **({"steps": 1, "size": 1, "seconds": 1, "seed": 0} | limits))


def test_withholding_never_selects_an_action(m):
    before = h.Decision("write", (("灯1", "on"),), ("灯10",))
    assert m.reviewed(before, ((1, 3),)) == h.Decision("stop")
    assert m.reviewed(before, ()) is before
    for route in ("read", "inventory", "stop", "mentor"):
        initial = h.Decision(route)
        assert m.reviewed(initial, ((0, 1),)) is initial
    for scores in [[float("nan")], [False], [2], [], [-0.1]]:
        with pytest.raises(ValueError):
            m.segments(m.encode(R, "开"), scores)
