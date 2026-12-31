"""Contract checks for a second opinion limited to a named room, never an action."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h

ROOM = h.Room("厅2", (h.Device("壁灯", "lamp"), h.Device("前室灯", "lamp"), h.Device("开关", "panel", (1,))))
NAMES = ("厅2", "画室")
TEXT = "打开厅2的壁灯"


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_address_review as m

    with torch.random.fork_rng(devices=[]):
        plain = m.spans.encode(ROOM, TEXT)
        marked = m.rooms.encode(ROOM, TEXT)
        heads = [m.spans.Tagger(m.spans.vocabulary([row])).eval() for row in (plain, marked)]
    return m, *heads


@pytest.mark.parametrize("hits", [(), ((0, 1),), ((2, 5),), ((1, 3),), ((2, 3), (4, 5))])
def test_unrelated_signals_preserved_without_extra_call(tools, monkeypatch, hits):
    m, first, second = tools
    review = m.bind(first, second, ROOM, TEXT, NAMES)
    assert review is not first
    monkeypatch.setattr(first, "predict", lambda rows: [hits])
    monkeypatch.setattr(second, "predict", lambda _: pytest.fail("unexpected second review"))
    assert review.predict([m.spans.encode(ROOM, TEXT)]) == [hits]


@pytest.mark.parametrize("other", [(), ((2, 3),), ((4, 6),)])
def test_only_unanimous_clear_outside_room(tools, monkeypatch, other):
    m, first, second = tools
    hits = ((2, 4),)
    calls = []

    def report(rows):
        calls.append(rows)
        return [other]

    monkeypatch.setattr(first, "predict", lambda rows: [hits])
    monkeypatch.setattr(second, "predict", report)
    base = {"models": {"heads": {"omission": first}, "check_count": True}}
    opt = m.options(base, second, ROOM, TEXT, NAMES)
    assert opt["models"]["check_count"] is True
    assert base["models"]["heads"]["omission"] is first
    assert m.options(base, second, ROOM, "查壁灯", NAMES) is base
    review = opt["models"]["heads"]["omission"]
    assert review.predict([m.spans.encode(ROOM, TEXT)]) == [hits if other else ()]
    assert calls == [[m.rooms.encode(ROOM, TEXT)]]
    with pytest.raises(ValueError, match="unexpected_review_input"):
        review.predict([m.spans.encode(ROOM, TEXT + "和收音机")])


@pytest.mark.parametrize(
    "text",
    [
        "开壁灯",
        "厅2的开关",
        "厅2的前室灯和壁灯",
        "厅2再说厅2的壁灯",
        "厅23的壁灯",
        "画室和厅2的壁灯",
        "厅2的壁灯和壁灯",
    ],
)
def test_no_reinterpretation(tools, text):
    m, first, second = tools
    assert m.bind(first, second, ROOM, text, NAMES) is first


def test_address_must_be_unique_registered_and_distinct_from_devices(tools):
    m, first, second = tools
    assert m.bind(first, second, ROOM, TEXT, ()) is first
    assert m.bind(first, second, ROOM, TEXT, ("画室",)) is first
    for name in ("厅", "前室", "前室灯"):
        assert (
            m.bind(first, second, h.Room(name, ROOM.devices), "开前室灯" if len(name) > 1 else TEXT, (name,))
            is first
        )
    for a, b in [(first, first), (second, second), (second, first), (None, second)]:
        with pytest.raises(ValueError, match="expected_independent"):
            m.bind(a, b, ROOM, TEXT, NAMES)
    with pytest.raises(ValueError, match="expected_independent"):
        m.bind(first, second.train(), ROOM, TEXT, NAMES)


@pytest.mark.parametrize("bad", [None, [], ((3, 2),), ((2, False),), ((0, 90),)])
def test_bad_detector_outputs_cannot_clear_an_alert(tools, monkeypatch, bad):
    m, first, second = tools
    review = m.bind(first, second, ROOM, TEXT, NAMES)
    monkeypatch.setattr(first, "predict", lambda _: [((2, 3),)])
    monkeypatch.setattr(second, "predict", lambda _: [bad])
    with pytest.raises(ValueError, match="invalid_review_spans"):
        review.predict([m.spans.encode(ROOM, TEXT)])
