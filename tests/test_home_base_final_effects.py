"""Two-lamp shadow checks are independent of fixture state and authorization."""

from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def effects(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_final_effects

    return home_base_final_effects


def _room(a="甲灯", b="乙灯"):
    return h.Room("合成房", (h.Device(b, "lamp"), h.Device(a, "lamp")))


def _vote(size, k, top=1.0):
    return tuple(top if i == k else (1 - top) / (size - 1) for i in range(size))


def _ballot(e, label):
    return tuple(_vote(n, k) for n, k in zip((e.power.COUNT, e.EACH, e.EACH), e.labels(label), strict=True))


def test_order_excludes_catalog_positions_and_normalizes_repeated_mentions(effects):
    e = effects
    room = _room()
    text = "开甲灯，关乙灯，乙灯不动，只做第1项"
    a = e.encode(room, text)
    assert a == e.encode(h.Room(room.name, tuple(reversed(room.devices))), text)
    b = e.encode(_room("甲灯9", "亮光"), "开甲灯9，关亮光，亮光不动，只做第１项")
    assert a.sequence.symbols == b.sequence.symbols
    assert a.sequence.symbols != e.encode(room, text.replace("1", "2")).sequence.symbols
    assert a.first < a.second
    with pytest.raises(ValueError):
        e.encode(room, "打开甲灯")


def test_all_effects_and_independent_vetoes(effects):
    e = effects
    for code in range(e.power.COUNT):
        scores = _ballot(e, code)
        assert e.decide(scores) == code
        for i in range(3):
            x = list(scores)
            x[i] = _vote(len(x[i]), (x[i].index(1.0) + 1) % len(x[i]))
            assert e.decide(tuple(x)) == e.power.OTHER
            x[i] = _vote(len(scores[i]), scores[i].index(1.0), 0.9)
            assert e.decide(tuple(x)) == e.power.OTHER
    for bad in (True, -1, e.power.COUNT):
        with pytest.raises(ValueError):
            e.labels(bad)
    for bad in (
        (),
        scores[:2],
        (scores[0], scores[1], (1, 1, 0, 0)),
        (scores[0], (0, float("nan"), 1, 0), scores[2]),
    ):
        with pytest.raises(ValueError):
            e.decide(bad)


def test_joint_check_does_not_supply_missing_actions(effects):
    e = effects
    room = _room()
    t = "打开甲灯，乙灯不要碰"
    scores = _ballot(e, e.power.PAIRS.index(("on", "preserve")))
    assert e.agrees(room, t, h.Decision("write", (("甲灯", "on"),), ("乙灯",)), scores)
    for plan in (
        h.Decision("stop"),
        h.Decision("write", (("乙灯", "on"),), ("甲灯",)),
        h.Decision("write", (("甲灯", "off"),), ("乙灯",)),
        h.Decision("write", (("甲灯", "on"),)),
        h.Decision("write", (("甲灯", "on"), ("乙灯", "off"))),
        h.Decision("write", (("甲灯", "brightness:35"),), ("乙灯",)),
    ):
        assert not e.agrees(room, t, plan, scores)


def test_effects_limits(effects):
    e = effects
    if e.torch.get_num_threads() != 1:
        with pytest.raises(ValueError, match="single_cpu_thread_required"):
            e.fit([], seed=1, steps=1, size=1, seconds=1)
        return
    opts = dict(seed=8, steps=1, size=4, seconds=12)
    examples = [(e.encode(_room(), f"甲灯和乙灯的第{k}项"), k) for k in range(e.power.COUNT)]
    with pytest.raises(ValueError, match="incomplete"):
        e.fit(examples[1:], **opts)
    for key, value in [("size", True), ("steps", 1201), ("seconds", 301), ("size", 129), ("seed", -1)]:
        with pytest.raises(ValueError, match="limits"):
            e.fit(examples, **(opts | {key: value}))


def test_effects_scores(effects):
    e = effects
    examples = [(e.encode(_room(), f"甲灯和乙灯的第{k}项"), k) for k in range(e.power.COUNT)]
    model = e.EffectsHead(e.spans.vocabulary([x.sequence for x, _ in examples]))
    with pytest.raises(ValueError, match="evaluation"):
        model.predict([examples[0][0]])
    model.eval()
    with pytest.raises(ValueError, match="evaluation"):
        model.predict([])
    votes = model.predict([x for x, _ in examples])
    assert len(votes) == len(examples)
    assert all(e.decide(scores) in range(e.power.COUNT) for scores in votes)
