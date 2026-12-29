from pathlib import Path

import pytest

from ldm import home_base as h

ROOM = h.Room(
    "展室",
    (
        h.Device("灯2", "lamp"),
        h.Device("灯20", "lamp"),
        h.Device("流苏帘", "curtain"),
        h.Device("散场", "scene"),
    ),
)


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_request_scope

    return home_base_request_scope


class Fixed:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, rows):
        self.calls.append(rows)
        return [self.scores]


def test_names_by_first_mention_and_registered_room(m):
    raw = "在展室关灯20，灯2不动，灯20亮度改为45%"
    row = m.encode(ROOM, raw)
    seq = row.sequence
    assert row == m.encode(h.Room(ROOM.name, ROOM.devices[::-1]), raw)
    assert seq.symbols.count(5) == 2 and seq.symbols.count(6) == 1
    assert seq.symbols[row.first] == 5 and seq.symbols[row.second] == 6
    assert seq.symbols.count(m.rooms.MARKER) == 2
    assert seq.symbols[-3:-1] == ("四", "五")
    assert "".join(raw[lo:hi] for lo, hi in seq.offsets) == raw


def test_same_surface_request_and_rewrite_remain_distinct(m):
    raw = "请闭合流苏帘"
    row = m.encode(ROOM, raw)
    assert row.first == row.second
    assert row != m.encode(ROOM, raw + "，改成陈述句")
    assert row != m.encode(ROOM, raw + "，调整灯2")
    with pytest.raises(ValueError, match="expected_named_scope"):
        m.encode(ROOM, "这里亮一点")


@pytest.mark.parametrize("verb", ["stop", "mentor", "inventory", "read"])
def test_no_model_call_or_promotion(m, verb):
    proposal = h.Decision(verb)
    assert m.reviewed(ROOM, "打开灯2和灯20", proposal, None) is proposal


def test_mask_applies_only_to_named_plans(m):
    p = h.Decision("write", (("灯2", "off"), ("灯20", "off")))
    for raw in ("所有灯都关掉", "关掉灯2和其余的灯", "关灯2和灯20，收起流苏帘"):
        assert m.reviewed(ROOM, raw, p, None) is p
    assert m.named_scope(ROOM, "关闭灯20和灯2", p) == 3
    assert m.named_scope(ROOM, "执行散场", h.Decision("write", (("散场", "run"),))) == 1


def test_review_only_removes_proposal_and_never_changes_target(m):
    text = "灯20别动，关掉灯2"
    original = h.Decision("write", (("灯2", "off"),), ("灯20",))
    assert m.named_scope(ROOM, text, original) == 2
    for mask in range(4):
        head = Fixed(tuple(float(i == mask) for i in range(4)))
        actual = m.reviewed(ROOM, text, original, head)
        assert actual == (original if mask == 2 else h.Decision("stop"))
        assert head.calls == [[m.encode(ROOM, text)]]
    assert m.reviewed(ROOM, text, original, Fixed((0.9, 0.1, 0.0, 0.0))) is original
    with pytest.raises(ValueError, match="invalid_role_scores"):
        m.reviewed(ROOM, text, original, Fixed((float("nan"), 0, 0, 0)))


@pytest.mark.parametrize(
    "steps,keep",
    [
        ((), ()),
        ((("灯2", "on"), ("灯2", "off")), ()),
        ((("灯2", "off"),), ("灯2",)),
        ((("灯2", "off"),), ("灯20", "灯20")),
    ],
)
def test_duplicate_and_contradictory_assignments(m, steps, keep):
    with pytest.raises(ValueError, match="invalid_"):
        m.named_scope(ROOM, "关灯2，灯20别动", h.Decision("write", steps, keep))
