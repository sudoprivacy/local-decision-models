"""Synthetic checks for the isolated room-aware omission experiment."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h

DEVICES = (h.Device("壁灯", "lamp"), h.Device("前厅灯", "lamp"), h.Device("柜", "panel", (1,)))
ROOM = h.Room("厅2", DEVICES)


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_spans

    return home_base_room_spans


def test_only_room_context_changes_with_room_identity(m):
    text = "不是厅2，是厅3，把壁灯关了"
    other = h.Room("厅3", DEVICES)
    old = m.spans.encode(ROOM, text)
    assert m.spans.encode(other, text) == old
    first, second = (m.encode(room, text) for room in (ROOM, other))
    assert first != second
    assert old.offsets == first.offsets == second.offsets
    assert first.symbols[:2] == ("不", "是")
    assert first.symbols[2:4] == second.symbols[6:8] == (m.MARKER,) * 2
    assert m.spans.labels(first, [(2, 4, m.spans.EXTRA)])[2:4] == (m.spans.EXTRA,) * 2
    assert m.spans.segments(first, [float(s == m.MARKER) for s in first.symbols]) == ((2, 4),)


def test_repetition_prefix_and_literal_metacharacters(m):
    text = "厅20、厅2、厅2，看一下壁灯"
    row = m.encode(ROOM, text)
    assert [i for i, s in enumerate(row.symbols) if s == m.MARKER] == [4, 5, 7, 8]
    assert m.encode(h.Room("A.区", DEVICES), "A区、AB区、A.区").symbols.count(m.MARKER) == 3
    assert m.encode(ROOM, "厅2３的灯") == m.spans.encode(ROOM, "厅2３的灯")


@pytest.mark.parametrize("name", ["前厅", "前厅灯", "厅灯", "灯区", "柜区", "区柜"])
def test_never_partly_mark_a_name_overlapping_a_device(m, name):
    room = h.Room(name, DEVICES)
    text = "打开前厅灯区柜区的壁灯"
    assert m.encode(room, text) == m.spans.encode(room, text)


def test_unprintable_marker_cannot_come_from_input(m):
    with pytest.raises(ValueError, match="invalid_text"):
        m.encode(ROOM, m.MARKER + "壁灯")
    with pytest.raises(ValueError, match="invalid_text"):
        h.Room(m.MARKER, DEVICES)


def test_replay_requires_matching_rows_and_context_vocabulary(m):
    text = "关掉厅2的壁灯"
    row = m.encode(ROOM, text)
    original = m.spans.encode(ROOM, text)
    with torch.random.fork_rng(devices=[]):
        old = m.spans.Tagger(m.spans.vocabulary([original])).eval()
        model = m.spans.Tagger(m.spans.vocabulary([row]))
    for invalid in (old, model, None):
        with pytest.raises(ValueError, match="expected_room_tagger"):
            m.bind(invalid, ROOM, text)
    model.eval()
    replay = m.bind(model, ROOM, text)
    assert replay.predict([original]) == model.predict([row])
    for rows in ([], [original, original], [row], [m.spans.encode(ROOM, "壁灯")]):
        with pytest.raises(ValueError, match="unexpected_replay_row"):
            replay.predict(rows)
