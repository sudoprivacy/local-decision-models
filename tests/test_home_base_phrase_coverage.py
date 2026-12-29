"""Wording reuse counts operate on synthetic data only."""

import json
from pathlib import Path

import pytest

from ldm import home_base as h

A = h.Room("屋1", (h.Device("台灯1", "lamp"), h.Device("台灯10", "lamp"), h.Device("门帘", "curtain")))
B = h.Room("书屋", (h.Device("壁灯", "lamp"), h.Device("灯带", "lamp"), h.Device("书屋帘", "curtain")))


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_phrase_coverage

    return home_base_phrase_coverage


def test_ordinal_and_type_but_not_catalog_order(m):
    before = m._shape(A, "屋1，开台灯10、保留台灯1，再看台灯10！")
    assert before == m._shape(B, "书屋开 壁灯保留灯带 再看壁灯")
    assert before != m._shape(B, "书屋开壁灯保留灯带再看灯带")
    assert before != m._shape(B, "书屋开书屋帘保留灯带再看书屋帘")
    assert before != m._shape(A, "屋10，开台灯10、保留台灯1，再看台灯10")
    assert m._shape(B, "拉开书屋帘") == m._shape(A, "拉开门帘")


def test_keep_unknown_words_and_numeric_values(m):
    assert m._shape(A, "台灯1调到８０％") == m._shape(B, "壁灯调到80%")
    assert m._shape(A, "台灯1调到80%") != m._shape(B, "壁灯调到8%")
    assert m._shape(A, "台灯101开") != m._shape(B, "壁灯开")
    assert m._shape(A, "开风扇") != m._shape(B, "开空调")
    with pytest.raises(ValueError):
        m._shape(B, "！？")


def test_all_repetitions_must_succeed_and_no_text_leaves_report(m):
    train = [(A, "开台灯1")]
    keep = h.Decision("stop")
    on = h.Decision("write", (("壁灯", "on"),))
    other = h.Decision("write", (("灯带", "on"),))
    report = m.compare(
        train, [(B, "开壁灯", on, on, on), (B, "开灯带", other, on, other), (B, "壁灯别动", keep, keep, on)]
    )
    assert report["seen"] == dict(
        requests=2,
        wordings=1,
        reference_all_correct=0,
        reference_correct=1,
        reference_write_errors=1,
        candidate_all_correct=1,
        candidate_correct=2,
        candidate_write_errors=0,
    )
    assert report["unseen"]["candidate_write_errors"] == 1
    assert "灯" not in json.dumps(report, ensure_ascii=False)
    for a, b in [([], []), (train, []), (train, [(A, "看台灯1", None, keep, on)])]:
        with pytest.raises(ValueError):
            m.compare(a, b)
