"""Matched controls for the omission and room reviewers, with no device path."""

from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Device, Room


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_carryover_audit

    return home_base_carryover_audit


def sample(m, name="吊扇"):
    room = Room("画室", (Device("蓝灯", "lamp"), Device("红灯", "lamp")))
    return m.Contrast(room, name, f"{name}也要开，开蓝灯", f"{name}算了，开蓝灯", f"{name}算了，开隔壁的蓝灯")


def rig(m):
    return m.spans.Tagger(()).eval(), tuple(m.spans.Tagger(()).eval() for _ in range(3))


def test_matched_changes_across_batches(m, monkeypatch):
    prior, candidate = rig(m), rig(m)

    def targets(model, rows):
        assert len(rows) in (48, 3)
        if model is prior[0]:
            return [(), ((0, 2),), ((0, 2),)] * (len(rows) // 3)
        return [((0, 2),), (), ()] * (len(rows) // 3)

    def locations(model, rows):
        if model in prior[1]:
            return [(0, 0)] * len(rows)
        return [(0, 0), (0, 0), (1, 1)] * (len(rows) // 3)

    monkeypatch.setattr(m.spans.Tagger, "predict", targets)
    monkeypatch.setattr(m.place, "predict", locations)
    cases = [sample(m, f"{ch}扇") for ch in "甲乙丙丁戊己庚辛壬癸一二三四五六七"]
    report = m.audit(iter(cases), prior, candidate)
    assert report["groups"] == 17
    assert report["reference"]["remote_blocked"] == 0
    assert report["reference"]["local_recognized"] == 17
    assert report["reference"]["local_accepted"] == 0
    assert report["candidate"]["complete_exact"] == 17
    assert report["false_to_true"]["complete"] == 17
    assert report["true_to_false"]["withdrawn_flagged"] == 17
    assert "扇" not in str(report)


def test_partial_mark_is_not_exact_and_wrong_room_is_separate(m, monkeypatch):
    pair = rig(m)
    monkeypatch.setattr(m.spans.Tagger, "predict", lambda *_: [((0, 1),), (), ()])
    monkeypatch.setattr(m.place, "predict", lambda *_: [(0, 0), (0, 0), (1, 1)])
    report = m.audit([sample(m)], pair, pair)
    assert report["reference"]["complete"] == 1
    assert report["reference"]["complete_exact"] == 0
    assert not any(report["false_to_true"].values())
    assert not any(report["true_to_false"].values())


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"unregistered": "蓝灯"}, "unregistered"),
        ({"unregistered": "画室"}, "unregistered"),
        ({"unregistered": " 吊扇"}, "unregistered"),
        ({"active": "打开蓝灯"}, "prior_device"),
        ({"active": "吊扇开，吊扇关，开蓝灯"}, "prior_device"),
        ({"active": "先打开蓝灯再开吊扇"}, "prior_device"),
        ({"active": "吊扇也开，开红灯和蓝灯"}, "registered_lamp"),
        ({"withdrawn": "吊扇不要开，打开红灯"}, "changed_lamp"),
        ({"elsewhere": "吊扇算了。开蓝灯！"}, "duplicate"),
    ],
)
def test_reject_unmatched_contrasts(m, changes, error):
    pair = rig(m)
    with pytest.raises(ValueError, match=error):
        m.audit([replace(sample(m), **changes)], pair, pair)


def test_no_inflation_by_repeating_a_group_or_omitting_all_groups(m):
    pair = rig(m)
    with pytest.raises(ValueError, match="duplicate"):
        m.audit([sample(m)] * 2, pair, pair)
    with pytest.raises(ValueError, match="empty"):
        m.audit([], pair, pair)


def test_frozen_models_and_no_aliasing(m):
    prior = rig(m)
    tagger, panel = rig(m)
    with pytest.raises(ValueError, match="omission"):
        m.audit([sample(m)], prior, (tagger.train(), panel))
    with pytest.raises(ValueError, match="omission"):
        m.audit([sample(m)], prior, (panel[0], panel))
    with pytest.raises(ValueError, match="duplicate_place"):
        m.audit([sample(m)], prior, (tagger.eval(), (panel[0],) * 3))


def test_reject_incomplete_batch(m, monkeypatch):
    pair = rig(m)
    monkeypatch.setattr(m.spans.Tagger, "predict", lambda *_: [(), ()])
    with pytest.raises(ValueError, match="shorter|longer"):
        m.audit([sample(m)], pair, pair)
