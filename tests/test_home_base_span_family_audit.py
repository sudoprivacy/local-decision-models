"""Only local, synthetic span fixtures."""

import json

import pytest
from test_home_base_span_groups import sample as group_fixture

sample = group_fixture


def _models(sample, monkeypatch, mutate):
    train, _, groups, _ = sample
    import home_base_span_family_audit as audit

    sp = train.spans
    nets = [sp.Tagger(tuple(sorted("丙甲"))).eval() for _ in range(2)]
    expected = {
        row: tuple((a, b) for a, b, label in marks if label == sp.EXTRA) for g in groups for row, marks in g
    }
    changed = expected.copy()
    mutate(changed, groups)
    for net, d in zip(nets, (expected, changed), strict=True):
        monkeypatch.setattr(net, "predict", lambda rows, answers=d: [answers[row] for row in rows])
    return audit, nets, groups


@pytest.mark.parametrize("idx", [0, 1, 2, 3])
def test_all_four_members_must_match(sample, monkeypatch, idx):
    def change(out, groups):
        row, marks = groups[1][idx]
        out[row] = () if out[row] else (marks[0][:2],)

    audit, nets, groups = _models(sample, monkeypatch, change)
    stats = audit.audit(iter(groups), *nets)
    c = stats["total"]
    assert c["groups"] == 2 and c["rows"] == 6
    assert c["before_complete"] == c["before_exact_groups"] == 2
    assert c["after_complete"] == c["after_exact_groups"] == 1
    assert c["lost_groups"] == 1
    assert stats["by_size"]["4"]["lost_groups"] == 1
    assert stats["by_size"]["2"]["lost_groups"] == 0
    assert c["new_false_alarm"] + c["new_missed_alarm"] == 1
    assert "循环扇" not in json.dumps(stats, ensure_ascii=False)


def test_unrelated_alarm_and_partial_detection(sample, monkeypatch):
    def change(out, groups):
        both = groups[1][0][0]
        out[both] = out[both][:1]
        out[groups[0][0][0]] = ((0, 1),)

    audit, nets, groups = _models(sample, monkeypatch, change)
    c = audit.audit(groups, *nets)["total"]
    assert c["after_complete"] == 2 and c["after_exact_groups"] == 0
    assert c["lost_targets"] == 2 and c["after_wrong_location"] == 1
    assert c["after_missed_alarm"] == 0


def test_added_and_cancelled_mixed_sizes(sample, monkeypatch):
    from ldm import home_base as h

    sp = sample[0].spans
    room = h.Room("屋", (h.Device("小灯", "lamp"),))
    extra = [(sp.encode(room, "关闭小灯"), []), (sp.encode(room, "关闭小灯，风也要关"), [(5, 6, sp.EXTRA)])]
    sample[2].append(extra)
    audit, nets, groups = _models(sample, monkeypatch, lambda *_: None)
    monkeypatch.setattr(sp, "MAX_BATCH", 3)
    stats = audit.audit(groups, *nets)
    assert stats["total"]["after_complete"] == 3
    assert stats["total"]["before_single_char_found"] == stats["total"]["single_char"] == 1
    assert stats["by_size"]["2"]["rows"] == stats["by_size"]["4"]["rows"] == 4


def test_incomplete_and_duplicate_groups_fail_before_scoring(sample, monkeypatch):
    audit, nets, groups = _models(sample, monkeypatch, lambda *_: None)
    monkeypatch.setattr(nets[0], "predict", lambda _: pytest.fail("scored invalid suite"))
    with pytest.raises(ValueError, match="incomplete_span_family"):
        audit.audit([groups[1][:-1]], *nets)
    with pytest.raises(ValueError, match="repeated_span_contrast"):
        audit.audit(groups + groups, *nets)
    with pytest.raises(ValueError, match="invalid_family_count"):
        audit.audit([], *nets)


def test_truncated_predictions_rejected(sample, monkeypatch):
    audit, nets, groups = _models(sample, monkeypatch, lambda *_: None)
    monkeypatch.setattr(nets[1], "predict", lambda rows: [()] * (len(rows) - 1))
    with pytest.raises(ValueError, match="incomplete_span_predictions"):
        audit.audit(groups, *nets)
