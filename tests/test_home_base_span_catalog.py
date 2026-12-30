"""Catalog contrasts are synthetic. No device or private record access."""

import json
from pathlib import Path

import pytest

from ldm import home_base as home


@pytest.fixture
def case(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_family_audit as audit

    names = ("壁灯", "台灯")
    room = home.Room("屋", tuple(home.Device(n, "lamp") for n in ("吊灯", *reversed(names))))
    return audit, (room, "🔆请开壁灯，台灯保持原样", names)


def test_catalog_offsets_are_codepoints_in_mention_order(case):
    audit, (room, text, names) = case
    full, first, second = audit.catalog_triplet(room, text, names)
    assert full == (audit.spans.encode(room, text), ())
    assert first[1] == ((3, 5, audit.spans.EXTRA),)
    assert second[1] == ((6, 8, audit.spans.EXTRA),)
    for (row, marks), name in zip((first, second), names, strict=True):
        a, b, _ = marks[0]
        assert text[a:b] == name
        assert sum(audit.spans._known(c) for c in row.symbols) == 1
        assert audit.spans.labels(row, marks).count(audit.spans.EXTRA) == 2
    assert [d.name for d in room.devices] == ["吊灯", "台灯", "壁灯"]


@pytest.mark.parametrize(
    "text,names",
    [
        ("打开壁灯", ("壁灯",)),
        ("关掉壁灯再打开壁灯", ("壁灯", "壁灯")),
        ("壁灯台灯吊灯", ("壁灯", "台灯")),
        ("台灯关，壁灯开", ("壁灯", "台灯")),
        ("壁灯开，台灯保持", ("壁灯",)),
        ("壁灯开，台灯关", None),
    ],
)
def test_only_reviewed_distinct_once_named_lamps(case, text, names):
    audit, (room, _, _) = case
    with pytest.raises(ValueError, match="expected_two_reviewed"):
        audit.catalog_triplet(room, text, names)


def test_non_lamp_and_rebinding_rejected(case):
    audit, (room, text, names) = case
    mixed = home.Room("屋", (home.Device("壁灯", "sensor"), home.Device("台灯", "lamp")))
    with pytest.raises(ValueError, match="expected_two_reviewed"):
        audit.catalog_triplet(mixed, text, names)
    ambiguous = home.Room("屋", (*room.devices, home.Device("灯", "lamp")))
    with pytest.raises(ValueError, match="changed_binding"):
        audit.catalog_triplet(ambiguous, text, names)
    with pytest.raises(ValueError, match="invalid_room"):
        audit.catalog_triplet(None, text, names)


def test_catalog_scoring_separates_detection_from_location(case, monkeypatch):
    audit, request = case
    views = audit.catalog_triplet(*request)
    truth = {row: tuple(m[:2] for m in marks) for row, marks in views}
    sp = audit.spans
    models = [sp.Tagger(()).eval() for _ in range(2)]
    wrong = dict(truth)
    wrong[views[1][0]] = ((0, 1),)
    for net, mapping in zip(models, (truth, wrong), strict=True):
        monkeypatch.setattr(net, "predict", lambda rows, d=mapping: [d[r] for r in rows])
    monkeypatch.setattr(sp, "MAX_BATCH", 2)
    report = audit.audit_catalog(iter([request]), *models)
    assert report["version"] == audit.CATALOG_VERSION
    counts = report["by_size"]["3"]
    assert counts["groups"] == counts["before_complete"] == counts["after_complete"] == 1
    assert counts["before_exact_groups"] == 1 and counts["after_exact_groups"] == 0
    assert counts["lost_targets"] == counts["after_wrong_location"] == 1
    assert counts["rows"] == 3 and counts["with_extra"] == 2
    assert "壁灯" not in json.dumps(report, ensure_ascii=False)
    with pytest.raises(ValueError, match="incomplete_span_family"):
        audit.audit([views], *models)


def test_reject_duplicates_and_size_before_scoring(case, monkeypatch):
    audit, request = case
    room, text, names = request
    with pytest.raises(ValueError, match="invalid_family_count"):
        audit.audit_catalog([], None, None)
    with pytest.raises(ValueError, match="repeated_span_contrast"):
        audit.audit_catalog([request, (room, text + "。", names)], None, None)
    monkeypatch.setattr(audit.spans, "MAX_ROWS", 2)
    with pytest.raises(ValueError, match="invalid_family_count"):
        audit.audit_catalog([request], None, None)
