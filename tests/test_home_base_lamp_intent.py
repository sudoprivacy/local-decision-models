"""Self-contained, synthetic tests. No network, external weights or gateway."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_home_base_release_audit import trio
from test_home_base_withdrawal_review import group


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_intent

    return home_base_lamp_intent


def _panels(study, kind=(2, 2, None), order=(2, None, 2)):
    w = study.edits
    return group(w, w.KIND_VERSION, kind), group(w, w.VERSION, order)


@pytest.mark.parametrize("swap", [False, True])
def test_annotation_tracks_retracted_mention_not_snapshot_index(study, swap):
    labels, _, new = trio(study.audit)
    record = labels[0]["record"]
    data = new[0]
    if swap:
        record["text"] = "关闭灰灯，打开青灯。第一个要求取消"
        order = (1, 1, None)
    else:
        record["text"] = "打开青灯，关闭灰灯。第二个要求取消"
        order = (2, None, 2)
    data["record"] = study.sha(study.encoded(record))
    data["plan"]["request_binding"] = study.edits.turn.binding(study.edits._input(record), record["text"])
    old = deepcopy(data)
    annotate = study.annotate(*_panels(study, order=order))
    out = annotate(record, data)
    assert out.receipt["withdrawn"] == ["灰灯"]
    assert out.receipt["explicit_preserve"] == []
    assert study.encoded(out.receipt["plan"]) == study.encoded(old["plan"])
    assert data == old and out.receipt["plan"]["preserve"] == ["灰灯"]
    assert annotate(record, out.receipt).votes == ()
    assert annotate(record, data).binding == out.binding


@pytest.mark.parametrize("kind,order", [((1, 2, 1), 2), (2, (2, None, None)), (2, 1), ((2, 1, None), 2)])
def test_need_both_majorities_for_the_same_protected_endpoint(study, kind, order):
    labels, _, new = trio(study.audit)
    review = study.annotate(*_panels(study, kind, order))
    assert review(labels[0]["record"], new[0]).receipt == new[0]
    assert review(labels[2]["record"], new[2]).votes == ()


def _weight(study, seed, code, *, mismatch=False):
    e = study.effects
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = e.EffectsHead(tuple(sorted("零一二三四五六七八九")))
    with torch.no_grad():
        layer = net.choice[-1]
        layer.weight.zero_()
        layer.bias.zero_()
        if code is not None:
            joint, left, right = e.labels(code)
            start = e.power.COUNT
            layer.bias[joint] = 20
            layer.bias[start + left] = 20
            layer.bias[start + e.EACH + ((right + 1) % e.EACH if mismatch else right)] = 20
    pin = f"{seed:064x}"
    key = torch.tensor(list(bytes.fromhex(pin)), dtype=torch.uint8)
    raw = study.kit._serialize(study.kit._encode({"pair": net.eval()}, {"pair": e.EffectsHead}, key))
    return raw, study.sha(raw), pin


def _head(study, seed, code, **kwargs):
    raw, digest, design = _weight(study, seed, code, **kwargs)
    return study.restore(raw, digest=digest, design=design)


def test_unanimous_direction_conflict_can_only_withhold(study):
    labels, _, new = trio(study.audit)
    heads = tuple(_head(study, i, 0) for i in (5, 9))
    check = study.directions(heads)
    original = deepcopy(new)
    for i in (0, 1):
        assert check(labels[i]["record"], new[i]).receipt == new[i]
    record = labels[2]["record"]
    new[2]["plan"]["steps"].reverse()
    original[2]["plan"]["steps"].reverse()
    out = check(record, new[2])
    assert out.votes == (0, 0)
    plan = out.receipt["plan"]
    assert plan["route"] == "stop" and plan["steps"] == [] and not plan["executed"]
    assert plan["abstained"] == "lamp_direction_conflict"
    assert check(record, out.receipt).receipt == out.receipt
    assert new == original
    assert check(record, new[2]).binding == out.binding


@pytest.mark.parametrize(
    "left,right,inconsistent",
    [(0, 1, False), (0, None, False), (0, 0, True), (2, 2, False), (8, 8, False), (1, 1, False)],
)
def test_no_direction_substitution_or_partial_veto(study, left, right, inconsistent):
    labels, _, new = trio(study.audit)
    review = study.directions((_head(study, 5, left), _head(study, 9, right, mismatch=inconsistent)))
    record = labels[2]["record"]
    assert review(record, new[2]).receipt == new[2]


def test_reject_untrusted_or_repeated_reviewers(study):
    raw, digest, pin = _weight(study, 7, 1)
    with pytest.raises(ValueError, match="untrusted"):
        study.restore(raw + b" ", digest=digest, design=pin)
    with pytest.raises(ValueError, match="invalid_pair_design"):
        study.restore(raw, digest=digest, design="bad")
    with pytest.raises(ValueError, match="unmatched_review_weights"):
        study.restore(raw, digest=digest, design="1" * 64)
    net = _head(study, 5, 0)
    with pytest.raises(ValueError, match="duplicate"):
        study.directions((net, deepcopy(net)))
    with pytest.raises(ValueError, match="expected_withdrawal_panel"):
        study.annotate(*reversed(_panels(study)))


@pytest.mark.parametrize("corrupt", ["executed", "binding", "protection"])
def test_reject_unrelated_or_live_receipts(study, corrupt):
    labels, _, new = trio(study.audit)
    src = new[0]
    if corrupt == "executed":
        src["plan"]["executed"] = True
    if corrupt == "binding":
        src["plan"]["request_binding"] = "mismatched"
    if corrupt == "protection":
        src["explicit_preserve"] = []
    for check in (
        study.annotate(*_panels(study)),
        study.directions(tuple(_head(study, i, 0) for i in (1, 2))),
    ):
        with pytest.raises(ValueError):
            check(labels[0]["record"], src)
