import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
import home_jev_choice_readout as readout
import home_power_veto as veto
import home_room_request_purpose as purposes


def projection(index=2, strength=1.):
    m = np.zeros((4096, 4))
    m[0, index] = strength
    return np.zeros(4096), m


def vector():
    x = np.zeros((1, 4096))
    x[0, 0] = 1
    return x


@pytest.mark.parametrize("labels,answer", [
    ((0, 0, 0), True), ((0, 0, 1), False), ((0, 2, 0), False), ((3, 0, 0), False),
    ((1, 1, 1), False),
])
def test_already_on_requires_three_power_views(labels, answer):
    head, *rest = map(projection, labels)
    features = [np.tile(vector(), (3, 1))]
    assert veto.unanimous_on(features, head, rest) is answer
    assert not veto.unanimous_on([], head, rest)
    assert not veto.unanimous_on(features, head, None)
    assert not veto.unanimous_on(features, head, rest[:1])
    assert not veto.unanimous_on([vector()], head, rest)
    assert not veto.unanimous_on(features, projection(0, 0), rest)


def test_only_the_last_position_is_copied_and_cleared_even_after_failure():
    buff = []
    x = torch.zeros(1, 3, 4096)
    x[0, 2, 0] = 1
    with pytest.raises(ValueError):
        with veto.capture_one(buff):
            readout.purpose_collector.get()(x)
            with pytest.raises(ValueError):
                with veto.capture_one([]):
                    pytest.fail()
            readout.purpose_collector.get()(x)
    x.zero_()
    np.testing.assert_array_equal(buff[0], vector())
    assert readout.purpose_collector.get() is None


@pytest.mark.parametrize("dims", [(2, 4, 4096), (1, 4096), (1, 1, 1024)])
def test_wrong_shape_resets_collector(dims):
    with pytest.raises(ValueError), veto.capture_one([]):
        readout.purpose_collector.get()(torch.zeros(*dims))
    assert readout.purpose_collector.get() is None


def test_load_veto_is_pinned_finite_and_read_only(tmp_path):
    path = tmp_path / "test.npz"
    c, w = projection()
    np.savez(path, center=c, weights=w)
    model = veto.load_veto(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert not model[0].flags.writeable and not model[1].flags.writeable
    with pytest.raises(ValueError):
        veto.load_veto(path, "0" * 64)
    for change in [dict(extra=w), dict(center=c[:8]), dict(weights=w.astype("f4")),
                   dict(weights=np.full_like(w, np.nan))]:
        np.savez(path, **{**dict(center=c, weights=w), **change})
        with pytest.raises(ValueError):
            veto.load_veto(path, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("direction", ["turn_off", "turn_on"])
def test_power_veto_cannot_retarget_change_direction_or_issue_a_command(direction):
    source = dict(mode="advice", model=hp.MODEL, observed_at="sample", target="group", action=direction,
                  members=["A", "B"], executed=False, inference_ms=50)
    for i in [0, 1, 3]:
        assert veto.review_power(source, [vector()], projection(i)) is source
    for strength, action in [(1., "hold"), (.01, "clarify")]:
        out = veto.review_power(source, [vector()], projection(2, strength))
        assert out == dict(mode="advice", model=hp.MODEL, observed_at="sample", target=None, action=action,
                           executed=False, inference_ms=50)
    for bad in [[], [vector(), vector()]]:
        with pytest.raises(ValueError):
            veto.review_power(source, bad, projection())
    for other in ("position", "clarify", "hold", "read", "run_scene", "keep", "open_contact"):
        current = {**source, "action": other}
        assert veto.review_power(current, [], projection()) is current


@pytest.mark.parametrize("branch", ["captured", "missing", "disabled"])
def test_only_the_first_purpose_pass_supplies_a_vector(monkeypatch, branch):
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, purpose_adapter=True)
    if branch != "disabled":
        scorer.power_veto = projection()
    calls = []

    def choose(*args, **kwargs):
        calls.append(kwargs)
        fn = readout.purpose_collector.get()
        if fn and branch == "captured":
            x = torch.zeros(1, 3, 4096)
            x[0, -1, 0] = 1
            fn(x)
        return "operate", 42

    def select(text, *args, choose_purpose, **kwargs):
        assert choose_purpose(*purposes.purpose_question(text)) == ("operate", 42)
        assert readout.purpose_collector.get() is None
        return dict(action="turn_off", target="group", members=["A", "B"], inference_ms=42)

    scorer.choose = choose
    monkeypatch.setattr(purposes, "select_purpose_action", select)
    snapshot = dict(observed_at="sample", devices=[], completed_power_changes=[], latest_change=None)
    if branch == "missing":
        with pytest.raises(ValueError, match="unique purpose"):
            scorer.observed_room("sample", snapshot)
    else:
        result = scorer.observed_room("sample", snapshot)
        assert result["action"] == ("turn_off" if branch == "disabled" else "hold")
        assert result["executed"] is False
    assert calls == [dict(require_full_input=True, purpose=True)]


@pytest.mark.parametrize("indices,result", [
    ((0, 0, 0), "turn_off"), ((1, 2, 3), "turn_off"), ((2, 1, 1), "turn_off"),
    ((2, 2, 0), "hold"), ((2, 0, 2), "hold"), ((1, 2, 2), "hold"), ((2, 2, 2), "hold"),
])
def test_agreement_can_only_block_the_original_power_proposal(indices, result):
    a = dict(mode="advice", model=hp.MODEL, executed=False, target="A", action="turn_off",
             observed_at="sample", inference_ms=42)
    features = np.tile(vector(), (3, 1))
    head, *views = map(projection, indices)
    r = veto.review_power(a, [features], head, views)
    assert r["action"] == result
    assert r["executed"] is False
    assert r["target"] == (None if result == "hold" else "A")
    with pytest.raises(ValueError):
        veto.review_power(a, [features[:2]], head, views)
    with pytest.raises(ValueError):
        veto.review_power(a, [features], head, views[1:])


def test_span_observer_rejects_missing_ids_and_mismatched_text():
    hidden = torch.zeros(1, 4, 4096)
    tokenizer = SimpleNamespace(decode=lambda *a, **kw: "not the original frame")
    for ids in (None, torch.arange(5)[None, :], torch.arange(4)[None, :]):
        buf = []
        with pytest.raises(ValueError), veto.capture_one(buf, "user", tokenizer):
            readout.purpose_collector.get()(hidden, ids)
        assert not buf
        assert readout.purpose_collector.get() is None


@pytest.mark.parametrize("direction,opposite,agree", [("turn_off", 0, 1), ("turn_on", 1, 0)])
def test_inverted_group_direction_is_never_rewritten_as_an_operation(direction, opposite, agree):
    proposal = dict(mode="advice", model=hp.MODEL, executed=False, target="group", members=["A", "B"],
                    action=direction, observed_at="sample", inference_ms=83)
    vector_set = [np.tile(vector(), (3, 1))]
    for left, right in [(opposite, 3), (3, opposite), (opposite, opposite)]:
        result = veto.review_power(proposal, vector_set, projection(opposite), [projection(left), projection(right)])
        assert result == dict(mode="advice", model=hp.MODEL, executed=False, target=None, action="clarify",
                              observed_at="sample", inference_ms=83)
    for primary, left, right in [(agree, opposite, opposite), (opposite, 3, 3), (agree, 3, agree)]:
        assert veto.review_power(proposal, vector_set, projection(primary),
                                 [projection(left), projection(right)]) is proposal
