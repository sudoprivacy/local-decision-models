"""Only veto complete offline proposals. No model or device service is used."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_home_base_plan_coverage import DEFER, KEEP, PAIR, READ, STOP, WRITE, row

from ldm.home_base import Decision


@pytest.fixture
def purpose(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_request_purpose as module

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield module
    finally:
        torch.set_num_threads(threads)


def _model(p, *values):
    with torch.random.fork_rng(devices=[]):
        model = p.Purpose(())
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor(values))
    return model.eval()


@pytest.mark.parametrize("choice", [KEEP, PAIR, WRITE])
@pytest.mark.parametrize("index", [0, 1, 2, None])
def test_purpose_never_selects_a_different_action(purpose, choice, index):
    p = purpose
    model = _model(p, *(float(i == index) for i in range(3)))
    item = row(p.coverage, choice, choice, choice)
    if choice == KEEP:
        item.reference.update(explicit_preserve=[], withdrawn=["蓝灯"])
    original = deepcopy(item.reference)
    result, reason = p.review(item.record, item.reference, model)
    assert item.reference == original and item.reference is not result
    assert result["plan"]["executed"] is False
    assert reason == ("undecided" if index is None else p.ROLES[index])
    if index == p.NEUTRAL:
        assert result == original
    else:
        assert result["explicit_preserve"] == result["withdrawn"] == []
        assert p.coverage._decision(result["plan"]) == STOP
        assert result["plan"]["abstained"] == reason


@pytest.mark.parametrize("other", [STOP, READ, DEFER, Decision("inventory")])
def test_read_transfer_and_stop_never_become_actions(purpose, other):
    p = purpose
    item = row(p.coverage, other, other, other)
    # A non-finite head makes accidental evaluation of non-write proposals observable.
    result = p.review(item.record, item.reference, _model(p, float("nan"), 0, 1))
    assert result == (item.reference, "not_applicable")


@pytest.mark.parametrize("wrong", ["record", "binding", "protection", "executed", "write", "state"])
def test_cannot_review_another_turn_or_live_receipt(purpose, wrong):
    p = purpose
    item = row(p.coverage, PAIR, PAIR, PAIR)
    receipt = item.reference
    if wrong == "record":
        item.record["text"] += "。"
    if wrong == "binding":
        receipt["plan"]["request_binding"] = "0" * 64
    if wrong == "protection":
        receipt["withdrawn"] = ["另一台"]
    if wrong == "executed":
        receipt["plan"]["executed"] = True
    if wrong == "write":
        receipt["plan"]["steps"][0]["device"] = "另一台"
    if wrong == "state":
        receipt["plan"]["mode"] = "control"
    with pytest.raises(ValueError):
        p.review(item.record, receipt, _model(p, 1, 0, 0))


def training(p):
    room = p.coverage._input(row(p.coverage, PAIR, PAIR, PAIR).record)

    def make(t):
        return p.spans.encode(room, t)

    return (
        [(make("甲白灯"), 0), (make("乙蓝灯"), 1), (make("丙蓝灯"), 2)],
        dict(held=[make("丁蓝灯")], seed=100, steps=2, size=4, seconds=8),
        make,
    )


def test_reproducible_cpu_fit_no_padding_effect_or_held_vocabulary(purpose):
    p = purpose
    data, options, make = training(p)
    state = torch.random.get_rng_state()
    first, vocab = p.fit(data, **options)
    second, _ = p.fit(data, **options)
    assert torch.equal(state, torch.random.get_rng_state())
    assert not first.training and "丁" not in vocab
    assert all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    short, long = make("甲白灯"), make("丙蓝灯丁乙白灯。")
    assert first.predict([short, long]) == first.predict([short]) + first.predict([long])
    assert torch.allclose(
        first(*p.spans.batch([short, long], first.lookup))[0],
        first(*p.spans.batch([short], first.lookup))[0],
        atol=1e-6,
    )


def test_split_rejects_device_and_punctuation_substitution(purpose):
    p = purpose
    data, options, make = training(p)
    for another in [make("丁，白灯。"), make("甲 蓝灯")]:
        with pytest.raises(ValueError, match="duplicate_or_held"):
            p.fit([*data, (another, 1)], **options)
    with pytest.raises(ValueError, match="missing_purpose_class"):
        p.fit(data[:2], **options)
    with pytest.raises(ValueError, match="invalid_purpose_label"):
        p.fit([*data, (make("嗨"), True)], **options)


@pytest.mark.parametrize(
    "change", [dict(size=129), dict(steps=0), dict(seed=False), dict(seconds=301), dict(held=[])]
)
def test_invalid_fit_limits(purpose, change):
    data, options, _ = training(purpose)
    with pytest.raises(ValueError):
        purpose.fit(data, **(options | change))


def test_training_mode_nonfinite_and_deadline_fail_closed(purpose, monkeypatch):
    p = purpose
    data, options, _ = training(p)
    with pytest.raises(ValueError, match="nonfinite"):
        _model(p, 0, float("inf"), 0).predict(options["held"])
    item = row(p.coverage, WRITE, WRITE, WRITE)
    with pytest.raises(ValueError, match="expected_frozen"):
        p.review(item.record, item.reference, p.Purpose(()))
    clock = iter([0, 50])
    monkeypatch.setattr(p, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError):
        p.fit(data, **options)
