"""Synthetic single-contact advice only. No hardware or external inference."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from ldm.home_base_yeelight import _step


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_single_contact as module

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield module
    finally:
        torch.set_num_threads(threads)


def make(m, text="请闭合甲组第1路", op="close:1", name="甲组", route="write"):
    record = dict(
        text=text,
        room="测试",
        registered_rooms=["测试", "邻室"],
        snapshot=dict(
            devices=[
                dict(label=n, product_type=k, state={"channel_power": {"1": False, "2": True}})
                for n, k in (("甲组", 7), ("乙组", 13))
            ]
        ),
    )
    c = m.coverage
    plan = dict(
        schema=c.turn.VERSION,
        mode="advice",
        executed=False,
        request_binding=c.turn.binding(c._input(record), text),
        route=route,
        steps=[_step(name, op)] if op else [],
        preserve=[],
        inference_ms=3,
    )
    receipt = dict(
        trial=c.PREVIEW_VERSION,
        record=c.sha(c.encoded(record)),
        explicit_preserve=[],
        withdrawn=[],
        plan=plan,
    )
    return record, receipt


def constant(m, logits):
    with torch.random.fork_rng(devices=[]):
        model = m.Direction(())
    with torch.no_grad():
        model.direction.output.weight.zero_()
        model.direction.output.bias.copy_(torch.tensor(logits))
    return model.eval()


@pytest.mark.parametrize(
    "op,name,text",
    [
        ("close:1", "甲组", "请闭合甲组第1路"),
        ("open:2", "乙组", "乙组第二路断开"),
    ],
)
@pytest.mark.parametrize("logits", [(2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_only_agree_or_stop(m, op, name, text, logits):
    record, receipt = make(m, text, op, name)
    original = deepcopy(receipt)
    result, reason = m.review(record, receipt, constant(m, logits))
    assert receipt == original and result is not receipt
    assert result["plan"]["executed"] is False
    if (op == "close:1" and logits[0] == 2) or (op == "open:2" and logits[0] == 0 and logits[1] == 1):
        assert reason == "agree" and result == original
    else:
        uncertain = logits[0] == logits[1]
        assert reason == ("contact_uncertain" if uncertain else "contact_opposite")
        assert result["plan"]["route"] == "stop" and result["plan"]["abstained"] == reason
        assert result["plan"]["steps"] == [] and result["plan"]["preserve"] == []


@pytest.mark.parametrize(
    "route,op", [("mentor", None), ("read", "status"), ("stop", None), ("write", "backlight_on")]
)
def test_unrelated_plans_never_reopened(m, route, op):
    record, x = make(m, "甲组", op, route=route)
    assert m.review(record, x, constant(m, (0.0, 1.0, 0.0))) == (x, "outside")


@pytest.mark.parametrize("pair", [False, True])
def test_other_scope_remains_with_paired_reviewer(m, pair):
    record, x = make(m, "甲组第1路闭合，乙组第2路断开")
    if pair:
        x["plan"]["steps"].append(_step("乙组", "open:2"))
    else:
        x["explicit_preserve"] = ["乙组"]
        x["plan"]["preserve"] = ["乙组"]
    assert m.review(record, x, constant(m, (0.0, 1.0, 0.0))) == (x, "outside")


@pytest.mark.parametrize("text", ["甲组第2路闭合", "闭合乙组第1路", "邻室甲组第1路闭合", "甲组闭合"])
def test_invalid_address_never_accepted(m, text):
    record, x = make(m, text)
    with pytest.raises(ValueError, match="inconsistent_contact_address"):
        m.review(record, x, constant(m, (1.0, 0.0, 0.0)))


def test_reject_bad_binding_mode_or_weights(m):
    record, x = make(m)
    model = constant(m, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="expected_frozen"):
        m.review(record, x, model.direction)
    with pytest.raises(ValueError, match="expected_frozen"):
        m.review(record, x, model.train())
    model.eval()
    with pytest.raises(ValueError, match="mismatched_receipt"):
        m.review(dict(record, text="甲组第1路断开"), x, model)
    x["plan"]["executed"] = True
    with pytest.raises(ValueError, match="expected_offline_advice"):
        m.review(record, x, model)
    x["plan"]["executed"] = False
    with pytest.raises(ValueError, match="nonfinite"):
        m.review(record, x, constant(m, (float("nan"), 0.0, 1.0)))


def test_training_and_masked_overlap_guard(m):
    room = m.coverage._input(make(m)[0])

    def encode(s):
        return m.spans.encode(room, s)

    samples = [
        (encode(t), label)
        for t, label in zip(("闭合甲组第1路", "断开甲组第1路", "取消操作"), m.LABELS, strict=True)
    ]
    kwargs = dict(held=[encode("看一下状态")], seed=43, steps=2, size=3, seconds=10)
    model, chars = m.fit(samples, **kwargs)
    assert model.predict(kwargs["held"])[0] in m.LABELS
    assert tuple(model.direction.lookup) == chars
    with pytest.raises(ValueError, match="invalid_direction"):
        m.fit(samples + [(encode("其它"), 1)], **kwargs)
    kwargs["held"] = [encode("闭合乙组第2路！")]
    with pytest.raises(ValueError, match="duplicate_or_held"):
        m.fit(samples, **kwargs)
