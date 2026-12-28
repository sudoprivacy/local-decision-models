"""The optional offline probe may veto a proposal, never add or change an action."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_replay

    return home_base_span_replay


@pytest.fixture
def record():
    devices = [dict(label=n, product_type=3, state={}) for n in ("顶灯", "台灯")]
    return dict(room="样例", snapshot=dict(devices=devices), text="开顶灯，台灯保持，风扇也启动")


def test_private_round_trip(api, tmp_path):
    chars = ("扇", "风")
    model = api.spans.Tagger(chars).eval()
    args = dict(chars=chars, design="a" * 64)
    data = api.serialize(model, **args)
    path = tmp_path / "saved.safetensors"
    path.write_bytes(data)
    before = torch.get_rng_state()
    copy = api.restore(path, digest=api.sha(data), **args)
    assert torch.equal(before, torch.get_rng_state())
    assert not copy.training and copy.lookup == model.lookup
    assert all(torch.equal(x, y) for x, y in zip(model.parameters(), copy.parameters(), strict=True))
    with pytest.raises(ValueError, match="mismatched_span_receipt"):
        api.restore(path, digest=api.sha(data), chars=("扇", "飘"), design="a" * 64)
    with pytest.raises(ValueError, match="mismatched_span_receipt"):
        api.restore(path, digest=api.sha(data), chars=chars, design="b" * 64)
    path.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        api.restore(path, digest=api.sha(data), **args)
    with pytest.raises(ValueError, match="invalid_span_model"):
        api.serialize(model.train(), **args)
    with pytest.raises(ValueError, match="invalid_span_model"):
        api.serialize(model.eval(), chars=(), design="a" * 64)
    with pytest.raises(ValueError, match="outside_git"):
        api.restore(Path(__file__), digest=api.sha(data), **args)


@pytest.mark.parametrize("fault", ["extra", "missing", "short", "nan", "type", "large"])
def test_private_checkpoint_schema(api, tmp_path, fault):
    args = dict(chars=(), design="a" * 64)
    state = api.spans.Tagger(()).state_dict()
    k = "project.bias"
    if fault == "extra":
        state["unknown"] = state[k].clone()
    if fault == "missing":
        del state[k]
    if fault == "short":
        state[k] = state[k][:1].clone()
    if fault == "nan":
        state[k][1] = float("nan")
    if fault == "type":
        state[k] = state[k].double()
    data = save(state, metadata=api._metadata(**args)) if fault != "large" else bytes(api._MAX_BYTES + 1)
    path = tmp_path / "wrong.safetensors"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="invalid_checkpoint|invalid_span_weights"):
        api.restore(path, digest=api.sha(data), **args)


class Probe:
    def __init__(self, vote):
        self.vote = vote
        self.calls = 0

    def predict(self, rows):
        self.calls += 1
        assert len(rows) == 1
        return [((0, 1),) if self.vote else ()]


def write(rows):
    assert len(rows) == 3
    return [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0]], 31


def receipt(api, record, answer):
    return dict(
        question=api.sha(api.encoded(api.missing.request(record["text"], ["顶灯", "台灯"]))), answer=answer
    )


@pytest.mark.parametrize(
    ("first", "second", "answer", "reason"),
    [
        (True, None, None, "possible_unregistered_target"),
        (False, None, None, None),
        (True, True, '{"遗漏":[]}', "possible_unregistered_target"),
        (False, False, '{"遗漏":["风扇"]}', None),
        (False, True, '{"遗漏":[]}', None),
        (True, False, '{"遗漏":["风扇"]}', "possible_unregistered_target"),
        (False, True, None, "unverified_catalog_review"),
        (True, False, "invalid", "unverified_catalog_review"),
        (True, False, '{"遗漏":["台灯"]}', "unverified_catalog_review"),
        (False, True, '{"遗漏":["别的设备"]}', "unverified_catalog_review"),
    ],
)
def test_only_veto_an_entire_draft(api, record, first, second, answer, reason):
    expected = api.replay(record, write)
    assert expected["route"] == "write" and expected["preserve"] == ["台灯"]
    calls = []

    def count(rows):
        calls.append(rows)
        return write(rows)

    archived = receipt(api, record, answer) if answer else None
    result = api.review(
        record, count, Probe(first), second=None if second is None else Probe(second), archived=archived
    )
    assert len(calls) == 1
    assert result == (
        dict(expected, route="stop", steps=[], preserve=[], abstained=reason) if reason else expected
    )
    assert result["executed"] is False and "风扇" not in str(result)


def test_mixed_questions_cannot_resolve_disagreement(api, record):
    archived = receipt(api, record, '{"遗漏":[]}')
    record["text"] += "。"
    result = api.review(record, write, Probe(False), second=Probe(True), archived=archived)
    assert result["abstained"] == "unverified_catalog_review" and not result["steps"]


@pytest.mark.parametrize("choice", [2, 3, 4])
def test_skip_rejected_queries_and_referrals(api, record, choice):
    primary = Probe(True)
    secondary = Probe(False)

    def score(rows):
        return [[int(i == choice) for i in range(5)], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], 17

    got = api.review(record, score, primary, second=secondary)
    assert got == api.replay(record, score) and got["route"] == {2: "read", 3: "mentor", 4: "stop"}[choice]
    assert primary.calls == secondary.calls == 0
