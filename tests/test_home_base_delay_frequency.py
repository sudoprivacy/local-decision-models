"""Only synthetic tensors. Never contact a worker or a gateway."""

import copy
from pathlib import Path

import pytest
import torch

from ldm.mentor.privacy import Plan, Step

PINS = dict(parent="a" * 64, update="b" * 64, catalog="c" * 64)
TRAIN = [
    ["train", "等十秒关灯", 1, 0],
    ["train", "每天到家等十秒关灯", 0, 0],
    ["train", "过五分钟再开", 1, 1],
    ["train", "每周一进门过五分钟再开", 0, 1],
]


@pytest.fixture
def freq(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_delay_frequency as f

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield f
    finally:
        torch.set_num_threads(previous)


def features():
    return torch.tensor(
        [
            [[1.0, 1.0], [-1.0, 0.0]],
            [[-1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [-1.0, 1.0]],
            [[-1.0, 1.0], [1.0, 1.0]],
        ]
    )


@pytest.mark.parametrize("arm", ["intent", "review"])
def test_frequency_contract_reload(freq, tmp_path, arm):
    import home_base_readout_pack as pack

    x = features()
    head = freq.train(x, TRAIN, arm=arm, **PINS)
    data = pack.serialize(head)
    path = tmp_path / "freq.safetensors"
    path.write_bytes(data)
    model = pack.restore(path, freq.sha(data), head.contract)
    ctx = dict(PINS, arm=arm, training=freq.sha(freq.encoded(TRAIN)))
    result = freq.margins(model, x, **ctx)
    assert result == freq.margins(head, x, **ctx)
    assert [int(r > 0) for r in result] == [row[2] for row in TRAIN]
    for k in ctx:
        bad = ctx | {k: ("review" if arm == "intent" else "intent") if k == "arm" else "d" * 64}
        with pytest.raises(ValueError, match="contract"):
            freq.margins(model, x, **bad)


@pytest.mark.parametrize(
    "field,value", [(0, "fresh"), (1, ""), (1, "每天到家等十秒关灯"), (2, True), (2, 0), (3, 4), (3, False)]
)
def test_training_rejects_holdout_duplicates_and_unpaired(freq, field, value):
    examples = copy.deepcopy(TRAIN)
    examples[0][field] = value
    with pytest.raises(ValueError):
        freq.train(features(), examples, arm="intent", **PINS)


@pytest.mark.parametrize("x", [torch.ones(4, 1, 2), torch.ones(3, 2, 2), torch.full((4, 2, 2), float("nan"))])
def test_invalid_tensors(freq, x):
    with pytest.raises(ValueError):
        freq.train(x, TRAIN, arm="review", **PINS)


@pytest.mark.parametrize("margin", [0, -0.01, 0.02])
def test_only_veto_existing_typed_proposal(freq, margin):
    proposal = Plan((Step("A", "delay_off", 3),), frozenset({"B"}))
    assert freq.screen(None, margin) is None
    assert freq.screen(proposal, margin) is (proposal if margin > 0 else None)


@pytest.mark.parametrize(
    "step",
    [Step("A", "on"), Step("A", "delay_on", False), Step("B", "delay_off", 2), Step("A", "delay_off", 86401)],
)
def test_wrong_scope(freq, step):
    with pytest.raises(ValueError):
        freq.screen(Plan((step,), frozenset({"B"})), 0.7)


@pytest.mark.parametrize("margin", [True, "0.9", float("nan"), float("inf")])
def test_no_invalid_margin(freq, margin):
    with pytest.raises(ValueError):
        freq.screen(Plan((Step("A", "delay_on", 2),)), margin)


class Head(torch.nn.Module):
    def _readout_positions(self, index, meta, length, device):
        return torch.as_tensor(index), torch.as_tensor(meta["column"])

    def forward(self, hidden, logits, meta):
        return logits


@pytest.mark.parametrize("n", [3, 4])
def test_one_existing_forward_owns_both_readouts(freq, n):
    head = Head()
    text = "等五秒开射灯"
    state = {"用户原话": text, "房间": "合成", "点名对象": {"射灯": "灯"}}
    last = freq.review_question(state)["question"]
    rows = [(state, dict(options=["a", "b"])) for _ in range(n - 1)] + [(state, last)]
    x = torch.arange(3 * n * 4, dtype=torch.float32).reshape(n, 3, 4).requires_grad_()
    logits = torch.randn(n, 3, 8)
    meta = {
        "record_index": list(range(n)),
        "column": [1] * (n - 1) + [2],
        "n_options": [2] * (n - 1) + [len(last["options"])],
    }
    with freq.capture(head, rows, text) as pairs:
        assert head(x, logits, meta) is logits
    assert len(pairs) == 1 and not pairs[0].requires_grad and not head._forward_pre_hooks
    torch.testing.assert_close(pairs[0], x[[0, -1], [1, 2]])
    with pytest.raises(ValueError, match="wrong_frequency_question"), freq.capture(head, rows, text + "!"):
        pytest.fail("misbound text")
    with pytest.raises(ValueError, match="frequency_forward"), freq.capture(head, rows, text):
        head(x, logits, meta)
        head(x, logits, meta)
    with pytest.raises(ValueError, match="mutated"), freq.capture(head, rows, text):
        head(x, logits, meta)
        rows[0][1]["options"].reverse()
    assert not head._forward_pre_hooks
