"""Local synthetic checks for the layer diagnostic, including mixed padding."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def layers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_speech_layers

    return home_base_speech_layers


class Characters:
    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)

    def __call__(self, prompt, **_):
        return {
            "input_ids": list(map(ord, prompt)),
            "offset_mapping": [(i, i + 1) for i in range(len(prompt))],
        }


class Head(torch.nn.Module):
    def _readout_positions(self, row, meta, length, device):
        return row, meta["column"]

    def forward(self, hidden, logits, meta):
        return logits


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(24))
        self.head = Head()

    def get_base_model(self):
        return SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=self.blocks)))

    def forward(self, *, input_ids, attention_mask):
        state = input_ids.float().unsqueeze(-1)
        for block in self.blocks:
            state = block(state + 1)
        meta = {
            "record_index": [0, 1],
            "n_options": [2, 2],
            "column": [input_ids.shape[1] - 1, input_ids.shape[1] - 2],
        }
        return self.head(state + 1, state * 0, meta)


def test_observe_layers_on_exact_original_spans(layers):
    model = Model().eval()
    rows = [layers.speech.question(t) for t in ('开"灯', "关\n灯")]
    prompt = ["Q" + json.dumps(q[0], ensure_ascii=False) + "A" for q in rows]
    assert len(prompt[0]) == len(prompt[1])
    ids = torch.tensor([[0, *map(ord, prompt[0])], [*map(ord, prompt[1]), 0]])
    mask = (ids != 0).long()
    with layers.observe(model, model.head, Characters(), rows) as features:
        result = model(input_ids=ids, attention_mask=mask)
    assert not result.any() and len(features) == 1
    f = features[0]
    assert tuple(f.shape) == (2, 3, 3, 1)
    for i, offset in enumerate((16, 24, 25)):
        assert f[:, i, 0].eq(ord("A") + offset).all()
        assert f[:, i, 1].eq(ord("灯") + offset).all()
        assert f[:, i, 2].eq(1).all()
    mask[1, 3] = 0
    with pytest.raises(ValueError, match="padding"), layers.observe(model, model.head, Characters(), rows):
        model(input_ids=ids, attention_mask=mask)
    with (
        pytest.raises(ValueError, match="eval_only"),
        layers.observe(model.train(), model.head, Characters(), rows),
    ):
        pass
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in model.modules())


def test_ambiguous_or_changed_spans_are_not_guessed(layers):
    text = "请求"
    prompt = json.dumps({"用户原话": text}, ensure_ascii=False)
    for invalid in ("无原文", prompt + prompt):
        with pytest.raises(ValueError, match="unique_speech"):
            layers.span(Characters(), list(map(ord, invalid)), text)

    class Bad(Characters):
        def __call__(self, prompt, **kw):
            return super().__call__(prompt + "x", **kw)

    with pytest.raises(ValueError, match="changed_speech_tokens"):
        layers.span(Bad(), list(map(ord, prompt)), text)


def test_aggregation_is_by_layer_and_view(layers):
    assert layers.combine([-1, 0, 3, 0, 1, 1, -1, 0, 3]) == 0
    assert layers.combine([1, 1, -1, 1, 1, -1, -1, -1, -1]) == 1
    for values in ([0] * 8, [0] * 10, [True] * 9, [0] * 8 + [float("nan")]):
        with pytest.raises(ValueError):
            layers.combine(values)
    assert (
        len({layers.contract("e" * 64, k, v) for k in (*layers.LAYERS, "final") for v in layers.VIEWS}) == 9
    )
    with pytest.raises(ValueError):
        layers.contract("e" * 64, 20, "choice")


def test_paired_fit_binds_each_view_to_its_position_and_kit(layers):
    kit = "d" * 64
    labels = [0, 1, 1, 0] * 3
    features = torch.tensor(labels, dtype=torch.float32)[:, None, None, None].expand(-1, 3, 3, 2)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        models = layers.fit(features, labels, kit=kit)
    finally:
        torch.set_num_threads(previous)
    subset = features[[2, 3, 1]]
    scores = layers.margins(models, subset, kit=kit)
    assert [s > 0 for s in scores] == [True, False, True]
    assert layers.margins(models, subset[:1], kit=kit) == pytest.approx(scores[:1])
    for other, key in ((models[::-1], kit), (models, "e" * 64)):
        with pytest.raises(ValueError, match="wrong_feature_contract"):
            layers.margins(other, subset, kit=key)
    with pytest.raises(ValueError, match="speech_models"):
        layers.margins(models[:8], subset, kit=kit)
    for invalid in (subset[:, 1:], subset.long(), subset.squeeze(0) * float("nan")):
        with pytest.raises(ValueError, match="features"):
            layers.margins(models, invalid, kit=kit)
