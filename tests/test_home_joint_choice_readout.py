"""The independent role has more than one scoring position in each padded prompt."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_joint_choice_readout import enable_joint_choice_readout, joint_choice_scores


class Joint(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("verbalizer_ids", torch.tensor([2, 17, 11, 6]))

    def forward(self, hidden, logits, meta):
        assert hidden.shape[:2] == logits.shape[:2]
        out = []
        for row, pos, width in zip(meta["record_index"], meta["readout_positions"], meta["width"], strict=True):
            if pos < 0:
                raise ValueError("invalid position")
            column = pos + (hidden.shape[1] - meta["seq_lens"][row] if meta["left_padding"] else 0)
            values = logits[row, column].float().log_softmax(-1)[self.verbalizer_ids[:width]]
            out.append(((values + torch.arange(width) / 4) / 1.7).softmax(-1))
        return out


@pytest.mark.parametrize("left", [True, False])
def test_joint_readout_preserves_every_question_hook_and_original_buffer(left):
    head = Joint()
    original = head.verbalizer_ids
    gen = torch.Generator().manual_seed(421)
    projection = torch.nn.Linear(9, 23, bias=False)
    hidden = torch.randn((2, 31, 9), generator=gen)
    with torch.no_grad():
        projection.weight.copy_(torch.randn(projection.weight.shape, generator=gen))
    meta = dict(record_index=[0, 0, 0, 1, 1, 1], readout_positions=[4, 15, 30, 3, 11, 22],
                width=[4, 3, 3, 4, 3, 3], seq_lens=[31, 23], left_padding=left)
    expected = head(hidden, projection(hidden), meta)
    observed = []
    handle = head.register_forward_pre_hook(lambda _, args: observed.append(args))
    try:
        actual = joint_choice_scores(head, projection, hidden, meta)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        assert len(observed) == 1
        inputs, scores, received = observed[0]
        assert inputs is hidden and received is meta and scores.shape == (2, 31, 4)
        assert head.verbalizer_ids is original
        with pytest.raises(ValueError, match="invalid position"):
            joint_choice_scores(head, projection, hidden, {**meta, "readout_positions": [-1] * 6})
        assert head.verbalizer_ids is original and original.tolist() == [2, 17, 11, 6]
    finally:
        handle.remove()


def test_joint_readout_wrapper_skips_training_and_other_contracts(monkeypatch):
    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(9, 23, bias=False)

        def get_output_embeddings(self):
            return self.projection

        def forward(self, *args, **kw):
            return "original"

        def model(self, hidden, *, return_dict):
            assert return_dict
            return SimpleNamespace(last_hidden_state=hidden)

    head, model = Joint(), Core()
    for name, attrs in (
        ("home_joint_swift_plugin", dict(JointHead=Joint)),
        ("swift.model.decision_head", dict(get_scoring_head=lambda _: head)),
        ("transformers.models.qwen3_5.modeling_qwen3_5", dict(Qwen3_5ForConditionalGeneration=Core)),
    ):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    enable_joint_choice_readout(model)
    meta = dict(record_index=[0, 0], readout_positions=[1, 3], width=[4, 3], seq_lens=[4], left_padding=True)
    x = torch.randn((1, 4, 9))
    with torch.no_grad():
        assert model(x, decision_meta=meta) == "original"
    model.eval()
    assert model(x, decision_meta=meta) == "original"
    with torch.inference_mode():
        assert model(x, decision_meta=meta, labels=[1]) == "original"
        assert model(x, decision_meta=meta, logits_to_keep=1) == "original"
        assert model(x, decision_meta={}) == "original"
        torch.testing.assert_close(model(x, decision_meta=meta), head(x, model.projection(x), meta))
    shared = Core().eval()
    shared.active_adapters = ["default"]
    with pytest.raises(ValueError, match="together"):
        enable_joint_choice_readout(shared, review_head=head)
    enable_joint_choice_readout(shared, review_head=head, review_role="lamp_review")
    with torch.inference_mode():
        assert shared(x, decision_meta={}) == "original"
        with pytest.raises(ValueError, match="Mismatched"):
            shared(x, decision_meta=meta)
        shared.active_adapters = ["lamp_review"]
        with pytest.raises(ValueError, match="Mismatched"):
            shared(x, decision_meta={})
        with pytest.raises(ValueError, match="complete"):
            shared(x, decision_meta=meta, logits_to_keep=1)
        torch.testing.assert_close(shared(x, decision_meta=meta), head(x, shared.projection(x), meta))
    model.projection = torch.nn.Linear(9, 23, bias=True)
    with pytest.raises(ValueError, match="dense"):
        enable_joint_choice_readout(model)
