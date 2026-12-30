"""A miniature local model verifies prompt construction and hook lifetime on CPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ldm import home_base as h

TEXT = "门灯关掉，窗灯照旧"
ROOM = h.Room("合成小屋", (h.Device("窗灯", "lamp"), h.Device("门灯", "lamp")))


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_inference

    return home_base_pair_inference


class Tokens:
    padding_side = "left"

    def encode(self, letter, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(letter) - 64]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert [v["role"] for v in messages] == ["system", "user"]
        assert TEXT in messages[1]["content"]
        return "<|im_start|>" * 3 + messages[1]["content"] + "<think>\n\n</think>\n\n"

    def __call__(self, rows, *, return_tensors, add_special_tokens, padding):
        assert (
            len(rows) == len(set(rows)) == 3 and return_tensors == "pt" and not add_special_tokens and padding
        )
        return {
            "input_ids": torch.tensor([[0, 1], [2, 2], [3, 3]]),
            "attention_mask": torch.tensor([[0, 1], [1, 1], [1, 1]]),
        }


class Net(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.embedding = torch.nn.Embedding(5, 5)
        self.lm_head = torch.nn.Identity()
        self.calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, input_ids, attention_mask, use_cache, logits_to_keep, return_dict):
        assert not self.training and not torch.is_grad_enabled()
        assert logits_to_keep == 1 and not use_cache and return_dict
        self.calls += 1
        x = torch.eye(5)[input_ids[:, -1]].unsqueeze(1) * 10
        if self.mode == "twice":
            self.lm_head(x)
        if self.mode == "fail":
            raise RuntimeError("fixture")
        if self.mode == "unused":
            return SimpleNamespace(logits=x)
        if self.mode == "outside":
            x[:, :, 0] = 20
        return SimpleNamespace(logits=self.lm_head(x))


def test_native_capture_one_batch_and_full_vocabulary(runtime):
    net = Net("normal").eval()
    record = runtime.capture(net, Tokens(), ROOM, TEXT, width=5)
    assert net.calls == 1 and not net.lm_head._forward_pre_hooks
    assert [s["tokens"] for s in record["scores"]] == [1, 2, 2]
    vote, x = runtime.replay.checked(ROOM, TEXT, record, width=5)
    assert vote.result() == ("off", "preserve")
    assert torch.equal(x, 10 * torch.eye(5, dtype=torch.bfloat16)[1:4])
    net.mode = "outside"
    blocked = runtime.capture(net, Tokens(), ROOM, TEXT, width=5)
    assert runtime.replay.checked(ROOM, TEXT, blocked, width=5)[0].result() is None


@pytest.mark.parametrize("mode,err", [("twice", "layout"), ("fail", "fixture"), ("unused", "missing_native")])
def test_native_hook_removed_on_error(runtime, mode, err):
    net = Net(mode).eval()
    with pytest.raises((ValueError, RuntimeError), match=err):
        runtime.capture(net, Tokens(), ROOM, TEXT, width=5)
    assert not net.lm_head._forward_pre_hooks


def test_reject_wrong_width_or_training(runtime):
    net = Net("normal")
    with pytest.raises(ValueError, match="invalid_local_model"):
        runtime.capture(net, Tokens(), ROOM, TEXT, width=5)
    with pytest.raises(ValueError, match="layout"):
        runtime.capture(net.eval(), Tokens(), ROOM, TEXT, width=4)
    assert not net.lm_head._forward_pre_hooks


def test_require_expected_tokenizer_layout(runtime):
    net = Net("normal").eval()
    tokens = Tokens()
    tokens.padding_side = "right"
    with pytest.raises(ValueError, match="left_padding"):
        runtime.capture(net, tokens, ROOM, TEXT, width=5)
    tokens.padding_side = "left"
    tokens.encode = lambda *args, **kwargs: [1]
    with pytest.raises(ValueError, match="ambiguous_answer_tokens"):
        runtime.capture(net, tokens, ROOM, TEXT, width=5)
    assert net.calls == 0
