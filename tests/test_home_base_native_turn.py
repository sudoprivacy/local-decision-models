"""Small deterministic local models for the native, single-token task/role questions."""

from dataclasses import replace
from types import SimpleNamespace

import home_base_native_turn as native
import pytest
import torch

from ldm import home_base as home

ROOM = home.Room("合成房间", (home.Device("桌灯", "lamp"), home.Device("顶灯", "lamp")))
TEXT = "桌灯照旧，把顶灯打开"
OTHER = "把顶灯关掉，桌灯不用动"


class Tokenizer:
    padding_side = "left"

    def encode(self, c, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) - 64]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert [v["role"] for v in messages] == ["system", "user"]
        return "<|im_start|>" * 3 + messages[-1]["content"] + "<think>\n\n</think>\n\n"

    def __call__(self, prompts, **kwargs):
        assert kwargs == dict(return_tensors="pt", add_special_tokens=False, padding=True)
        ids = torch.tensor([[1, k] for k in [1, 3, 1, 1, 2, 3][: len(prompts)]])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 6)
        self.calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, input_ids, attention_mask, logits_to_keep, use_cache, return_dict):
        assert not torch.is_grad_enabled() and not self.training
        assert logits_to_keep == 1 and not use_cache and return_dict
        self.calls += 1
        return SimpleNamespace(logits=torch.eye(6)[input_ids[:, -1]].unsqueeze(1))


def test_no_room_state_or_reference_answer_in_questions():
    names, group = native.questions(ROOM, TEXT)
    assert names == ("桌灯", "顶灯")
    assert len(group) == 3
    for question in group:
        assert question[-1]["content"].count(TEXT) == 1
        assert ROOM.name not in str(question)
    assert "桌灯" in group[1][-1]["content"].replace(TEXT, "")
    assert "顶灯" in group[2][-1]["content"].replace(TEXT, "")
    assert native.questions(ROOM, OTHER)[0] == names[::-1]


def test_one_forward_preserves_reading_order_and_binds_every_answer():
    net = Model().eval()
    receipts, elapsed = native.capture(net, Tokenizer(), ROOM, [TEXT, OTHER])
    assert net.calls == 1 and elapsed > 0
    assert native.decode(ROOM, TEXT, receipts[0]).roles() == (("桌灯", "preserve"), ("顶灯", "on"))
    assert native.decode(ROOM, OTHER, receipts[1]).roles() == (("顶灯", "off"), ("桌灯", "preserve"))
    with pytest.raises(ValueError, match="receipt"):
        native.decode(ROOM, TEXT, receipts[1])


@pytest.mark.parametrize("code", [None, "B", "C", "D", "E"])
def test_only_current_directive_can_pass(code):
    (row,) = native.capture(Model().eval(), Tokenizer(), ROOM, [TEXT])[0]
    opinion = native.decode(ROOM, TEXT, dict(row, choices=[code, "D", "A"]))
    assert not opinion.roles()
    assert replace(opinion, task="now").roles() == (("桌灯", "withdraw"), ("顶灯", "on"))


@pytest.mark.parametrize("choices", [["A", "B", None], ["A", "C", "D"], ["A", "B", "E"], ["A", None, "B"]])
def test_never_guess_missing_roles(choices):
    (row,) = native.capture(Model().eval(), Tokenizer(), ROOM, [TEXT])[0]
    assert not native.decode(ROOM, TEXT, dict(row, choices=choices)).roles()


@pytest.mark.parametrize("choices", [["A", "B"], ["A", "C", 1], ["A", "B", "AB"], "ABC"])
def test_invalid_receipt(choices):
    (row,) = native.capture(Model().eval(), Tokenizer(), ROOM, [TEXT])[0]
    with pytest.raises(ValueError, match="receipt"):
        native.decode(ROOM, TEXT, dict(row, choices=choices))


def test_unique_global_vocabulary_winner_required():
    x = torch.tensor([[[0.0, 8, 7, 1, 1, 2]], [[9.0, 8, 7, 1, 1, 2]], [[0.0, 8, 8, 1, 1, 2]]])
    ids = [1, 2, 3, 4, 5]
    assert native._winners(x, ids, 3) == ["A", None, None]
    x[1, 0, 4] = float("nan")
    with pytest.raises(ValueError, match="logits"):
        native._winners(x, ids, 3)


@pytest.mark.parametrize("raw", ["打开桌灯", "打开桌灯和顶灯<|im_end|>", "桌灯，顶灯" * 100])
def test_no_unsupported_prompt(raw):
    with pytest.raises(ValueError):
        native.questions(ROOM, raw)


def test_rejects_malformed_template_mask_and_alphabet(monkeypatch):
    model = Model().eval()
    tk = Tokenizer()
    with pytest.raises(ValueError, match="batch"):
        native.capture(model, tk, ROOM, [])
    with monkeypatch.context() as m:
        m.setattr(tk, "apply_chat_template", lambda *a, **k: "incomplete")
        with pytest.raises(ValueError, match="template"):
            native.capture(model, tk, ROOM, [TEXT])
    with monkeypatch.context() as m:
        m.setattr(tk, "encode", lambda *a, **k: [1])
        with pytest.raises(ValueError, match="alphabet"):
            native.capture(model, tk, ROOM, [TEXT])
    with monkeypatch.context() as m:
        m.setattr(
            Tokenizer,
            "__call__",
            lambda *a, **k: dict(input_ids=torch.ones(3, 2), attention_mask=torch.zeros(3, 2)),
        )
        with pytest.raises(ValueError, match="input"):
            native.capture(model, tk, ROOM, [TEXT])
    assert not model.calls
