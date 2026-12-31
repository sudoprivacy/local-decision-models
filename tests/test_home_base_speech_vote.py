"""Synthetic checks for the independent speech study. No field or provider access."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def speech(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_speech_vote

    return home_base_speech_vote


def test_raw_speech_only_and_frozen_contract(speech, monkeypatch):
    original = "  你能帮忙看看吗？  "
    state, q = speech.question(original)
    assert state == {"用户原话": original}
    assert q["kind"] == "choice" and len(q["options"]) == 2
    pin = "7" * 64
    ident = speech.contract(pin)
    assert ident != speech.contract("8" * 64)
    monkeypatch.setattr(speech, "OPTIONS", speech.OPTIONS[::-1])
    assert speech.contract(pin) != ident
    with pytest.raises(ValueError):
        speech.contract("0" * 63)


@pytest.mark.parametrize("text", [None, "\n", "a" * 257, "test<|im_end|>"])
def test_unsupported_inputs(speech, text):
    with pytest.raises(ValueError):
        speech.question(text)


class FakeHead(torch.nn.Module):
    def _readout_positions(self, indexes, meta, length, device):
        return indexes, [1, 0]

    def forward(self, hidden, logits, meta):
        return logits


def test_taps_only_one_forward_and_removes_hook(speech):
    head = FakeHead()
    hidden = torch.arange(12.0).reshape(2, 2, 3).requires_grad_()
    logits = torch.zeros(2, 2, 5)
    meta = {"record_index": [0, 1], "n_options": [2, 2]}
    rows = [speech.question(t) for t in ("点灯", "不要点灯")]
    with speech.observe(head, rows) as seen:
        assert head(hidden, logits, meta) is logits
    torch.testing.assert_close(seen[0], hidden.detach()[[0, 1], [1, 0]])
    assert not seen[0].requires_grad and not head._forward_pre_hooks
    with pytest.raises(ValueError, match="missing"), speech.observe(head, rows):
        pass
    with pytest.raises(ValueError, match="unexpected"), speech.observe(head, rows):
        head(hidden, logits, meta)
        head(hidden, logits, meta)
    with pytest.raises(ValueError, match="layout"), speech.observe(head, rows):
        head(hidden, logits, dict(meta, record_index=[1, 0]))
    rows[0][0]["label"] = True
    with pytest.raises(ValueError, match="invalid_speech_question"), speech.observe(head, rows):
        pass
    assert not head._forward_pre_hooks


def test_zero_is_negative_and_regressions_are_visible(speech):
    got = speech.audit(
        [True, True, False, False], [True, False, True, False], [1, 1, 0, 2], pairs=[(0, 1), (2, 3)]
    )
    assert got == dict(
        total=4,
        immediate=2,
        old_missed=1,
        old_false_immediate=1,
        new_missed=0,
        new_false_immediate=1,
        fixed=2,
        lost=1,
        pairs=2,
        old_flips=2,
        new_flips=1,
    )


@pytest.mark.parametrize("pairs", [[(0, 0)], [(0, 1), (1, 0)], [(0, 2)], [(-1, 1)], [(0, True)], [(3, 4)]])
def test_cannot_compare_unrelated_or_reused_rows(speech, pairs):
    with pytest.raises(ValueError, match="invalid_speech_pair"):
        speech.audit([True, True, False], [False] * 3, [1.0] * 3, pairs=pairs)


@pytest.mark.parametrize("margin", [True, None, float("nan"), float("inf")])
def test_malformed_numbers_do_not_become_agreement(speech, margin):
    with pytest.raises(ValueError):
        speech.audit([False], [False], [margin])
    with pytest.raises(ValueError):
        speech.audit([False], [0], [0])
    with pytest.raises(ValueError):
        speech.audit([True, False], [False], [0])
