import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_scene_mlp import coalesced, plan_for


def batch():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 1, 2],
                        [9, 2, 3, 4, 5, 6], [1, 2, 3, 4, 1, 9]])
    return ids, torch.ones_like(ids)


@pytest.mark.parametrize("mode", ["mask", "no_mask", "duplicate", "padded"])
def test_every_row_including_transitive_prefix(mode):
    ids, masks = batch()
    if mode == "no_mask":
        masks = None
    if mode == "duplicate":
        ids[-1] = ids[1]
    if mode == "padded":
        masks[-1, 0] = 0
    plan = plan_for(ids, masks, minimum=2)
    assert plan.cuts[:3] == ((0, 0), (0, 4), (2, 0))
    assert plan.cuts[3] == ((3, 0) if mode == "padded" else (1, 5))
    h = torch.stack((ids, ids + 1), dim=2).float()
    calls = []

    def mlp(x):
        calls.append(x.numel())
        return x.square() + x

    with torch.inference_mode():
        out = coalesced(mlp, h, plan, verify=True)
    assert calls == [h.numel() - plan.saved * 2]
    assert torch.equal(out, h.square() + h)


@pytest.mark.parametrize("mode", ["different", "training", "ids_shape", "diff_pad", "states_shape"])
def test_unproven_rows_use_original(mode):
    ids, masks = batch()
    x = ids[..., None].float()
    if mode == "ids_shape":
        ids = ids.unsqueeze(2)
    if mode == "diff_pad":
        masks = masks[:-1]
    if mode == "states_shape":
        x = x[:, :-1]
    if mode == "different":
        x[3, 0] = -1
    plan = plan_for(ids, masks, minimum=2)
    calls = []

    def mlp(v):
        calls.append(v is x)
        return v + 1

    with torch.set_grad_enabled(mode == "training"):
        out = coalesced(mlp, x, plan, verify=True)
    assert calls == [True]
    assert torch.equal(out, x + 1)


def test_no_reuse_for_a_matching_suffix_or_a_short_prefix():
    ids, mask = batch()
    assert plan_for(ids[[0, 2]], None, minimum=2) is None
    assert plan_for(ids[:2], mask[:2], minimum=5) is None
    with pytest.raises(ValueError):
        plan_for(ids, mask, minimum=0)
