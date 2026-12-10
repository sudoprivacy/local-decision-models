import pytest
import torch
from torch import nn

from home_fused_mlp import pack_gate_up


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(8, 16, bias=False)
        self.up_proj = nn.Linear(8, 16, bias=False)
        self.down_proj = nn.Linear(16, 8, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_frozen_mlp_keeps_checkpoint_layout_and_observes_parameter_changes():
    layer = SmallMLP().eval().requires_grad_(False)
    x = torch.linspace(-1, 1, 48).reshape(2, 3, 8)
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    original = layer.forward
    with torch.no_grad():
        expected = original(x)
        pack_gate_up(layer)
        assert before.keys() == layer.state_dict().keys()
        for key, value in layer.state_dict().items():
            assert torch.equal(before[key], value)
        assert layer.gate_proj.weight.untyped_storage().data_ptr() == layer.up_proj.weight.untyped_storage().data_ptr()
        torch.testing.assert_close(layer(x), expected)
        layer.up_proj.weight.mul_(0.5)
        torch.testing.assert_close(layer(x), original(x))
        layer.up_proj.weight = nn.Parameter(torch.zeros_like(layer.up_proj.weight), requires_grad=False)
        assert torch.count_nonzero(layer(x)) == 0


def test_pack_requires_plain_inference_layers_and_respects_runtime_hooks():
    layer = SmallMLP().eval()
    with pytest.raises(ValueError):
        pack_gate_up(layer)
    layer.requires_grad_(False)
    pack_gate_up(layer)
    layer.gate_proj.register_forward_hook(lambda _, inputs, result: torch.zeros_like(result))
    with torch.inference_mode():
        assert torch.count_nonzero(layer(torch.ones(2, 8))) == 0
