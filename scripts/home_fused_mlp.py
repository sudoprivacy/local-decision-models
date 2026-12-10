"""Pack the frozen gate and up projections for the office Qwen inference worker."""

from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F


def _plain_projection(module):
    return (type(module) is nn.Linear and module.bias is None
            and not module.weight.requires_grad and module.weight.is_contiguous()
            and not module._forward_pre_hooks and not module._forward_hooks
            and not hasattr(module, "_hf_hook"))


def pack_gate_up(layer):
    gate, up = layer.gate_proj, layer.up_proj
    if (layer.training or not _plain_projection(gate) or not _plain_projection(up)
            or gate.weight.shape != up.weight.shape or gate.weight.device != up.weight.device
            or gate.weight.dtype != up.weight.dtype):
        raise ValueError("Expected matching frozen dense gate and up projections")
    width = gate.out_features
    packed = torch.cat((gate.weight.detach(), up.weight.detach()), dim=0)
    # Keep both checkpoint names and make their tensors views of the packed
    # storage. This avoids retaining two copies of the model's MLP weights.
    gate.weight = nn.Parameter(packed[:width], requires_grad=False)
    up.weight = nn.Parameter(packed[width:], requires_grad=False)
    gate_ptr, up_ptr = gate.weight.data_ptr(), up.weight.data_ptr()
    original = layer.forward

    @wraps(original)
    def forward(x):
        if (layer.training or torch.is_grad_enabled() or layer.gate_proj is not gate or layer.up_proj is not up
                or not _plain_projection(gate) or not _plain_projection(up)
                or gate.weight.data_ptr() != gate_ptr or up.weight.data_ptr() != up_ptr):
            return original(x)
        gate_x, up_x = F.linear(x, packed).split(width, dim=-1)
        return layer.down_proj(layer.act_fn(gate_x) * up_x)

    layer.forward = forward


def enable_fused_mlp(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

    layers = [layer for layer in model.modules() if type(layer) is Qwen3_5MLP]
    if not layers:
        raise ValueError("No native Qwen3.5 MLP layers")
    for layer in layers:
        pack_gate_up(layer)
    return len(layers)
