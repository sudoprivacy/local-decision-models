from types import SimpleNamespace

import home_gb10_pointwise as fast
import home_joint_ballot as joint
import pytest
import torch


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(joint, "_pointwise", type(joint._pointwise)())
    return torch.device("cpu")


def test_forward_interception_restores_only_registered_layers(cpu):
    module = torch.nn.Identity()
    def registered(x):
        return x + 1

    joint.install_pointwise([(module, registered)])
    with pytest.raises(ValueError, match="fault"):
        with joint._forward(module, lambda x: 3):
            assert module(0) == 3
            with pytest.raises(RuntimeError, match="overridden"):
                with joint._forward(module, lambda x: x):
                    pytest.fail("nested overrides are not allowed")
            raise ValueError("fault")
    assert module.forward is registered and module(0) == 1
    module.forward = lambda x: 10
    with pytest.raises(RuntimeError, match="overridden"):
        with joint._forward(module, registered):
            pytest.fail("unexpected layer modification")
    del module.forward
    with pytest.raises(RuntimeError, match="overridden"):
        with joint._forward(module, registered):
            pytest.fail("missing registered override")


def test_install_does_not_replace_existing_forwards(cpu):
    first, other = torch.nn.Identity(), torch.nn.Identity()
    other.forward = lambda x: 1
    with pytest.raises(RuntimeError):
        joint.install_pointwise([(first, abs), (other, abs)])
    assert not joint._pointwise and "forward" not in vars(first) and other(0) == 1


def test_layout_rejects_strides_empty_views_negative_bits_and_wrong_types(cpu):
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert fast._layout(x, cpu, x.dtype)
    for y in (x.T, x[:, :3], x[:0], x._neg_view(), x.float()):
        assert not fast._layout(y, cpu, x.dtype)
    assert not fast._layout(x, torch.device("cuda:0"), x.dtype)


@pytest.mark.parametrize("gated", [False, True])
def test_wrappers_preserve_input_contract_and_native_fallback(cpu, gated):
    width = 128 if gated else 4096
    x = torch.ones(2, width, dtype=torch.bfloat16)
    y = torch.ones_like(x) if gated else None
    weight = torch.ones(width, dtype=torch.float32 if gated else x.dtype)
    layer = SimpleNamespace(training=False, weight=weight, eps=0.001, variance_epsilon=0.002,
                            forward=lambda *args: args)
    ops = SimpleNamespace(device=cpu, norm=lambda *args: args)
    forward = fast._wrap_norm(ops, layer, gated)
    assert len(forward(x, y)) == (2 if gated else 1)
    with torch.no_grad():
        res = forward(x, y)
        assert res[0] is x and res[1] is weight and res[2] == (0.002 if gated else 0.001) and res[3] is y
        if gated:
            assert len(forward(x)) == 2
            assert len(forward(x, y[:, :1])) == 2
        assert len(forward(x.float(), y)) == (2 if gated else 1)
        layer.training = True
        assert len(forward(x, y)) == (2 if gated else 1)


def test_mlp_does_not_rerun_projections_when_product_layout_is_unsupported(cpu):
    calls = []

    def project(x):
        calls.append(1)
        return x.T

    ops = SimpleNamespace(device=cpu, multiply=lambda *_: pytest.fail("strided input"))
    layer = SimpleNamespace(training=False, forward=lambda x: x, gate_proj=project, up_proj=project,
                            act_fn=torch.nn.SiLU(), down_proj=lambda x: x)
    forward = fast._wrap_mlp(ops, layer)
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    assert forward(x) is x and not calls
    with torch.inference_mode():
        assert torch.equal(forward(x), layer.act_fn(x.T) * x.T)
        assert len(calls) == 2


def test_plan_requires_all_exact_layer_types_before_installation(cpu):
    class RMS(torch.nn.Module):
        def __init__(self, dtype):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(128, dtype=dtype))

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.act_fn = torch.nn.SiLU()

    classes = SimpleNamespace(Qwen3_5RMSNorm=RMS, Qwen3_5RMSNormGated=RMS, Qwen3_5MLP=MLP)
    ops = SimpleNamespace(device=cpu)
    blocks = []
    for i in range(32):
        block = SimpleNamespace(input_layernorm=RMS(torch.bfloat16).eval(),
                                post_attention_layernorm=RMS(torch.bfloat16).eval(), mlp=MLP().eval())
        if i % 4 != 3:
            block.linear_attn = SimpleNamespace(norm=RMS(torch.float32).eval())
        blocks.append(block)
    bindings = fast._plan(ops, blocks, classes, torch.nn.SiLU)
    assert len(bindings) == 120 and not joint._pointwise
    with pytest.raises(ValueError, match="unmodified"):
        fast._plan(ops, blocks[:-1], classes, torch.nn.SiLU)
    with pytest.raises(ValueError, match="unmodified"):
        fast._plan(ops, blocks[:1] + blocks[:1] + blocks[2:], classes, torch.nn.SiLU)
    with pytest.raises(ValueError, match="activation"):
        fast._plan(ops, blocks, classes, torch.nn.ReLU)
    blocks[-1].mlp.act_fn.forward = lambda _: None
    with pytest.raises(ValueError, match="activation"):
        fast._plan(ops, blocks, classes, torch.nn.SiLU)
    assert all("forward" not in vars(m) for m, _ in bindings)
    blocks[0].linear_attn.norm.bfloat16()
    with pytest.raises(ValueError, match="gated"):
        fast._plan(ops, blocks, classes, torch.nn.SiLU)
