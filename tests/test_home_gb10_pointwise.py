from types import SimpleNamespace

import home_gb10_pointwise as fast
import home_joint_ballot as joint
import pytest
import torch


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(joint, "_pointwise", type(joint._pointwise)())
    return torch.device("cpu")


@pytest.mark.parametrize(("width", "upper"), [(4096, 2048), (128, 32768)])
def test_row_norm_limits_and_input_alignment(cpu, width, upper):
    x = torch.empty((upper + 1, width), dtype=torch.bfloat16)
    weight = torch.empty(width + 1, dtype=x.dtype if width == 4096 else torch.float32)
    gate = None if width == 4096 else x
    assert not fast._row_eligible(x[:19], weight[:-1], gate)
    with torch.inference_mode():
        for size in (15, 16, 17, upper, upper + 1):
            assert fast._row_eligible(x[:size], weight[:-1], gate) == (16 <= size <= upper)
        if width == 4096:
            assert not fast._row_eligible(x[:19], weight[1:], None)
            misaligned = x.flatten()[1:1 + 19 * width].reshape(19, width)
            assert not fast._row_eligible(misaligned, weight[:-1], None)


def _conv():
    return torch.nn.Conv1d(8192, 8192, 4, padding=3, groups=8192, bias=False, dtype=torch.bfloat16).eval()


def test_conv_plan_does_not_replace_existing_callbacks_or_partial_profiles(cpu):
    ops = SimpleNamespace(device=cpu)
    blocks = [SimpleNamespace(linear_attn=SimpleNamespace(
        conv1d=_conv(), activation="silu", causal_conv1d_fn=None)) for _ in range(24)]
    assert len(fast._conv_plan(ops, blocks)) == 24
    with pytest.raises(ValueError, match="24 GDN"):
        fast._conv_plan(ops, blocks[:-1])
    with pytest.raises(ValueError, match="24 GDN"):
        fast._conv_plan(ops, blocks[1:] + [blocks[1]])
    last = blocks[-1].linear_attn
    last.causal_conv1d_fn = object()
    with pytest.raises(ValueError, match="convolution"):
        fast._conv_plan(ops, blocks)
    last.causal_conv1d_fn = None
    last.conv1d.padding = (1,)
    with pytest.raises(ValueError, match="convolution"):
        fast._conv_plan(ops, blocks)
    assert all(b.linear_attn.causal_conv1d_fn is None for b in blocks)


def test_conv_dispatch_preserves_torch_for_training_and_strided_views(cpu):
    conv = _conv()
    calls = []
    ops = SimpleNamespace(device=cpu, causal_silu=lambda x, w: calls.append(x) or x)
    apply = fast._wrap_conv(ops, conv)
    args = dict(weight=conv.weight.squeeze(1), bias=None, activation="silu", seq_idx=None)
    x = torch.randn(2, 7, 8192, dtype=torch.bfloat16).transpose(1, 2)
    torch.testing.assert_close(apply(x=x, **args), torch.nn.functional.silu(conv(x)[:, :, :7]))
    assert not calls
    with torch.inference_mode():
        assert apply(x=x, **args) is x
        assert apply(x=x.contiguous(), **args).is_contiguous()
        padded = x[:, :, ::2]
        torch.testing.assert_close(apply(x=padded, **args), torch.nn.functional.silu(conv(padded)[:, :, :4]))
        conv.train()
        torch.testing.assert_close(apply(x=x, **args), torch.nn.functional.silu(conv(x)[:, :, :7]))
        for changes in (dict(seq_idx=4), dict(weight=args["weight"].clone()), dict(activation="tanh"), dict(bias=x)):
            with pytest.raises(RuntimeError):
                apply(x=x, **{**args, **changes})
    assert len(calls) == 2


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


@pytest.mark.parametrize("linear", [True, False])
@pytest.mark.parametrize("direction_rows", [1, 3])
def test_direct_prefill_keeps_masks_and_both_residuals(cpu, linear, direction_rows):
    def projection():
        result = torch.nn.Linear(4, 4, bias=False).eval()
        torch.nn.init.eye_(result.weight)
        return result

    masks = []

    def mask(hidden, pad):
        if pad is None:
            return hidden
        masks.append(pad)
        return hidden * pad.unsqueeze(-1)

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if linear:
                self.in_proj_qkv, self.in_proj_z, self.out_proj = projection(), projection(), projection()
            else:
                self.q_proj, self.k_proj, self.v_proj = projection(), projection(), projection()

        def forward(self, hidden_states, attention_mask, **kw):
            h = mask(hidden_states, attention_mask)
            if linear:
                assert kw == {"cache_params": None}
                return self.out_proj(self.in_proj_qkv(h) + self.in_proj_z(h) + h)
            assert kw == {"position_embeddings": "pos", "past_key_values": None}
            return self.q_proj(hidden_states) + self.k_proj(hidden_states) + self.v_proj(hidden_states) + h, None

    block = SimpleNamespace(input_layernorm=projection(), post_attention_layernorm=projection(), mlp=projection())
    attn = Attention().eval()
    setattr(block, "linear_attn" if linear else "self_attn", attn)

    def lane(count, n):
        x = torch.arange(count * n * 4, dtype=torch.float32).reshape(count, n, 4)
        pad = torch.ones(count, n)
        pad[:, 0] = 0
        return x, {"attention_mask": pad, "position_embeddings": "pos", "past_key_values": None}

    left, right = lane(2, 3), lane(direction_rows, 5)

    def native(x, **kw):
        y = block.input_layernorm(x)
        if linear:
            y = attn(y, kw["attention_mask"], cache_params=kw["past_key_values"])
        else:
            y = attn(y, **kw)[0]
        value = x + y
        return value + block.mlp(block.post_attention_layernorm(value))

    def discarded(*args, **kw):
        pytest.fail("re-entered dummy decoder computation")

    with torch.inference_mode():
        expected = [native(x, **kw) for x, kw in (left, right)]
        masks.clear()
        modules = (block.input_layernorm, block.post_attention_layernorm, block.mlp)
        bindings = [(m, m.forward) for m in modules]
        joint.install_pointwise(bindings)
        checks = []
        args = torch, block, discarded, [], left, right, ("member", "default")
        actual = joint._combine(*args, gdn_mask=mask, checks=checks, paired_prefill=True)
        joint._verify_inputs(torch, checks)
        assert len(masks) == 2 and masks[0] is left[1]["attention_mask"] and masks[1] is right[1]["attention_mask"]
        for x, y in zip(actual, expected, strict=True):
            assert torch.equal(x, y)
        assert all(m.forward is f for m, f in bindings)
        if linear:
            assert "forward" not in vars(attn.out_proj)
            with pytest.raises(RuntimeError, match="mask preparation"):
                joint._combine(*args, paired_prefill=True)
        block.post_attention_layernorm.forward = lambda x: x
        with pytest.raises(RuntimeError, match="override"):
            joint._combine(*args, gdn_mask=mask, checks=[], paired_prefill=True)
