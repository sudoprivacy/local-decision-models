"""Opt-in CUDA kernels for the pinned residential Qwen3.5 GB10 worker.

Keep the reduction order, matmul shapes, adapter selection, input checks and
both precision boundaries in gated RMSNorm. Causal convolution is a separate
opt-in and uses the same BF16 SiLU table as the feed-forward path.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

KERNELS = r"""
typedef unsigned short Bf16;
__device__ __forceinline__ float mul_ieee(float a, float b){
    float c;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}
__device__ __forceinline__ float unpack(Bf16 v) {
    return __uint_as_float(((unsigned)v) << 16);
}
__device__ __forceinline__ Bf16 cast(float x) {
    unsigned v=__float_as_uint(x);
    if ((v&0x7fffffffU)>0x7f800000U) return 0x7fff;
    return ((v+0x7fffU+((v>>16)&1U))>>16);
}
extern "C" __global__ void squares(const Bf16 *x, float *y, int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    float a=unpack(x[i]);
    y[i]=mul_ieee(a,a);
}
extern "C" __global__ void apply(const Bf16 *x, const float* rs, const Bf16 *w, Bf16 *out, int width, int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    float a=mul_ieee(unpack(x[i]),rs[i/width]);
    out[i]=cast(mul_ieee(a,__fadd_rn(1.f,unpack(w[i%width]))));
}
extern "C" __global__ void gated(const Bf16 *x, const float* rs, const float *w, Bf16 *out, int width, int n, const Bf16 *g, const float* gate_table) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    float a=unpack(cast(mul_ieee(unpack(x[i]),rs[i/width])));
    float t=mul_ieee(a,w[i%width]);
    float gate=gate_table[g[i]];
    out[i]=cast(mul_ieee(t,gate));
}
extern "C" __global__ void product(const Bf16 *x, const Bf16 *w, Bf16 *out, int n, const Bf16* gate_table) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    float gate=unpack(gate_table[x[i]]);
    out[i]=cast(mul_ieee(unpack(w[i]),gate));
}
extern "C" __global__ void causal_silu(const Bf16 *x, const Bf16 *w, Bf16 *out, const Bf16 *act,
                                      int length, int width, int n, int channels_last) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    int c=channels_last ? i%width : (i/length)%width;
    int t=channels_last ? (i/width)%length : i%length;
    int stride=channels_last ? width : 1;
    float v=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        int back=3-j;
        if (t>=back) v=__fmaf_rn(unpack(x[i-back*stride]),unpack(w[4*c+j]),v);
    }
    // Conv1d rounds before SiLU. Never read into the preceding batch item.
    out[i]=act[cast(v)];
}
"""


# Each lane sums groups of four FP32 squares in strided order, then
# combines its four accumulators before the warp reduction. The 128-wide
# gate also rounds the normalized value to BF16 before applying its weight.
ROW_NORMS = r"""
__device__ __forceinline__ float norm_reduce(float t) {
    #pragma unroll
    for (int i=16; i>0; i>>=1) t=__fadd_rn(t,__shfl_down_sync(0xffffffff,t,i));
    return __shfl_sync(0xffffffff,t,0);
}
extern "C" __global__ void gate_row(const Bf16 *x, const float *w, Bf16 *out, const Bf16 *g, const float* gate_table, float eps, int n) {
    int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=n)return;
    int i=128*row+lane*4;
    float t=0.f;
    float a[4];
    #pragma unroll
    for(int j=0;j<4;++j){
        a[j]=unpack(x[i+j]);
        t=__fadd_rn(t,mul_ieee(a[j],a[j]));
    }
    float rs=rsqrtf(__fadd_rn(mul_ieee(norm_reduce(t),1.f/128),eps));
    #pragma unroll
    for(int j=0;j<4;++j){
        float v=unpack(cast(mul_ieee(a[j],rs)));
        out[i+j]=cast(mul_ieee(mul_ieee(v,w[lane*4+j]),gate_table[g[i+j]]));
    }
}
extern "C" __global__ void norm_row(const Bf16 *x, const Bf16 *w, Bf16 *out, float eps, int n) {
    int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=n)return;
    const auto* src=reinterpret_cast<const uint2*>(x)+1024*row+lane;
    const auto* weight=reinterpret_cast<const uint2*>(w)+lane;
    auto* dst=reinterpret_cast<uint2*>(out)+1024*row+lane;
    float sums[4]={};
    #pragma unroll 4
    for(int j=0;j<32;++j){
        uint2 a=src[j*32];
        #pragma unroll
        for(int k=0;k<4;++k){
            float v=unpack(reinterpret_cast<const Bf16*>(&a)[k]);
            sums[k]=__fadd_rn(sums[k],mul_ieee(v,v));
        }
    }
    float t=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[1]),sums[2]),sums[3]);
    float rs=rsqrtf(__fadd_rn(mul_ieee(norm_reduce(t),1.f/4096),eps));
    #pragma unroll 4
    for(int j=0;j<32;++j){
        uint2 a=src[j*32],b=weight[j*32],z;
        #pragma unroll
        for(int k=0;k<4;++k){
            float v=unpack(reinterpret_cast<const Bf16*>(&a)[k]);
            float wt=unpack(reinterpret_cast<const Bf16*>(&b)[k]);
            reinterpret_cast<Bf16*>(&z)[k]=cast(mul_ieee(mul_ieee(v,rs),__fadd_rn(1.f,wt)));
        }
        dst[j*32]=z;
    }
}
"""


def _row_eligible(x, weight, gate):
    # The FP32 mean uses a different reduction tree for short inputs.
    # Only handle inference shapes tested against this exact GB10 build.
    if not torch.is_inference_mode_enabled() or torch.is_autocast_enabled():
        return False
    if gate is None:
        return (x.size(-1) == 4096 and 16 <= x.numel() // 4096 <= 2048
                and x.data_ptr() % 8 == 0 and weight.data_ptr() % 8 == 0)
    return x.size(-1) == 128 and 16 <= x.numel() // 128 <= 32768


def _layout(x, device, dtype):
    return (x.device == device and x.dtype == dtype and x.layout == torch.strided
            and x.is_contiguous() and not x.is_neg() and not x.is_conj()
            and 0 < x.numel() < 2**31)


class _Kernels:
    def __init__(self, cp, device, *, row_norms=False):
        self.device = device
        self.cp = cp
        self.stream_id = None
        # Index by unsigned BF16 bits. Use torch's own evaluation of every SiLU
        # input, once per worker. GDN takes FP32 SiLU, MLP rounds it to BF16.
        grid = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        self.full = torch.nn.functional.silu(grid.float())
        self.rounded = torch.nn.functional.silu(grid)
        self.row_norms = row_norms
        code = KERNELS + ROW_NORMS if row_norms else KERNELS
        self.module = cp.RawModule(code=code, options=("--std=c++17", "--ftz=false"))
        self.squares, self.apply, self.gated, self.product = (
            self.module.get_function(name) for name in ("squares", "apply", "gated", "product")
        )

        if row_norms:
            self.regular = self.module.get_function("norm_row")
            self.gated_row = self.module.get_function("gate_row")

    def _torch_stream(self):
        # The serial worker can borrow another thread for a paired score.
        # The active torch stream, not the CuPy default, owns every buffer.
        active = torch.cuda.current_stream(self.device)
        if self.stream_id != active.cuda_stream:
            self.stream = self.cp.cuda.Stream.from_external(active)
            self.stream_id = active.cuda_stream
        return self.stream

    def launch(self, kernel, x, *args):
        values = tuple(np.int32(v) if type(v) is int else np.uint64(v.data_ptr()) for v in (x, *args))
        kernel(((x.numel() + 255) // 256,), (256,), values, stream=self._torch_stream())

    def _row_norm(self, x, weight, eps, gate):
        # One warp owns the whole row. Reuse only the requesting torch
        # stream, including when scoring a pair from the worker thread.
        out = torch.empty_like(x)
        if gate is None:
            args, kernel, warps = (x, weight, out), self.regular, 4
        else:
            args, kernel, warps = (x, weight, out, gate, self.full), self.gated_row, 8
        rows = x.numel() // x.size(-1)
        ptrs = tuple(np.uint64(v.data_ptr()) for v in args)
        kernel(((rows + warps - 1) // warps,), (warps * 32,), (*ptrs, np.float32(eps), np.int32(rows)),
               stream=self._torch_stream())
        return out

    def norm(self, x, weight, eps, gate=None):
        if self.row_norms and _row_eligible(x, weight, gate):
            return self._row_norm(x, weight, eps, gate)
        width = x.size(-1)
        sq = torch.empty_like(x, dtype=torch.float32)
        self.launch(self.squares, x, sq, x.numel())
        inv = torch.rsqrt(sq.mean(-1, keepdim=True) + eps)
        out = torch.empty_like(x)
        if gate is None:
            self.launch(self.apply, x, inv, weight, out, width, x.numel())
        else:
            self.launch(self.gated, x, inv, weight, out, width, x.numel(), gate, self.full)
        return out

    def multiply(self, x, y):
        out = torch.empty_like(x)
        self.launch(self.product, x, y, out, x.numel(), self.rounded)
        return out

    def causal_silu(self, x, weight):
        # Shape is always [batch, channels, time]. Accept the transposed
        # projection and a contiguous cache continuation without reordering.
        out = torch.empty_like(x)
        self.launch(self.causal, x, weight, out, self.rounded, x.size(2), x.size(1), x.numel(),
                    int(x.transpose(1, 2).is_contiguous()))
        return out


def _wrap_conv(ops, conv):
    def apply(*, x, weight, bias, activation, seq_idx):
        if (seq_idx is not None or activation not in ("silu", "swish") or bias is not None
                or weight.data_ptr() != conv.weight.data_ptr() or weight.shape != (conv.groups, 4)):
            raise RuntimeError("Unexpected GDN convolution arguments")
        if (not torch.is_inference_mode_enabled() or torch.is_autocast_enabled() or conv.training
                or x.ndim != 3 or x.size(1) != conv.groups
                or not _layout(weight, ops.device, torch.bfloat16)
                or not (_layout(x, ops.device, torch.bfloat16)
                        or _layout(x.transpose(1, 2), ops.device, torch.bfloat16))):
            return torch.nn.functional.silu(conv(x)[:, :, :x.size(-1)])
        return ops.causal_silu(x, weight)
    return apply


def _conv_plan(ops, blocks):
    plan = []
    for block in blocks:
        if not hasattr(block, "linear_attn"):
            continue
        layer = block.linear_attn
        conv = layer.conv1d
        if (layer.causal_conv1d_fn is not None or layer.activation not in ("silu", "swish")
                or type(conv) is not torch.nn.Conv1d or conv.bias is not None
                or conv.training or conv.padding_mode != "zeros" or conv.padding != (3,)
                or conv.kernel_size != (4,) or conv.dilation != (1,) or conv.stride != (1,)
                or not (conv.in_channels == conv.out_channels == conv.groups == 8192)
                or "forward" in vars(conv) or conv._forward_hooks or conv._forward_pre_hooks
                or not _layout(conv.weight, ops.device, torch.bfloat16)):
            raise ValueError("Unexpected GDN causal convolution")
        plan.append((layer, _wrap_conv(ops, conv)))
    if len(plan) != 24 or len({id(layer) for layer, _ in plan}) != 24:
        raise ValueError("Expected 24 GDN convolutions")
    return plan


def _check_conv(ops, conv):
    generator = torch.Generator(device=ops.device).manual_seed(2555)
    for length, channels_last in ((177, True), (88, False)):
        x = torch.randn((2, length, conv.groups), dtype=torch.bfloat16, generator=generator,
                        device=ops.device).transpose(1, 2)
        if not channels_last:
            x = x.contiguous()
        reference = torch.nn.functional.silu(conv(x)[:, :, :length])
        actual = ops.causal_silu(x, conv.weight.squeeze(1))
        if not torch.equal(reference.view(torch.int16), actual.view(torch.int16)):
            raise ValueError("GB10 convolution startup comparison failed")


def _wrap_norm(ops, layer, gated):
    original = layer.forward
    dtype = torch.float32 if gated else torch.bfloat16
    width = 128 if gated else 4096

    def forward(hidden_states, gate=None):
        x = hidden_states
        if (not torch.is_grad_enabled() and not layer.training
                and x.ndim >= 2 and x.shape[-1] == width and layer.weight.shape == (width,)
                and _layout(x, ops.device, torch.bfloat16) and _layout(layer.weight, ops.device, dtype)
                and ((not gated and gate is None) or
                     (gated and gate is not None and gate.shape == x.shape
                      and _layout(gate, ops.device, torch.bfloat16)))):
            eps = layer.variance_epsilon if gated else layer.eps
            return ops.norm(x, layer.weight, eps, gate)
        return original(x, gate) if gated else original(x)

    return forward


def _wrap_mlp(ops, layer):
    original = layer.forward

    def forward(x):
        if torch.is_grad_enabled() or layer.training or not _layout(x, ops.device, torch.bfloat16):
            return original(x)
        a, b = layer.gate_proj(x), layer.up_proj(x)
        if (a.shape == b.shape and _layout(a, ops.device, torch.bfloat16)
                and _layout(b, ops.device, torch.bfloat16)):
            return layer.down_proj(ops.multiply(a, b))
        return layer.down_proj(layer.act_fn(a) * b)

    return forward


def _self_test(ops, block):
    generator = torch.Generator(device=ops.device).manual_seed(2452)

    def sample(width):
        return torch.randn((37, width), dtype=torch.bfloat16, generator=generator, device=ops.device)

    def check(native, actual):
        if not torch.equal(native.view(torch.int16), actual.view(torch.int16)):
            raise ValueError("GB10 startup comparison failed")

    rms, gated = block.input_layernorm, block.linear_attn.norm
    x, y, v = sample(4096), sample(128), sample(128)
    v[0, :4] = torch.tensor([-88.5, -88, -87.5, -86.5], device=ops.device)
    check(rms(x), ops.norm(x, rms.weight, rms.eps))
    check(gated(y, v), ops.norm(y, gated.weight, gated.variance_epsilon, v))
    a, b = sample(12288), sample(12288)
    a.mul_(32)
    check(block.mlp.act_fn(a) * b, ops.multiply(a, b))
    check(block.mlp(x), _wrap_mlp(ops, block.mlp)(x))


def _plan(ops, blocks, q, silu_type):
    # Check all modules before mutating any of them. Pair scoring temporarily
    # intercepts a subset of these same forwards and restores the exact callable.
    bindings = []
    for block in blocks:
        for norm in (block.input_layernorm, block.post_attention_layernorm):
            if type(norm) is not q.Qwen3_5RMSNorm or norm.weight.dtype != torch.bfloat16:
                raise ValueError("Unexpected input or residual normalization")
            bindings.append((norm, _wrap_norm(ops, norm, False)))
        if hasattr(block, "linear_attn"):
            n = block.linear_attn.norm
            if type(n) is not q.Qwen3_5RMSNormGated or n.weight.dtype != torch.float32:
                raise ValueError("Unexpected gated normalization")
            bindings.append((n, _wrap_norm(ops, n, True)))
        mlp = block.mlp
        if (type(mlp) is not q.Qwen3_5MLP or type(mlp.act_fn) is not silu_type or "forward" in vars(mlp.act_fn)
                or mlp.act_fn._forward_hooks or mlp.act_fn._forward_pre_hooks):
            raise ValueError("Unexpected feed-forward activation")
        bindings.append((mlp, _wrap_mlp(ops, mlp)))
    if (len(bindings) != 120 or len({id(m) for m, _ in bindings}) != len(bindings)
            or any(m.training or "forward" in vars(m) for m, _ in bindings)):
        raise ValueError("Expected an unmodified residential decoder")
    return bindings


def enable_pointwise(adapters, *, causal_conv=False, row_norms=False):
    """Require the registered single-device inference profile before installing."""
    import cupy
    from compare_room_prefix import _SOURCE
    from home_joint_ballot import install_pointwise
    from transformers.activations import SiLUActivation
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    model = adapters.model
    if (not adapters.paired_prefill or model.training or torch.__version__ != "2.11.0+cu130"
            or cupy.__version__ != "14.0.1" or hashlib.sha256(Path(q.__file__).read_bytes()).hexdigest() != _SOURCE):
        raise ValueError("Unexpected pointwise inference profile")
    blocks = model.get_base_model().model.language_model.layers
    device = next(model.parameters()).device
    if (device.type != "cuda" or device.index != 0 or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(device) != "NVIDIA GB10"
            or any(p.device != device for p in model.parameters())):
        raise ValueError("Expected a single GB10 with a resident model")
    with torch.cuda.device(device), torch.inference_mode():
        ops = _Kernels(cupy, device, row_norms=row_norms)
        bindings = _plan(ops, blocks, q, SiLUActivation)
        _self_test(ops, next(b for b in blocks if hasattr(b, "linear_attn")))
        plan = []
        if causal_conv:
            plan = _conv_plan(ops, blocks)
            ops.causal = ops.module.get_function("causal_silu")
            _check_conv(ops, plan[0][0].conv1d)
        torch.cuda.synchronize(device)
    install_pointwise(bindings)
    for layer, fn in plan:
        layer.causal_conv1d_fn = fn
