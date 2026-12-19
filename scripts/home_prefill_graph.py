# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional prefill for up to four office Qwen3.5 decision rows.

Adapted from Transformers 5.8.1. The chunk-local row recurrence replays the
original PyTorch operations in a CUDA graph or a checked GB10 kernel. Other shapes and cache modes use Transformers.
"""

import hashlib
import inspect
import logging
import sys
from functools import partial

import numpy as np
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    l2norm,
    torch_chunk_gated_delta_rule,
)


def _update_rows(attn):
    for index in range(1, attn.shape[-1]):
        row = attn[..., index, :index].clone()
        sub = attn[..., :index, :index].clone()
        attn[..., index, :index] = row + (row.unsqueeze(-1) * sub).sum(-2)


class _RowGraphs:
    """Share captures across layers of one serial inference worker."""

    def __init__(self):
        self.entries = {}

    def __call__(self, attn):
        current = torch.cuda.current_stream(attn.device)
        key = (attn.device, current.cuda_stream, attn.dtype, attn.shape)
        if key not in self.entries:
            if len(self.entries) >= 12 or not attn.is_contiguous():
                _update_rows(attn)
                return
            with torch.cuda.device(attn.device):
                static = torch.empty_like(attn)
                static.copy_(attn)
                side = torch.cuda.Stream(device=attn.device)
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    _update_rows(static)
                current.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    _update_rows(static)
            self.entries[key] = static, graph
        static, graph = self.entries[key]
        static.copy_(attn)
        graph.replay()
        attn.copy_(static)


class _FusedRowUpdate:
    """One block per chunk on the validated GB10 runtime."""

    def __init__(self, cupy):
        self.cupy = cupy
        self.kernel = cupy.RawKernel(_ROW_KERNEL, "update_chunk_rows", options=("--std=c++17",))
        self.pack_kernel = cupy.RawKernel(_PACK_KERNEL, "pack_inputs", options=("--std=c++17",))
        self.other_shapes = _RowGraphs()

    def pack(self, query, key, value, beta, padded):
        # Only the original BF16 scoring layout qualifies. Value is normally
        # a strided view of the convolution result. Keep its three strides.
        batch, length, heads, width = query.shape
        if (not 1 <= batch <= 4 or not 1 <= length <= 2048 or (heads, width) != (32, 128)
                or padded != (length + 63) // 64 * 64 or key.shape != query.shape or value.shape != query.shape
                or beta.shape != query.shape[:-1] or not query.is_contiguous() or not key.is_contiguous()
                or not beta.is_contiguous() or value.stride(-1) != 1 or not query.is_cuda
                or any(x.device != query.device or x.dtype != torch.bfloat16 or x.is_neg()
                       for x in (query, key, value, beta))):
            return None
        buffers = query.new_empty((4, batch, heads, padded, width), dtype=torch.float32)
        cupy = self.cupy
        with cupy.cuda.Device(query.device.index):
            stream = cupy.cuda.Stream.from_external(torch.cuda.current_stream(query.device))
            with stream:
                # Transfer pointers on the current PyTorch stream, not tensor contents.
                args = tuple(np.uint64(x.data_ptr()) for x in (query, key, value, beta, buffers))
                args += (np.int32(length), np.int32(padded), *(np.int64(d) for d in value.stride()[:3]),
                         np.float32(1 / width**0.5))
                self.pack_kernel((padded, heads, batch), (width,), args, stream=stream)
        return buffers.unbind(0)

    def __call__(self, attn, decay=None):
        if attn.dtype != torch.float32 or attn.shape[-2:] != (64, 64) or not attn.is_contiguous():
            if decay is not None:
                raise ValueError("Expected a contiguous GB10 chunk matrix")
            self.other_shapes(attn)
            return
        if decay is not None and (decay.shape != attn.shape or decay.device != attn.device
                                  or decay.dtype != torch.float32 or not decay.is_contiguous() or decay.is_neg()):
            raise ValueError("Unexpected chunk decay layout")
        cupy = self.cupy
        with cupy.cuda.Device(attn.device.index):
            stream = cupy.cuda.Stream.from_external(torch.cuda.current_stream(attn.device))
            with stream:
                array = cupy.asarray(attn.detach())
                if array.data.ptr != attn.data_ptr():
                    raise RuntimeError("Expected a zero-copy CUDA view of the attention matrix")
                decay_ptr = np.uint64(decay.data_ptr() if decay is not None else 0)
                self.kernel((array.size // 4096,), (64,), (array, decay_ptr), stream=stream)


_PACK_KERNEL = r"""
// One sequence position and head per block. BF16 widens exactly to FP32
// by occupying its high 16 bits. Each thread writes four disjoint outputs.
extern "C" __global__ void pack_inputs(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    const unsigned short* beta, float* out, int length, int padded,
    long long vb, long long vt, long long vh, float scale
) {
    const int h = blockIdx.y, b = blockIdx.z, t = blockIdx.x, f = threadIdx.x;
    const int j = ((b * 32 + h) * padded + t) * 128 + f;
    const int area = gridDim.z * 32 * padded * 128;
    float q0 = 0.0f, k0 = 0.0f, v0 = 0.0f, weight = 0.0f;
    if (t < length) {
        const int pos = (b * length + t) * 32 + h;
        q0 = __uint_as_float(static_cast<unsigned>(q[pos * 128 + f]) << 16);
        k0 = __uint_as_float(static_cast<unsigned>(k[pos * 128 + f]) << 16);
        v0 = __uint_as_float(static_cast<unsigned>(v[b * vb + t * vt + h * vh + f]) << 16);
        weight = __uint_as_float(static_cast<unsigned>(beta[pos]) << 16);
    }
    out[j] = __fmul_rn(q0, scale);
    out[j + area] = k0;
    out[j + 2 * area] = __fmul_rn(k0, weight);
    out[j + 3 * area] = __fmul_rn(v0, weight);
}
"""


_ROW_KERNEL = r"""
// Each matrix is an independent strict lower-triangular chunk. Each thread
// produces one column. The four accumulators follow the FP32 reduction used
// by the pinned PyTorch build for these short strided sums.
extern "C" __global__ void update_chunk_rows(float* matrices, const float* decay) {
    constexpr int width = 64;
    const int column = threadIdx.x;
    float* matrix = matrices + static_cast<size_t>(blockIdx.x) * width * width;
    __shared__ float rows[width][width];
    __shared__ float coefficients[width];
    if (decay) decay += static_cast<size_t>(blockIdx.x) * width * width;
    for (int row = 0; row < width; ++row) {
        const int index = row * width + column;
        // Match mul, masked_fill(0), neg in that order. Retain the original
        // strict lower-triangular interface for standalone row updates.
        rows[row][column] = !decay ? matrix[index]
            : column < row ? -__fmul_rn(matrix[index], decay[index]) : -0.0f;
    }
    __syncthreads();

    for (int row = 1; row < width; ++row) {
        coefficients[column] = rows[row][column];
        __syncthreads();
        if (column < row) {
            float accum[4] = {};
            for (int k = 0; k < row; ++k) {
                const float product = __fmul_rn(coefficients[k], rows[k][column]);
                accum[k % 4] = __fadd_rn(accum[k % 4], product);
            }
            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(accum[0], accum[1]), accum[2]), accum[3]);
            rows[row][column] = __fadd_rn(coefficients[column], sum);
        }
        __syncthreads();
    }
    for (int row = 0; row < width; ++row)
        matrix[row * width + column] = decay && row == column ? 1.0f : rows[row][column];
}
"""


def _row_update_for_device(device):
    fallback = _RowGraphs()
    if (device.type != "cuda" or torch.__version__ != "2.11.0+cu130"
            or torch.cuda.get_device_name(device) != "NVIDIA GB10"):
        return fallback
    try:
        import cupy
    except (ImportError, OSError):
        return fallback
    if cupy.__version__ != "14.0.1":
        return fallback
    try:
        fused = _FusedRowUpdate(cupy)
        # Check the pinned reduction order before using the kernel for employee requests.
        with torch.inference_mode(), torch.cuda.device(device):
            generator = torch.Generator(device=device).manual_seed(1209)
            matrices = torch.randn((1, 32, 2, 64, 64), generator=generator, device=device,
                                   dtype=torch.float32).tril_(-1).mul_(0.08)
            expected = matrices.clone()
            _update_rows(expected)
            fused(matrices)
            if not torch.equal(expected, matrices):
                raise ValueError("Fused prefill startup comparison failed")
            inputs = torch.randn((1, 65, 32, 384), generator=generator, device=device, dtype=torch.bfloat16)
            q, k, v = inputs.chunk(3, dim=-1)
            g = -torch.rand(q.shape[:-1], generator=generator, device=device)
            args = (q.contiguous(), k.contiguous(), v, g, g.sigmoid().bfloat16())
            expected, _ = _graph_prefill(_update_rows, *args)
            actual, _ = _graph_prefill(fused, *args)
            if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
                raise ValueError("Fused chunk packing startup comparison failed")
    except (cupy.cuda.compiler.CompileException, OSError, RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Using CUDA row graphs after fused prefill check: %s", type(exc).__name__)
        return fallback
    print("GB10 fused prefill row check passed", file=sys.stderr, flush=True)
    return fused


def _graph_prefill(
    update_rows,
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    *,
    prefix_layer=None,
):
    prefix = None
    if prefix_layer is not None:
        from compare_room_prefix import _ACTIVE

        prefix = _ACTIVE.get()
    cached = initial_state is not None or output_final_state
    if (
        torch.is_grad_enabled() or (cached and prefix is None) or chunk_size != 64
        or not query.is_cuda or query.dtype != torch.bfloat16 or not 1 <= query.shape[0] <= 4
        or not 1 <= query.shape[1] <= 2048
    ):
        return torch_chunk_gated_delta_rule(
            query, key, value, g, beta, chunk_size, initial_state, output_final_state, use_qk_l2norm_in_kernel,
        )
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (-sequence_length) % chunk_size
    total_sequence_length = sequence_length + pad_size

    # Produce the chunk layout in one copy. Only the tail needs initialization.
    # A private buffer is important: the caller can pass overlapping Q/K views.
    def transpose_and_pad(x):
        y = x.new_empty((x.size(0), x.size(2), total_sequence_length, *x.shape[3:]), dtype=torch.float32)
        y[:, :, :sequence_length].copy_(x.transpose(1, 2))
        if pad_size:
            y[:, :, sequence_length:].zero_()
        return y

    def scaled(x, factor):
        # A non-scalar FP32 factor promotes BF16 before multiplication. Using
        # a Python scalar here would round the product back to BF16.
        if x.dtype == torch.float64:
            x = x.float()
        y = x.new_empty((batch_size, num_heads, total_sequence_length, x.shape[-1]), dtype=torch.float32)
        torch.mul(x.transpose(1, 2), factor, out=y[:, :, :sequence_length])
        if pad_size:
            y[:, :, sequence_length:].zero_()
        return y

    fused = isinstance(update_rows, _FusedRowUpdate)
    packed = update_rows.pack(query, key, value, beta, total_sequence_length) if fused else None
    g = transpose_and_pad(g)
    if packed is None:
        key, beta = transpose_and_pad(key), transpose_and_pad(beta)
        scale = 1 / (query.shape[-1] ** 0.5)
        query = scaled(query, beta.new_full((1,), scale))
        v_beta = scaled(value, beta[:, :, :sequence_length, None])
        k_beta = key * beta.unsqueeze(-1)
    else:
        query, key, k_beta, v_beta = packed
    # reshape to chunks
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    # chunk decay
    g = g.cumsum(dim=-1)
    # Mask after exp. Above-diagonal values never enter a matrix product.
    decay_mask = (g.unsqueeze(-1) - g.unsqueeze(-2)).exp().tril()
    attn = k_beta @ key.transpose(-1, -2)
    if fused and attn.is_contiguous() and decay_mask.is_contiguous() and attn.dtype == torch.float32:
        update_rows(attn, decay_mask)
    else:
        mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device))
        attn.mul_(decay_mask).masked_fill_(mask, 0).neg_()
        update_rows(attn)
        attn.diagonal(dim1=-2, dim2=-1).fill_(1)
    value = attn @ v_beta
    # An uncached first chunk has no incoming contribution. Keep the absent
    # state implicit until a later chunk or prefix snapshot needs it.
    last_recurrent_state = initial_state
    state_shape = (batch_size, num_heads, k_head_dim, v_head_dim)
    if initial_state is not None and (initial_state.shape != state_shape or initial_state.dtype != value.dtype):
        raise ValueError("Unexpected precision or shape in GDN continuation")
    if initial_state is not None or total_sequence_length > chunk_size:
        k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    core_attn_out = value.new_empty(
        (batch_size, sequence_length, num_heads, v_head_dim), dtype=initial_dtype,
    )

    # Propagate only when a previous state exists. A supplied state always counts.
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        if last_recurrent_state is None:
            v_new = v_i
            output = attn @ v_new
        else:
            v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
            v_new = v_i - v_prime
            attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
            output = attn_inter + attn @ v_new
        # Cast straight into the final sequence-major layout, excluding padding.
        dest = core_attn_out[:, i * chunk_size:(i + 1) * chunk_size]
        dest.copy_(output.transpose(1, 2)[:, :dest.shape[1]])
        # No later chunk or prefix consumer needs the terminal recurrence.
        if i + 1 == total_sequence_length // chunk_size and not output_final_state:
            break
        k_decay = k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]
        change = k_decay.transpose(-1, -2) @ v_new
        if last_recurrent_state is None:
            last_recurrent_state = change
        else:
            last_recurrent_state = last_recurrent_state * g[:, :, i, -1, None, None].exp() + change

        if prefix is not None and output_final_state:
            prefix.save_recurrent(prefix_layer, (i + 1) * chunk_size, last_recurrent_state)

    return core_attn_out, last_recurrent_state if output_final_state else None


def enable_prefill_graph(model):
    """Install on the pinned fallback only. Leave other models and fast kernels alone."""
    digest = hashlib.sha256(inspect.getsource(torch_chunk_gated_delta_rule).encode()).hexdigest()
    layers = [m for m in model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)]
    if digest != "b0541ee0e4e9d1a5c719faa1f544a4bb4561229337418e2263253df38cd691e9" or not layers:
        raise ValueError("Unsupported Qwen3.5 gated delta implementation for captured row operations")
    if any(layer.chunk_gated_delta_rule is not torch_chunk_gated_delta_rule for layer in layers):
        raise ValueError("Prefill graph requires the stock PyTorch gated delta rule")
    update_rows = _row_update_for_device(next(layers[0].parameters()).device)
    prefill = partial(_graph_prefill, update_rows)
    for layer in layers:
        layer.chunk_gated_delta_rule = prefill
