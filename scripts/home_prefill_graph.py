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

    def __init__(self, cupy, *, columns=False):
        self.cupy = cupy
        source = _COLUMN_KERNEL if columns else _ROW_KERNEL
        self.kernel = cupy.RawKernel(source, "update_chunk_rows", options=("--std=c++17",))
        self.other_shapes = _RowGraphs()

    def __call__(self, attn):
        if attn.dtype != torch.float32 or attn.shape[-2:] != (64, 64) or not attn.is_contiguous():
            self.other_shapes(attn)
            return
        cupy = self.cupy
        with cupy.cuda.Device(attn.device.index):
            stream = cupy.cuda.Stream.from_external(torch.cuda.current_stream(attn.device))
            with stream:
                array = cupy.asarray(attn.detach())
                if array.data.ptr != attn.data_ptr():
                    raise RuntimeError("Expected a zero-copy CUDA view of the attention matrix")
                self.kernel((array.size // 4096,), (64,), (array,), stream=stream)


_ROW_KERNEL = r"""
// Each matrix is an independent strict lower-triangular chunk. Each thread
// produces one column. The four accumulators follow the FP32 reduction used
// by the pinned PyTorch build for these short strided sums.
extern "C" __global__ void update_chunk_rows(float* matrices) {
    constexpr int width = 64;
    const int column = threadIdx.x;
    float* matrix = matrices + static_cast<size_t>(blockIdx.x) * width * width;
    __shared__ float rows[width][width];
    __shared__ float coefficients[width];
    for (int row = 0; row < width; ++row) rows[row][column] = matrix[row * width + column];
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
    for (int row = 1; row < width; ++row) matrix[row * width + column] = rows[row][column];
}
"""


_COLUMN_KERNEL = r"""
// Read the original coefficients once. Each column depends only on those
// coefficients and its own previously updated values. Preserve every FP32
// product and the four-accumulator sum, including terms above the diagonal.
// Unrolling lets NVRTC place the column in registers on the pinned GB10.
#ifdef FOLD_DECAY
extern "C" __global__ void update_chunk_rows(float* matrices, const float* decay) {
#else
extern "C" __global__ void update_chunk_rows(float* matrices) {
#endif
    const int col=threadIdx.x;
    float *matrix=matrices + static_cast<size_t>(blockIdx.x)*4096;
    __shared__ float orig[64][64];
    float work[64];
    #pragma unroll
    for(int i=0;i<64;++i) {
#ifdef FOLD_DECAY
        // Match masked_fill_(..., 0).neg_() including the sign of zero.
        float val=col<i ? -__fmul_rn(matrix[64*i+col],
            decay[static_cast<size_t>(blockIdx.x)*4096+64*i+col]) : -0.0f;
#else
        float val=matrix[64*i+col];
#endif
        orig[i][col]=val;
        work[i]=val;
    }
    __syncthreads();
    #pragma unroll
    for(int i=1;i<64;++i) {
        float sums[4]={};
        int k=0;
        #pragma unroll
        for(;k+3<i;k+=4){
            #pragma unroll
            for(int j=0;j<4;++j){
                sums[j]=__fadd_rn(sums[j],__fmul_rn(orig[i][k+j],work[k+j]));
            }
        }
        #pragma unroll
        for(int j=0;j<3;++j) {
            if(k+j<i)sums[j]=__fadd_rn(sums[j],__fmul_rn(orig[i][k+j],work[k+j]));
        }
        float delta=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[1]),sums[2]),sums[3]);
        if(col < i) work[i]=__fadd_rn(orig[i][col],delta);
    }
    #pragma unroll
#ifdef FOLD_DECAY
    for(int i=0;i<64;++i) matrix[i*64+col]=(i==col ? 1.0f : work[i]);
#else
    for(int i=1;i<64;++i) matrix[i*64+col]=work[i];
#endif
}
"""


_STATE_KERNEL = r"""
extern "C" __global__ void change_state(float* change, const float* previous, const float* decay) {
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    // Match the separate FP32 multiply and add in the reference recurrence.
    change[idx]=__fadd_rn(__fmul_rn(previous[idx],decay[idx/16384]),change[idx]);
}
"""


class _FoldedChunks:
    """Capture-only operations on the fixed direct-input shapes."""

    def __init__(self, cupy):
        self.cupy = cupy
        self.columns = cupy.RawKernel(_COLUMN_KERNEL, "update_chunk_rows",
                                      options=("--std=c++17", "-DFOLD_DECAY"))
        self.state = cupy.RawKernel(_STATE_KERNEL, "change_state", options=("--std=c++17",))

    def _launch(self, kernel, threads, elements_per_block, *tensors):
        device = tensors[0].device
        count = tensors[0].numel()
        if (device.type != "cuda" or not 0 < count < 2**31 or count % elements_per_block
                or any(t.device != device or t.dtype != torch.float32 or not t.is_contiguous()
                       for t in tensors)):
            raise ValueError("Unexpected GB10 chunk buffer")
        cupy = self.cupy
        with cupy.cuda.Device(device.index):
            stream = cupy.cuda.Stream.from_external(torch.cuda.current_stream(device))
            with stream:
                arrays = tuple(cupy.asarray(t.detach()) for t in tensors)
                if any(a.data.ptr != t.data_ptr() for a, t in zip(arrays, tensors, strict=True)):
                    raise RuntimeError("Expected zero-copy GB10 chunk buffers")
                kernel((count // elements_per_block,), (threads,), arrays, stream=stream)

    def update_rows(self, attn, decay):
        if attn.shape != decay.shape or attn.shape[-2:] != (64, 64):
            raise ValueError("Expected matching 64 by 64 decay and attention matrices")
        self._launch(self.columns, 64, 4096, attn, decay)

    def update_state(self, previous, decay, change):
        if (change.shape != previous.shape or change.shape[-2:] != (128, 128)
                or decay.shape != (*change.shape[:-2], 1, 1)):
            raise ValueError("Expected one decay per 128 by 128 state")
        self._launch(self.state, 256, 256, change, previous, decay)
        return change


def _accumulate(value, left, right, sign):
    # Collapse only the batch/head axes. baddbmm applies the sign and
    # residual in its epilogue, without overwriting any incoming tensor.
    return torch.baddbmm(value.flatten(0, 1), left.flatten(0, 1), right.flatten(0, 1),
                         alpha=sign).view(value.shape)


def _row_update_for_device(device, *, columns=False):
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
        fused = _FusedRowUpdate(cupy, columns=columns)
        # Check the pinned reduction order before using the kernel for employee requests.
        with torch.inference_mode(), torch.cuda.device(device):
            generator = torch.Generator(device=device).manual_seed(1209)
            matrices = torch.randn((1, 32, 2, 64, 64), generator=generator, device=device,
                                   dtype=torch.float32).tril_(-1).mul_(0.08)
            expected = matrices.clone()
            _update_rows(expected)
            fused(matrices)
            if not torch.equal(expected.view(torch.int32), matrices.view(torch.int32)):
                raise ValueError("Fused prefill startup comparison failed")
    except (cupy.cuda.compiler.CompileException, OSError, RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Using CUDA row graphs after fused prefill check: %s", type(exc).__name__)
        return fallback
    print("GB10 fused prefill row check passed", file=sys.stderr, flush=True)
    return fused


class _ChunkGraphs:
    """Fixed, stream-local scratch buffers for the office GB10 inferencer.

    Only capture on startup and only on the fused row implementation. Ordinary
    fallback, including every cache or prefix mode, never initiates capture.
    """

    shapes = ((1, 192), (1, 128), (2, 256), (2, 128), (3, 128))

    def __init__(self, rows, device, *, packer=None, direct=False, folded=False, long_prefill=False):
        if long_prefill and not folded:
            raise ValueError("Long prefill requires checked folded chunks")
        if not isinstance(rows, _FusedRowUpdate):
            raise ValueError("Paired prefill requires the checked GB10 kernel")
        if folded and (not direct or packer is None):
            raise ValueError("Folded GB10 chunks require direct inputs")
        self.folded = _FoldedChunks(rows.cupy) if folded else None
        # CUDA records raw pointers, so the table and kernel must outlive every replay.
        self.packer = packer
        self.direct = direct
        self.stream = torch.cuda.current_stream(device)
        self.entries = {}
        with torch.cuda.device(device), torch.inference_mode():
            for batch, length in self.shapes:
                self.entries[batch, length] = self._capture(rows, batch, length)
            if long_prefill:
                # One extra padded bucket for a full room observation. The same
                # startup parity check must pass as for every smaller graph.
                self.entries[1, 1024] = self._capture(rows, 1, 1024)

    def _capture(self, rows, batch, length):
        shape = (batch, length, 32, 128)
        device = self.stream.device
        if self.direct:
            layout = (batch, 32, length, 128)
            static = tuple(torch.zeros(dims, dtype=torch.float32, device=device)
                           for dims in (layout, layout, layout, layout, layout[:-1]))
        else:
            static = tuple(torch.zeros(dims, dtype=dtype, device=device) for dims, dtype in (
                (shape, torch.bfloat16), (shape, torch.bfloat16), (shape, torch.bfloat16),
                (shape[:-1], torch.float32), (shape[:-1], torch.bfloat16)))
        side = torch.cuda.Stream(device=device)
        side.wait_stream(self.stream)

        def compute():
            if self.direct:
                return _finish_chunks(rows, *static, length, torch.bfloat16, 64,
                                      packed=True, folded=self.folded)[0]
            return _graph_prefill(rows, *static, use_qk_l2norm_in_kernel=True, packer=self.packer)[0]

        with torch.cuda.stream(side):
            compute()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                output = compute()
                # Clear the tail before a shorter subsequent input arrives.
                if not self.direct:
                    for tensor in static:
                        tensor.zero_()
            finally:
                graph.capture_end()
        self.stream.wait_stream(side)
        if self.folded is not None:
            # Validate the actual captured graph including the strided batch
            # views. Use a private generator so model RNG state is unaffected.
            gen = torch.Generator(device=device).manual_seed(3239 + length + batch)
            for tensor in static[:-1]:
                tensor.normal_(std=0.065, generator=gen)
            static[-1].uniform_(-0.43, 0, generator=gen)
            expected = _finish_chunks(rows, *static, length, torch.bfloat16, 64, packed=True)[0]
            graph.replay()
            if not torch.equal(output.view(torch.int16), expected.view(torch.int16)):
                raise ValueError("Folded GB10 graph startup comparison failed")
            for tensor in static:
                tensor.zero_()
        return static, graph, output

    def run(self, args):
        q, k, v, g, beta = args
        batch, length = q.shape[:2]
        entry = self.entries.get((batch, (length + 63) // 64 * 64))
        if (entry is None or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled()
                or q.shape[2:] != (32, 128) or q.dtype != torch.bfloat16 or q.device != self.stream.device
                or k.shape != q.shape or v.shape != q.shape or beta.shape != q.shape[:-1] or g.shape != beta.shape
                or any(x.device != q.device or x.dtype != q.dtype for x in (k, v, beta))
                or g.device != q.device or g.dtype != torch.float32
                or torch.cuda.current_stream(q.device) != self.stream or torch.cuda.is_current_stream_capturing()):
            return None
        static, graph, output = entry
        if self.direct:
            if not self.packer._fill(args, static):
                return None
        else:
            for dest, source in zip(static, args, strict=True):
                dest[:, :length].copy_(source)
        graph.replay()
        # No captured tensor may escape or be overwritten on a later layer.
        return output[:, :length].clone(memory_format=torch.contiguous_format), None


def _prepare_chunks(query, key, value, g, beta, total_sequence_length, use_qk_l2norm_in_kernel):
    batch_size, sequence_length, num_heads, _ = key.shape
    pad_size = total_sequence_length - sequence_length
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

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

    key, beta, g = [transpose_and_pad(x) for x in (key, beta, g)]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = scaled(query, beta.new_full((1,), scale))
    v_beta = scaled(value, beta[:, :, :sequence_length, None])
    k_beta = key * beta.unsqueeze(-1)
    return query, key, k_beta, v_beta, g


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
    chunks=None,
    packer=None,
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
    if chunks is not None and not cached and prefix is None and use_qk_l2norm_in_kernel:
        replay = chunks.run((query, key, value, g, beta))
        if replay is not None:
            return replay
    initial_dtype = query.dtype
    sequence_length = key.size(1)
    pad_size = (-sequence_length) % chunk_size
    total_sequence_length = sequence_length + pad_size

    if packer is not None:
        if pad_size or not use_qk_l2norm_in_kernel or cached or prefix is not None or chunks is not None:
            raise ValueError("Packed inputs require an independent, padded prefill graph")
        query, key, k_beta, v_beta, g = packer(query, key, value, g, beta)
    else:
        query, key, k_beta, v_beta, g = _prepare_chunks(
            query, key, value, g, beta, total_sequence_length, use_qk_l2norm_in_kernel,
        )
    return _finish_chunks(update_rows, query, key, k_beta, v_beta, g, sequence_length, initial_dtype, chunk_size,
                          packed=packer is not None, initial_state=initial_state, output_final_state=output_final_state,
                          prefix=prefix, prefix_layer=prefix_layer)


def _finish_chunks(update_rows, query, key, k_beta, v_beta, g, sequence_length, initial_dtype, chunk_size, *,
                   packed, initial_state=None, output_final_state=False, prefix=None, prefix_layer=None, folded=None):
    batch_size, num_heads, total_sequence_length, k_head_dim = key.shape
    v_head_dim = v_beta.shape[-1]
    # reshape to chunks
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    if folded is None:
        mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    elif not packed or initial_state is not None or prefix is not None or output_final_state:
        raise ValueError("Folded chunks require an independent direct prefill")

    # chunk decay
    g = g.cumsum(dim=-1)
    # Mask after exp. Above-diagonal values never enter a matrix product.
    decay_mask = (g.unsqueeze(-1) - g.unsqueeze(-2)).exp().tril()
    attn = k_beta @ key.transpose(-1, -2)
    if folded is None:
        attn.mul_(decay_mask).masked_fill_(mask, 0).neg_()
        update_rows(attn)
        # Row updates only touch the strict lower triangle. The diagonal
        # is zero, so restore the identity without another full allocation.
        attn.diagonal(dim1=-2, dim2=-1).fill_(1)
    else:
        folded.update_rows(attn, decay_mask)
    value = attn @ v_beta
    # An uncached first chunk has no incoming contribution. Keep the absent
    # state implicit until a later chunk or prefix snapshot needs it.
    last_recurrent_state = initial_state
    state_shape = (batch_size, num_heads, k_head_dim, v_head_dim)
    if initial_state is not None and (initial_state.shape != state_shape or initial_state.dtype != value.dtype):
        raise ValueError("Unexpected precision or shape in GDN continuation")
    # In a packed graph the first chunk has no incoming state. Avoid
    # producing a decay matrix for it. Later chunks reuse the same exp(g)
    # for both products, without changing the FP32 multiplication order.
    if packed:
        row_weights = attn
    elif initial_state is not None or total_sequence_length > chunk_size:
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
            decay = g[:, :, i, :, None].exp()
            if packed:
                keys = row_weights[:, :, i] @ (k_beta[:, :, i] * decay)
            else:
                keys = k_cumdecay[:, :, i]
            if folded is None:
                v_prime = keys @ last_recurrent_state
                v_new = v_i - v_prime
                attn_inter = (q_i * decay) @ last_recurrent_state
                output = attn_inter + attn @ v_new
            else:
                v_new = _accumulate(v_i, keys, last_recurrent_state, -1)
                attn_inter = (q_i * decay) @ last_recurrent_state
                output = _accumulate(attn_inter, attn, v_new, 1)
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
        elif folded is not None:
            last_recurrent_state = folded.update_state(last_recurrent_state,
                                                      g[:, :, i, -1, None, None].exp(), change)
        else:
            last_recurrent_state = last_recurrent_state * g[:, :, i, -1, None, None].exp() + change

        if prefix is not None and output_final_state:
            prefix.save_recurrent(prefix_layer, (i + 1) * chunk_size, last_recurrent_state)

    return core_attn_out, last_recurrent_state if output_final_state else None


def _fixed_graphs(rows, device, *, packed_columns, direct=False, folded=False, long_prefill=False):
    if long_prefill and not folded:
        raise ValueError("Long prefill requires checked folded chunks")
    if folded and not direct:
        raise ValueError("Folded GB10 chunks require direct inputs")
    if not packed_columns:
        if direct:
            raise ValueError("Direct inputs require packed columns")
        return _ChunkGraphs(rows, device)
    from home_gb10_pack import DirectInputs, PackedInputs

    accelerated = _row_update_for_device(device, columns=True)
    if not isinstance(rows, _FusedRowUpdate) or not isinstance(accelerated, _FusedRowUpdate):
        raise ValueError("Packed prefill requires verified GB10 row and column kernels")
    factory = DirectInputs if direct else PackedInputs
    return _ChunkGraphs(accelerated, device, packer=factory(accelerated.cupy, device), direct=direct,
                        folded=folded, long_prefill=long_prefill)


def enable_prefill_graph(model, *, paired=False, packed_columns=False, direct=False, folded=False, long_prefill=False):
    """Install on the pinned fallback only. Leave other models and fast kernels alone."""
    digest = hashlib.sha256(inspect.getsource(torch_chunk_gated_delta_rule).encode()).hexdigest()
    layers = [m for m in model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)]
    if digest != "b0541ee0e4e9d1a5c719faa1f544a4bb4561229337418e2263253df38cd691e9" or not layers:
        raise ValueError("Unsupported Qwen3.5 gated delta implementation for captured row operations")
    if any(layer.chunk_gated_delta_rule is not torch_chunk_gated_delta_rule for layer in layers):
        raise ValueError("Prefill graph requires the stock PyTorch gated delta rule")
    if long_prefill and not folded:
        raise ValueError("Long prefill requires checked folded chunks")
    if packed_columns and not paired:
        raise ValueError("Packed columns require paired prefill")
    if direct and not packed_columns:
        raise ValueError("Direct inputs require packed columns")
    if folded and not direct:
        raise ValueError("Folded GB10 chunks require direct inputs")
    device = next(layers[0].parameters()).device
    update_rows = _row_update_for_device(device)
    chunks = (_fixed_graphs(update_rows, device, packed_columns=packed_columns, direct=direct, folded=folded,
                            long_prefill=long_prefill) if paired else None)
    prefill = partial(_graph_prefill, update_rows, chunks=chunks)
    for layer in layers:
        layer.chunk_gated_delta_rule = prefill
