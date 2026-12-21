"""Experimental preparation for the five fixed Qwen3.5 GB10 prefill graphs.

Run only on the graph's own contiguous scratch copies. The half-warp reduction
reproduces the pinned PyTorch BF16 squared norm, including the rounding before
the sum. This is not valid for arbitrary input layouts or PyTorch versions.
"""

import numpy as np
import torch

_KERNEL = r"""
using BF = unsigned short;

__device__ __forceinline__ float expand(BF v) {
    return __uint_as_float(static_cast<unsigned>(v) << 16);
}
__device__ __forceinline__ BF narrow(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fff;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}
__device__ __forceinline__ float inv_norm(const float* x, const BF* table) {
    // A contiguous 8-element group is accumulated in order. Even a
    // balanced tree inside this group changes scores near rounding ties.
    float sum = 0;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const float square = expand(narrow(__fmul_rn(x[i], x[i])));
        sum = __fadd_rn(sum, square);
    }
    #pragma unroll
    for (int delta=8; delta>0; delta/=2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta, 16));
    return expand(table[narrow(__shfl_sync(0xffffffff, sum, 0, 16))]);
}

extern "C" __global__ void prepare(
    const uint4* query, const uint4* key, const uint4* value, const BF* beta,
    const BF* table, float4* q, float4* k, float4* kb, float4* vb, int length, float scale
) {
    // [batch, time, head, 128] to [batch, head, time, 128].
    const int row = blockIdx.x*16 + threadIdx.x/16;
    const int lane = threadIdx.x%16;
    const int out = (row/(length*32)*32 + row%32)*length + row/32%length;
    const int src = row*16 + lane;
    const float factor = expand(beta[row]);
    const uint4 q4 = query[src], k4 = key[src], v4 = value[src];
    float x[8], y[8], z[8];
    #pragma unroll
    for (int i=0; i<8; ++i) {
        x[i] = expand(reinterpret_cast<const BF*>(&q4)[i]);
        y[i] = expand(reinterpret_cast<const BF*>(&k4)[i]);
        z[i] = expand(reinterpret_cast<const BF*>(&v4)[i]);
    }
    const float qi = inv_norm(x, table), ki = inv_norm(y, table);
    #pragma unroll
    for (int half=0; half<2; ++half) {
        float4 a, b, c, d;
        #pragma unroll
        for (int r=0; r<4; ++r) {
            const int i = half*4 + r;
            const float nq = expand(narrow(__fmul_rn(x[i], qi)));
            const float nk = expand(narrow(__fmul_rn(y[i], ki)));
            reinterpret_cast<float*>(&a)[r] = __fmul_rn(nq, scale);
            reinterpret_cast<float*>(&b)[r] = nk;
            reinterpret_cast<float*>(&c)[r] = __fmul_rn(nk, factor);
            reinterpret_cast<float*>(&d)[r] = __fmul_rn(z[i], factor);
        }
        const int dst = out*32 + lane*2 + half;
        q[dst] = a;
        k[dst] = b;
        kb[dst] = c;
        vb[dst] = d;
    }
}
"""


class PackedInputs:
    """Own the compiled function and keep its lookup storage alive through graph replay."""

    def __init__(self, cp, device):
        if (device.type != "cuda" or device.index != 0 or torch.cuda.get_device_name(device) != "NVIDIA GB10"
                or torch.__version__ != "2.11.0+cu130" or cp.__version__ != "14.0.1"):
            raise ValueError("Unknown packed prefill runtime")
        self.device = device
        self.cp = cp
        self.kernel = cp.RawKernel(_KERNEL, "prepare", options=("--std=c++17", "--ftz=false"))
        grid = torch.arange(65536, dtype=torch.int32, device=device).short().view(torch.bfloat16)
        self.table = torch.rsqrt(grid + 1e-6)

    def __call__(self, q, k, v, g, beta):
        batch, length, heads, width = q.shape
        if ((heads, width) != (32, 128) or not 0 < length <= 256 or length % 64 or not 1 <= batch <= 3
                or k.shape != q.shape or v.shape != q.shape or beta.shape != q.shape[:-1]
                or g.shape != beta.shape or g.device != self.device or g.dtype != torch.float32
                or any(x.dtype != torch.bfloat16 or x.device != self.device or not x.is_contiguous()
                       or x.data_ptr() % 16 for x in (q, k, v, beta))):
            raise ValueError("Expected aligned GB10 graph inputs")
        outputs = tuple(q.new_empty((batch, heads, length, width), dtype=torch.float32) for _ in range(4))
        stream = self.cp.cuda.Stream.from_external(torch.cuda.current_stream(self.device))
        ptrs = tuple(np.uint64(x.data_ptr()) for x in (q, k, v, beta, self.table, *outputs))
        self.kernel((batch * length * heads // 16,), (256,),
                    (*ptrs, np.int32(length), np.float32(width ** -0.5)), stream=stream)
        return *outputs, g.transpose(1, 2).contiguous()
