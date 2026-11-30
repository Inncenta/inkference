"""Fused activation quantizers for the expert matmuls.

nvfp4_quantize: port of Ollama mlx/nvfp4_activation.go (the Metal kernel), bit-identical to
inkference_ref.quant.nvfp4_activation_4over6 (one launch instead of ~30 graph ops).
mxfp8_quantize: one thread per 32-value block, same math as experts.go:mxfp8ExpertInput.
"""
from __future__ import annotations

import mlx.core as mx

from inkference_ref import quant as ref
from . import enabled, size_input

_ROUND_HEADER = """
inline float round_e4m3(float x) {
    // Nonnegative E4M3FN with round-to-nearest-even (subnormal spacing 2^-9 below 2^-6).
    uint exponent = (as_type<uint>(x) >> 23) & 255u;
    float spacing = as_type<float>((max(exponent, 121u) - 3u) << 23);
    return rint(x / spacing) * spacing;
}
inline float round_e2m1(float x) {
    float m = abs(x);
    float q = m > 0.25f ? 0.5f : 0.0f;
    if (m >= 0.75f) q = 1.0f;
    if (m > 1.25f) q = 1.5f;
    if (m >= 1.75f) q = 2.0f;
    if (m > 2.5f) q = 3.0f;
    if (m >= 3.5f) q = 4.0f;
    if (m > 5.0f) q = 6.0f;
    return x < 0.0f ? -q : q;
}
"""

_NVFP4_SOURCE = """
#pragma clang fp contract(off) reassociate(off)
uint row = threadgroup_position_in_grid.y;
uint worker = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint group = simdgroup_index_in_threadgroup;
uint start = row * W + worker * 16;
bool active = worker < W / 16;
float data[16];
float block_max = 0.0f;
for (uint i = 0; i < 16; ++i) {
    data[i] = active ? float(x[start + i]) : 0.0f;
    block_max = max(block_max, abs(data[i]));
}
threadgroup float partial[G / 32];
float simd_amax = simd_max(block_max);
if (lane == 0) partial[group] = simd_amax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float row_max = simd_max(lane < G / 32 ? partial[lane] : 0.0f);
if (worker == 0) amax[row] = row_max;
if (!active) return;
float normalizer = min(float(MaxProduct) / row_max, FLT_MAX);
float decoder = 1.0f / normalizer;
float outer = row_max * (1.0f / float(MaxProduct));
float scale_a = round_e4m3(min(block_max * (normalizer * (1.0f / 6.0f)), 448.0f));
float scale_b = round_e4m3(min(block_max * (normalizer * 0.25f), 448.0f));
float inv_a = min(1.0f / (scale_a * decoder), FLT_MAX);
float inv_b = min(1.0f / (scale_b * decoder), FLT_MAX);
float candidate_a[16], candidate_b[16];
float error_a = 0.0f, error_b = 0.0f;
for (uint i = 0; i < 16; ++i) {
    candidate_a[i] = round_e2m1(data[i] * inv_a) * scale_a;
    candidate_b[i] = round_e2m1(data[i] * inv_b) * scale_b;
    error_a += abs(data[i] - candidate_a[i] * outer);
    error_b += abs(data[i] - candidate_b[i] * outer);
}
for (uint i = 0; i < 16; ++i) {
    inner[start + i] = error_b < error_a ? candidate_b[i] : candidate_a[i];
}
"""

_MXFP8_SOURCE = """
#pragma clang fp contract(off) reassociate(off)
uint block = thread_position_in_grid.x;
const uint NBlocks = uint(sizes[0]);       // at run time: no kernel variant per row count
if (block >= NBlocks) return;
uint base = block * 32;
float v[32];
float vmax = 0.0f;
for (uint i = 0; i < 32; ++i) {
    v[i] = float(x[base + i]);
    vmax = max(vmax, abs(v[i]));
}
float raw = vmax * (1.0f / 448.0f);
int bits = as_type<int>(raw);
int exponent = (bits >> 23) + ((bits & 0x7FFFFF) > 0 ? 1 : 0);
exponent = min(exponent, 254);
const float minimum = as_type<float>(0x00400000u);            // 2^-127
exponent = raw > minimum ? exponent : 0;
float scale = max(as_type<float>(uint(exponent) << 23), minimum);
float inverse = exponent == 0 ? as_type<float>(0x7F000000u) : 1.0f / scale;   // 2^127
for (uint i = 0; i < 32; ++i) {
    float s = clamp(v[i] * inverse, -448.0f, 448.0f);
    float r = round_e4m3(abs(s));
    y[base + i] = static_cast<OutT>((s < 0.0f ? -r : r) * scale);
}
"""

_nvfp4_kernel = None
_mxfp8_kernel = None


def nvfp4_quantize(x: mx.array, max_product: int = ref.NVFP4_ACTIVATION_MAX_PRODUCT,
                   values_dtype: mx.Dtype = mx.float32) -> tuple[mx.array, mx.array]:
    """Same contract as inkference_ref.quant.nvfp4_activation_4over6: (inner fp32 like x, amax fp32 [..., 1]).
    values_dtype=float16 stores the inner values as fp16: they are E2M1 x E4M3 products, exact in fp16."""
    width = x.shape[-1]
    if not enabled("nvfp4_quantize") or x.dtype != mx.bfloat16 or width % 16 or width > 4096:
        inner, amax = ref.nvfp4_activation_4over6(x, max_product)
        return inner.astype(values_dtype), amax
    global _nvfp4_kernel
    if _nvfp4_kernel is None:
        _nvfp4_kernel = mx.fast.metal_kernel(name="inkference_nvfp4_quantize", input_names=["x"],
                                             output_names=["inner", "amax"], header=_ROUND_HEADER,
                                             source=_NVFP4_SOURCE)
    rows = x.size // width
    workers = (width // 16 + 31) // 32 * 32
    inner, amax = _nvfp4_kernel(inputs=[x], template=[("W", width), ("G", workers), ("MaxProduct", max_product)],
                                grid=(workers, rows, 1), threadgroup=(workers, 1, 1),
                                output_shapes=[x.shape, x.shape[:-1] + (1,)],
                                output_dtypes=[values_dtype, mx.float32])
    return inner, amax


def mxfp8_quantize(x: mx.array, values_dtype: mx.Dtype = mx.float32) -> mx.array:
    """Same contract as inkference_ref.quant.mxfp8_activation: fp32 fake-quantized values, same shape.
    values_dtype=bfloat16 stores them exactly (E4M3 x 2^k has 4 significant bits)."""
    if not enabled("mxfp8_quantize") or x.shape[-1] % 32:
        return ref.mxfp8_activation(x).astype(values_dtype)
    global _mxfp8_kernel
    if _mxfp8_kernel is None:
        _mxfp8_kernel = mx.fast.metal_kernel(name="inkference_mxfp8_quantize", input_names=["x", "sizes"], output_names=["y"],
                                             header=_ROUND_HEADER, source=_MXFP8_SOURCE)
    blocks = x.size // 32
    threads = (blocks + 255) // 256 * 256
    return _mxfp8_kernel(inputs=[x, size_input(blocks)], template=[("OutT", values_dtype)], grid=(threads, 1, 1),
                         threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[values_dtype])[0]
