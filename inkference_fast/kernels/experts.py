"""Expert epilogues around MLX's gather_qmm (the matvecs themselves already run near bandwidth).

swiglu_quantize: per route, the gate/up epilogue and the quantization of the down projection's input in one
launch. It replaces ~16 graph ops: outer scale, bf16 rounding of gate and up, softcapped SwiGLU, routing
weight, bf16 rounding, 4-over-6 (NVFP4) or MXFP8 quantization. Semantics of Ollama's
nvfp4_swiglu_quantize / mxfp8_swiglu_quantize (PR #19843).

expert_sum: per token, the 8 routes' down outputs. Each route gets its outer scale (NVFP4) and bf16 rounding,
then an fp32 sum in route order and a final bf16 rounding. Semantics of Ollama's expert_sum. `order` maps
(token, k) to the route row, which also covers the sorted prefill layout.
"""
from __future__ import annotations

import mlx.core as mx

from .quant import _ROUND_HEADER

_HELPERS = _ROUND_HEADER + """
inline float mlx_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::exp(-metal::abs(x)));
    return x < 0.0f ? 1.0f - y : y;
}
inline float bf16_round(float x) { return float(bfloat(x)); }
inline float softcapped_swiglu(float g, float u, float gate_cap, float up_cap) {
    float sg = metal::precise::tanh(g / gate_cap) * gate_cap;
    float su = metal::precise::tanh(u / up_cap) * up_cap;
    return (sg * mlx_sigmoid(g)) * su;
}
"""

_SWIGLU_NVFP4 = """
#pragma clang fp contract(off) reassociate(off)
uint route = threadgroup_position_in_grid.y;
uint worker = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint group = simdgroup_index_in_threadgroup;
bool active = worker < I / 16;
float outer = (xmax[token_of_route[route]] * maxima[ids[route]]) / (denominator[0] * float(MaxProduct));
float score = scores[route];
float data[16];
float block_max = 0.0f;
for (uint i = 0; i < 16; ++i) {
    float a = 0.0f;
    if (active) {
        uint j = worker * 16 + i;
        float g = bf16_round(inner[route * 2 * I + 2 * j] * outer);
        float u = bf16_round(inner[route * 2 * I + 2 * j + 1] * outer);
        a = bf16_round(softcapped_swiglu(g, u, caps[0], caps[1]) * score);
    }
    data[i] = a;
    block_max = max(block_max, abs(a));
}
threadgroup float partial[G / 32];
float simd_amax = simd_max(block_max);
if (lane == 0) partial[group] = simd_amax;
threadgroup_barrier(mem_flags::mem_threadgroup);
float row_max = simd_max(lane < G / 32 ? partial[lane] : 0.0f);
if (worker == 0) amax[route] = row_max;
if (!active) return;
float normalizer = min(float(MaxProduct) / row_max, FLT_MAX);
float decoder = 1.0f / normalizer;
float outer_q = row_max * (1.0f / float(MaxProduct));
float scale_a = round_e4m3(min(block_max * (normalizer * (1.0f / 6.0f)), 448.0f));
float scale_b = round_e4m3(min(block_max * (normalizer * 0.25f), 448.0f));
float inv_a = min(1.0f / (scale_a * decoder), FLT_MAX);
float inv_b = min(1.0f / (scale_b * decoder), FLT_MAX);
float candidate_a[16], candidate_b[16];
float error_a = 0.0f, error_b = 0.0f;
for (uint i = 0; i < 16; ++i) {
    candidate_a[i] = round_e2m1(data[i] * inv_a) * scale_a;
    candidate_b[i] = round_e2m1(data[i] * inv_b) * scale_b;
    error_a += abs(data[i] - candidate_a[i] * outer_q);
    error_b += abs(data[i] - candidate_b[i] * outer_q);
}
for (uint i = 0; i < 16; ++i) {
    values[route * I + worker * 16 + i] = error_b < error_a ? candidate_b[i] : candidate_a[i];
}
"""

_SWIGLU_MXFP8 = """
#pragma clang fp contract(off) reassociate(off)
uint route = threadgroup_position_in_grid.y;
uint block = thread_index_in_threadgroup;
if (block >= I / 32) return;
float score = scores[route];
float v[32];
float vmax = 0.0f;
for (uint i = 0; i < 32; ++i) {
    uint j = block * 32 + i;
    float g = bf16_round(inner[route * 2 * I + 2 * j]);
    float u = bf16_round(inner[route * 2 * I + 2 * j + 1]);
    v[i] = bf16_round(softcapped_swiglu(g, u, caps[0], caps[1]) * score);
    vmax = max(vmax, abs(v[i]));
}
float raw = vmax * (1.0f / 448.0f);
int bits = as_type<int>(raw);
int exponent = (bits >> 23) + ((bits & 0x7FFFFF) > 0 ? 1 : 0);
exponent = min(exponent, 254);
const float minimum = as_type<float>(0x00400000u);
exponent = raw > minimum ? exponent : 0;
float scale = max(as_type<float>(uint(exponent) << 23), minimum);
float inverse = exponent == 0 ? as_type<float>(0x7F000000u) : 1.0f / scale;
for (uint i = 0; i < 32; ++i) {
    float s = clamp(v[i] * inverse, -448.0f, 448.0f);
    float r = round_e4m3(abs(s));
    values[route * I + block * 32 + i] = static_cast<OutT>((s < 0.0f ? -r : r) * scale);
}
"""

_SUM_NVFP4 = """
#pragma clang fp contract(off) reassociate(off)
uint c = thread_position_in_grid.x;
uint t = thread_position_in_grid.y;
if (c >= H) return;
float total = 0.0f;
for (uint k = 0; k < K; ++k) {
    uint r = order[t * K + k];
    float outer = (amax[r] * maxima[ids[r]]) / (denominator[0] * float(MaxProduct));
    total += float(bfloat(down[r * H + c] * outer));
}
out[t * H + c] = bfloat(total);
"""

_SUM_MXFP8 = """
#pragma clang fp contract(off) reassociate(off)
uint c = thread_position_in_grid.x;
uint t = thread_position_in_grid.y;
if (c >= H) return;
float total = 0.0f;
for (uint k = 0; k < K; ++k) {
    total += float(bfloat(down[order[t * K + k] * H + c]));
}
out[t * H + c] = bfloat(total);
"""

_QMV_NVFP4 = """
// y[route, n] = sum_k x[xrow[route], k] * W[e, n, k], with W = E2M1 x E4M3(scale per 16) (no outer scale).
// One simdgroup computes RPS rows of one route; lanes stride over the packed words of a row (coalesced).
uint route = threadgroup_position_in_grid.y;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint row0 = (threadgroup_position_in_grid.x * SG + sg) * RPS;
uint e = idx[route];
const device float* xv = x + xrow[route] * K;
const device uint* wb = w + ulong(e) * N * (K / 8);
const device uchar* sb = s + ulong(e) * N * (K / 16);
float acc[RPS];
for (uint r = 0; r < RPS; ++r) acc[r] = 0.0f;
for (uint word = lane; word < K / 8; word += 32) {
    float4 xa = *(const device float4*)(xv + word * 8);
    float4 xb = *(const device float4*)(xv + word * 8 + 4);
    float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    for (uint r = 0; r < RPS; ++r) {
        uint row = row0 + r;
        uint q = wb[row * (K / 8) + word];
        uchar code = sb[row * (K / 16) + word / 2];
        float scale = float(as_type<half>(ushort(ushort(code & 0x7F) << 7))) * 256.0f;   // E4M3 (positive)
        float d = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            uint b = (q >> (4 * i)) & 15u;
            float v = float(as_type<half>(ushort(((b & 8u) << 12) | ((b & 7u) << 9)))) * 16384.0f;  // E2M1
            d = fma(v, xs[i], d);
        }
        acc[r] = fma(d, scale, acc[r]);
    }
}
for (uint r = 0; r < RPS; ++r) {
    float total = simd_sum(acc[r]);
    if (lane == 0) y[route * N + row0 + r] = total;
}
"""

SG_QMV, RPS_QMV = 4, 4     # M3 Pro sweep: 4x4 ~120 GB/s on cold experts (8x4 ~91-119, noisy)

_kernels: dict[str, object] = {}


def _get(name: str, inputs: list[str], outputs: list[str], source: str):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name=f"inkference_{name}", input_names=inputs, output_names=outputs,
                                              header=_HELPERS, source=source)
    return _kernels[name]


def expert_qmv_nvfp4(x: mx.array, xrow: mx.array, weight: mx.array, scales: mx.array, idx: mx.array) -> mx.array:
    """Decode expert matvec. x fp32 [rows, K] (NVFP4-quantized activations), xrow uint32 [routes] (x row per
    route), idx uint32 [routes] (expert per route), weight uint32 [E, N, K/8], scales uint8 [E, N, K/16].
    Returns fp32 [routes, N] like mx.gather_qmm(mode='nvfp4') with fp32 inputs."""
    routes = idx.shape[0]
    n, kw = weight.shape[1], weight.shape[2]
    k = kw * 8
    rows_per_tg = SG_QMV * RPS_QMV
    if n % rows_per_tg:
        raise ValueError(f"N={n} must be a multiple of {rows_per_tg}")
    kernel = _get("expert_qmv_nvfp4", ["x", "xrow", "w", "s", "idx"], ["y"], _QMV_NVFP4)
    return kernel(inputs=[x, xrow, weight, scales, idx], template=[("K", k), ("N", n), ("SG", SG_QMV), ("RPS", RPS_QMV)],
                  grid=(n // rows_per_tg * 32 * SG_QMV, routes, 1), threadgroup=(32 * SG_QMV, 1, 1),
                  output_shapes=[(routes, n)], output_dtypes=[mx.float32])[0]


def swiglu_quantize_nvfp4(inner, xmax, token_of_route, maxima, denominator, ids, scores, gate_cap, up_cap,
                          max_product: int = 1536, values_dtype: mx.Dtype = mx.float32):
    """inner fp32 [routes, 2I] (gate/up interleaved) -> (values [routes, I], amax fp32 [routes]). The values are
    NVFP4 (E2M1 x E4M3), so values_dtype=float16 stores them exactly."""
    routes, two_i = inner.shape
    width = two_i // 2
    workers = (width // 16 + 31) // 32 * 32
    kernel = _get("swiglu_quantize_nvfp4",
                  ["inner", "xmax", "token_of_route", "maxima", "denominator", "ids", "scores", "caps"],
                  ["values", "amax"], _SWIGLU_NVFP4)
    caps = mx.array([gate_cap, up_cap], dtype=mx.float32)
    return kernel(inputs=[inner, xmax, token_of_route, maxima, denominator, ids, scores, caps],
                  template=[("I", width), ("G", workers), ("MaxProduct", max_product)],
                  grid=(workers, routes, 1), threadgroup=(workers, 1, 1),
                  output_shapes=[(routes, width), (routes,)], output_dtypes=[values_dtype, mx.float32])


def swiglu_quantize_mxfp8(inner, scores, gate_cap, up_cap, values_dtype: mx.Dtype = mx.float32):
    """inner fp32 [routes, 2I] -> MXFP8 fake-quantized values [routes, I] (exact in bf16 as well)."""
    routes, two_i = inner.shape
    width = two_i // 2
    threads = (width // 32 + 31) // 32 * 32
    kernel = _get("swiglu_quantize_mxfp8", ["inner", "scores", "caps"], ["values"], _SWIGLU_MXFP8)
    caps = mx.array([gate_cap, up_cap], dtype=mx.float32)
    return kernel(inputs=[inner, scores, caps], template=[("I", width), ("OutT", values_dtype)], grid=(threads, routes, 1),
                  threadgroup=(threads, 1, 1), output_shapes=[(routes, width)], output_dtypes=[values_dtype])[0]


def expert_sum_nvfp4(down, amax, maxima, denominator, ids, order, top_k: int, max_product: int = 1536):
    """down fp32 [routes, H] -> bf16 [routes // top_k, H]."""
    routes, h = down.shape
    tokens = routes // top_k
    kernel = _get("expert_sum_nvfp4", ["down", "amax", "maxima", "denominator", "ids", "order"], ["out"], _SUM_NVFP4)
    return kernel(inputs=[down, amax, maxima, denominator, ids, order],
                  template=[("H", h), ("K", top_k), ("MaxProduct", max_product)],
                  grid=(h, tokens, 1), threadgroup=(min(h, 256), 1, 1),
                  output_shapes=[(tokens, h)], output_dtypes=[mx.bfloat16])[0]


def expert_sum_mxfp8(down, order, top_k: int):
    """down fp32 [routes, H] (pre-rounding) -> bf16 [routes // top_k, H]."""
    routes, h = down.shape
    tokens = routes // top_k
    kernel = _get("expert_sum_mxfp8", ["down", "order"], ["out"], _SUM_MXFP8)
    return kernel(inputs=[down, order], template=[("H", h), ("K", top_k)], grid=(h, tokens, 1),
                  threadgroup=(min(h, 256), 1, 1), output_shapes=[(tokens, h)], output_dtypes=[mx.bfloat16])[0]
