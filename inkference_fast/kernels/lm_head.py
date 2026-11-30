"""LM head: bf16 weights, fp32 accumulation, softcap; plus a fused GEMV + argmax for greedy decode.

Layout follows Strata's ink_linear_bf16_mv1 / ink_unembed_argmax_bf16: SG simdgroups x R rows per threadgroup,
each lane reads 8 bf16 (one uint4) per step at a 512-byte stride, fp32 accumulation, simd_sum. Each row's
arithmetic is the same for any number of input rows M, so results are batch-invariant.
Reading bf16 weights halves the traffic of the reference's fp32 copy (0.92 GB vs 1.84 GB per token).
"""
from __future__ import annotations

import mlx.core as mx

from . import enabled

SG, R = 8, 4                     # simdgroups per threadgroup, rows per simdgroup -> 32 rows per threadgroup
WIDE_M, WIDE_R = 6, 2            # more input rows than WIDE_M: fewer rows per simdgroup (registers)

_COMMON = """
uint tg = threadgroup_position_in_grid.x;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint row0 = (tg * SG + sg) * R;
float acc[M][R];
for (uint m = 0; m < M; ++m) for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
const device uint4* wrows = (const device uint4*)w;
for (uint s = 0; s < H / 256; ++s) {
    uint c = (s * 32 + lane) * 8;
    for (uint r = 0; r < R; ++r) {
        uint row = row0 + r;
        if (row >= V) break;
        uint4 q = wrows[(row * H + c) / 8];
        float wv[8] = {as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u),
                       as_type<float>(q.y << 16), as_type<float>(q.y & 0xFFFF0000u),
                       as_type<float>(q.z << 16), as_type<float>(q.z & 0xFFFF0000u),
                       as_type<float>(q.w << 16), as_type<float>(q.w & 0xFFFF0000u)};
        for (uint m = 0; m < M; ++m) {
            float xs[8];
            if (XBF) {          // bf16 input rows: one 16-byte load, exact conversion to fp32
                uint4 p = *(const device uint4*)(x + m * H + c);
                xs[0] = as_type<float>(p.x << 16); xs[1] = as_type<float>(p.x & 0xFFFF0000u);
                xs[2] = as_type<float>(p.y << 16); xs[3] = as_type<float>(p.y & 0xFFFF0000u);
                xs[4] = as_type<float>(p.z << 16); xs[5] = as_type<float>(p.z & 0xFFFF0000u);
                xs[6] = as_type<float>(p.w << 16); xs[7] = as_type<float>(p.w & 0xFFFF0000u);
            } else {
                float4 a = *(const device float4*)(x + m * H + c);
                float4 b = *(const device float4*)(x + m * H + c + 4);
                xs[0] = a.x; xs[1] = a.y; xs[2] = a.z; xs[3] = a.w;
                xs[4] = b.x; xs[5] = b.y; xs[6] = b.z; xs[7] = b.w;
            }
            float d = 0.0f;
            for (uint i = 0; i < 8; ++i) d = fma(wv[i], xs[i], d);
            acc[m][r] += d;
        }
    }
}
"""

_LOGITS_SOURCE = _COMMON + """
for (uint r = 0; r < R; ++r) {
    uint row = row0 + r;
    for (uint m = 0; m < M; ++m) {
        float total = simd_sum(acc[m][r]);
        if (lane == 0 && row < V) out[m * V + row] = metal::precise::tanh(total / cap[0]) * cap[0];
    }
}
"""

_ARGMAX_SOURCE = _COMMON + """
// Per input row m (M <= 8). Softcap is monotonic, so the argmax of the raw dot products is the argmax of the
// logits. Each row's sums are computed exactly as for M == 1; ties go to the lowest vocabulary id.
threadgroup float best_value[M * SG];
threadgroup uint best_index[M * SG];
for (uint m = 0; m < M; ++m) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint r = 0; r < R; ++r) {
        uint row = row0 + r;
        float total = simd_sum(acc[m][r]);
        if (row < V && total > bv) { bv = total; bi = row; }
    }
    if (lane == 0) { best_value[m * SG + sg] = bv; best_index[m * SG + sg] = bi; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0 && lane < M) {
    uint m = lane;
    float v = best_value[m * SG];
    uint i = best_index[m * SG];
    for (uint g = 1; g < SG; ++g) {
        if (best_value[m * SG + g] > v) { v = best_value[m * SG + g]; i = best_index[m * SG + g]; }
    }
    part_value[m * NG + tg] = v;
    part_index[m * NG + tg] = i;
}
"""

_kernels: dict[str, object] = {}


def _kernel(kind: str):
    if kind not in _kernels:
        if kind == "logits":
            _kernels[kind] = mx.fast.metal_kernel(name="inkference_lm_head_logits", input_names=["x", "w", "cap"],
                                                  output_names=["out"], source=_LOGITS_SOURCE)
        else:
            _kernels[kind] = mx.fast.metal_kernel(name="inkference_lm_head_argmax", input_names=["x", "w"],
                                                  output_names=["part_value", "part_index"], source=_ARGMAX_SOURCE)
    return _kernels[kind]


def _rows(hidden: mx.array, h: int) -> mx.array:
    """Input rows [M, H]: bf16 rows are read as they are (bf16 -> fp32 is exact), anything else as fp32."""
    x = hidden.reshape(-1, h)
    return x if x.dtype == mx.bfloat16 else x.astype(mx.float32)


def _r(m: int) -> int:
    return R if m <= WIDE_M else WIDE_R


def _grid(vocab: int, r: int = R) -> tuple[int, int]:
    groups = (vocab + SG * r - 1) // (SG * r)
    return groups, groups * 32 * SG


def lm_head_logits(hidden: mx.array, weight: mx.array, cap: float) -> mx.array:
    """hidden [..., H] -> softcapped fp32 logits [..., V] with bf16 weight [V, H]."""
    vocab, h = weight.shape
    lead = hidden.shape[:-1]
    x = _rows(hidden, h)
    if not enabled("lm_head") or weight.dtype != mx.bfloat16 or h % 256:
        logits = x.astype(mx.float32) @ weight.astype(mx.float32).T
        return (mx.tanh(logits / cap) * cap).reshape(*lead, vocab)
    capv = mx.array([cap], dtype=mx.float32)
    outs = []
    for start in range(0, x.shape[0], 8):                 # tiles of <= 8 rows; each row computed identically
        tile = x[start:start + 8]
        r = _r(tile.shape[0])
        groups, threads = _grid(vocab, r)
        outs.append(_kernel("logits")(inputs=[tile, weight, capv],
                                      template=[("H", h), ("V", vocab), ("M", tile.shape[0]), ("SG", SG), ("R", r),
                                                ("XBF", tile.dtype == mx.bfloat16)],
                                      grid=(threads, 1, 1), threadgroup=(32 * SG, 1, 1),
                                      output_shapes=[(tile.shape[0], vocab)], output_dtypes=[mx.float32])[0])
    logits = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
    return logits.reshape(*lead, vocab)


def lm_head_argmax(hidden: mx.array, weight: mx.array) -> mx.array:
    """Greedy next tokens (uint32 [M], lazily evaluated) for M <= 8 hidden rows [..., H]. Ties -> lowest id.
    Every row is computed exactly as it would be alone, so a verify step's argmaxes equal plain decoding's."""
    vocab, h = weight.shape
    x = _rows(hidden, h)
    m = x.shape[0]
    if not 1 <= m <= 8:
        raise ValueError("lm_head_argmax takes 1 to 8 rows")
    if not enabled("lm_head") or weight.dtype != mx.bfloat16 or h % 256:
        return mx.argmax(x.astype(mx.float32) @ weight.astype(mx.float32).T, axis=-1).astype(mx.uint32)
    r = _r(m)
    groups, threads = _grid(vocab, r)
    value, index = _kernel("argmax")(inputs=[x, weight],
                                     template=[("H", h), ("V", vocab), ("M", m), ("SG", SG), ("R", r),
                                               ("NG", groups), ("XBF", x.dtype == mx.bfloat16)],
                                     grid=(threads, 1, 1), threadgroup=(32 * SG, 1, 1),
                                     output_shapes=[(m, groups), (m, groups)], output_dtypes=[mx.float32, mx.uint32])
    return mx.take_along_axis(index, mx.argmax(value, axis=-1)[:, None], axis=-1).reshape(m)
