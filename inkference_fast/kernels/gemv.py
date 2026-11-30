"""Grouped bf16 GEMV for decode/verify (1..8 rows): one launch computes several projections whose weights are
concatenated row-wise, each column range reading its own input (Ollama's grouped_short_matmul idea, with
Strata's mv1 layout).

out[m, n] = OT( sum_k W[n, k] * x[group(n), m, k] ), with group(n) = 0 for n < E0, 1 for n < E1, else 2.
fp32 accumulation, then one rounding to the output type: bf16 (as MLX's bf16 matmul) or fp32 (the router
logits). Each output row's arithmetic is the same for any M, so results are batch-invariant.
"""
from __future__ import annotations

import mlx.core as mx

from . import enabled

SG, R = 8, 4
WIDE_M, WIDE_R = 6, 2      # more input rows than WIDE_M: fewer rows per simdgroup (registers)

_SOURCE = """
uint tg = threadgroup_position_in_grid.x;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint row0 = (tg * SG + sg) * R;
float acc[M][R];
for (uint m = 0; m < M; ++m) for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
const device uint4* wrows = (const device uint4*)w;
for (uint s = 0; s < K / 256; ++s) {
    uint c = (s * 32 + lane) * 8;
    for (uint r = 0; r < R; ++r) {
        uint row = row0 + r;
        if (row >= N) break;
        uint g = row < E0 ? 0 : (row < E1 ? 1 : 2);
        uint4 q = wrows[(row * K + c) / 8];
        float wv[8] = {as_type<float>(q.x << 16), as_type<float>(q.x & 0xFFFF0000u),
                       as_type<float>(q.y << 16), as_type<float>(q.y & 0xFFFF0000u),
                       as_type<float>(q.z << 16), as_type<float>(q.z & 0xFFFF0000u),
                       as_type<float>(q.w << 16), as_type<float>(q.w & 0xFFFF0000u)};
        const device XT* xg = g == 0 ? x0 : (g == 1 ? x1 : x2);
        for (uint m = 0; m < M; ++m) {
            const device XT* xr = xg + m * RS + g * GOFF + c;
            float xs[8];
            if (XBF) {          // bf16 rows: one 16-byte load, exact conversion to fp32
                uint4 p = *(const device uint4*)xr;
                xs[0] = as_type<float>(p.x << 16); xs[1] = as_type<float>(p.x & 0xFFFF0000u);
                xs[2] = as_type<float>(p.y << 16); xs[3] = as_type<float>(p.y & 0xFFFF0000u);
                xs[4] = as_type<float>(p.z << 16); xs[5] = as_type<float>(p.z & 0xFFFF0000u);
                xs[6] = as_type<float>(p.w << 16); xs[7] = as_type<float>(p.w & 0xFFFF0000u);
            } else {
                for (uint i = 0; i < 8; ++i) xs[i] = float(xr[i]);
            }
            float d = wv[0] * xs[0];
            for (uint i = 1; i < 8; ++i) d = fma(wv[i], xs[i], d);
            acc[m][r] += d;
        }
    }
}
for (uint r = 0; r < R; ++r) {
    uint row = row0 + r;
    for (uint m = 0; m < M; ++m) {
        float total = simd_sum(acc[m][r]);
        if (lane == 0 && row < N) out[m * N + row] = static_cast<OT>(total);
    }
}
"""

_kernel = None


def gemv(xs: list[mx.array] | mx.array, weight: mx.array, ends: tuple[int, int] | None = None,
         out_dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """xs: up to 3 input row blocks [M, K] (the same dtype; a list, or one [M, K] array), or one [M, G, K] array
    whose G groups (1 or 3) are the blocks, read in place. M <= 8; weight bf16 [N, K].
    ends = (E0, E1): rows below E0 read block 0, below E1 block 1, the rest block 2 (None: one group).
    Returns [M, N] in out_dtype (bf16 or fp32)."""
    if isinstance(xs, mx.array) and xs.ndim == 3:
        rows, groups, k = xs.shape
        row_stride, group_offset = groups * k, (k if groups > 1 else 0)
        xs = [xs]
    else:
        groups = 0
        xs = [xs] if isinstance(xs, mx.array) else list(xs)
        rows, k = xs[0].shape
        row_stride, group_offset = k, 0
    n = weight.shape[0]
    e0, e1 = ends if ends is not None else (n, n)
    if not enabled("gemv") or weight.dtype != mx.bfloat16 or k % 256 or rows > 8:
        if groups:
            xs = [xs[0][:, min(g, groups - 1)] for g in range(3)]
        bounds = [0, e0, e1, n]
        compute = mx.float32 if out_dtype == mx.float32 else mx.bfloat16
        parts = [xs[min(g, len(xs) - 1)].astype(compute) @ weight[bounds[g]:bounds[g + 1]].T.astype(compute)
                 for g in range(3) if bounds[g + 1] > bounds[g]]
        return mx.concatenate(parts, axis=-1).astype(out_dtype)
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="inkference_gemv", input_names=["x0", "x1", "x2", "w"],
                                       output_names=["out"], source=_SOURCE)
    while len(xs) < 3:                              # unused groups are never read, but must be bindable
        xs.append(xs[-1])
    r = R if rows <= WIDE_M else WIDE_R           # per-row arithmetic is the same for any r
    tgs = (n + SG * r - 1) // (SG * r)
    return _kernel(inputs=[*xs, weight],
                   template=[("K", k), ("N", n), ("M", rows), ("E0", e0), ("E1", e1), ("SG", SG), ("R", r),
                             ("RS", row_stride), ("GOFF", group_offset), ("XT", xs[0].dtype), ("OT", out_dtype),
                             ("XBF", xs[0].dtype == mx.bfloat16)],
                   grid=(tgs * 32 * SG, 1, 1), threadgroup=(32 * SG, 1, 1),
                   output_shapes=[(rows, n)], output_dtypes=[out_dtype])[0]
