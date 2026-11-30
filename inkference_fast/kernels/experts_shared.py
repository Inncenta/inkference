"""Route-shared expert matvec for verify steps (2..8 token rows): each unique expert's weights are read once and
applied to every route that chose it (Strata's ink_moe_plan idea; Ollama's short_gather_qmm route sharing).

expert_plan: one threadgroup turns the R = T*8 route expert ids into slots, one per unique expert (ascending
expert id), each holding that expert's routes in ascending route order (at most T: a token picks an expert once).

expert_qmv_nvfp4_shared: like kernels.experts.expert_qmv_nvfp4, but a threadgroup serves one slot. Every route's
arithmetic is identical to the single-route kernel (same lane-to-word walk, FMA chain, scale FMA and simd_sum),
so results are bit-identical to it and to plain decoding. Empty slots exit at once.
"""
from __future__ import annotations

import mlx.core as mx

from .experts import RPS_QMV, SG_QMV, _get

_PLAN = """
// thread e = expert id (one threadgroup of E threads); R routes, T = max routes per expert
uint e = thread_index_in_threadgroup;
uint mine[T];
uint n = 0;
for (uint r = 0; r < R && n < T; ++r) {
    if (ids[r] == e) { mine[n] = r; ++n; }
}
threadgroup uint prefix[E];
prefix[e] = n > 0 ? 1 : 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint stride = 1; stride < E; stride *= 2) {
    uint left = e >= stride ? prefix[e - stride] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix[e] += left;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint total = prefix[E - 1];
if (n > 0) {
    uint slot = prefix[e] - 1;
    slot_expert[slot] = e;
    slot_count[slot] = n;
    for (uint i = 0; i < T; ++i) slot_routes[slot * T + i] = i < n ? mine[i] : 0;
}
for (uint s = total + e; s < R; s += E) slot_count[s] = 0;      // unused slots: the matvec skips them
"""

_QMV_SHARED = """
// One threadgroup = (row tile, slot). y[route, n] for every route of the slot's expert, each computed exactly as
// expert_qmv_nvfp4 computes it for a single route.
uint slot = threadgroup_position_in_grid.y;
uint count = slot_count[slot];
if (count == 0) return;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint row0 = (threadgroup_position_in_grid.x * SG + sg) * RPS;
uint e = slot_expert[slot];
const device uint* wb = w + ulong(e) * N * (K / 8);
const device uchar* sb = s + ulong(e) * N * (K / 16);
uint routes[T];
for (uint j = 0; j < T; ++j) routes[j] = slot_routes[slot * T + j];
float acc[T][RPS];
for (uint j = 0; j < T; ++j) for (uint r = 0; r < RPS; ++r) acc[j][r] = 0.0f;
for (uint word = lane; word < K / 8; word += 32) {
    float wv[RPS][8];
    float scale[RPS];
    for (uint r = 0; r < RPS; ++r) {
        uint row = row0 + r;
        uint q = wb[row * (K / 8) + word];
        uchar code = sb[row * (K / 16) + word / 2];
        scale[r] = float(as_type<half>(ushort(ushort(code & 0x7F) << 7))) * 256.0f;              // E4M3 (positive)
        for (uint i = 0; i < 8; ++i) {
            uint b = (q >> (4 * i)) & 15u;
            wv[r][i] = float(as_type<half>(ushort(((b & 8u) << 12) | ((b & 7u) << 9)))) * 16384.0f;  // E2M1
        }
    }
    for (uint j = 0; j < T; ++j) {
        if (j >= count) break;
        const device float* xv = x + xrow[routes[j]] * K;
        float4 xa = *(const device float4*)(xv + word * 8);
        float4 xb = *(const device float4*)(xv + word * 8 + 4);
        float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        for (uint r = 0; r < RPS; ++r) {
            float d = 0.0f;
            for (uint i = 0; i < 8; ++i) d = fma(wv[r][i], xs[i], d);
            acc[j][r] = fma(d, scale[r], acc[j][r]);
        }
    }
}
for (uint j = 0; j < T; ++j) {
    if (j >= count) break;
    for (uint r = 0; r < RPS; ++r) {
        float total = simd_sum(acc[j][r]);
        if (lane == 0) y[routes[j] * N + row0 + r] = total;
    }
}
"""


_QMV_MXFP8_SHARED = """
// MXFP8 expert matvec, route-shared (same structure as the NVFP4 kernel): W = E4M3 values (4 per uint32, little
// endian) x E8M0 scale per 32 values. One threadgroup = (row tile, slot); each route of the slot's expert gets
// y[route, n] = sum_k x[xrow[route], k] * W[e, n, k], with a fixed per-route order (decode and verify agree).
uint slot = threadgroup_position_in_grid.y;
uint count = slot_count[slot];
if (count == 0) return;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint row0 = (threadgroup_position_in_grid.x * SG + sg) * RPS;
uint e = slot_expert[slot];
const device uint* wb = w + ulong(e) * N * (K / 4);
const device uchar* sb = s + ulong(e) * N * (K / 32);
uint routes[T];
for (uint j = 0; j < T; ++j) routes[j] = slot_routes[slot * T + j];
float acc[T][RPS];
for (uint j = 0; j < T; ++j) for (uint r = 0; r < RPS; ++r) acc[j][r] = 0.0f;
for (uint word = lane; word < K / 4; word += 32) {
    float wv[RPS][4];
    float scale[RPS];
    for (uint r = 0; r < RPS; ++r) {
        uint row = row0 + r;
        uint q = wb[row * (K / 4) + word];
        scale[r] = as_type<float>(uint(sb[row * (K / 32) + word / 8]) << 23);                  // E8M0 = 2^(s-127)
        for (uint i = 0; i < 4; ++i) {
            uint b = (q >> (8 * i)) & 255u;
            wv[r][i] = float(as_type<half>(ushort(((b & 128u) << 8) | ((b & 127u) << 7)))) * 256.0f;   // E4M3
        }
    }
    for (uint j = 0; j < T; ++j) {
        if (j >= count) break;
        float4 xa = *(const device float4*)(x + xrow[routes[j]] * K + word * 4);
        float xs[4] = {xa.x, xa.y, xa.z, xa.w};
        for (uint r = 0; r < RPS; ++r) {
            float d = 0.0f;
            for (uint i = 0; i < 4; ++i) d = fma(wv[r][i], xs[i], d);
            acc[j][r] = fma(d, scale[r], acc[j][r]);
        }
    }
}
for (uint j = 0; j < T; ++j) {
    if (j >= count) break;
    for (uint r = 0; r < RPS; ++r) {
        float total = simd_sum(acc[j][r]);
        if (lane == 0) y[routes[j] * N + row0 + r] = total;
    }
}
"""


import os as _os
# Rows per simdgroup: 4 as in the single-route kernel, fewer when many routes share an expert (register pressure).
WIDE_RPS = int(_os.environ.get("INKFERENCE_SHARED_RPS", "2"))


def expert_plan(route_ids: mx.array, experts: int, max_per_expert: int) -> tuple[mx.array, mx.array, mx.array]:
    """route_ids uint32 [R] -> (slot_expert [R], slot_count [R], slot_routes [R, max_per_expert]), uint32."""
    r = route_ids.shape[0]
    kernel = _get(f"expert_plan", ["ids"], ["slot_expert", "slot_count", "slot_routes"], _PLAN)
    return tuple(kernel(inputs=[route_ids], template=[("R", r), ("E", experts), ("T", max_per_expert)],
                        grid=(experts, 1, 1), threadgroup=(experts, 1, 1),
                        output_shapes=[(r,), (r,), (r * max_per_expert,)],
                        output_dtypes=[mx.uint32, mx.uint32, mx.uint32]))


def expert_qmv_nvfp4_shared(x: mx.array, xrow: mx.array, weight: mx.array, scales: mx.array, plan) -> mx.array:
    """x fp32 [rows, K]; xrow uint32 [R] (x row of each route); weight uint32 [E, N, K/8]; scales uint8
    [E, N, K/16]; plan from expert_plan. Returns fp32 [R, N], bit-identical per route to expert_qmv_nvfp4."""
    slot_expert, slot_count, slot_routes = plan
    routes = slot_count.shape[0]
    t = slot_routes.shape[0] // routes
    n, kw = weight.shape[1], weight.shape[2]
    k = kw * 8
    rps = RPS_QMV if t <= 4 else WIDE_RPS
    rows_per_tg = SG_QMV * rps
    kernel = _get("expert_qmv_nvfp4_shared", ["x", "xrow", "w", "s", "slot_expert", "slot_count", "slot_routes"],
                  ["y"], _QMV_SHARED)
    return kernel(inputs=[x, xrow, weight, scales, slot_expert, slot_count, slot_routes],
                  template=[("K", k), ("N", n), ("SG", SG_QMV), ("RPS", rps), ("T", t)],
                  grid=(n // rows_per_tg * 32 * SG_QMV, routes, 1), threadgroup=(32 * SG_QMV, 1, 1),
                  output_shapes=[(routes, n)], output_dtypes=[mx.float32])[0]


def expert_qmv_mxfp8_shared(x: mx.array, xrow: mx.array, weight: mx.array, scales: mx.array, plan) -> mx.array:
    """MXFP8 version: weight uint32 [E, N, K/4] (E4M3 bytes), scales uint8 [E, N, K/32] (E8M0); x fp32 [rows, K].
    Returns fp32 [R, N]. Same results for a route whatever else shares its expert (decode == verify)."""
    slot_expert, slot_count, slot_routes = plan
    routes = slot_count.shape[0]
    t = slot_routes.shape[0] // routes
    n, kw = weight.shape[1], weight.shape[2]
    k = kw * 4
    rps = RPS_QMV if t <= 4 else WIDE_RPS
    rows_per_tg = SG_QMV * rps
    kernel = _get("expert_qmv_mxfp8_shared", ["x", "xrow", "w", "s", "slot_expert", "slot_count", "slot_routes"],
                  ["y"], _QMV_MXFP8_SHARED)
    return kernel(inputs=[x, xrow, weight, scales, slot_expert, slot_count, slot_routes],
                  template=[("K", k), ("N", n), ("SG", SG_QMV), ("RPS", rps), ("T", t)],
                  grid=(n // rows_per_tg * 32 * SG_QMV, routes, 1), threadgroup=(32 * SG_QMV, 1, 1),
                  output_shapes=[(routes, n)], output_dtypes=[mx.float32])[0]
