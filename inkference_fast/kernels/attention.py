"""Decode/verify attention kernels (T <= 8 query rows).

attention_prep: the elementwise work between the projections and the cache, in one launch:
- L2 clip of q (with per-head scale and tau), k and r (with scale and tau);
- parameterless RMS norm of v.

relative_attention_decode: split-K attention straight from the KV cache.
- One threadgroup per (query row, KV head, key part); one simdgroup per query head of that KV group, so each
  K/V row is read once for its 3 query heads.
- The bias table bf16(r . proj[:, d]) for d < 1024 is built in threadgroup memory; distances past the
  range get no bias. The per-token sink is an extra softmax logit in part 0.
- fp32 online softmax. Parts are merged by attention_merge, which also applies the sigmoid output gate.
- Batch-invariant: each query row splits its keys exactly as a one-row decode at its position would
  (decode_parts of its own span), so a verify step of T rows reproduces T single-token steps bit for bit.
  The grid has the parts of the step's last row; rows that need fewer parts leave the extra ones empty.
- Designs from Ollama's relative_attention_part/merge and Strata's ink_relpos_gqa_splitk (both MIT).

Cache layout: [slots, kv_heads, head_dim] bf16. Position p lives in slot p % CAP for ring caches (sliding
layers), otherwise slot p.
"""
from __future__ import annotations

import math

import mlx.core as mx

_PREP_SOURCE = """
#pragma clang fp contract(off) reassociate(off)
uint tg = threadgroup_position_in_grid.x;
uint t = threadgroup_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
const float qk_clip = consts[0], rel_clip = consts[1], eps = consts[2];
float tau = taus[t];
if (tg < HQ) {                                       // q head: x * scale, clip, * tau
    uint h = tg;
    float v[4]; float ss = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint d = lane * 4 + i;
        v[i] = float(q[t * HQ * D + h * D + d]) * float(q_scale[h * D + d]);
        ss += v[i] * v[i];
    }
    float norm = metal::sqrt(simd_sum(ss));
    float f = min(qk_clip / (norm + 1e-6f), 1.0f);
    for (uint i = 0; i < 4; ++i) qc[t * HQ * D + h * D + lane * 4 + i] = bfloat((v[i] * f) * tau);
} else if (tg < HQ + HKV) {                          // k head: clip
    uint h = tg - HQ;
    float v[4]; float ss = 0.0f;
    for (uint i = 0; i < 4; ++i) { v[i] = float(k[t * HKV * D + h * D + lane * 4 + i]); ss += v[i] * v[i]; }
    float norm = metal::sqrt(simd_sum(ss));
    float f = min(qk_clip / (norm + 1e-6f), 1.0f);
    for (uint i = 0; i < 4; ++i) kc[t * HKV * D + h * D + lane * 4 + i] = bfloat(v[i] * f);
} else if (tg < HQ + 2 * HKV) {                      // v head: RMS norm, no weight
    uint h = tg - HQ - HKV;
    float v[4]; float ss = 0.0f;
    for (uint i = 0; i < 4; ++i) { v[i] = float(vin[t * HKV * D + h * D + lane * 4 + i]); ss += v[i] * v[i]; }
    float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + eps);
    for (uint i = 0; i < 4; ++i) vn[t * HKV * D + h * D + lane * 4 + i] = bfloat(v[i] * inv);
} else {                                             // r head (DR dims): x * scale, clip, * tau
    uint h = tg - HQ - 2 * HKV;
    float v = 0.0f;
    if (lane < DR) v = float(r[t * HQ * DR + h * DR + lane]) * float(r_scale[h * DR + lane]);
    float norm = metal::sqrt(simd_sum(v * v));
    float f = min(rel_clip / (norm + 1e-6f), 1.0f);
    if (lane < DR) rc[t * HQ * DR + h * DR + lane] = bfloat((v * f) * tau);
}
"""

_ATTN_SOURCE = """
uint part = threadgroup_position_in_grid.x;
uint kvh = threadgroup_position_in_grid.y;
uint t = threadgroup_position_in_grid.z;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint h = kvh * GQA + sg;
int pq = params[0] + int(t);
int lo = WINDOW > 0 ? max(0, pq - WINDOW + 1) : 0;
int span = pq - lo + 1;
int prow = 1;                                             // decode_parts(span), capped by the grid's P
while (prow < P && span > PART_KEYS * prow) prow *= 2;
uint base = (t * HQ + h) * P + part;
if (int(part) >= prow) {                                  // uniform per threadgroup: no barrier is skipped
    if (lane == 0) { pm[base] = -INFINITY; pl[base] = 0.0f; }
    for (uint i = 0; i < 4; ++i) pacc[base * D + lane * 4 + i] = 0.0f;
    return;
}
int chunk = (span + prow - 1) / prow;
int p0 = lo + int(part) * chunk;
int p1 = min(pq, p0 + chunk - 1);
int dmin = pq - p1;
int ntab = max(0, min(pq - p0, RR - 1) - dmin + 1);      // distances in [dmin, dmin + ntab) get bias

threadgroup float table[GQA * TBL];
float rr[DR];
for (uint i = 0; i < DR; ++i) rr[i] = float(r[t * HQ * DR + h * DR + i]);
for (int j = int(lane); j < ntab; j += 32) {
    int d = dmin + j;
    float acc = 0.0f;
    for (uint i = 0; i < DR; ++i) acc = fma(rr[i], float(proj[i * RR + d]), acc);
    table[sg * TBL + j] = float(bfloat(acc));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float q4[4];
for (uint i = 0; i < 4; ++i) q4[i] = float(q[t * HQ * D + h * D + lane * 4 + i]);
float m = -INFINITY, l = 0.0f;
float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
if (part == 0) { m = float(sink[t * HQ + h]); l = 1.0f; }
// KU keys per iteration: all their K/V loads are issued before any is used, so each simdgroup keeps KU keys
// in flight instead of one (a key-at-a-time loop streamed K/V at only ~70 GB/s on the M3 Pro).
for (int p = p0; p <= p1; p += KU) {
    float s[KU];
    float vv[KU][4];
    for (uint u = 0; u < KU; ++u) {
        int pk = p + int(u);
        bool ok = pk <= p1;
        uint slot = RING ? uint(ok ? pk : p) % CAP : uint(ok ? pk : p);
        const device bfloat16_t* kr = kc + (slot * HKV + kvh) * D + lane * 4;
        const device bfloat16_t* vr = vc + (slot * HKV + kvh) * D + lane * 4;
        float dot = 0.0f;
        for (uint i = 0; i < 4; ++i) { dot = fma(q4[i], float(kr[i]), dot); vv[u][i] = float(vr[i]); }
        s[u] = dot;
    }
    float tile_max = -INFINITY;
    for (uint u = 0; u < KU; ++u) {
        int pk = p + int(u);
        float sv = simd_sum(s[u]) * scale[0];
        int d = pq - pk;
        if (d - dmin < ntab) sv += table[sg * TBL + (d - dmin)];
        s[u] = pk <= p1 ? sv : -INFINITY;
        tile_max = max(tile_max, s[u]);
    }
    float mn = max(m, tile_max);
    float corr = metal::exp(m - mn);
    l = l * corr;
    for (uint i = 0; i < 4; ++i) acc[i] = acc[i] * corr;
    for (uint u = 0; u < KU; ++u) {
        float e = metal::exp(s[u] - mn);
        l += e;
        for (uint i = 0; i < 4; ++i) acc[i] = fma(e, vv[u][i], acc[i]);
    }
    m = mn;
}
if (lane == 0) { pm[base] = m; pl[base] = l; }
for (uint i = 0; i < 4; ++i) pacc[base * D + lane * 4 + i] = acc[i];
"""

_MERGE_SOURCE = """
uint h = threadgroup_position_in_grid.x;
uint t = threadgroup_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint base = (t * HQ + h) * P;
float mx_ = -INFINITY;
for (uint p = 0; p < P; ++p) mx_ = max(mx_, pm[base + p]);
float total = 0.0f;
float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint p = 0; p < P; ++p) {
    float w = pm[base + p] == -INFINITY ? 0.0f : metal::exp(pm[base + p] - mx_);
    total += pl[base + p] * w;
    for (uint i = 0; i < 4; ++i) acc[i] += pacc[(base + p) * D + lane * 4 + i] * w;
}
for (uint i = 0; i < 4; ++i) {
    uint d = h * D + lane * 4 + i;
    float g = float(gate[t * HQ * D + d]);
    float sig = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    sig = g < 0.0f ? 1.0f - sig : sig;
    out[t * HQ * D + d] = bfloat((acc[i] / total) * sig);
}
"""

PART_KEYS = 32           # keys per split part in decode attention
MAX_PARTS = 64


def decode_parts(span: int) -> int:
    """Key-range splits for a query row that attends to `span` keys. At decode there are only 8 KV-head
    threadgroups per part, so the kernel is latency-bound unless the keys are split finely. Measured on the
    M3 Pro: about 32 keys per part beat 256 by ~4 ms/token. Powers of two up to 64, so few kernel variants
    are compiled. The kernel recomputes this per row (see the module docstring)."""
    p = 1
    while p < MAX_PARTS and span > PART_KEYS * p:
        p *= 2
    return p


_kernels: dict[str, object] = {}


def _get(name, inputs, outputs, source):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name=f"inkference_{name}", input_names=inputs, output_names=outputs,
                                              source=source)
    return _kernels[name]


def attention_prep(q, k, v, r, q_scale, r_scale, tau, qk_clip, rel_clip, eps):
    """q [T, HQ*D], k/v [T, HKV*D], r [T, HQ*DR] (bf16, post-conv for k/v); tau fp32 [T].
    Returns bf16 (q_clipped, k_clipped, v_normed, r_clipped), same shapes."""
    t = q.shape[0]
    hq, d = q_scale.shape
    hkv = k.shape[1] // d
    dr = r_scale.shape[1]
    kernel = _get("attention_prep", ["q", "k", "vin", "r", "q_scale", "r_scale", "taus", "consts"],
                  ["qc", "kc", "vn", "rc"], _PREP_SOURCE)
    consts = mx.array([qk_clip, rel_clip, eps], dtype=mx.float32)
    return kernel(inputs=[q, k, v, r, q_scale, r_scale, tau, consts],
                  template=[("HQ", hq), ("HKV", hkv), ("D", d), ("DR", dr)],
                  grid=(32 * (2 * hq + 2 * hkv), t, 1), threadgroup=(32, 1, 1),
                  output_shapes=[q.shape, k.shape, v.shape, r.shape],
                  output_dtypes=[mx.bfloat16] * 4)


def relative_attention_decode(q, r, proj, sink, gate, k_cache, v_cache, q_pos: int, window: int, ring: int,
                              parts: int):
    """q, gate [T, HQ*D]; r [T, HQ*DR]; sink [T, HQ] (bf16). k/v_cache [slots, HKV, D] bf16.
    q_pos is the absolute position of query row 0; ring = slot capacity for ring caches (0 = linear).
    parts: a power of two, the grid's key splits. Each row uses min(parts, decode_parts(its span)); pass
    decode_parts(span of the last row) for batch-invariant results.
    Returns the gated attention output, bf16 [T, HQ*D]."""
    if parts < 1 or parts & (parts - 1) or parts > MAX_PARTS:
        raise ValueError(f"parts must be a power of two <= {MAX_PARTS}, got {parts}")
    t = q.shape[0]
    _, hkv, d = k_cache.shape
    dr, rr = proj.shape
    hq = sink.shape[1]
    gqa = hq // hkv
    params = mx.array([q_pos], dtype=mx.int32)
    scale = mx.array([1.0 / math.sqrt(d)], dtype=mx.float32)
    template = [("HQ", hq), ("HKV", hkv), ("GQA", gqa), ("D", d), ("DR", dr), ("RR", rr), ("P", parts),
                ("WINDOW", window), ("RING", ring > 0), ("CAP", max(ring, 1)), ("TBL", rr), ("KU", 8),
                ("PART_KEYS", PART_KEYS)]
    kernel = _get("relative_attention_decode",
                  ["q", "r", "proj", "sink", "kc", "vc", "params", "scale"],
                  ["pm", "pl", "pacc"], _ATTN_SOURCE)
    pm, pl, pacc = kernel(inputs=[q, r, proj, sink, k_cache, v_cache, params, scale], template=template,
                          grid=(parts * 32 * gqa, hkv, t),
                          threadgroup=(32 * gqa, 1, 1),
                          output_shapes=[(t * hq * parts,), (t * hq * parts,), (t * hq * parts, d)],
                          output_dtypes=[mx.float32, mx.float32, mx.float32])
    merge = _get("attention_merge", ["pm", "pl", "pacc", "gate"], ["out"], _MERGE_SOURCE)
    return merge(inputs=[pm, pl, pacc, gate], template=[("HQ", hq), ("D", d), ("P", parts)],
                 grid=(32 * hq, t, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(t, hq * d)], output_dtypes=[mx.bfloat16])[0]
