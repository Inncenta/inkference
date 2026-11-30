"""Prefill flash attention with the relative-position bias and per-token sink, without materializing the dense
[H, T, S] bias. Port of mlx-lm PR #2086 kernels.py:relative_attention (Copyright © 2026 Apple Inc., MIT; see NOTICE).

Changes: K/V tiles are staged with 16-byte loads (bf16 inputs); the output is fp32, so the attention result is not rounded to bf16 before the output gate (inkference_ref
keeps attention in fp32 through the gate); or, with a gate input, the gate is applied in the epilogue:
bf16(attention * sigmoid(gate)) with MLX's sigmoid formula, the same bits as the separate fp32 ops.

Numerics: Q, K, V and the probabilities pass through half precision in simdgroup matrices, with fp32
accumulation. q/k are L2-clipped and v has unit RMS, so half holds them. This differs from the reference's
fp32 attention at the rounding level only.
"""
from __future__ import annotations

import mlx.core as mx

BQ, TG = 32, 128
# Measured (step 4): staging K/V with 16-byte loads is 1.10-1.14x faster than per-element loads, same bits.
# Running the 3 query heads of a KV group in one threadgroup (K/V staged once) was 0.92-0.96x: not used.

_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK = 16;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const float qscale = scale[0] * LOG2E;
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];
    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device T* qp = q + head * q_strides[1] + row * q_strides[2] + db * 8 + fn;
            qv = half2(float(qp[0]), float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }
    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float row_max = row_ok ? float(sinks[row * HQ + head]) * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const device T* bias = rel + (size_t(row_ok ? row : 0) * HQ + head) * R;
    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    const device T* k_head = k + kv_head * k_strides[1];
    const device T* v_head = v + kv_head * v_strides[1];
    for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BK * D / 8; c += TG) {
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            if (VEC) {                          // bf16 rows with unit stride: one 16-byte load per 8 values
                uint4 kw = uint4(0), vw = uint4(0);
                if (key < S) {
                    kw = *(const device uint4*)(k_head + key * k_strides[2] + col);
                    vw = *(const device uint4*)(v_head + key * v_strides[2] + col);
                }
                half4 v_lo, v_hi;
                for (int j = 0; j < 4; ++j) {
                    const float k0f = as_type<float>(kw[j] << 16), k1f = as_type<float>(kw[j] & 0xFFFF0000u);
                    const float v0f = as_type<float>(vw[j] << 16), v1f = as_type<float>(vw[j] & 0xFFFF0000u);
                    Ks[(col + 2 * j) * LDK + r] = half(k0f);
                    Ks[(col + 2 * j + 1) * LDK + r] = half(k1f);
                    if (j < 2) { v_lo[2 * j] = half(v0f); v_lo[2 * j + 1] = half(v1f); }
                    else { v_hi[2 * j - 4] = half(v0f); v_hi[2 * j - 3] = half(v1f); }
                }
                *(threadgroup half4*)(Vs + r * LDV + col) = v_lo;
                *(threadgroup half4*)(Vs + r * LDV + col + 4) = v_hi;
            } else {
                for (int j = 0; j < 8; ++j) {
                    float kx = 0.0f, vx = 0.0f;
                    if (key < S) {
                        kx = float(k_head[key * k_strides[2] + col + j]);
                        vx = float(v_head[key * v_strides[2] + col + j]);
                    }
                    Ks[(col + j) * LDK + r] = half(kx);
                    Vs[r * LDV + col + j] = half(vx);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) continue;
        simdgroup_float8x8 scores[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }
        float tile_max = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && d >= 0 && (WINDOW == 0 || d < WINDOW);
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (d < R) s += float(bias[d]) * LOG2E;
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        const float new_max = max(row_max, tile_max);
        const float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;
        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }
    if (row_ok) {
        device OutT* op = out + (size_t(row) * HQ + head) * D;
        auto gp = gate + size_t(row) * gate_strides[0] + head * D;      // constant space for the placeholder
        for (int db = 0; db < D / 8; ++db) {
            for (int e = 0; e < 2; ++e) {
                const float a = acc[db].thread_elements()[e] / row_sum;
                if (GATED) {                    // inkference_ref: attended * sigmoid(gate) in fp32 (MLX's Sigmoid)
                    const float g = float(gp[db * 8 + fn + e]);
                    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
                    op[db * 8 + fn + e] = static_cast<OutT>(a * (g < 0.0f ? y : 1.0f - y));
                } else {
                    op[db * 8 + fn + e] = static_cast<OutT>(a);
                }
            }
        }
    }
"""

_kernel = None
_NO_GATE: dict = {}


def flash_relative_attention(q: mx.array, k: mx.array, v: mx.array, rel: mx.array, sinks: mx.array, scale: float,
                             window: int, gate: mx.array | None = None) -> mx.array:
    """q (1, Hq, L, D), k/v (1, Hkv, S, D), bf16, with the queries at the last L keys (strided views are fine).
    rel (1, L, Hq, R): the bias at distances below R. sinks (1, L, Hq). Returns fp32 (1, L, Hq, D); with gate
    (L, Hq*D) bf16 (rows may be strided), returns bf16(attention * sigmoid(gate)) instead."""
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="inkference_flash_relative_attention",
                                       input_names=["q", "k", "v", "rel", "sinks", "sizes", "scale", "gate"],
                                       output_names=["out"], source=_SOURCE, ensure_row_contiguous=False)
    _, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    gated = gate is not None
    if gated and gate.shape != (length, hq * d):
        raise ValueError(f"gate must be ({length}, {hq * d}) with unit column stride (a column slice is fine)")
    out_dtype = q.dtype if gated else mx.float32
    vec = q.dtype == mx.bfloat16 and k.dtype == mx.bfloat16 and v.dtype == mx.bfloat16 and d % 8 == 0
    if not gated and q.dtype not in _NO_GATE:
        _NO_GATE[q.dtype] = mx.zeros((1, 1), dtype=q.dtype)
        mx.eval(_NO_GATE[q.dtype])
    return _kernel(inputs=[q, k, v, mx.contiguous(rel), mx.contiguous(sinks.astype(mx.float32)),
                           mx.array([length, s], dtype=mx.int32), mx.array([scale], dtype=mx.float32),
                           gate if gated else _NO_GATE[q.dtype]],
                   template=[("T", q.dtype), ("D", d), ("HQ", hq), ("HKV", hkv), ("R", rel.shape[-1]),
                             ("WINDOW", window), ("BQ", BQ), ("TG", TG), ("GATED", gated), ("OutT", out_dtype),
                             ("VEC", vec)],
                   grid=((length + BQ - 1) // BQ * TG, hq, 1), threadgroup=(TG, 1, 1),
                   output_shapes=[(1, length, hq, d)], output_dtypes=[out_dtype])[0]
