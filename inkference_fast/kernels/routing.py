"""Sigmoid top-k expert routing in one launch (replaces ~9 graph ops per visit).

Selection: sigmoid(logit) + bias, highest first, ties to the lower expert index (as Ollama's route_topk).
Weights: the chosen experts' sigmoids divided by their sum, times route_scale. The reference computes the same
quantity as softmax(log sigmoid), so weights can differ in the last bits; the selected sets match.
"""
from __future__ import annotations

import mlx.core as mx

from inkference_ref.experts import route_experts
from . import enabled

_SOURCE = """
uint row = threadgroup_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
float sel[EPL];
float sig[EPL];
for (uint j = 0; j < EPL; ++j) {
    uint e = lane * EPL + j;
    float x = logits[row * E + e];
    float t = 1.0f / (1.0f + metal::exp(-metal::abs(x)));   // MLX's sigmoid formulation
    float s = x < 0.0f ? 1.0f - t : t;
    sig[j] = s;
    sel[j] = s + float(bias[e]);
}
uint chosen[K];
float weight[K];
float total = 0.0f;
for (uint k = 0; k < K; ++k) {
    float best = -INFINITY;
    uint best_index = 0xFFFFFFFFu;
    for (uint j = 0; j < EPL; ++j) {
        if (sel[j] > best) { best = sel[j]; best_index = lane * EPL + j; }
    }
    float top = simd_max(best);
    uint winner = simd_min(best == top ? best_index : 0xFFFFFFFFu);
    float mine = 0.0f;
    if (winner / EPL == lane) {
        uint j = winner % EPL;
        mine = sig[j];
        sel[j] = -INFINITY;
    }
    float s = simd_sum(mine);            // exactly one lane contributes
    chosen[k] = winner;
    weight[k] = s;
    total += s;
}
if (lane == 0) {
    for (uint k = 0; k < K; ++k) {
        indices[row * K + k] = chosen[k];
        weights[row * K + k] = weight[k] / total * scale[0];
    }
}
"""

_kernel = None


def route_topk(logits: mx.array, bias: mx.array | None, top_k: int, scale: float) -> tuple[mx.array, mx.array]:
    """logits fp32 [N, E] -> (indices uint32 [N, k], weights fp32 [N, k])."""
    n, experts = logits.shape
    if not enabled("route_topk") or bias is None or experts % 32 or logits.dtype != mx.float32:
        return route_experts(logits, bias, top_k, scale)
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="inkference_route_topk", input_names=["logits", "bias", "scale"],
                                       output_names=["indices", "weights"], source=_SOURCE)
    return tuple(_kernel(inputs=[logits, bias, mx.array([scale], dtype=mx.float32)],
                         template=[("E", experts), ("EPL", experts // 32), ("K", top_k)],
                         grid=(32, n, 1), threadgroup=(32, 1, 1),
                         output_shapes=[(n, top_k), (n, top_k)], output_dtypes=[mx.uint32, mx.float32]))
