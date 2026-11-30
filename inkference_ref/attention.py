"""Inkling attention: L2-clipped q/k, RMS-normed v, a query-dependent relative-position bias, a per-token
attention sink, short convolutions on k/v, log-length scaling in full-attention layers, and an output gate.

Port of attention.go (selfAttention.forward, clipL2Tensors, relativeBiasGraph, relativeWindowSDPA semantics).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx

from .cache import CONV_K, CONV_V, VisitCache
from .conv import ShortConv

RESIDUAL_EPSILON = 1e-6   # residual.go:residualEpsilon, also used by clipL2


def linear(x: mx.array, weight: mx.array) -> mx.array:
    """nn.Linear without bias: x @ W.T in the inputs' dtype."""
    return x @ weight.T


def clip_l2(x: mx.array, weight: mx.array | None, tau: mx.array | None, threshold: float) -> mx.array:
    """Port of attention.go:clipL2Tensors. fp32: v = x*weight; v *= min(thr/(|v|+eps), 1); v *= tau; cast back."""
    values = x.astype(mx.float32)
    if weight is not None:
        values = values * weight.astype(mx.float32)
    norm = mx.sqrt(mx.sum(values * values, axis=-1, keepdims=True))
    factor = mx.array(threshold, mx.float32) / (norm + RESIDUAL_EPSILON)
    values = values * mx.minimum(factor, 1.0)
    if tau is not None:
        values = values * tau
    return values.astype(x.dtype)


def log_tau(offset: int, tokens: int, floor: float, alpha: float) -> mx.array:
    """tau = 1 + alpha * ln(max(position/floor, 1)) with 1-based positions. Shape [1, T, 1, 1]."""
    length = (offset + mx.arange(1, tokens + 1)).astype(mx.float32)
    ratio = mx.maximum(length / mx.array(floor, mx.float32), 1.0)
    return (mx.log(ratio) * mx.array(alpha, mx.float32) + 1.0).reshape(1, tokens, 1, 1)


def relative_bias(table: mx.array, q_first: int, k_first: int, keys: int) -> mx.array:
    """bias[b,h,i,j] = table[b,h,i,d] for d = q_pos(i) - k_pos(j) in [0, R), else 0. fp32 [B,H,T,S].
    Port of attention.go:relativeBiasGraph (with explicit positions)."""
    t, r = table.shape[2], table.shape[3]
    distance = (q_first + mx.arange(t))[:, None] - (k_first + mx.arange(keys))[None, :]       # [T, S]
    index = mx.clip(distance, 0, r - 1).astype(mx.int32)
    bias = mx.take_along_axis(table, index[None, None], axis=-1).astype(mx.float32)
    return mx.where((distance >= 0) & (distance < r), bias, 0.0)


def relative_attention(q: mx.array, k: mx.array, v: mx.array, table: mx.array, sink: mx.array,
                       q_first: int, k_first: int, window: int, scale: float) -> mx.array:
    """Attention core, all fp32 (attention.go keeps attention in fp32 through the output gate).

    q: [B,H,T,D]; k, v: [B,KV,S,D] (the full history to attend, including this step); table: [B,H,T,R];
    sink: [B,H,T,1]. Allowed keys: causal, and for sliding-window layers distance < window.
    The sink is one extra softmax logit per (head, query): implemented as Ollama does, by subtracting it from
    the bias and passing a zero sink per head (same softmax denominator). Returns [B,H,T,D] fp32."""
    s = k.shape[2]
    q = q.astype(mx.float32)
    k = k.astype(mx.float32)
    v = v.astype(mx.float32)
    distance = (q_first + mx.arange(q.shape[2]))[:, None] - (k_first + mx.arange(s))[None, :]
    allowed = distance >= 0
    if window > 0:
        allowed = allowed & (distance < window)
    shifted = relative_bias(table, q_first, k_first, s) - sink.astype(mx.float32)
    mask = mx.where(allowed[None, None], shifted, -mx.inf)
    sinks = mx.zeros((q.shape[1],), dtype=mx.float32)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)


@dataclass
class Attention:
    """Port of attention.go:selfAttention. Weights are bf16 [out, in] matrices."""
    wq: mx.array
    wk: mx.array
    wv: mx.array
    wo: mx.array
    wr: mx.array
    wgate: mx.array
    wsink: mx.array
    position_projection: mx.array     # rel_logits_proj.proj [d_rel, R]
    q_scale: mx.array                 # q_l2_clip.scale [heads, head_dim]
    r_scale: mx.array                 # rel_l2_clip.scale [heads, d_rel]
    key_conv: ShortConv
    value_conv: ShortConv
    head_dim: int
    heads: int
    kv_heads: int
    window: int                       # 0 = full attention
    eps: float
    qk_clip: float
    rel_clip: float
    log_floor: float
    log_alpha: float

    def project(self, xq: mx.array, xk: mx.array, xv: mx.array, cache: VisitCache, offset: int):
        """Projections, convs, clipping and bias table: everything before the attention core.
        Returns q [B,H,T,D], k/v [B,KV,T,D] (bf16), table [B,H,T,R], sink [B,H,T,1]."""
        b, t, _ = xq.shape
        q = linear(xq, self.wq).reshape(b, t, self.heads, self.head_dim)
        k, cache.conv_tails[CONV_K] = self.key_conv(linear(xk, self.wk), xk, cache.conv_tails[CONV_K])
        v, cache.conv_tails[CONV_V] = self.value_conv(linear(xv, self.wv), xv, cache.conv_tails[CONV_V])
        k = k.reshape(b, t, self.kv_heads, self.head_dim)
        v = v.reshape(b, t, self.kv_heads, self.head_dim)
        r = linear(xq, self.wr).reshape(b, t, self.heads, self.position_projection.shape[0])
        tau = None
        if self.window == 0 and self.log_floor > 0 and self.log_alpha != 0:
            tau = log_tau(offset, t, self.log_floor, self.log_alpha)
        q = clip_l2(q, self.q_scale, tau, self.qk_clip).transpose(0, 2, 1, 3)
        k = clip_l2(k, None, None, self.qk_clip).transpose(0, 2, 1, 3)
        v = mx.fast.rms_norm(v, None, self.eps).transpose(0, 2, 1, 3)
        r = clip_l2(r, self.r_scale, tau, self.rel_clip)
        table = (r @ self.position_projection).transpose(0, 2, 1, 3)
        sink = linear(xq, self.wsink).transpose(0, 2, 1)[..., None]
        return q, k, v, table, sink

    def __call__(self, xq: mx.array, xk: mx.array, xv: mx.array, cache: VisitCache, offset: int) -> mx.array:
        b, t, _ = xq.shape
        q, k, v, table, sink = self.project(xq, xk, xv, cache, offset)
        keys, values, k_first = cache.append(k, v, offset)
        scale = 1.0 / math.sqrt(self.head_dim)
        attended = relative_attention(q, keys, values, table, sink, offset, k_first, self.window, scale)
        attended = attended.transpose(0, 2, 1, 3).reshape(b, t, self.heads * self.head_dim)
        gate = linear(xq, self.wgate)
        gated = (attended.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(xq.dtype)
        return linear(gated, self.wo)
