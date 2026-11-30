"""FastAttention: decode/verify (<= 8 rows) through fused kernels, prefill through the reference math, both on
the in-place FastVisitCache.

The input projections of a layer are concatenated once at load, as [q|r|gate|sink] (input xq), [k|k_dyn]
(input xk), [v|v_dyn] (input xv). One grouped GEMV computes them all in decode. The reference Attention used by
prefill gets row views of the same buffer, so the weights are not duplicated.
"""
from __future__ import annotations

import dataclasses
import math

import mlx.core as mx

from inkference_ref.attention import Attention, linear, log_tau, relative_attention
from inkference_ref.cache import CONV_K, CONV_V
from inkference_ref.conv import ShortConv

from .cache import FastVisitCache
from .kernels import enabled
from .kernels.attention import attention_prep, decode_parts, relative_attention_decode
from .kernels.conv import short_conv
from .kernels.gemv import gemv
from .kernels.prefill_attention import flash_relative_attention

DECODE_ROWS = 8


class FastShortConv(ShortConv):
    """ShortConv through the fused conv kernel (bit-identical)."""
    def __call__(self, x, conditioning, tail):
        dynamic = None
        if self.dynamic is not None:
            t = x.shape[1]
            dynamic = linear(conditioning, self.dynamic).astype(mx.float32).reshape(t, self.heads, -1)
        return short_conv(self, x, dynamic, tail)


_ONES: dict[int, mx.array] = {}
_TAU: dict[tuple[float, float], mx.array] = {}


def _ones(t: int) -> mx.array:
    if t not in _ONES:
        _ONES[t] = mx.ones((t,), dtype=mx.float32)
        mx.eval(_ONES[t])
    return _ONES[t]


def _tau(offset: int, t: int, floor: float, alpha: float) -> mx.array:
    """log_tau for positions offset .. offset+t-1, fp32 [T]: a slice of a table built with the same elementwise
    ops (so the same bits), instead of about 7 small launches per global-layer visit."""
    table = _TAU.get((floor, alpha))
    if table is None or table.shape[0] < offset + t:
        n = (offset + t + 4095) // 4096 * 4096
        table = log_tau(0, n, floor, alpha).reshape(n)
        mx.eval(table)
        _TAU[(floor, alpha)] = table
    return table[offset:offset + t]


class FastAttention:
    def __init__(self, ref: Attention):
        self.window = ref.window
        self.heads, self.kv_heads, self.head_dim = ref.heads, ref.kv_heads, ref.head_dim
        dynamic = ref.key_conv.dynamic is not None
        blocks = [ref.wq, ref.wr, ref.wgate, ref.wsink, ref.wk]
        if dynamic:
            blocks.append(ref.key_conv.dynamic)
        blocks.append(ref.wv)
        if dynamic:
            blocks.append(ref.value_conv.dynamic)
        self.w_in = mx.concatenate(blocks, axis=0)
        sizes = [b.shape[0] for b in blocks]
        offsets = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
        names = ["q", "r", "gate", "sink", "k"] + (["k_dyn"] if dynamic else []) + ["v"] + (["v_dyn"] if dynamic else [])
        self.slices = {n: (offsets[i], offsets[i + 1]) for i, n in enumerate(names)}
        self.ends = (self.slices["sink"][1], self.slices["k_dyn" if dynamic else "k"][1])
        view = lambda n: self.w_in[self.slices[n][0]:self.slices[n][1]]
        key_conv = FastShortConv(weight=ref.key_conv.weight, dynamic=view("k_dyn") if dynamic else None,
                                 heads=ref.key_conv.heads)
        value_conv = FastShortConv(weight=ref.value_conv.weight, dynamic=view("v_dyn") if dynamic else None,
                                   heads=ref.value_conv.heads)
        self.ref = dataclasses.replace(ref, wq=view("q"), wr=view("r"), wgate=view("gate"), wsink=view("sink"),
                                       wk=view("k"), wv=view("v"), key_conv=key_conv, value_conv=value_conv)

    def parameters(self) -> list[mx.array]:
        r = self.ref
        return [self.w_in, r.wo, r.position_projection, r.q_scale, r.r_scale, r.key_conv.weight, r.value_conv.weight]

    def __call__(self, xq, xk, xv, cache: FastVisitCache, offset: int, qkv: mx.array | None = None) -> mx.array:
        """xq, xk, xv [1, T, H]. qkv: the same inputs as one [T, Q, H] array (Q = 1 when q, k and v share one
        input, else 3), which the decode path reads in place; built from xq, xk, xv when not given."""
        b, t, _ = xq.shape
        if t <= DECODE_ROWS and enabled("attention_decode"):
            if qkv is None:
                qkv = mx.stack([xq[0], xk[0], xv[0]], axis=1)
            return self._decode(qkv, cache, offset)[None]
        return self._prefill(xq, xk, xv, cache, offset)

    def _decode(self, qkv, cache: FastVisitCache, offset: int) -> mx.array:
        r, t, s = self.ref, qkv.shape[0], self.slices
        proj = gemv(qkv, self.w_in, self.ends)
        cut = lambda n: proj[:, s[n][0]:s[n][1]]
        heads_taps = lambda n: cut(n).reshape(t, r.kv_heads, -1)        # bf16, read as fp32 by the conv kernel
        k, cache.conv_tails[CONV_K] = short_conv(r.key_conv, cut("k")[None], heads_taps("k_dyn") if "k_dyn" in s else None,
                                                 cache.conv_tails[CONV_K])
        v, cache.conv_tails[CONV_V] = short_conv(r.value_conv, cut("v")[None], heads_taps("v_dyn") if "v_dyn" in s else None,
                                                 cache.conv_tails[CONV_V])
        if r.window == 0 and r.log_floor > 0 and r.log_alpha != 0:
            tau = _tau(offset, t, r.log_floor, r.log_alpha)
        else:
            tau = _ones(t)
        qc, kc, vn, rc = attention_prep(cut("q"), k.reshape(t, -1), v.reshape(t, -1), cut("r"), r.q_scale, r.r_scale, tau,
                                        r.qk_clip, r.rel_clip, r.eps)
        cache.write(kc.reshape(t, r.kv_heads, r.head_dim), vn.reshape(t, r.kv_heads, r.head_dim), offset)
        span = min(r.window, offset + t) if r.window else offset + t      # keys seen by the last row
        attended = relative_attention_decode(qc, rc, r.position_projection, cut("sink"), cut("gate"),
                                             cache.keys, cache.values, offset, r.window, cache.ring,
                                             decode_parts(span))
        return gemv(attended, r.wo)

    def _prefill(self, xq, xk, xv, cache: FastVisitCache, offset: int) -> mx.array:
        """Prefill rows: the input projections as one GEMM per distinct input (one when q, k and v share it),
        the convs and clips through the decode kernels (attention_prep has the reference math per row), flash
        attention with the output gate in its epilogue, then the output projection."""
        if not enabled("prefill_fused"):
            return self._prefill_reference(xq, xk, xv, cache, offset)
        r, s = self.ref, self.slices
        t = xq.shape[1]
        if xq is xk and xk is xv:
            proj = linear(xq[0], self.w_in)                                   # [T, all outputs] bf16
            groups = [(proj, 0)]
        else:
            q_end, k_end = self.ends
            groups = [(linear(xq[0], self.w_in[:q_end]), 0), (linear(xk[0], self.w_in[q_end:k_end]), q_end),
                      (linear(xv[0], self.w_in[k_end:]), k_end)]

        def cut(name):                                                        # a column view of its group
            lo, hi = s[name]
            for out, base in groups:
                if base <= lo and hi <= base + out.shape[1]:
                    return out[:, lo - base:hi - base]
            raise KeyError(name)

        heads_taps = lambda n: cut(n).reshape(t, r.kv_heads, -1)            # bf16, read as fp32 by the conv kernel
        k, cache.conv_tails[CONV_K] = short_conv(r.key_conv, cut("k")[None], heads_taps("k_dyn") if "k_dyn" in s else None,
                                                 cache.conv_tails[CONV_K])
        v, cache.conv_tails[CONV_V] = short_conv(r.value_conv, cut("v")[None], heads_taps("v_dyn") if "v_dyn" in s else None,
                                                 cache.conv_tails[CONV_V])
        if r.window == 0 and r.log_floor > 0 and r.log_alpha != 0:
            tau = _tau(offset, t, r.log_floor, r.log_alpha)
        else:
            tau = _ones(t)
        qc, kc, vn, rc = attention_prep(cut("q"), k.reshape(t, -1), v.reshape(t, -1), cut("r"), r.q_scale, r.r_scale,
                                        tau, r.qk_clip, r.rel_clip, r.eps)
        cache.write(kc.reshape(t, r.kv_heads, r.head_dim), vn.reshape(t, r.kv_heads, r.head_dim), offset)
        lo = max(0, offset - r.window + 1) if r.window else 0
        keys, values = cache.ordered(lo, offset + t)
        keys, values = keys.transpose(1, 0, 2)[None], values.transpose(1, 0, 2)[None]
        table = rc.reshape(1, t, r.heads, -1) @ r.position_projection         # [1, T, H, R] bf16, as project()
        q = qc.reshape(1, t, r.heads, r.head_dim).transpose(0, 2, 1, 3)
        gated = flash_relative_attention(q, keys, values, table, cut("sink")[None], 1.0 / math.sqrt(r.head_dim),
                                         r.window, gate=cut("gate"))
        return linear(gated.reshape(1, t, r.heads * r.head_dim), r.wo)

    def _prefill_reference(self, xq, xk, xv, cache: FastVisitCache, offset: int) -> mx.array:
        """inkference_ref.attention.Attention.__call__ with the in-place cache."""
        r = self.ref
        b, t, _ = xq.shape
        q, k, v, table, sink = r.project(xq, xk, xv, cache, offset)
        cache.write(k[0].transpose(1, 0, 2), v[0].transpose(1, 0, 2), offset)
        lo = max(0, offset - r.window + 1) if r.window else 0
        keys, values = cache.ordered(lo, offset + t)
        keys, values = keys.transpose(1, 0, 2)[None], values.transpose(1, 0, 2)[None]
        scale = 1.0 / math.sqrt(r.head_dim)
        if enabled("flash_attention"):          # queries are the last t keys of the ordered history
            attended = flash_relative_attention(q, keys, values, table.transpose(0, 2, 1, 3),
                                                sink[..., 0].transpose(0, 2, 1), scale, r.window)
            attended = attended.reshape(b, t, r.heads * r.head_dim)
        else:
            attended = relative_attention(q, keys, values, table, sink, offset, lo, r.window, scale)
            attended = attended.transpose(0, 2, 1, 3).reshape(b, t, r.heads * r.head_dim)
        gate = linear(xq, r.wgate)
        gated = (attended.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(xq.dtype)
        return linear(gated, r.wo)
