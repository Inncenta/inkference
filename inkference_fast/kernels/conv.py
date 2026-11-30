"""Short causal convolution (4 taps) with scaled residual, one launch: replaces concat + 4 multiply-adds +
scale (~8 graph ops). One thread per (channel, block of TB tokens) walks its tokens with a TAPS-value register
window. Same fp32 operation order as inkference_ref.conv.conv_taps, so results are bit-identical.

Static weights [taps, C] are chronological (tap 0 = oldest). Dynamic convs add per-token, per-head coefficients
[T, heads, taps] (fp32, or bf16 read as fp32) to static weights indexed by lag (tap 0 = current token).
"""
from __future__ import annotations

import math

import mlx.core as mx

from inkference_ref.conv import ShortConv
from . import enabled, placeholder, size_input

_SOURCE = """
#pragma clang fp contract(off) reassociate(off)
uint c = thread_position_in_grid.x;
if (c >= C) return;
const int T = sizes[0];                     // rows (a run-time value: no new kernel variant per prompt length)
const int t0 = int(thread_position_in_grid.y) * TB;
const int t1 = min(t0 + TB, int(T));
// w[j] = input at position t - (TAPS - 1) + j (positions below 0 are rows of the old tail)
float w[TAPS];
for (int j = 0; j < int(TAPS) - 1; ++j) {
    int p = t0 - (int(TAPS) - 1) + j;
    w[j] = p < 0 ? float(tail[(int(TAPS) - 1 + p) * C + c]) : float(x[p * C + c]);
}
float coef_static[TAPS];
for (uint tap = 0; tap < TAPS; ++tap) coef_static[tap] = float(weight[tap * C + c]);
for (int t = t0; t < t1; ++t) {
    w[TAPS - 1] = float(x[t * C + c]);
    float total = 0.0f;
    for (uint tap = 0; tap < TAPS; ++tap) {
        float coef = coef_static[tap];
        uint start = tap;
        if (DYNAMIC) {
            start = TAPS - 1 - tap;
            coef = coef + float(dynamic[(t * HEADS + c / (C / HEADS)) * TAPS + tap]);
        }
        float product = w[start] * coef;
        total = tap == 0 ? product : total + product;
    }
    total = total + w[TAPS - 1];
    OutT out = static_cast<OutT>(total * scale[0]);
    y[t * C + c] = out;
    if (RESID != 0) sum[t * C + c] = static_cast<SumT>(float(resid[t * C + c]) + float(out));   // fp32 or rounded
    for (int j = 0; j < int(TAPS) - 1; ++j) w[j] = w[j + 1];
}
// The first block's thread writes the new tail. HIST: the whole history [old tail | T inputs], so a speculative
// step can keep the tail after any prefix of its rows as a view (FastVisitCache.keep); otherwise the last TAPS-1
// positions (old tail rows when T < TAPS-1).
if (t0 == 0) {
    const int rows = HIST ? int(TAPS) - 1 + int(T) : int(TAPS) - 1;
    const int first = HIST ? 1 - int(TAPS) : int(T) - (int(TAPS) - 1);
    for (int i = 0; i < rows; ++i) {
        int p = first + i;
        new_tail[i * C + c] = static_cast<OutT>(p < 0 ? float(tail[(int(TAPS) - 1 + p) * C + c]) : float(x[p * C + c]));
    }
}
"""

HISTORY_ROWS = 8         # steps of up to this many rows (decode, verify) return the whole conv history
TB = 16                  # tokens per thread (>= HISTORY_ROWS: a history step is one block)

_kernel = None


def short_conv_residual(conv: ShortConv, x: mx.array, tail: mx.array | None, resid: mx.array,
                        sum_dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
    """Static conv plus residual add in one launch: (y, new_tail, resid + y). The sum is fp32, or rounded to
    sum_dtype, matching residual.py:afterAttention and the FFN update in model.go:decoderLayer.forward."""
    return _launch(conv, x, None, tail, resid, sum_dtype)


def short_conv(conv: ShortConv, x: mx.array, dynamic: mx.array | None, tail: mx.array | None) -> tuple[mx.array, mx.array]:
    """x [1, T, C]; dynamic fp32 or bf16 [T, heads, taps] (dynamic convs only); tail [1, >= taps-1, C] or None
    (only its last taps-1 rows are read). Returns (y [1, T, C] in x.dtype, new tail): for T <= HISTORY_ROWS the
    whole history [1, taps-1+T, C] (old tail, then x), else [1, taps-1, C]."""
    return _launch(conv, x, dynamic, tail, None, None)[:2]


def _launch(conv, x, dynamic, tail, resid, sum_dtype):
    _, t, c = x.shape
    taps = conv.weight.shape[0]
    if tail is not None and tail.shape[1] != taps - 1:
        tail = tail[:, -(taps - 1):]                       # a history from a previous short step: a row view
    hist = t <= HISTORY_ROWS
    if not enabled("short_conv"):
        y, new_tail = _reference(conv, x, dynamic, tail, hist)
        if resid is None:
            return y, new_tail, None
        total = resid.astype(mx.float32) + y.astype(mx.float32)
        return y, new_tail, total if sum_dtype == mx.float32 else total.astype(sum_dtype)
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="inkference_short_conv",
                                       input_names=["x", "tail", "weight", "dynamic", "scale", "resid", "sizes"],
                                       output_names=["y", "new_tail", "sum"], source=_SOURCE)
    is_dynamic = conv.dynamic is not None
    terms = taps + 1 + (taps if is_dynamic else 0)
    if tail is None:
        tail = mx.zeros((1, taps - 1, c), dtype=x.dtype)
    dyn = dynamic.reshape(-1) if is_dynamic else placeholder()
    mode = 0 if resid is None else (1 if sum_dtype == mx.float32 else 2)
    sum_dtype = sum_dtype or mx.float32
    y, new_tail, total = _kernel(
        inputs=[x, tail.astype(x.dtype), conv.weight, dyn, mx.array([1.0 / math.sqrt(terms)], dtype=mx.float32),
                resid if resid is not None else placeholder(), size_input(t)],
        template=[("C", c), ("TAPS", taps), ("DYNAMIC", is_dynamic), ("HEADS", max(conv.heads, 1)),
                  ("OutT", x.dtype), ("RESID", mode), ("SumT", sum_dtype), ("HIST", hist), ("TB", TB)],
        grid=((c + 255) // 256 * 256, (t + TB - 1) // TB, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape, (1, taps - 1 + (t if hist else 0), c), x.shape if mode else (1,)],
        output_dtypes=[x.dtype, x.dtype, sum_dtype])
    return y, new_tail, (total if mode else None)


def _reference(conv, x, dynamic, tail, hist=False):
    """inkference_ref.conv.conv_taps over [tail | x] (the fallback when the kernel is off)."""
    from inkference_ref.conv import conv_taps
    _, t, c = x.shape
    taps = conv.weight.shape[0]
    per_token = None if dynamic is None else dynamic.astype(mx.float32).reshape(1, t, conv.heads, taps)
    if conv.dynamic is not None and per_token is None:
        raise ValueError("dynamic conv needs its per-token coefficients")
    head = tail if tail is not None else mx.zeros((1, taps - 1, c), x.dtype)
    window = mx.concatenate([head.astype(x.dtype), x], axis=1)
    return conv_taps(window, x, conv.weight, per_token), (window if hist else window[:, -(taps - 1):, :])
