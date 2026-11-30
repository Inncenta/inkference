"""Short causal convolutions (4 taps) with a scaled residual. Port of conv.go."""
from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx


def conv_taps(window: mx.array, x: mx.array, weight: mx.array, per_token: mx.array | None = None) -> mx.array:
    """Port of conv.go:convTaps.

    window: [B, taps-1+T, C] (history then x). weight: [taps, C].
    Static weights are chronological (tap 0 = oldest). With `per_token` ([B, T, heads, taps], fp32) the taps are
    indexed by lag (tap 0 = current token) and each head's channels add that token's dynamic coefficient.
    out = (sum of taps + x) / sqrt(terms), terms = taps + 1 (+ taps when dynamic). All math in fp32."""
    b, t, c = x.shape
    taps = weight.shape[0]
    tail = taps - 1
    terms = taps + 1 + (taps if per_token is not None else 0)
    total = None
    for tap in range(taps):
        start = tap
        coef = weight[tap:tap + 1].astype(mx.float32)                       # [1, C]
        if per_token is not None:
            start = tail - tap
            heads = per_token.shape[2]
            shift = per_token[..., tap:tap + 1]                             # [B, T, heads, 1]
            coef = (coef.reshape(1, 1, heads, c // heads) + shift).reshape(b, t, c)
        lagged = window[:, start:start + t, :].astype(mx.float32)
        product = lagged * coef
        total = product if total is None else total + product
    total = total + x.astype(mx.float32)
    return (total * (1.0 / math.sqrt(terms))).astype(x.dtype)


@dataclass
class ShortConv:
    """Port of conv.go:shortConv. `weight` is [taps, C]; `dynamic` is weight_proj [heads*taps, in] or None."""
    weight: mx.array
    dynamic: mx.array | None = None
    heads: int = 0

    def __call__(self, x: mx.array, conditioning: mx.array | None, tail: mx.array | None) -> tuple[mx.array, mx.array]:
        """x: [B, T, C]. tail: the previous taps-1 inputs [B, taps-1, C] (None at the start of a sequence).
        Returns (output, new tail)."""
        b, t, c = x.shape
        taps = self.weight.shape[0]
        if tail is None:
            tail = mx.zeros((b, taps - 1, c), dtype=x.dtype)
        window = mx.concatenate([tail.astype(x.dtype), x], axis=1)
        new_tail = window[:, -(taps - 1):, :]
        per_token = None
        if self.dynamic is not None:
            if conditioning is None:
                raise ValueError("a dynamic short convolution needs its conditioning input")
            per_token = (conditioning @ self.dynamic.T).astype(mx.float32).reshape(b, t, self.heads, taps)
        return conv_taps(window, x, self.weight, per_token), new_tail
