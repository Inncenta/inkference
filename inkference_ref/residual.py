"""Depth-wise attention residuals (block AttnRes) and the loop message gates. Port of residual.go."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mlx.core as mx

from .attention import RESIDUAL_EPSILON, linear


def mix_residuals(sources: list[mx.array], query: mx.array, normalize_values: bool = True) -> mx.array:
    """Attention across residual blocks, independently at each token. Port of residual.go:mixResiduals.

    sources: list of [..., H]. query: [H] (one mixture) or [Q, H] (one mixture per row; output [..., Q, H]).
    Keys are the RMS-normalized sources (no weight); with normalize_values the values are too. fp32."""
    values = mx.stack(sources, axis=-2).astype(mx.float32)                 # [..., S, H]
    keys = mx.fast.rms_norm(values, None, RESIDUAL_EPSILON)
    if normalize_values:
        values = keys
    single = query.ndim == 1
    if len(sources) == 1 and single:
        return values.squeeze(-2)
    if single:
        query = query[None]
    query = query.astype(mx.float32) * (1.0 / math.sqrt(keys.shape[-1]))
    scores = mx.sum(mx.expand_dims(keys, -3) * mx.expand_dims(query, -2), axis=-1)      # [..., Q, S]
    weights = mx.expand_dims(mx.softmax(scores, axis=-1, precise=True), -1)            # [..., Q, S, 1]
    mixed = mx.sum(mx.expand_dims(values, -3) * weights, axis=-2)                       # [..., Q, H]
    return mixed.squeeze(-2) if single else mixed


@dataclass
class ResidualStream:
    """Port of residual.go:residualStream. `blocks` are completed residual blocks, `partial` the running block."""
    blocks: list[mx.array] = field(default_factory=list)
    partial: mx.array | None = None

    def mix(self, query: mx.array, normalize_values: bool) -> mx.array:
        return mix_residuals(self.blocks + [self.partial], query, normalize_values)

    def after_attention(self, attention: mx.array, boundary: bool) -> "ResidualStream":
        """At a block boundary the running block is closed and the attention output starts the next one.
        Otherwise the attention output is added in fp32 (no rounding before the FFN input mix)."""
        if boundary:
            return ResidualStream(self.blocks + [self.partial], attention)
        return ResidualStream(list(self.blocks), self.partial.astype(mx.float32) + attention.astype(mx.float32))


def unweighted_rms_bf16(x: mx.array) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), None, RESIDUAL_EPSILON).astype(mx.bfloat16)


@dataclass
class MessageGate:
    """Loop controller: mixes a message from the previous pass into an input. Port of residual.go:messageGate.
    down: bf16 [rank, 2H]; gain, forget: fp32 [H, rank]."""
    down: mx.array
    gain: mx.array
    forget: mx.array

    def __call__(self, inp: mx.array, message: mx.array) -> mx.array:
        compressed = linear(mx.concatenate([unweighted_rms_bf16(inp), unweighted_rms_bf16(message)], axis=-1), self.down)
        compressed = compressed.astype(mx.float32)
        gain = mx.tanh(linear(compressed, self.gain))
        forget = mx.tanh(linear(compressed, self.forget))
        keep = forget * -1.0 + 1.0
        return inp * keep + message * gain
