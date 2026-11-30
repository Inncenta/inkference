"""Per-visit caches: one KV cache and four short-convolution tails for each of the 48 layer visits."""
from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

CONV_K, CONV_V, CONV_ATTN_OUT, CONV_FFN_OUT = range(4)


@dataclass
class VisitCache:
    keys: mx.array | None = None            # bf16 [1, kv_heads, S, head_dim]
    values: mx.array | None = None
    first_pos: int = 0                      # absolute position of keys[:, :, 0]
    window: int = 0                         # >0: keep only the last `window` positions (sliding-window layers)
    conv_tails: list[mx.array | None] = field(default_factory=lambda: [None] * 4)

    def append(self, k: mx.array, v: mx.array, offset: int) -> tuple[mx.array, mx.array, int]:
        """Add this step's keys/values. Returns the history to attend over (old cache + new) and its first
        position; then stores it, trimmed to the window for sliding-window layers."""
        if self.keys is None:
            keys, values, first = k, v, offset
        else:
            if self.first_pos + self.keys.shape[2] != offset:
                raise ValueError(f"cache ends at {self.first_pos + self.keys.shape[2]}, new tokens start at {offset}")
            keys = mx.concatenate([self.keys, k], axis=2)
            values = mx.concatenate([self.values, v], axis=2)
            first = self.first_pos
        drop = keys.shape[2] - self.window if self.window > 0 else 0
        if drop > 0:
            self.keys, self.values, self.first_pos = keys[:, :, drop:], values[:, :, drop:], first + drop
        else:
            self.keys, self.values, self.first_pos = keys, values, first
        return keys, values, first

    def arrays(self) -> list[mx.array]:
        return [a for a in [self.keys, self.values, *self.conv_tails] if a is not None]

    def clone(self) -> "VisitCache":
        """Cheap copy: MLX arrays are immutable, so sharing them is safe."""
        return VisitCache(self.keys, self.values, self.first_pos, self.window, list(self.conv_tails))
