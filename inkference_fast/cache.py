"""Per-visit caches for the fast path: KV buffers written in place (no per-step concatenation).

Sliding-window layers use a ring of `window + max_chunk` slots (position p in slot p % ring). That is enough
that writing a chunk of up to max_chunk tokens never overwrites a key an earlier query of the same chunk still
needs (Strata's 1024-slot Metal ring has that bug). Global layers use a linear buffer that grows in 4096-slot
steps. Layout [slots, kv_heads, head_dim] bf16, read directly by the decode attention kernel.

MLX slice assignment updates the array object in place (its buffer is reused when nothing else holds it), so
clone() takes slices to get independent snapshots.

Rewinding (inkference_fast.session): a linear buffer's rows below the new length are untouched by later writes, so
moving `length` back is enough. A ring still holds the `window` positions before L as long as at most
`ring - window` later positions were written; past that, the saved copy of those positions (save_window) is
written back. Conv tails are replaced, never written in place, so keeping references to them is a snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

GROW = 4096


@dataclass
class FastVisitCache:
    window: int                     # 0 = full attention (linear buffer)
    ring: int                       # slot count of the ring, 0 for linear buffers
    kv_heads: int = 8
    head_dim: int = 128
    keys: mx.array | None = None
    values: mx.array | None = None
    length: int = 0                 # positions written so far (= next position)
    conv_tails: list[mx.array | None] = field(default_factory=lambda: [None] * 4)

    def write(self, k: mx.array, v: mx.array, offset: int) -> None:
        """k, v: [T, kv_heads, head_dim] bf16 for positions offset .. offset+T-1."""
        if offset != self.length:
            raise ValueError(f"cache holds {self.length} positions, new tokens start at {offset}")
        t = k.shape[0]
        if self.ring:
            if t > self.ring - self.window:
                raise ValueError(f"chunk of {t} tokens exceeds the ring's spare capacity {self.ring - self.window}")
            self._ring_put(offset, k, v)
        else:
            self.reserve(offset + t)
            self.keys[offset:offset + t] = k
            self.values[offset:offset + t] = v
        self.length = offset + t

    def reserve(self, positions: int) -> None:
        """Make room for `positions` positions: rings get their slots, linear buffers grow (in GROW steps) with a
        copy of the rows written so far. Reserving the whole context once avoids later grow-and-copy steps, which
        need the old and the new buffer at the same time."""
        if self.ring:
            if self.keys is None:
                self.keys = mx.zeros((self.ring, self.kv_heads, self.head_dim), dtype=mx.bfloat16)
                self.values = mx.zeros_like(self.keys)
            return
        if self.keys is not None and positions <= self.keys.shape[0]:
            return
        capacity = (positions + GROW - 1) // GROW * GROW
        grown_k = mx.zeros((capacity, self.kv_heads, self.head_dim), dtype=mx.bfloat16)
        grown_v = mx.zeros_like(grown_k)
        if self.keys is not None and self.length:
            grown_k[:self.length] = self.keys[:self.length]
            grown_v[:self.length] = self.values[:self.length]
        self.keys, self.values = grown_k, grown_v

    def _ring_put(self, position: int, k: mx.array, v: mx.array) -> None:
        """Store rows for positions position.. in their ring slots (wrapping at the end of the ring)."""
        self.reserve(0)
        t = k.shape[0]
        start = position % self.ring
        first = min(t, self.ring - start)
        self.keys[start:start + first] = k[:first]
        self.values[start:start + first] = v[:first]
        if first < t:
            self.keys[0:t - first] = k[first:]
            self.values[0:t - first] = v[first:]

    def save_window(self) -> tuple[mx.array, mx.array] | None:
        """For a ring: an evaluated copy of the last `window` positions (what attention at the current length can
        still read), so rewind() can restore them after the ring has moved on. None for linear buffers."""
        if not self.ring or self.keys is None:
            return None
        lo = max(0, self.length - self.window)
        keys, values = self.ordered(lo, self.length)
        mx.eval(keys, values)                  # copies now, before later writes reuse the ring's buffer
        return keys, values

    def rewind(self, length: int, conv_tails: list, window: tuple[mx.array, mx.array] | None) -> None:
        """Go back to an earlier state: `length` positions, with that state's conv tails and (for rings) its
        save_window() copy, which is written back only when later writes may have overwritten those slots."""
        if length > self.length:
            raise ValueError(f"cannot rewind forward: cache holds {self.length} positions, asked for {length}")
        if self.ring and self.length - length > self.ring - self.window and length > 0:
            if window is None or window[0].shape[0] != min(self.window, length):
                raise ValueError("the ring has moved past this state and no saved window was given")
            self._ring_put(length - window[0].shape[0], *window)
        self.length = length
        self.conv_tails = list(conv_tails)

    def keep(self, rows: int, step_rows: int) -> None:
        """After a step of `step_rows` rows (a speculative verify), keep only its first `rows` rows: the KV length
        moves back (rejected rows are overwritten later), and each conv tail becomes the row view of the step's
        conv history [old tail | inputs] that ends after row `rows` (short steps return whole histories)."""
        if not 0 < rows <= step_rows:
            raise ValueError(f"cannot keep {rows} of {step_rows} rows")
        if rows == step_rows:
            return
        self.length -= step_rows - rows
        for i, tail in enumerate(self.conv_tails):
            if tail is None:
                continue
            if tail.shape[1] < step_rows + 1:
                raise ValueError("conv tail holds no history for this step (more rows than HISTORY_ROWS?)")
            self.conv_tails[i] = tail[:, :tail.shape[1] - (step_rows - rows)]

    def ordered(self, lo: int, hi: int) -> tuple[mx.array, mx.array]:
        """Keys/values of positions lo .. hi-1 in position order, [hi-lo, kv_heads, head_dim]."""
        if self.ring:
            if hi - lo > self.ring or lo < self.length - self.ring:
                raise ValueError(f"positions {lo}..{hi} are no longer all in the ring")
            slots = mx.arange(lo, hi) % self.ring
            return mx.take(self.keys, slots, axis=0), mx.take(self.values, slots, axis=0)
        return self.keys[lo:hi], self.values[lo:hi]

    def arrays(self) -> list[mx.array]:
        return [a for a in [self.keys, self.values, *self.conv_tails] if a is not None]

    def clone(self) -> "FastVisitCache":
        keys = None if self.keys is None else self.keys[:]
        values = None if self.values is None else self.values[:]
        return FastVisitCache(self.window, self.ring, self.kv_heads, self.head_dim, keys, values, self.length,
                              list(self.conv_tails))
