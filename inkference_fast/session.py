"""Conversation sessions: one target cache (and drafter context) kept between requests.

A chat request's prompt usually starts with the previous request's prompt and reply, so only the new tokens need
a prefill. The session knows exactly which token ids its cache holds (`ids`). At the end of every prompt it takes a
checkpoint, so a request that diverges inside the last reply (a regenerate, a reply the client re-tokenized,
reasoning the client dropped, a reply cut at a stop string) rewinds there instead of re-reading the whole
conversation. Anything that diverges earlier is prefilled from the start.

Why a rewind is exact (inkference_fast/cache.py): linear KV buffers and the drafter context never rewrite rows below
their length; ring caches get their last `window` positions back from a copy when the ring has moved on; conv
tails and the drafter's fused feature are replaced (never written in place), so references to them are snapshots.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import mlx.core as mx

from .model import PREFILL_CHUNK


@dataclass
class Checkpoint:
    """The state right after a prompt: enough to continue from `position` as if nothing came after it."""
    position: int
    hidden: mx.array                 # last prompt position's hidden [1, 1, H] (gives the first token)
    tails: list                      # per visit: its conv tails
    windows: list                    # per visit: save_window() copy (rings) or None
    draft_length: int
    draft_feature: mx.array | None


@dataclass
class Prepared:
    hidden: mx.array                 # last prompt position's hidden [1, 1, H]
    reused: int                      # prompt tokens whose cache rows were reused
    prefilled: int                   # prompt tokens prefilled for this request


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Session:
    """model: FastModel. decoder: SpeculativeDecoder (drafting on) or None. capacity: positions to reserve."""

    def __init__(self, model, decoder=None, capacity: int = 0, chunk: int = PREFILL_CHUNK):
        self.model, self.decoder, self.capacity, self.chunk = model, decoder, capacity, chunk
        self.cache = model.new_cache(capacity)
        self.state = decoder.draft.new_state(capacity) if decoder is not None else None
        self.ids: list[int] = []
        self.checkpoint: Checkpoint | None = None

    @property
    def length(self) -> int:
        return self.cache[0].length

    def clear(self) -> None:
        """Forget the conversation (buffers stay allocated)."""
        for c in self.cache:
            c.rewind(0, [None] * len(c.conv_tails), None)
        if self.state is not None:
            self.decoder.draft.rewind(self.state, 0, None)
        self.ids = []
        self.checkpoint = None

    def prepare(self, prompt_ids: list[int], on_chunk: Callable[[int], None] | None = None) -> Prepared:
        """Bring the cache to exactly `prompt_ids`, reusing what it already holds. on_chunk(done) reports prompt
        tokens covered so far (reused ones included) and may raise to stop between prefill chunks."""
        if not prompt_ids:
            raise ValueError("the prompt is empty")
        common = common_prefix(self.ids, prompt_ids)
        cp = self.checkpoint
        if common == len(self.ids) and common < len(prompt_ids):
            start = common                                         # the prompt extends what the cache holds
        elif cp is not None and cp.position <= common:
            self._rewind(cp)                                       # diverges after the last prompt's end
            if cp.position == len(prompt_ids):
                return Prepared(cp.hidden, cp.position, 0)
            start = cp.position
        else:
            self.clear()
            start = 0
        hidden = self._prefill(prompt_ids, start, on_chunk)
        self._take_checkpoint(hidden)
        return Prepared(hidden, start, len(prompt_ids) - start)

    def generate(self, prepared: Prepared, max_tokens: int, stop_ids, policy=None,
                 record: list | None = None, sampler=None) -> Iterator[int]:
        """Tokens after prepare(): greedy, or sampled with a sampler (inkference_fast.sampling.Sampler); drafting when
        the session has a decoder. Afterwards (also when the consumer stops early) `ids` again names exactly the
        rows in the cache."""
        produced = [] if record is None else record
        start = len(self.ids)
        try:
            if self.decoder is not None:
                session = (self.cache, self.state, prepared.hidden, start)
                yield from self.decoder.generate_from(session, max_tokens, policy=policy, stop_ids=stop_ids,
                                                      record=produced, sampler=sampler)
            else:
                yield from self.model.generate_from(self.cache, prepared.hidden, start, max_tokens, stop_ids,
                                                    produced, sampler)
        finally:
            self.ids = (self.ids + produced)[:self.length]

    # ---------------------------------------------------------------- internals
    def _prefill(self, prompt_ids: list[int], start: int, on_chunk) -> mx.array:
        self.ids = list(prompt_ids[:start])
        if on_chunk is not None:
            on_chunk(start)

        def done(n: int) -> None:
            self.ids = list(prompt_ids[:start + n])
            if on_chunk is not None:
                on_chunk(start + n)

        new = prompt_ids[start:]
        if self.decoder is not None:
            return self.decoder.prefill(new, self.cache, self.state, self.chunk, start, done)
        return self.model.prefill_hidden(new, self.cache, self.chunk, start, done)

    def _take_checkpoint(self, hidden: mx.array) -> None:
        if self.state is not None:
            self.decoder.draft.flush(self.state)                  # pending rows are not part of a saved state
            mx.eval(self.state.keys, self.state.values)
        mx.eval(hidden)
        self.checkpoint = Checkpoint(
            position=self.length, hidden=hidden, tails=[list(c.conv_tails) for c in self.cache],
            windows=[c.save_window() for c in self.cache],
            draft_length=self.state.length if self.state is not None else 0,
            draft_feature=self.state.feature if self.state is not None else None)

    def _rewind(self, cp: Checkpoint) -> None:
        for c, tails, window in zip(self.cache, cp.tails, cp.windows):
            c.rewind(cp.position, tails, window)
        if self.state is not None:
            self.decoder.draft.rewind(self.state, cp.draft_length, cp.draft_feature)
        self.ids = self.ids[:cp.position]
