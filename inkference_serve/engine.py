"""Engines behind the server's worker thread. FastEngine: the fast model, its drafter and one conversation Session.
MockEngine: scripted tokens through the real tokenizer, no model (fast HTTP tests; Strata has the same).

Only the worker thread calls into an engine: every MLX call stays on one thread."""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from typing import Callable, Iterator

from .chat import CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE, END_SAMPLING, MESSAGE_MODEL


class Cancelled(Exception):
    """Raised from a progress callback to stop a request between prefill chunks."""


@dataclass
class Drafts:
    drafted: int = 0
    accepted: int = 0


class FastEngine:
    name = "fast"

    def __init__(self, settings, log: Callable[[str], None]):
        import mlx.core as mx

        from inkference_fast.model import FastModel
        from inkference_fast.session import Session
        from inkference_ref.store import OllamaStore
        from inkference_ref.tokenizer import InklingTokenizer

        self.mx = mx
        self.settings = settings
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
        store = OllamaStore()
        self.tokenizer = InklingTokenizer(store)
        t0 = time.perf_counter()
        log("[inkference] loading Inkling 2 Mini from Ollama's model store ...")
        self.model = FastModel.from_ollama(store)
        self.decoder = None
        if settings.drafting:
            from inkference_fast.draft import DraftModel
            from inkference_fast.speculative import SpeculativeDecoder
            self.decoder = SpeculativeDecoder(self.model, DraftModel.from_store(self.model, store))
        log(f"[inkference] loaded in {time.perf_counter() - t0:.1f} s; warming up the kernels ...")
        t1 = time.perf_counter()
        self.warmup()
        self.session = Session(self.model, self.decoder, capacity=settings.context + 16)
        self.drafts = Drafts()
        log(f"[inkference] warmed up in {time.perf_counter() - t1:.1f} s; {self.memory()[0]:.1f} GB in use")

    def warmup(self) -> None:
        """Compile the kernels a request can use (prefill tile variants, verify rows, drafting) on throwaway caches,
        so the first request is not slowed by Metal compiles."""
        mx = self.mx
        ids = [(1000 + 7 * i) % 150000 for i in range(2048)]
        for n in (64, 2048):                                   # small- and large-tile grouped expert GEMMs
            mx.eval(self.model.prefill_hidden(ids[:n], self.model.new_cache()))
        if self.decoder is not None:
            self.decoder.warmup()
        from inkference_fast.sampling import Sampler, SamplingParams
        from inkference_fast.session import Session
        from inkference_fast.speculative import DepthPolicy
        session = Session(self.model, self.decoder)
        warm = [SamplingParams(temperature=1.0, top_p=0.95, top_k=40, min_p=0.05, seed=1),
                SamplingParams(temperature=0.7, seed=2, presence_penalty=0.5, repetition_penalty=1.1)]
        for params in [None] + warm:                               # greedy, sampled (drafting), penalized (plain)
            prepared = session.prepare(ids[:40 + len(session.ids)])
            sampler = Sampler(params, session.ids) if params is not None else None
            policy = DepthPolicy(fixed=4) if self.decoder is not None else None
            for _ in session.generate(prepared, 12, (), policy=policy, sampler=sampler):
                pass
        del session
        gc.collect()
        mx.clear_cache()

    def prepare(self, ids: list[int], on_chunk):
        return self.session.prepare(ids, on_chunk)

    def generate(self, prepared, max_tokens: int, stop_ids, sampling=None) -> Iterator[int]:
        """Greedy unless `sampling` (the server's Sampling) has a temperature; sampled requests draft too
        (speculative sampling), except with repetition penalties, which run plain steps."""
        from inkference_fast.sampling import Sampler, SamplingParams
        sampler = None
        if sampling is not None and not sampling.greedy:
            params = SamplingParams(temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k,
                                    min_p=sampling.min_p, seed=sampling.seed,
                                    presence_penalty=sampling.presence_penalty,
                                    frequency_penalty=sampling.frequency_penalty,
                                    repetition_penalty=sampling.repetition_penalty)
            sampler = Sampler(params, history=self.session.ids)
        policy = None
        if self.decoder is not None:
            from inkference_fast.speculative import DepthPolicy
            seeded = sampler is not None and sampling.seed is not None
            policy = DepthPolicy(timing=not seeded)     # seeded: depth choices from acceptance only, so it repeats
        try:
            yield from self.session.generate(prepared, max_tokens, stop_ids, policy=policy, sampler=sampler)
        finally:
            stats = self.decoder.stats if self.decoder is not None else None
            self.drafts = Drafts(stats.drafted, stats.accepted) if stats is not None else Drafts()

    def cached_tokens(self) -> int:
        return len(self.session.ids)

    def forget(self) -> None:
        """Drop the conversation cache (after an error left it in an unknown state)."""
        self.session.clear()

    def memory(self) -> tuple[float, float]:
        return self.mx.get_active_memory() / 1e9, self.mx.get_peak_memory() / 1e9

    def close(self) -> None:
        mx = self.mx
        self.session = self.decoder = self.model = None
        gc.collect()
        mx.clear_cache()
        mx.set_wired_limit(0)


class MockEngine:
    """Answers "Mock answer to a prompt of N tokens." (with a short reasoning segment first when the prompt opens a
    thinking turn), token by token. INKFERENCE_MOCK_DELAY (s per token) and INKFERENCE_MOCK_PREFILL (s per 512 prompt
    tokens) slow it down for cancellation and keep-alive tests. It keeps the prompt-prefix bookkeeping of a real
    session, so cached-token reporting is testable too."""
    name = "mock"

    def __init__(self, settings, log: Callable[[str], None]):
        from inkference_ref.store import OllamaStore
        from inkference_ref.tokenizer import InklingTokenizer
        self.tokenizer = InklingTokenizer(OllamaStore())
        self.ids: list[int] = []
        self.delay = float(os.environ.get("INKFERENCE_MOCK_DELAY", "0"))
        self.prefill_delay = float(os.environ.get("INKFERENCE_MOCK_PREFILL", "0"))
        self.drafts = Drafts()
        log("[inkference] mock engine ready (no model loaded)")

    def prepare(self, ids: list[int], on_chunk):
        from inkference_fast.session import common_prefix
        reused = common_prefix(self.ids, ids)
        if reused == len(ids):
            reused = max(0, len(ids) - 1)
        self.ids = list(ids[:reused])
        on_chunk(reused)
        for done in range(reused, len(ids), 512):
            time.sleep(self.prefill_delay)
            self.ids = list(ids[:min(done + 512, len(ids))])
            on_chunk(min(done + 512, len(ids)))
        self.ids = list(ids)
        return MockPrepared(ids, reused, len(ids) - reused)

    def generate(self, prepared, max_tokens: int, stop_ids, sampling=None) -> Iterator[int]:
        encode = self.tokenizer.encode
        answer = encode(f"Mock answer to a prompt of {len(prepared.ids)} tokens.") + [END_MESSAGE, END_SAMPLING]
        script = answer
        if prepared.ids[-1] == MESSAGE_MODEL:                  # thinking turn
            script = ([CONTENT_THINKING] + encode("Thinking it over.") + [END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT]
                      + answer)
        elif prepared.ids[-1] != CONTENT_TEXT:
            script = [CONTENT_TEXT] + answer
        produced = []
        self.drafts = Drafts(drafted=len(script), accepted=len(script) // 2)
        try:
            for token in script[:max_tokens]:
                if self.delay:
                    time.sleep(self.delay)
                produced.append(token)
                yield token
                if token in stop_ids:
                    return
        finally:
            self.ids = self.ids + produced

    def cached_tokens(self) -> int:
        return len(self.ids)

    def forget(self) -> None:
        self.ids = []

    def memory(self) -> tuple[float, float]:
        return 0.0, 0.0

    def close(self) -> None:
        pass


@dataclass
class MockPrepared:
    ids: list
    reused: int
    prefilled: int


def make_engine(settings, log):
    return MockEngine(settings, log) if settings.engine == "mock" else FastEngine(settings, log)
