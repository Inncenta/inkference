"""Speculative decoding must be lossless: its output equals plain greedy decoding token for token.

Slow tests (they load the model). The scripted drafter forces every (depth, accepted) combination, so cache
rollback is exercised for every accept length, including the window (1024) and ring-wrap (window + MAX_CHUNK)
positions."""
import json
from pathlib import Path

import mlx.core as mx
import pytest

from inkference_fast.draft import DraftModel
from inkference_fast.model import MAX_CHUNK
from inkference_fast.speculative import DepthPolicy, SpeculativeDecoder

GOLDEN = Path(__file__).resolve().parents[2] / "golden/ollama-0.40.17"
pytestmark = pytest.mark.slow


def golden_ids(name: str) -> list[int]:
    return json.loads((GOLDEN / f"{name}.json").read_text())["prompt_ids"]


@pytest.fixture(scope="module")
def spec(fast_model):
    decoder = SpeculativeDecoder(fast_model, DraftModel.from_store(fast_model))
    decoder.warmup()
    return decoder


class ScriptedDraft:
    """Proposes the plain-greedy continuation for the first `accept` drafts of each round, then wrong tokens,
    following a schedule of (depth, accept) pairs. Context calls go to the real drafter (kept in sync)."""

    def __init__(self, real: DraftModel, prompt_len: int, plain: list[int], schedule: list[tuple[int, int]]):
        self.real, self.prompt_len, self.plain, self.schedule = real, prompt_len, plain, schedule
        self.round = 0
        self.accepted: list[int] = []

    def new_state(self):
        return self.real.new_state()

    def extend_context(self, state, taps, start):
        self.real.extend_context(state, taps, start)

    def propose(self, state, anchor, pos, count=None):
        depth, accept = self.schedule[self.round % len(self.schedule)]
        self.round += 1
        # plain[i] is the token at position prompt_len + i; drafts are the tokens at pos + 1 ...
        truth = [self.plain[pos + 1 + i - self.prompt_len] if pos + 1 + i - self.prompt_len < len(self.plain)
                 else 0 for i in range(count)]
        out = truth[:min(accept, count)]
        out += [(t + 7) % 200000 for t in truth[len(out):]]       # wrong on purpose
        self.accepted.append(min(accept, count))
        return mx.array(out, dtype=mx.int32)


class ScheduledPolicy(DepthPolicy):
    def __init__(self, schedule):
        super().__init__()
        self.schedule = schedule
        self.i = 0

    def choose(self, remaining):
        depth = self.schedule[self.i % len(self.schedule)][0]
        self.i += 1
        return max(0, min(depth, remaining - 1))


@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5, 6, 7, None])
def test_speculative_equals_plain(fast_model, spec, depth):
    ids = golden_ids("fib")
    plain = list(fast_model.generate(ids, 64))
    assert list(spec.generate(ids, 64, depth=depth)) == plain


RING_WRAP = 1024 + MAX_CHUNK          # slot count of the sliding-window rings: position RING_WRAP reuses slot 0


@pytest.mark.parametrize("prompt_len", [60, 1000, RING_WRAP - 90])
def test_scripted_accept_lengths_cover_every_rollback(fast_model, spec, prompt_len):
    """Every accept length 0..k for k = 1..7 (and parked plain steps between rounds), across the window (1024)
    and ring-wrap positions (the 120 generated tokens cross both)."""
    ids = (golden_ids("long_1500") * 3)[:prompt_len]
    n = 120
    plain = list(fast_model.generate(ids, n))
    schedule = [(k, a) for k in range(1, 8) for a in range(k + 1)] + [(0, 0)]
    scripted = ScriptedDraft(spec.draft, len(ids), plain, schedule)
    decoder = SpeculativeDecoder(fast_model, scripted)
    out = list(decoder.generate(ids, n, policy=ScheduledPolicy(schedule)))
    assert out == plain
    assert decoder.stats.rounds > 20
    assert decoder.stats.accepted == sum(scripted.accepted)      # every scripted accept length really happened


def test_speculative_stops_and_budgets(fast_model, spec):
    ids = golden_ids("json")
    for n in (1, 2, 3, 9):
        assert list(spec.generate(ids, n, depth=7)) == list(fast_model.generate(ids, n))
