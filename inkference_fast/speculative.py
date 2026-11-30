"""Greedy speculative decoding with Inkling's built-in drafter (lossless: the output equals plain greedy decoding).

Each round, with the anchor = the last emitted token (not yet run through the target) at position `pos`:
1. the drafter proposes 7 tokens; the first k are verified (k from the depth policy);
2. one target forward over [anchor, d1..dk] (k+1 <= 8 rows; each row is computed exactly as a single-token
   step would be, see REPORT_step2 §3) gives the target's greedy token after every row;
3. the longest prefix of drafts that matches is accepted; the target's token at the first mismatch (or after
   all k) is emitted too and becomes the next anchor;
4. target caches keep the committed rows (anchor + accepted drafts), and their taps extend the drafter context.

Depth 0 ("parked") runs plain pipelined decoding, still buffering taps for the drafter, so a prompt where the
drafter rarely lands costs about what plain decoding costs, plus occasional shallow probes.
Design follows Ollama v0.40.17 mlxrunner (dflash.go, speculate.go, speculate_depth.go; MIT, see NOTICE).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

import mlx.core as mx

from inkference_ref.tokenizer import EOS_ID

from .draft import DraftModel
from .model import PREFILL_CHUNK, chunk_bounds
from .kernels.lm_head import lm_head_argmax
from .sampling import Sampler, process

MAX_DEPTH = 7
STOP_IDS = frozenset({EOS_ID, 200010})          # <|content_model_end_sampling|>, <|end_message|>

# Prior round costs (ms) until measurements arrive: drafting + a verify of k+1 rows (measured curve).
PRIOR_DRAFT_MS = 11.0
PRIOR_VERIFY_MS = {1: 49.9, 2: 57.9, 3: 64.6, 4: 73.0, 5: 81.1, 6: 90.4, 7: 100.3, 8: 116.4}
PRIOR_PLAIN_MS = 48.5


@dataclass
class DepthPolicy:
    """Ollama-style adaptive depth: choose k maximising expected committed tokens per round / round cost.

    Acceptance: per-position conditional rates (accepted at i | reached i): a running mean over the first
    `window` samples, then an EWMA, starting from an optimistic prior so drafting gets tried. Cost: measured
    wall time per round for each depth (per token when parked); the first measurement replaces the prior, then
    an EWMA. While parked, the policy asks for a shadow probe now and then (exponential backoff): the drafter
    guesses alongside plain decoding and its guesses are scored against the tokens that follow, which costs
    only the drafting, not a verify step."""
    fixed: int | None = None
    prior_acceptance: float = 0.6
    prior_weight: int = 2         # the prior counts as this many samples (one lucky early round can't dominate)
    window: int = 10
    cost_beta: float = 0.3
    shadow_depth: int = 3
    probe_min: int = 32
    probe_max: int = 256
    first_depth: int = 3          # the first round (no measurements yet) drafts at most this deep
    start_parked: bool = False    # True: begin parked with a shadow probe (measured worse on code: -15..20%)
    timing: bool = True           # False: keep the prior costs (choices then depend only on acceptance, so a
                                  # seeded sampled request repeats exactly)
    acc: list = field(default_factory=list)
    count: list = field(default_factory=list)
    cost: dict = field(default_factory=dict)
    measured: set = field(default_factory=set)
    parked_steps: int = 0
    probe_every: int = 0
    rounds: int = 0
    probe_due: bool = False

    def __post_init__(self):
        self.acc = [self.prior_acceptance] * (MAX_DEPTH + 1)
        self.count = [self.prior_weight] * (MAX_DEPTH + 1)
        self.probe_every = self.probe_min
        self.cost = {0: PRIOR_PLAIN_MS, **{k: PRIOR_DRAFT_MS + PRIOR_VERIFY_MS[k + 1] for k in range(1, 8)}}

    def effective(self, i: int, previous: float) -> float:
        """Acceptance at position i for decisions: deeper positions see few samples when earlier drafts fail, so
        until they have data their estimate leans on the position before (instead of the optimistic prior)."""
        samples = self.count[i] - self.prior_weight
        return (self.acc[i] * samples + previous * 2.0) / (samples + 2.0) if i > 1 else self.acc[i]

    def expected(self, k: int) -> float:
        total, reach, prev = 1.0, 1.0, self.acc[1]
        for i in range(1, k + 1):
            prev = self.effective(i, prev)
            reach *= prev
            total += reach
        return total

    def choose(self, remaining: int) -> int:
        """Depth for the next round, given how many tokens may still be emitted (a round emits up to k+1)."""
        limit = min(MAX_DEPTH, remaining - 1)
        if limit <= 0:
            return 0
        if self.fixed is not None:
            return min(self.fixed, limit)
        k = max(range(limit + 1), key=lambda d: self.expected(d) / self.cost[d])
        if not self.rounds:
            k = min(k, self.first_depth)
        if k == 0:
            self.parked_steps += 1
            if self.parked_steps >= self.probe_every:              # look again, cheaply (a shadow probe)
                self.parked_steps = 0
                self.probe_every = min(self.probe_every * 2, self.probe_max)
                self.probe_due = True
        else:
            self.parked_steps = 0
            self.probe_every = self.probe_min
        return k

    def record_round(self, k: int, accepted: int, seconds: float) -> None:
        self.rounds += 1
        self._acceptance(k, accepted)
        self._cost(k, seconds * 1e3)

    def record_shadow(self, k: int, accepted: int) -> None:
        """A shadow probe's outcome: how many of k drafts matched the tokens plain decoding produced."""
        self._acceptance(k, accepted)

    def _acceptance(self, k: int, accepted: int) -> None:
        for i in range(1, k + 1):
            if accepted < i - 1:
                break
            self.count[i] += 1
            n = min(self.count[i], self.window)
            self.acc[i] += ((1.0 if accepted >= i else 0.0) - self.acc[i]) / n

    def record_plain(self, seconds: float) -> None:
        self._cost(0, seconds * 1e3)

    def _cost(self, k: int, ms: float) -> None:
        if not self.timing:
            return
        if k not in self.measured:
            self.measured.add(k)
            self.cost[k] = min(ms, 2 * self.cost[k])          # a first sample can carry a one-off stall
        else:
            step = self.cost_beta * (ms - self.cost[k])
            self.cost[k] += max(-0.25 * self.cost[k], min(step, 0.25 * self.cost[k]))   # Ollama clamps to ±25%


@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0               # drafts offered for verification
    accepted: int = 0              # drafts accepted
    plain_steps: int = 0
    shadow_probes: int = 0
    depths: dict = field(default_factory=dict)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0


class SpeculativeDecoder:
    def __init__(self, model, draft: DraftModel, fast_drafting: bool = True):
        self.model = model
        self.draft = draft
        if fast_drafting and hasattr(draft, "enable_fast_drafting") and draft.scan is None:
            draft.enable_fast_drafting()
        self.stats = SpecStats()
        self._next_depth = 0

    def warmup(self) -> None:
        """Compile every kernel variant a round can use (1..8 target rows, 1..7 draft rows) on a throwaway cache,
        so first-use compiles don't distort the policy's cost measurements."""
        ids = list(range(1000, 1016))
        cache, state = self.model.new_cache(), self.draft.new_state()
        self.prefill(ids, cache, state)
        pos = len(ids)
        for t in range(1, 9):
            hidden, taps = self.model.forward(mx.array([ids[:t]], dtype=mx.int32), cache, pos, taps=True)
            mx.eval(lm_head_argmax(hidden, self.model.unembed), taps)
            if t > 1:
                for c in cache:
                    c.keep(1, t)
            self.draft.extend_context(state, taps[:1], pos)
            if t <= 7:
                mx.eval(self.draft.propose(state, ids[t], pos + 1, t))
            pos += 1

    def prefill(self, prompt_ids: list[int], cache, state, chunk: int = PREFILL_CHUNK, offset: int = 0,
                on_chunk=None) -> mx.array:
        """Target prefill with taps of prompt_ids at positions offset..; the drafter context gets every position.
        Returns the last hidden. on_chunk(done) runs after each chunk and may raise to stop between chunks."""
        hidden = None
        for start, end in chunk_bounds(len(prompt_ids), chunk):
            ids = mx.array(prompt_ids[start:end], dtype=mx.int32)[None]
            hidden, taps = self.model.forward(ids, cache, offset + start, taps=True)
            mx.eval(hidden, taps, [a for c in cache for a in c.arrays()])
            self.draft.extend_context(state, taps, offset + start)
            if on_chunk is not None:
                on_chunk(end)
        return hidden[:, -1:]

    def start(self, prompt_ids: list[int]) -> tuple:
        """Prefill a prompt (target caches and drafter context). Returns a session for generate_from."""
        cache, state = self.model.new_cache(), self.draft.new_state()
        hidden = self.prefill(prompt_ids, cache, state)
        return cache, state, hidden, len(prompt_ids)

    def generate(self, prompt_ids: list[int], max_tokens: int, depth: int | None = None,
                 policy: DepthPolicy | None = None) -> Iterator[int]:
        """Greedy decoding with drafting. depth: a fixed draft depth (0..7); otherwise the adaptive policy."""
        return self.generate_from(self.start(prompt_ids), max_tokens, depth, policy)

    def generate_from(self, session: tuple, max_tokens: int, depth: int | None = None,
                      policy: DepthPolicy | None = None, stop_ids=STOP_IDS,
                      record: list | None = None, sampler: Sampler | None = None) -> Iterator[int]:
        """Tokens after a prefill session (cache, state, hidden, pos). A stop token is yielded, then generation
        ends. `record` gets every token produced, a burst at a time: the target caches and the drafter context
        hold rows for all of them except the last (the anchor of the next round). With a sampler
        (inkference_fast.sampling) the tokens are sampled, drafts included (speculative sampling: the output follows
        the same distribution as plain sampling); without one, greedy and equal to plain greedy decoding."""
        model, draft = self.model, self.draft
        policy = policy or DepthPolicy(fixed=depth)
        if sampler is not None and sampler.params.penalized:
            policy = DepthPolicy(fixed=0)        # penalties depend on the tokens before each row: plain steps only
        self.stats = stats = SpecStats()
        cache, state, hidden, pos = session
        if max_tokens <= 0:
            return
        first = model.next_token(hidden) if sampler is None else sampler.token(model.logits(hidden), pos)
        anchor = int(first.item())
        if record is not None:
            record.append(anchor)
        yield anchor
        emitted = 1
        if anchor in stop_ids:
            return
        if policy.fixed is None and policy.start_parked:
            k, policy.probe_due = 0, True
        else:
            k = policy.choose(max_tokens - emitted)
        while emitted < max_tokens:
            if k == 0:
                for value in self._parked(policy, cache, state, anchor, pos, max_tokens - emitted, stop_ids, record,
                                          sampler):
                    emitted += 1
                    pos += 1
                    anchor = value
                    yield value
                    if value in stop_ids:
                        return
                k = self._next_depth
                continue
            t0 = time.perf_counter()
            if sampler is None:
                drafts = draft.propose(state, anchor, pos, k)
                mx.async_eval(drafts)                  # the GPU drafts while Python builds the verify graph
                ids = mx.concatenate([mx.array([anchor], dtype=mx.int32), drafts.astype(mx.int32)])
                hidden, taps = model.forward(ids[None], cache, pos, taps=True)
                preds = lm_head_argmax(hidden, model.unembed)
                mx.eval(preds, drafts)
                p, d = preds.tolist(), drafts.tolist()
                j = 0
                while j < k and d[j] == p[j]:
                    j += 1
                burst = d[:j] + [p[j]]
            else:
                drafts, q = draft.propose(state, anchor, pos, k, sampler=sampler)
                mx.async_eval(drafts, q)
                ids = mx.concatenate([mx.array([anchor], dtype=mx.int32), drafts.astype(mx.int32)])
                hidden, taps = model.forward(ids[None], cache, pos, taps=True)
                p_lp = process(model.logits(hidden)[0], sampler.params)          # [k+1, V], rows as single steps
                accepted, residual, bonus = sampler.accept(p_lp, q, drafts, pos)
                mx.eval(accepted, residual, bonus, drafts)
                passed, d = accepted.tolist(), drafts.tolist()
                j = 0
                while j < k and passed[j]:
                    j += 1
                burst = d[:j] + [residual.tolist()[j] if j < k else int(bonus.item())]
            cut = len(burst)                         # tokens of the burst that are emitted: up to a stop or the budget
            for i, value in enumerate(burst):
                if value in stop_ids or emitted + i + 1 >= max_tokens:
                    cut = i + 1
                    break
            for c in cache:                          # rows: the anchor + the emitted drafts before the last token
                c.keep(cut, k + 1)
            draft.extend_context(state, taps[:cut], pos)
            policy.record_round(k, j, time.perf_counter() - t0)
            stats.rounds += 1
            stats.drafted += k
            stats.accepted += j
            stats.depths[k] = stats.depths.get(k, 0) + 1
            pos += cut
            anchor = burst[cut - 1]
            if record is not None:
                record.extend(burst[:cut])
            for value in burst[:cut]:
                emitted += 1
                yield value
            if anchor in stop_ids or emitted >= max_tokens:
                return
            k = policy.choose(max_tokens - emitted)

    def _parked(self, policy: DepthPolicy, cache, state, anchor: int, pos: int, budget: int,
                stop_ids=STOP_IDS, record: list | None = None, sampler: Sampler | None = None) -> Iterator[int]:
        """Plain pipelined steps from `anchor` at `pos` (the first step is already decided), continuing while the
        policy keeps choosing depth 0. As in FastModel.generate_from, the next step's graph is queued before the
        current token is read back. Taps are buffered for the drafter. When the policy asks for a probe, the
        drafter guesses the tokens after the current one alongside the plain steps (a shadow probe); the guesses
        are scored once those tokens are out. Sets self._next_depth when it stops."""
        model, draft = self.model, self.draft
        hidden, taps = model.forward(mx.array([[anchor]], dtype=mx.int32), cache, pos, taps=True)
        token = model.next_token(hidden) if sampler is None else sampler.token(model.logits(hidden), pos + 1)
        draft.extend_context(state, taps, pos)
        mx.async_eval(token)
        last = time.perf_counter()
        made = 0
        values: list[int] = []
        shadow = None                                    # (drafts, first run index they predict, count)
        while True:
            made += 1                                    # `token` is this run's made-th token, at pos + made
            left = budget - made
            next_depth = policy.choose(left) if left > 0 else 0
            probe, policy.probe_due = policy.probe_due, False
            following = None
            if left > 0 and next_depth == 0:
                pending = []
                if probe and shadow is None and left > 1:
                    count = min(policy.shadow_depth, left - 1)
                    shadow = (draft.propose(state, token, pos + made, count), made + 1, count)
                    pending.append(shadow[0])
                hidden, taps = model.forward(token.reshape(1, 1).astype(mx.int32), cache, pos + made, taps=True)
                following = (model.next_token(hidden) if sampler is None
                             else sampler.token(model.logits(hidden), pos + made + 1))
                draft.extend_context(state, taps, pos + made)
                mx.async_eval(following, *pending)
            value = int(token.item())
            values.append(value)
            now = time.perf_counter()
            policy.record_plain(now - last)
            last = now
            self.stats.plain_steps += 1
            if shadow is not None and made >= shadow[1] + shadow[2] - 1:
                guesses, first, count = shadow
                truth = values[first - 1:first - 1 + count]
                a = 0
                for g, t in zip(guesses.tolist(), truth):
                    if g != t:
                        break
                    a += 1
                policy.record_shadow(count, a)
                self.stats.shadow_probes += 1
                shadow = None
            if record is not None:
                record.append(value)
            yield value
            if value in stop_ids or following is None:
                self._next_depth = next_depth
                return
            token = following
