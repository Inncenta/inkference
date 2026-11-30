"""Temperature sampling for the fast engine, including lossless speculative sampling with the drafter.

process(): logits -> log-probabilities of the sampling distribution. top-k, then top-p, then min-p work on the
temperature-1 distribution (renormalised after each cut), then the temperature is applied: llama.cpp's order.
Greedy requests (temperature 0) never come here; they keep the exact argmax paths.

Speculative sampling (Leviathan et al. 2023, Chen et al. 2023). Each draft is sampled from the drafter's processed
distribution q. The verify forward gives the target's processed distribution p for every row (verify rows are
bit-identical to single decode steps, so p is exactly what plain sampling would use). Draft i is accepted with
probability min(1, p_i(d_i) / q_i(d_i)); at the first rejection the token comes from normalize(max(p_i - q_i, 0));
when all k drafts pass, the next token comes from p_k. The emitted tokens then follow p exactly, for any q: the
drafter's shortcuts (4-bit scores) only change how often drafts are accepted.

Random keys come from (seed, position, purpose), so a seeded request with a fixed draft-depth schedule repeats.
"""
from __future__ import annotations

import math
import secrets
from dataclasses import dataclass

import mlx.core as mx

FIRST_SPECIAL = 199998          # special tokens (199998..200057) never count for repetition penalties
MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    penalty_window: int = 64           # last N tokens (prompt included) the penalties look at, as llama.cpp

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0

    @property
    def penalized(self) -> bool:
        return self.presence_penalty != 0 or self.frequency_penalty != 0 or self.repetition_penalty != 1


def key_for(seed: int, position: int, purpose: int) -> mx.array:
    """A random key from (seed, position, purpose), mixed with splitmix64."""
    x = (seed * 0x9E3779B97F4A7C15 + position * 0xD1B54A32D192ED03 + purpose * 0x94D049BB133111EB) & MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & MASK64
    x ^= x >> 31
    return mx.random.key(x)


def _renormalize(lp: mx.array) -> mx.array:
    return lp - mx.logsumexp(lp, axis=-1, keepdims=True)


def process(logits: mx.array, params: SamplingParams) -> mx.array:
    """logits [rows, V] -> log-probabilities [rows, V] fp32 of the sampling distribution (-inf outside it)."""
    lp = _renormalize(logits.astype(mx.float32))
    vocab = lp.shape[-1]
    neg = mx.array(-math.inf, dtype=mx.float32)
    if 0 < params.top_k < vocab:
        kth = mx.min(mx.topk(lp, params.top_k, axis=-1), axis=-1, keepdims=True)
        lp = _renormalize(mx.where(lp >= kth, lp, neg))
    if params.top_p < 1.0:
        ordered = -mx.sort(-lp, axis=-1)                                   # descending
        cum = mx.cumsum(mx.exp(ordered), axis=-1)
        # the nucleus ends at the first token where the mass reaches top_p (cum is non-decreasing, and rounding can
        # leave its end just below 1, hence the clamp)
        last = mx.minimum(mx.sum((cum < params.top_p).astype(mx.int32), axis=-1, keepdims=True), vocab - 1)
        cut = mx.take_along_axis(ordered, last, axis=-1)
        lp = _renormalize(mx.where(lp >= cut, lp, neg))
    if params.min_p > 0.0:
        floor = mx.max(lp, axis=-1, keepdims=True) + math.log(params.min_p)
        lp = _renormalize(mx.where(lp >= floor, lp, neg))
    if params.temperature != 1.0:
        lp = _renormalize(lp / params.temperature)
    return lp


def speculative_accept(p_lp: mx.array, q_lp: mx.array, drafts: mx.array, seed: int, position: int):
    """p_lp [..., k+1, V] target and q_lp [..., k, V] drafter log-probabilities (processed), drafts int32 [..., k]
    (sampled from q); leading dimensions are independent rounds (tests). Returns (accepted bool [..., k], residual
    tokens int32 [..., k], bonus token int32 [...]), all lazy: the first False in `accepted` is the first
    rejection, and that row's residual token is emitted instead of the draft; with no rejection, the bonus."""
    k = drafts.shape[-1]
    rows = drafts[..., None].astype(mx.int32)
    p_rows = p_lp[..., :k, :]
    p_draft = mx.take_along_axis(p_rows, rows, axis=-1)[..., 0]
    q_draft = mx.take_along_axis(q_lp, rows, axis=-1)[..., 0]
    u = mx.random.uniform(shape=drafts.shape, key=key_for(seed, position, 2))
    accepted = (mx.log(u) <= p_draft - q_draft) & (p_draft > -math.inf)    # u <= p/q; never a token p excludes
    residual = mx.maximum(mx.exp(p_rows) - mx.exp(q_lp), 0.0)
    has_mass = mx.sum(residual, axis=-1, keepdims=True) > 0
    residual_lp = mx.where(has_mass, mx.log(residual), p_rows)             # p == q: no rejection can happen
    residual_tokens = mx.random.categorical(residual_lp, axis=-1, key=key_for(seed, position, 3)).astype(mx.int32)
    bonus = mx.random.categorical(p_lp[..., k, :], axis=-1, key=key_for(seed, position, 4)).astype(mx.int32)
    return accepted, residual_tokens, bonus


class Sampler:
    """One request's sampling: its parameters, its seed and (for penalties) the recent tokens."""

    def __init__(self, params: SamplingParams, history: list[int] | None = None):
        if params.greedy:
            raise ValueError("greedy requests use the argmax paths, not a Sampler")
        self.params = params
        self.seed = params.seed if params.seed is not None else secrets.randbits(63)
        self.recent: list[mx.array] = []
        if params.penalized and history:
            kept = [t for t in history[-params.penalty_window:] if t < FIRST_SPECIAL]
            if kept:
                self.recent.append(mx.array(kept, dtype=mx.int32))
        self._ordinary = None

    def _penalize(self, logits: mx.array) -> mx.array:
        p = self.params
        if not p.penalized or not self.recent:
            return logits
        vocab = logits.shape[-1]
        window = mx.concatenate(self.recent)[-p.penalty_window:]
        counts = mx.zeros((vocab,), dtype=mx.float32).at[window].add(1.0)
        if self._ordinary is None:
            self._ordinary = (mx.arange(vocab) < FIRST_SPECIAL).astype(mx.float32)
        counts = counts * self._ordinary
        seen = counts > 0
        if p.repetition_penalty != 1.0:
            r = p.repetition_penalty
            logits = mx.where(seen, mx.where(logits > 0, logits / r, logits * r), logits)
        return logits - p.frequency_penalty * counts - p.presence_penalty * seen.astype(mx.float32)

    def token(self, logits: mx.array, position: int) -> mx.array:
        """logits [..., V] of one position -> the sampled token, lazy int32 [1]."""
        logits = self._penalize(logits.reshape(-1).astype(mx.float32))
        lp = process(logits[None], self.params)
        token = mx.random.categorical(lp, axis=-1, key=key_for(self.seed, position, 0)).astype(mx.int32)
        if self.params.penalized:
            self.recent.append(token)
            if len(self.recent) > 2 * self.params.penalty_window:
                self.recent = [mx.concatenate(self.recent)[-self.params.penalty_window:]]
        return token

    def draft_token(self, scores: mx.array, position: int) -> tuple[mx.array, mx.array]:
        """The drafter's scores [1, V] for `position` -> (sampled token int32 [1], its q log-probs [1, V])."""
        lq = process(scores.astype(mx.float32), self.params)
        token = mx.random.categorical(lq, axis=-1, key=key_for(self.seed, position, 1)).astype(mx.int32)
        return token, lq

    def accept(self, p_lp: mx.array, q_lp: mx.array, drafts: mx.array, position: int):
        return speculative_accept(p_lp, q_lp, drafts, self.seed, position)
