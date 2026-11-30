"""Sampling (inkference_fast/sampling.py). Quick tests check the processing against NumPy and the speculative-sampling
acceptance rule's output distribution on synthetic p and q; slow tests run it inside the engine."""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from inkference_fast.sampling import Sampler, SamplingParams, process, speculative_accept

GOLDEN = Path(__file__).resolve().parents[2] / "golden/ollama-0.40.17"


def np_process(logits: np.ndarray, p: SamplingParams) -> np.ndarray:
    """Reference: probabilities after top-k, top-p, min-p (temperature-1 distribution, renormalised), then T."""
    lp = logits - np.log(np.exp(logits - logits.max()).sum()) - logits.max()
    keep = np.ones_like(lp, dtype=bool)

    def renorm(mask):
        x = np.where(mask, lp, -np.inf)
        return x - (np.log(np.exp(x - x.max()).sum()) + x.max())

    if 0 < p.top_k < len(lp):
        kth = np.sort(lp)[-p.top_k]
        keep &= lp >= kth
        lp = renorm(keep)
    if p.top_p < 1:
        order = np.sort(lp)[::-1]
        cum = np.cumsum(np.exp(order))
        last = min(int((cum < p.top_p).sum()), len(lp) - 1)
        keep &= lp >= order[last]
        lp = renorm(keep)
    if p.min_p > 0:
        keep &= lp >= lp.max() + np.log(p.min_p)
        lp = renorm(keep)
    x = np.where(keep, lp / p.temperature, -np.inf)
    x = np.exp(x - x.max())
    return x / x.sum()


@pytest.mark.parametrize("params", [
    SamplingParams(temperature=1.0),
    SamplingParams(temperature=0.7, top_k=5),
    SamplingParams(temperature=1.3, top_p=0.8),
    SamplingParams(temperature=1.0, min_p=0.1),
    SamplingParams(temperature=0.5, top_k=10, top_p=0.9, min_p=0.02),
])
def test_process_matches_numpy(params):
    rng = np.random.default_rng(3)
    logits = (rng.standard_normal(64) * 2.5).astype(np.float32)
    got = np.exp(np.array(process(mx.array(logits)[None], params))[0])
    want = np_process(logits.astype(np.float64), params)
    assert np.allclose(got, want, atol=2e-6)
    assert abs(got.sum() - 1) < 1e-5


def test_speculative_acceptance_follows_the_target_distribution():
    """200k independent rounds of k=3 drafts on a 6-token vocabulary with row distributions that do not depend on
    the prefix: the emitted tokens at every depth follow p (total variation < 0.006), and the first draft is
    accepted with probability sum(min(p0, q0))."""
    rng = np.random.default_rng(11)
    vocab, k, n = 6, 3, 200_000
    p = rng.dirichlet(np.ones(vocab) * 0.7, size=k + 1)
    q = rng.dirichlet(np.ones(vocab) * 0.7, size=k)
    q[1, 2] = 0.0                                            # q can miss tokens p has (the residual covers them)
    q[1] /= q[1].sum()
    with np.errstate(divide="ignore"):                       # log(0) = -inf is the point here
        p_lp = mx.broadcast_to(mx.array(np.log(p), dtype=mx.float32), (n, k + 1, vocab))
        q_lp = mx.broadcast_to(mx.array(np.log(q), dtype=mx.float32), (n, k, vocab))
    drafts = mx.random.categorical(q_lp, axis=-1, key=mx.random.key(5)).astype(mx.int32)
    accepted, residual, bonus = speculative_accept(p_lp, q_lp, drafts, seed=123, position=7)
    acc, res, bon, d = (np.array(a) for a in (accepted, residual, bonus, drafts))
    first_reject = np.where(acc.all(axis=1), k, np.argmin(acc, axis=1))
    emitted = np.full((n, k + 1), -1)
    for i in range(k + 1):
        emitted[:, i] = np.where(first_reject > i, d[:, min(i, k - 1)], -1)
        emitted[:, i] = np.where(first_reject == i, res[:, min(i, k - 1)] if i < k else bon, emitted[:, i])
    for depth in range(k + 1):
        tokens = emitted[:, depth][emitted[:, depth] >= 0]
        freq = np.bincount(tokens, minlength=vocab) / len(tokens)
        tv = 0.5 * np.abs(freq - p[depth]).sum()
        assert tv < 0.006 + 2 / np.sqrt(len(tokens)), (depth, tv, len(tokens))
    rate = (first_reject > 0).mean()
    assert abs(rate - np.minimum(p[0], q[0]).sum()) < 0.005


def test_seed_repeats_and_differs():
    logits = mx.array(np.random.default_rng(0).standard_normal(1000).astype(np.float32))
    params = SamplingParams(temperature=1.0, seed=42)
    a = [Sampler(params).token(logits, pos).item() for pos in range(20)]
    b = [Sampler(params).token(logits, pos).item() for pos in range(20)]
    c = [Sampler(SamplingParams(temperature=1.0, seed=43)).token(logits, pos).item() for pos in range(20)]
    assert a == b and a != c


def test_penalties_push_recent_tokens_down():
    logits = mx.zeros((300000,), dtype=mx.float32)[:200058]
    sampler = Sampler(SamplingParams(temperature=1.0, presence_penalty=1.0, frequency_penalty=0.5,
                                     repetition_penalty=1.0), history=[5, 5, 7, 200010])
    out = np.array(sampler._penalize(logits))
    assert out[5] == pytest.approx(-2.0) and out[7] == pytest.approx(-1.5)
    assert out[200010] == 0.0 and out[6] == 0.0                # special tokens and unseen tokens are untouched


# ---------------------------------------------------------------- with the model (slow)
def golden_ids(name: str) -> list[int]:
    return json.loads((GOLDEN / f"{name}.json").read_text())["prompt_ids"]


@pytest.fixture(scope="module")
def spec(fast_model):
    from inkference_fast.draft import DraftModel
    from inkference_fast.speculative import SpeculativeDecoder
    decoder = SpeculativeDecoder(fast_model, DraftModel.from_store(fast_model))
    decoder.warmup()
    return decoder


@pytest.mark.slow
def test_top_k_one_sampling_equals_greedy(fast_model, spec):
    """top_k = 1 makes p and q one-hot at their argmax: the sampled machinery (drafted rounds, rejection,
    residual and bonus draws, parked steps) must then give exactly the greedy tokens."""
    from inkference_fast.speculative import DepthPolicy
    ids = golden_ids("lru")
    greedy = list(spec.generate(ids, 64))
    params = SamplingParams(temperature=1.0, top_k=1, seed=9)
    for depth in (None, 3, 7):
        sampled = list(spec.generate_from(spec.start(ids), 64, policy=DepthPolicy(fixed=depth),
                                          sampler=Sampler(params)))
        assert sampled == greedy, depth
    cache = fast_model.new_cache()
    hidden = fast_model.prefill_hidden(ids, cache)
    plain = list(fast_model.generate_from(cache, hidden, len(ids), 64, sampler=Sampler(params)))
    assert plain == list(fast_model.generate(ids, 64))[:len(plain)]


@pytest.mark.slow
def test_seeded_sampling_with_drafting_repeats(fast_model, spec):
    from inkference_fast.speculative import DepthPolicy
    ids = golden_ids("fib")
    params = SamplingParams(temperature=0.8, top_p=0.95, seed=1234)
    runs = [list(spec.generate_from(spec.start(ids), 64, policy=DepthPolicy(timing=False),
                                    sampler=Sampler(params))) for _ in range(2)]
    assert runs[0] == runs[1]
    other = list(spec.generate_from(spec.start(ids), 64, policy=DepthPolicy(timing=False),
                                    sampler=Sampler(SamplingParams(temperature=0.8, top_p=0.95, seed=99))))
    assert other != runs[0]


@pytest.mark.slow
def test_speculative_sampling_matches_plain_sampling_statistics(fast_model, spec):
    """Sanity check on real text at temperature 1: the target log-probability of the sampled tokens has the same
    mean with drafting as without (a biased acceptance rule would shift it), over 6 prompts x 4 seeds x 96 tokens."""
    from inkference_fast.speculative import DepthPolicy
    params = dict(temperature=1.0)
    means = {"plain": [], "spec": []}
    accepted = drafted = 0
    for name in ("fib", "lru", "json", "french", "long_1500", "story"):
        path = GOLDEN / f"{name}.json"
        if not path.exists():
            continue
        ids = golden_ids(name)[-1200:]
        for seed in range(4):
            for mode in ("plain", "spec"):
                policy = DepthPolicy(fixed=0 if mode == "plain" else None)
                out = list(spec.generate_from(spec.start(ids), 96, policy=policy,
                                              sampler=Sampler(SamplingParams(seed=seed, **params))))
                if mode == "spec":
                    accepted += spec.stats.accepted
                    drafted += spec.stats.drafted
                seq = ids + out
                cache = fast_model.new_cache()
                logits = fast_model.logits(fast_model.forward(mx.array(seq[:-1], dtype=mx.int32)[None], cache, 0))[0]
                lp = logits[len(ids) - 1:] - mx.logsumexp(logits[len(ids) - 1:], axis=-1, keepdims=True)
                chosen = mx.take_along_axis(lp, mx.array(out, dtype=mx.int32)[:, None], axis=-1)
                means[mode].append(mx.mean(chosen).item())
    plain, spec_mean = np.mean(means["plain"]), np.mean(means["spec"])
    spread = np.std(means["plain"] + means["spec"]) / np.sqrt(len(means["plain"]))
    print(f"mean target log-prob: plain {plain:.3f}, spec {spec_mean:.3f} (spread {spread:.3f}); "
          f"drafts accepted {accepted}/{drafted}")
    assert abs(plain - spec_mean) < 4 * spread + 0.05
    assert drafted and accepted / drafted > 0.15
