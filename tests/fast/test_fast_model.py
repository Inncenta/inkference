"""Whole-model tests of the fast engine (slow: loads ~21 GB). Run with: pytest -m slow -s tests/fast"""
import json
import math
from pathlib import Path

import mlx.core as mx
import pytest

from compare_golden import TARGETS, case_line, evaluate_case, summarize
from dump_layers import visit_stats
from inkference_ref.tokenizer import EOS_ID

GOLDEN = Path(__file__).resolve().parents[2] / "golden/ollama-0.40.17"


def golden(name: str) -> dict:
    return json.loads((GOLDEN / f"{name}.json").read_text())


def top5(logits: mx.array) -> tuple[list[int], mx.array]:
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.argsort(-lp)[:5].tolist(), lp


@pytest.mark.slow
def test_fast_golden_targets(fast_model):
    """The step-1 golden targets vs Ollama 0.40.17 hold for the fast engine."""
    cases = [evaluate_case(fast_model, json.loads(p.read_text())) for p in sorted(GOLDEN.glob("*.json"))]
    for c in cases:
        print(case_line(c))
    agg = summarize(cases)
    print({k: v for k, v in agg.items() if k != "pass"})
    failed = {k: agg[k] for k, ok in agg["pass"].items() if not ok}
    assert not failed, f"missed targets {failed} (targets {TARGETS})"


@pytest.mark.parametrize("n,t", [(60, 8), (200, 8), (1020, 8), (1300, 8), (1300, 3)])
@pytest.mark.slow
def test_fast_verify_matches_single_decode(fast_model, n, t):
    """Step-3 prerequisite: a T-row verify forward gives every row exactly the bits of T one-token decode steps
    (n = 60, 200 and 1020 put the rows across decode-attention split boundaries)."""
    ids = golden("long_1500")["prompt_ids"]
    cache = fast_model.new_cache()
    fast_model.prefill(ids[:n], cache)
    snapshot = [c.clone() for c in cache]
    cont = ids[n:n + t]
    verify = fast_model.forward(mx.array(cont, dtype=mx.int32)[None], snapshot, n)
    steps = mx.concatenate([fast_model.forward(mx.array([[tok]], dtype=mx.int32), cache, n + j)
                            for j, tok in enumerate(cont)], axis=1)
    mx.eval(verify, steps)
    equal = [mx.array_equal(verify[0, j], steps[0, j]).item() for j in range(t)]
    assert all(equal), equal


@pytest.mark.slow
def test_fast_chunk_size_invariance(fast_model):
    """The same 1300-token prompt in chunks of 2048, 512, 256 and 97 gives the same next-token distribution: same
    argmax, total variation < 0.01, and |dlogprob| < 0.3 on every token above 0.25% probability. (The next token of
    this prompt has p ~ 1; ranks 4-8 hold ~1e-7-probability tokens within 1 nat of each other, whose order changes
    with any rounding difference, so a top-5 overlap is not a meaningful check here.)"""
    ids = golden("long_1500")["prompt_ids"][:1300]
    logprobs = {}
    for chunk in (2048, 512, 256, 97):
        logits = fast_model.prefill(ids, fast_model.new_cache(), chunk)
        logprobs[chunk] = logits - mx.logsumexp(logits)
    ref = logprobs[2048]
    likely = mx.array([i for i in mx.argsort(-ref)[:20].tolist() if ref[i].item() > math.log(0.0025)])
    for chunk in (512, 256, 97):
        lp = logprobs[chunk]
        tv = 0.5 * mx.sum(mx.abs(mx.exp(lp) - mx.exp(ref))).item()
        delta = mx.max(mx.abs(lp[likely] - ref[likely])).item()
        print(f"chunk {chunk}: argmax {mx.argmax(lp).item()} vs {mx.argmax(ref).item()}, total variation {tv:.2e}, "
              f"max |dlogprob| over {likely.size} likely tokens {delta:.4f}")
        assert mx.argmax(lp).item() == mx.argmax(ref).item()
        assert tv < 0.01 and delta < 0.3


@pytest.mark.slow
def test_fast_decode_matches_teacher_forcing(fast_model):
    """Decode 40 true continuation tokens one by one (decode kernels) vs teacher forcing them in 9-row forwards
    (the prefill path at its smallest size: different GEMMs, flash attention, grouped expert matmul), on 4 golden
    prompts. The paths share few kernels and routing flips amplify rounding differences (REPORT_step1.md section
    9), so the comparison is statistical over the 156 positions, on head tokens (above e^-5 in either path).
    Measured (step 3 / step 4): argmax 0.994 / 0.994, mean |dlogprob| 0.140 / 0.144, p95 0.649 / 0.596; single
    positions reach ~1 nat (1.7 with 39-row forwards in step 3), so no per-position bound is asserted."""
    deltas, agree = [], []
    for name, cut in (("long_1500", 1290), ("lru", None), ("json", None), ("french", None)):
        g = golden(name)
        ids = g["prompt_ids"] + [t["id"] for t in g["tokens"]]
        split = cut or len(g["prompt_ids"])
        prompt, cont = ids[:split], ids[split:split + 40]
        cache = fast_model.new_cache()
        stepped = [fast_model.prefill(prompt, cache)]
        for j, token in enumerate(cont[:-1]):
            stepped.append(fast_model.decode_step(token, cache, len(prompt) + j))
        cache = fast_model.new_cache()
        forced = [fast_model.prefill(prompt, cache)]
        for pos in range(0, len(cont) - 1, 9):
            rows = cont[pos:min(pos + 9, len(cont) - 1)]
            forced += list(fast_model.logits(fast_model.forward(mx.array(rows, dtype=mx.int32)[None], cache,
                                                                 len(prompt) + pos))[0])
        for a, b in zip(stepped[1:], forced[1:]):
            a, b = a - mx.logsumexp(a), b - mx.logsumexp(b)
            agree.append(mx.argmax(a).item() == mx.argmax(b).item())
            deltas.append(mx.max(mx.where(mx.maximum(a, b) > -5, mx.abs(a - b), 0.0)).item())
    deltas.sort()
    rate, mean, p95 = sum(agree) / len(agree), sum(deltas) / len(deltas), deltas[int(0.95 * len(deltas))]
    print(f"decode vs teacher forcing over {len(deltas)} positions: argmax agree {rate:.3f}, |dlogprob| on head "
          f"tokens mean {mean:.4f} p95 {p95:.3f} max {deltas[-1]:.3f}")
    assert rate >= 0.98 and mean <= 0.2 and p95 <= 0.8


@pytest.mark.slow
def test_fast_pipelined_generate_matches_stepwise(fast_model):
    """generate() (lazy tokens, next step queued before the current token is read, fused argmax head) gives the
    tokens of a plain synchronous greedy loop."""
    prompt = golden("fib")["prompt_ids"]
    fast = list(fast_model.generate(prompt, 32))
    cache = fast_model.new_cache()
    logits = fast_model.prefill(prompt, cache)
    plain = []
    for i in range(32):
        token = int(mx.argmax(logits).item())
        plain.append(token)
        if token == EOS_ID:
            break
        logits = fast_model.decode_step(token, cache, len(prompt) + i)
    assert fast == plain


@pytest.mark.slow
def test_fast_no_nan_or_inf(fast_model):
    """Every visit's residual stream is finite on a 300-token prompt."""
    rows = visit_stats(fast_model, golden("long_1500")["prompt_ids"][:300])
    assert len(rows) == 48
    bad = [r for r in rows if not r["finite"]]
    assert not bad, bad
    print("absmax of partial per visit:", [round(r["absmax"], 1) for r in rows])
