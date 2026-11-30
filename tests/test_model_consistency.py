"""Whole-model consistency (slow: loads ~22 GB). Run with: pytest -m slow -s"""
import json
from pathlib import Path

import mlx.core as mx
import pytest

from dump_layers import visit_stats

GOLDEN = Path(__file__).resolve().parents[1] / "golden/ollama-0.40.17"


def long_ids() -> list[int]:
    return json.loads((GOLDEN / "long_1500.json").read_text())["prompt_ids"]


def top5(logits: mx.array) -> tuple[list[int], mx.array]:
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    idx = mx.argsort(-lp)[:5]
    return idx.tolist(), lp


@pytest.mark.slow
def test_chunk_size_invariance(model):
    """(a) The same 1300-token prompt in chunks of 1300, 256 and 97 gives the same next-token prediction."""
    ids = long_ids()[:1300]
    results = {}
    for chunk in (1300, 256, 97):
        results[chunk] = top5(model.prefill(ids, model.new_cache(), chunk))
    ref_top, ref_lp = results[1300]
    for chunk in (256, 97):
        top, lp = results[chunk]
        overlap = len(set(top) & set(ref_top))
        delta = mx.max(mx.abs(lp[mx.array(ref_top)] - ref_lp[mx.array(ref_top)])).item()
        print(f"chunk {chunk}: argmax {top[0]} vs {ref_top[0]}, top-5 overlap {overlap}, max |dlogprob| top-5 {delta:.4f}")
        assert top[0] == ref_top[0]
        assert overlap >= 4


@pytest.mark.slow
def test_decode_steps_match_teacher_forcing(model):
    """(b) Prefill 1290 tokens then decode the 10 true next tokens one by one, vs score() on the same sequence."""
    ids = long_ids()[:1300]
    prompt, cont = ids[:1290], ids[1290:1300]
    cache = model.new_cache()
    logits = model.prefill(prompt, cache)
    stepped = [logits]
    for j, token in enumerate(cont[:-1]):
        stepped.append(model.decode_step(token, cache, len(prompt) + j))
    scored = model.score(prompt, cont)
    worst = 0.0
    for j, (lg, s) in enumerate(zip(stepped, scored)):
        top, lp = top5(lg)
        assert top[0] == s.argmax_id, f"position {j}"
        assert len(set(top) & {i for i, _ in s.top}) >= 4, f"position {j}"
        worst = max(worst, abs(lp[cont[j]].item() - s.target_logprob))
    print(f"decode vs teacher forcing: 10/10 argmax agree, max |dlogprob| of the true token {worst:.4f}")


@pytest.mark.slow
def test_no_nan_or_inf(model):
    """(c) Every visit's residual stream is finite on a 300-token prompt."""
    rows = visit_stats(model, long_ids()[:300])
    assert len(rows) == 48
    bad = [r for r in rows if not r["finite"]]
    assert not bad, bad
    print("absmax of partial per visit:", [round(r["absmax"], 1) for r in rows])
