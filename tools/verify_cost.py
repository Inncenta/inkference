"""Cost of one verify step (target forward over T rows + per-row argmax) for T = 1..8, and its parts.

Usage: .venv/bin/python tools/verify_cost.py [--context 128] [--rows 1,2,4,8]
Parts: the same step with the routed experts replaced by zeros (the trunk: attention, glue, LM head), and the
LM-head argmax alone. Medians of several runs on an idle machine; Python graph building is reported apart.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx  # noqa: E402

import inkference_fast.model as fm  # noqa: E402
from inkference_fast.kernels.lm_head import lm_head_argmax  # noqa: E402
from inkference_fast.model import FastModel  # noqa: E402


def timed(model, cache, ids, pos, runs=8):
    saved = [(c.length, list(c.conv_tails)) for c in cache]
    builds, runs_ms = [], []
    for r in range(runs + 2):
        for c, (length, tails) in zip(cache, saved):
            c.length, c.conv_tails = length, list(tails)
        t0 = time.perf_counter()
        hidden = model.forward(mx.array([ids], dtype=mx.int32), cache, pos)
        out = lm_head_argmax(hidden, model.unembed)
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        if r >= 2:
            builds.append((t1 - t0) * 1e3)
            runs_ms.append((t2 - t1) * 1e3)
    for c, (length, tails) in zip(cache, saved):
        c.length, c.conv_tails = length, list(tails)
    return statistics.median(builds), statistics.median(runs_ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--rows", default="1,2,3,4,5,6,7,8")
    args = ap.parse_args()
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    model = FastModel.from_ollama()
    prompt = [(i * 7919) % 150000 + 1000 for i in range(args.context)]
    cache = model.new_cache()
    model.prefill_hidden(prompt, cache)
    rows = [int(r) for r in args.rows.split(",")]
    ids = [(i * 104729) % 150000 + 1000 for i in range(8)]
    full = {t: timed(model, cache, ids[:t], args.context) for t in rows}
    original = fm.FastRoutedExperts.__call__
    fm.FastRoutedExperts.__call__ = lambda self, x: x * 0
    trunk = {t: timed(model, cache, ids[:t], args.context) for t in rows}
    fm.FastRoutedExperts.__call__ = original
    head = {}
    for t in rows:
        h = mx.random.normal((t, model.config.hidden_size)).astype(mx.bfloat16)
        mx.eval(h)
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            mx.eval(lm_head_argmax(h, model.unembed))
            ts.append((time.perf_counter() - t0) * 1e3)
        head[t] = statistics.median(ts[2:])
    print(f"context {args.context}: verify step = target forward over T rows + per-row argmax (ms, GPU part)")
    print(f"{'T':>3s} {'total':>8s} {'experts':>8s} {'trunk':>8s} {'lm head':>8s} {'build':>7s}")
    for t in rows:
        print(f"{t:3d} {full[t][1]:8.1f} {full[t][1] - trunk[t][1]:8.1f} {trunk[t][1]:8.1f} {head[t]:8.2f} {full[t][0]:7.1f}")


if __name__ == "__main__":
    main()
