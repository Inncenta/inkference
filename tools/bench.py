#!/usr/bin/env python3
"""Benchmark an engine: prefill tok/s at several prompt lengths and decode ms/token at several contexts.
Ollama and Strata must not hold the model.
    .venv/bin/python tools/bench.py --engine fast --prompts 512,2048 --contexts 128,2048 --out reports/bench_fast.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from inkference_ref.store import OllamaStore  # noqa: E402
from inkference_ref.tokenizer import InklingTokenizer  # noqa: E402

SOURCES = sorted((ROOT / "reference").rglob("*.py")) + sorted((ROOT / "reference").rglob("*.go"))


def corpus_tokens(store: OllamaStore, n: int) -> list[int]:
    """Real code text (the reference sources), cycled if needed: plain decode/prefill speed does not depend on
    content, but real text keeps routing realistic."""
    tok = InklingTokenizer(store)
    ids: list[int] = []
    for path in SOURCES:
        ids += tok.encode(path.read_text(errors="replace"))
        if len(ids) >= n:
            break
    while len(ids) < n:
        ids += ids
    return ids[:n]


def load(engine: str, store: OllamaStore):
    if engine == "fast":
        from inkference_fast.model import FastModel
        return FastModel.from_ollama(store)
    from inkference_ref.model import InklingModel
    return InklingModel.from_ollama(store)


def prefill_rate(model, ids: list[int], chunk: int | None) -> float:
    cache = model.new_cache()
    t0 = time.perf_counter()
    mx.eval(model.prefill(ids, cache) if chunk is None else model.prefill(ids, cache, chunk))
    return len(ids) / (time.perf_counter() - t0)


def decode_ms(model, engine: str, context: list[int], steps: int, chunk: int | None) -> float:
    """Median ms between consecutive greedy tokens after a prefill of `context`."""
    cache = model.new_cache()
    stamps = []
    kw = {} if chunk is None else {"chunk": chunk}
    if engine == "fast":
        hidden = model.prefill_hidden(context, cache, **kw)
        for _ in model.generate_from(cache, hidden, len(context), steps):
            stamps.append(time.perf_counter())
    else:
        logits = model.prefill(context, cache, **kw)
        for i in range(steps):
            token = int(mx.argmax(logits).item())
            stamps.append(time.perf_counter())
            logits = model.decode_step(token, cache, len(context) + i)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])][2:]          # skip warm-up steps
    return 1000 * statistics.median(gaps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["ref", "fast"], default="fast")
    ap.add_argument("--prompts", default="512,2048")
    ap.add_argument("--contexts", default="128,2048")
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=None, help="prefill chunk (default: the engine's)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    store = OllamaStore()
    prompts = [int(p) for p in a.prompts.split(",") if p]
    contexts = [int(c) for c in a.contexts.split(",") if c]
    tokens = corpus_tokens(store, max(prompts + contexts) + 64)

    t0 = time.perf_counter()
    model = load(a.engine, store)
    result = {"engine": a.engine, "mlx": mx.__version__, "load_s": time.perf_counter() - t0, "prefill": {}, "decode": {}}
    prefill_rate(model, tokens[:64], a.chunk)                          # warm up kernels
    for n in prompts:
        result["prefill"][n] = statistics.median(prefill_rate(model, tokens[i * 11:i * 11 + n], a.chunk)
                                                 for i in range(a.runs))
        print(f"prefill {n:>6} tok: {result['prefill'][n]:7.1f} tok/s", flush=True)
    for c in contexts:
        ms = decode_ms(model, a.engine, tokens[:c], a.decode_steps, a.chunk)
        result["decode"][c] = {"ms_per_token": ms, "tok_s": 1000 / ms}
        print(f"decode @ {c:>6} ctx: {ms:6.1f} ms/token  ({1000 / ms:5.1f} tok/s)", flush=True)
    result["peak_mem_gb"] = mx.get_peak_memory() / 1e9
    print(f"load {result['load_s']:.1f}s, peak memory {result['peak_mem_gb']:.1f} GB")
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
