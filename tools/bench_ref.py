#!/usr/bin/env python3
"""Benchmark the reference implementation (step-1 spec, section 7). Ollama/Strata must not hold the model.
    .venv/bin/python tools/bench_ref.py --out reports/bench.json
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from inkference_ref.model import InklingModel  # noqa: E402
from inkference_ref.store import OllamaStore  # noqa: E402
from inkference_ref.tokenizer import InklingTokenizer  # noqa: E402

SOURCE = ROOT / "reference/transformers-inkling2_loop/modeling_inkling2_loop.py"


def timed_prefill(model: InklingModel, ids: list[int]) -> float:
    cache = model.new_cache()
    t0 = time.perf_counter()
    mx.eval(model.prefill(ids, cache, 512))
    return len(ids) / (time.perf_counter() - t0)


def timed_decode(model: InklingModel, prompt: list[int], steps: int) -> list[float]:
    cache = model.new_cache()
    logits = model.prefill(prompt, cache, 512)
    times = []
    for i in range(steps):
        token = int(mx.argmax(logits).item())
        t0 = time.perf_counter()
        logits = model.decode_step(token, cache, len(prompt) + i)
        mx.eval(logits)
        times.append(time.perf_counter() - t0)
    return times


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/bench.json"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--no-wired-limit", action="store_true")
    a = ap.parse_args()
    if not a.no_wired_limit:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    store = OllamaStore()
    tokens = InklingTokenizer(store).encode(SOURCE.read_text())
    result = {"mlx": mx.__version__, "manifest_digest": store.manifest_digest}

    for act_quant in (True, False):
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        model = InklingModel.from_ollama(store, act_quant=act_quant)
        load_s = time.perf_counter() - t0
        label = "w4a4" if act_quant else "w4a16"
        row = {"load_s": load_s}
        timed_prefill(model, tokens[:64])                                 # warm up kernels
        if act_quant:
            for n in (512, 2048):
                rates = [timed_prefill(model, tokens[i * 7: i * 7 + n]) for i in range(a.runs)]
                row[f"prefill_{n}_tok_s"] = statistics.median(rates)
        times = timed_decode(model, tokens[:128], a.decode_steps)[2:]     # drop the first steps (warm-up)
        row["decode_ms_per_token"] = 1000 * statistics.median(times)
        row["decode_tok_s"] = 1 / statistics.median(times)
        row["peak_mem_gb"] = mx.get_peak_memory() / 1e9
        result[label] = row
        print(label, json.dumps(row), flush=True)
        del model
        gc.collect()
        mx.clear_cache()

    Path(a.out).write_text(json.dumps(result, indent=1))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
