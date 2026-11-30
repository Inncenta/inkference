"""How many of the drafter's tokens would the target accept? (Step 3, milestone 1.)

For each prompt:
1. decode a greedy continuation with the plain engine;
2. run the target teacher-forced over prompt + continuation to get the drafter taps of every position;
3. at every continuation position n, draft 7 tokens from anchor seq[n] with the context of positions < n, and
   count how many leading drafts equal the greedy continuation (the accepted length a(n), 0..7).

Every position is treated as a possible round start, which estimates the acceptance distribution a real
speculative loop sees. The report projects tok/s per draft depth from verify-cost curves.

Run with .venv-mlxlm/bin/python (it has transformers, for the chat template of the chat prompts).
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from inkference_fast.draft import DraftModel  # noqa: E402
from inkference_fast.model import FastModel  # noqa: E402

CHAT = {
    "fib": "Write a Python function that returns the n-th Fibonacci number, with a docstring and a few tests.",
    "lru": "Implement an LRU cache class in Python with get and put methods, and briefly explain the design.",
    "ottoman": "Explain the administrative reforms of the Ottoman Empire in the 19th century.",
    "balat": "İstanbul'daki Balat semtinin tarihini anlat.",
    "train": "A train travels 120 km in 1.5 hours. What is its average speed? Show your reasoning step by step.",
    "json": "Give me a JSON object describing a fictional employee with name, age, skills and address fields.",
}
STOP = {200006, 200010}

# Verify cost (ms) of a target forward over T rows, short context. "now": measured before route sharing.
# "shared": 35 ms + 15 ms x unique experts / 8 + 0.7 ms per extra row (unique experts measured on real text).
VERIFY_NOW = {1: 49.9, 2: 60.3, 3: 71.5, 4: 83.6, 5: 96.5, 6: 109.3, 7: 124.3, 8: 139.2}
UNIQUE = [8.0, 12.6, 16.3, 19.5, 22.2, 24.8, 27.0, 29.1]
VERIFY_SHARED = {t: 35 + 15 * UNIQUE[t - 1] / 8 + 0.7 * (t - 1) for t in range(1, 9)}
PLAIN_MS = 48.2
SYNC_MS = 2.0          # host round trip per speculative round


def chat_ids(tok, prompt: str) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                   tokenize=False, reasoning_effort="none")
    return tok.encode(text + "<|message_model|><|content_text|>", add_special_tokens=False)


def taps_for(model: FastModel, seq: list[int], chunk: int = 512) -> mx.array:
    cache = model.new_cache()
    parts = []
    for start in range(0, len(seq), chunk):
        ids = mx.array(seq[start:start + chunk], dtype=mx.int32)[None]
        _, taps = model.forward(ids, cache, start, taps=True)
        mx.eval(taps, [a for c in cache for a in c.arrays()])
        parts.append(taps)
    return mx.concatenate(parts, axis=0)


def measure(model: FastModel, draft: DraftModel, prompt_ids: list[int], tokens: int) -> dict:
    cont = []
    for t in model.generate(prompt_ids, tokens):
        cont.append(t)
        if t in STOP:
            break
    seq = prompt_ids + cont
    taps = taps_for(model, seq[:-1])
    p = len(prompt_ids)
    state = draft.new_state()
    draft.extend_context(state, taps[:p], 0)
    accepted, times = [], []
    for n in range(p, len(seq) - 1):
        t0 = time.perf_counter()
        drafts = draft.propose(state, seq[n], n)
        mx.eval(drafts)
        times.append(time.perf_counter() - t0)
        target = seq[n + 1:n + 8]
        a = 0
        for d, want in zip(drafts.tolist(), target):
            if d != want:
                break
            a += 1
        if len(target) == 7 or a < len(target):          # skip tails where the outcome is cut off
            accepted.append(a)
        draft.extend_context(state, taps[n:n + 1], n)
    return {"prompt_tokens": p, "continuation": len(cont), "accepted": accepted,
            "draft_ms": 1e3 * statistics.median(times[1:] if len(times) > 1 else times)}


def summarize(accepted: list[int]) -> dict:
    n = len(accepted)
    mean_at = {k: sum(min(a, k) for a in accepted) / n for k in range(1, 8)}
    cond = []
    for i in range(1, 8):
        reach = sum(a >= i - 1 for a in accepted)
        cond.append(sum(a >= i for a in accepted) / reach if reach else 0.0)
    return {"positions": n, "mean_accepted": mean_at, "conditional": cond, "ratio_depth7": mean_at[7] / 7}


def project(mean_at: dict, draft_ms: float, verify: dict) -> tuple[int, float]:
    best = (0, 1000.0 / PLAIN_MS)
    for k in range(1, 8):
        tps = 1000.0 * (1 + mean_at[k]) / (draft_ms + verify[k + 1] + SYNC_MS)
        if tps > best[1]:
            best = (k, tps)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--sets", default="chat,golden")
    ap.add_argument("--out", default=str(ROOT / "reports/draft_acceptance_m1.json"))
    ap.add_argument("--head", default="exact", help="exact, or q4 / q8: the drafter's approximate candidate head")
    ap.add_argument("--candidates", type=int, default=64)
    ap.add_argument("--markov", default="exact", help="exact, or q4 / q8: quantized copy of the markov correction")
    ap.add_argument("--layers", default="exact", help="exact, or q4 / q8: quantized drafter layer weights")
    args = ap.parse_args()
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    model = FastModel.from_ollama()
    draft = DraftModel.from_store(model)
    if args.head != "exact":
        draft.enable_candidate_head(bits=int(args.head[1:]), candidates=args.candidates)
    if args.markov != "exact":
        draft.enable_quantized_markov(bits=int(args.markov[1:]))
    if args.layers != "exact":
        draft.enable_quantized_layers(bits=int(args.layers[1:]))
    cases = []
    if "chat" in args.sets:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ROOT / "models/inkling-2-mini-mlx"))
        cases += [(f"chat/{k}", chat_ids(tok, v)) for k, v in CHAT.items()]
    if "golden" in args.sets:
        for path in sorted(glob.glob(str(ROOT / "golden/ollama-0.40.17/*.json"))):
            g = json.loads(Path(path).read_text())
            if len(g["prompt_ids"]) <= 2048:
                cases.append((f"golden/{g['name']}", g["prompt_ids"]))
    report = {"tokens": args.tokens, "head": args.head, "candidates": args.candidates, "cases": {}}
    print(f"{'case':16s} {'pos':>4s} {'a@1':>5s} {'a@3':>5s} {'a@7':>5s}  conditional acceptance by position 1..7"
          f"      draft ms  best k: now / shared")
    for name, ids in cases:
        r = measure(model, draft, ids, args.tokens)
        s = summarize(r["accepted"])
        k_now, tps_now = project(s["mean_accepted"], r["draft_ms"], VERIFY_NOW)
        k_sh, tps_sh = project(s["mean_accepted"], 10.0, VERIFY_SHARED)
        report["cases"][name] = {**r, **s, "projection": {"now": [k_now, tps_now], "shared_10ms": [k_sh, tps_sh]}}
        m = s["mean_accepted"]
        print(f"{name:16s} {s['positions']:4d} {m[1]:5.2f} {m[3]:5.2f} {m[7]:5.2f}  "
              + " ".join(f"{c:.2f}" for c in s["conditional"])
              + f"   {r['draft_ms']:6.1f}   k={k_now} {tps_now:5.1f} / k={k_sh} {tps_sh:5.1f} tok/s", flush=True)
    allacc = [a for c in report["cases"].values() for a in c["accepted"]]
    s = summarize(allacc)
    report["all"] = s
    print("all positions: mean accepted at depth 1..7:", " ".join(f"{s['mean_accepted'][k]:.2f}" for k in range(1, 8)),
          f"| conditional: {' '.join(f'{c:.2f}' for c in s['conditional'])} | ratio@7 {s['ratio_depth7']:.2f}")
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("->", args.out)


if __name__ == "__main__":
    main()
