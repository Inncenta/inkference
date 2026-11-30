#!/usr/bin/env python3
"""Baseline benchmark of an Ollama model using server-side timings.

Measures:
  - cold load time
  - prefill (prompt eval) throughput at several prompt lengths
  - decode (generation) throughput at a fixed output length
  - time to first token (load + prefill) for each prompt length

Each prompt starts with a unique nonce, so Ollama's prompt cache can't reuse earlier runs.
"""
import argparse, json, statistics, subprocess, sys, time, urllib.request, uuid

HOST = "http://127.0.0.1:11434"

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer profiles kernels, "
    "measures memory bandwidth, and inspects attention caches on unified memory. "
)


def api(path, payload):
    req = urllib.request.Request(HOST + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def generate(model, prompt, num_predict, num_ctx, keep_alive="30m"):
    return api("/api/generate", {
        "model": model, "prompt": prompt, "stream": False, "raw": True,
        "keep_alive": keep_alive,
        "options": {"num_predict": num_predict, "num_ctx": num_ctx,
                    "temperature": 0, "seed": 42},
    })


def make_prompt(target_tokens, tokens_per_filler):
    reps = max(1, round(target_tokens / tokens_per_filler))
    return f"[{uuid.uuid4().hex}] " + FILLER * reps + "\nSummarize the text above:"


def unload(model):
    try:
        api("/api/generate", {"model": model, "keep_alive": 0})
    except Exception:
        pass
    time.sleep(2)


def tps(n, ns):
    return n / (ns / 1e9) if ns else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--prompt-lens", default="128,512,2048,8192")
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="bench_results.json")
    a = ap.parse_args()
    lens = [int(x) for x in a.prompt_lens.split(",")]

    # Cold load
    unload(a.model)
    t0 = time.time()
    r = generate(a.model, "Hi", 1, a.num_ctx)
    cold = {"wall_s": time.time() - t0, "load_s": r["load_duration"] / 1e9}
    print(f"cold load: {cold['load_s']:.2f}s (wall {cold['wall_s']:.2f}s)")

    # Calibrate tokens per filler block
    r = generate(a.model, f"[{uuid.uuid4().hex}] " + FILLER * 20, 1, a.num_ctx)
    base = generate(a.model, f"[{uuid.uuid4().hex}] ", 1, a.num_ctx)["prompt_eval_count"]
    tpf = (r["prompt_eval_count"] - base) / 20
    print(f"calibration: {tpf:.1f} tokens per filler block")

    # Warmup
    generate(a.model, make_prompt(256, tpf), 32, a.num_ctx)

    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    print(ps)

    results = []
    for L in lens:
        rows = []
        for i in range(a.runs):
            r = generate(a.model, make_prompt(L, tpf), a.gen_tokens, a.num_ctx)
            row = {
                "prompt_tokens": r["prompt_eval_count"],
                "prefill_s": r["prompt_eval_duration"] / 1e9,
                "prefill_tps": tps(r["prompt_eval_count"], r["prompt_eval_duration"]),
                "gen_tokens": r["eval_count"],
                "decode_s": r["eval_duration"] / 1e9,
                "decode_tps": tps(r["eval_count"], r["eval_duration"]),
                "ttft_s": (r["load_duration"] + r["prompt_eval_duration"]) / 1e9,
                "total_s": r["total_duration"] / 1e9,
            }
            rows.append(row)
            print(f"  ctx~{L:>5} run {i+1}: prompt={row['prompt_tokens']:>5} "
                  f"prefill={row['prefill_tps']:8.1f} tok/s  "
                  f"decode={row['decode_tps']:6.1f} tok/s ({row['gen_tokens']} tok)  "
                  f"ttft={row['ttft_s']:.2f}s", flush=True)
        med = lambda k: statistics.median(x[k] for x in rows)
        results.append({"target_len": L, "runs": rows,
                        "median": {k: med(k) for k in rows[0]}})

    print("\n=== SUMMARY (median of %d runs) ===" % a.runs)
    print(f"{'prompt tok':>10} | {'prefill tok/s':>13} | {'decode tok/s':>12} | {'TTFT s':>7}")
    print("-" * 52)
    for res in results:
        m = res["median"]
        print(f"{m['prompt_tokens']:>10.0f} | {m['prefill_tps']:>13.1f} | "
              f"{m['decode_tps']:>12.1f} | {m['ttft_s']:>7.2f}")
    print(f"cold load: {cold['load_s']:.2f}s")

    ver = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    with open(a.out, "w") as f:
        json.dump({"model": a.model, "ollama": ver, "num_ctx": a.num_ctx,
                   "gen_tokens": a.gen_tokens, "cold": cold, "ollama_ps": ps,
                   "results": results}, f, indent=2)
    print(f"saved {a.out}")


if __name__ == "__main__":
    sys.exit(main())
