#!/usr/bin/env python3
"""Capture golden greedy continuations and top-5 logprobs from Ollama (step-1 spec, section 5).

Needs Ollama running. Loads inkling-2-mini into Ollama (~22 GB) and unloads it at the end.
    .venv/bin/python tools/capture_golden.py --out golden/ollama-0.40.17
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inkference_ref.store import OllamaStore  # noqa: E402
from inkference_ref.tokenizer import InklingTokenizer  # noqa: E402

LONG_SOURCE = ROOT / "reference/transformers-inkling2_loop/modeling_inkling2_loop.py"
PROMPTS: list[tuple[str, str, int]] = [
    ("capital", "The capital of France is", 48),
    ("fib", "def fibonacci(n):", 48),
    ("ottoman", "The history of the Ottoman Empire's administrative reforms in the 19th century", 48),
    ("balat", "İstanbul'un en eski semtlerinden biri olan Balat,", 48),
    ("train", "Question: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nAnswer:", 48),
    ("json", '{"name": "Alice", "age": 30, "skills": [', 48),
    ("lru", 'class LRUCache:\n    """A least-recently-used cache with a fixed capacity."""\n\n    def __init__(self, capacity: int):', 48),
    ("french", 'Translate to French: "The weather is nice today."\nFrench:', 48),
    ("long_1500", "@long:1500", 32),
    ("long_9000", "@long:9000", 32),
]


def post(host: str, path: str, payload: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(host + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def long_prefix(tok: InklingTokenizer, max_tokens: int) -> str:
    """Longest line-aligned prefix of LONG_SOURCE with at most max_tokens tokens."""
    lines = LONG_SOURCE.read_text().splitlines(keepends=True)
    lo, hi, best = 1, len(lines), ""
    while lo <= hi:
        mid = (lo + hi) // 2
        text = "".join(lines[:mid])
        if len(tok.encode(text)) <= max_tokens:
            best, lo = text, mid + 1
        else:
            hi = mid - 1
    if not best:
        raise ValueError(f"no prefix of {LONG_SOURCE} fits in {max_tokens} tokens")
    return best


def request(model: str, prompt: str, n: int) -> dict:
    return {"model": model, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
            "top_logprobs": 5, "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 0, "num_predict": n, "num_ctx": 16384}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "golden/ollama-0.40.17"))
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="inkling-2-mini")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = OllamaStore(a.model)
    tok = InklingTokenizer(store)
    version = json.loads(urllib.request.urlopen(a.host + "/api/version", timeout=10).read())["version"]

    try:
        for name, text, n in PROMPTS:
            prompt = long_prefix(tok, int(text.split(":")[1])) if text.startswith("@long:") else text
            prompt_ids = tok.encode(prompt)
            req = request(a.model, prompt, n)
            t0 = time.time()
            first = post(a.host, "/api/generate", req)
            second = post(a.host, "/api/generate", req)
            seconds = time.time() - t0

            def tokens_of(r: dict) -> list[dict]:
                rows = []
                for e in r["logprobs"]:
                    rows.append({
                        "id": tok.id_for(bytes(e["bytes"]), e["token"]),
                        "text": e["token"],
                        "logprob": e["logprob"],
                        "top": [[tok.id_for(bytes(t["bytes"]), t["token"]), t["logprob"]] for t in e["top_logprobs"]],
                    })
                return rows

            tokens = tokens_of(first)
            again = tokens_of(second)
            deterministic = [t["id"] for t in tokens] == [t["id"] for t in again]
            logprob_noise = max((abs(x["logprob"] - y["logprob"]) for x, y in zip(tokens, again)), default=0.0)
            evaluated = first["prompt_eval_count"] + first.get("prompt_eval_cached_count", 0)
            decoded = tok.decode([t["id"] for t in tokens])
            record = {
                "name": name, "ollama_version": version, "manifest_digest": store.manifest_digest,
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "request": {k: v for k, v in req.items() if k != "prompt"},
                "prompt": prompt, "prompt_ids": prompt_ids,
                "prompt_eval_count": first["prompt_eval_count"],
                "prompt_eval_cached_count": first.get("prompt_eval_cached_count", 0),
                "prompt_ids_match_ollama": len(prompt_ids) == evaluated,
                "response": first["response"], "decode_matches_response": decoded == first["response"],
                "done_reason": first.get("done_reason"),
                "deterministic": deterministic, "rerun_max_abs_logprob_diff": logprob_noise,
                "tokens": tokens,
            }
            (out / f"{name}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
            print(f"{name:<10} prompt={len(prompt_ids):>5} tok (ollama {evaluated}) gen={len(tokens):>3} "
                  f"deterministic={deterministic} rerun_dlogprob={logprob_noise:.4f} "
                  f"decode_ok={decoded == first['response']} {seconds:5.1f}s | {first['response'][:50]!r}", flush=True)
    finally:
        post(a.host, "/api/generate", {"model": a.model, "keep_alive": 0})
        for _ in range(60):
            loaded = json.loads(urllib.request.urlopen(a.host + "/api/ps", timeout=10).read()).get("models", [])
            if not any(m.get("name", "").split(":")[0] == a.model for m in loaded):
                print("Ollama unloaded the model.")
                break
            time.sleep(1)
        else:
            raise RuntimeError("Ollama did not unload the model within 60 s")


if __name__ == "__main__":
    main()
