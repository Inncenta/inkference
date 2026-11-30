#!/usr/bin/env python3
"""How likely does an engine find the official GSM8K solutions? A reasoning-quality check far more sensitive than
accuracy: every token of ~200 worked solutions (~20k tokens) is scored, not just the final number.

For each GSM8K item of data/quality/items.json: a system message with a tag unique to the item comes first (so no
two prompts share their first tokens; see bench_quality.salted), then the question as in the benchmark. The
official solution follows as the answer, with its calculator annotations (<<48/2=24>>) removed and "#### N"
written as "Answer: N". One forward pass over prompt + solution gives each solution token's log-probability.

  .venv/bin/python tools/solution_nll.py --engine fast --raw RAW_DIR      # RAW_DIR holds gsm8k_test.jsonl
  .venv/bin/python tools/solution_nll.py --engine ref --raw RAW_DIR
  .venv/bin/python tools/solution_nll.py --compare fast ref
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/quality/probe"


def solution_text(answer: str) -> str:
    body, final = answer.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\n\nAnswer: {final.strip().replace(',', '')}"


def run(engine: str, raw: Path) -> None:
    import mlx.core as mx
    from bench_quality import salted
    from inkference_ref.store import OllamaStore
    from inkference_ref.tokenizer import InklingTokenizer
    from inkference_serve.chat import render
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    if engine == "fast":
        from inkference_fast.model import FastModel
        model = FastModel.from_ollama()
    else:
        from inkference_ref.model import InklingModel
        model = InklingModel.from_ollama()
    tok = InklingTokenizer(OllamaStore())
    gsm = [json.loads(line) for line in (raw / "gsm8k_test.jsonl").open()]
    items = json.loads((ROOT / "data/quality/items.json").read_text())["gsm8k"]
    h = model.embed.shape[1]
    rows = []
    t0 = time.time()
    for item in items:
        prompt = tok.encode(render(salted(item)["messages"], "none")[0])
        target = tok.encode(solution_text(gsm[int(item["id"].split("-")[1])]["answer"]))
        ids = prompt + target
        cache = model.new_cache()
        hidden = model.forward(mx.array(ids, dtype=mx.int32)[None], cache, 0).reshape(-1, h)
        rows_h = hidden[len(prompt) - 1:len(ids) - 1]                       # the rows that predict the solution
        logits = model.logits(rows_h.reshape(1, -1, h)).reshape(len(target), -1).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(target, dtype=mx.int32)
        token_lp = mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        argmax_ok = mx.argmax(lp, axis=-1) == tgt
        mx.eval(token_lp, argmax_ok)
        rows.append({"id": item["id"], "n": len(target), "lp": [round(float(v), 5) for v in token_lp.tolist()],
                     "argmax_ok": int(argmax_ok.astype(mx.int32).sum().item())})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"solution-nll-{engine}.json").write_text(json.dumps(rows))
    n = sum(r["n"] for r in rows)
    print(f"{engine}: {len(rows)} solutions, {n} tokens in {time.time() - t0:.0f} s; mean NLL "
          f"{-sum(sum(r['lp']) for r in rows) / n:.4f} nats/token; argmax = solution token "
          f"{sum(r['argmax_ok'] for r in rows) / n:.4f}")


def compare(a: str, b: str) -> None:
    A = {r["id"]: r for r in json.loads((OUT / f"solution-nll-{a}.json").read_text())}
    B = {r["id"]: r for r in json.loads((OUT / f"solution-nll-{b}.json").read_text())}
    ids = sorted(set(A) & set(B))
    for name, d in ((a, A), (b, B)):
        n = sum(d[i]["n"] for i in ids)
        print(f"{name:<6} mean NLL {-sum(sum(d[i]['lp']) for i in ids) / n:.4f} nats/token, "
              f"argmax = solution token {sum(d[i]['argmax_ok'] for i in ids) / n:.4f}")
    per_item = [(-statistics.mean(A[i]["lp"])) - (-statistics.mean(B[i]["lp"])) for i in ids]
    m = statistics.mean(per_item)
    c = 1.96 * statistics.stdev(per_item) / math.sqrt(len(per_item))
    abs_tok = statistics.mean(abs(x - y) for i in ids for x, y in zip(A[i]["lp"], B[i]["lp"]))
    print(f"{a} - {b}: per-item mean NLL difference {m:+.4f} ± {c:.4f} nats/token (> 0: {a} finds the solutions "
          f"less likely); mean |token logprob difference| {abs_tok:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["fast", "ref"])
    ap.add_argument("--raw", type=Path, help="directory with gsm8k_test.jsonl")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    run(a.engine, a.raw)


if __name__ == "__main__":
    main()
