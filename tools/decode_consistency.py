#!/usr/bin/env python3
"""Does a decode step give the same distribution as reading the same token in a prefill?

For MMLU prompts P with the correct letter L appended, the distribution after L is computed three ways:
  (a) one_shot:  prefill(P + [L]), the last row                      (prefill path, no hand-off)
  (b) decode:    prefill(P), then decode_step(L)                     (decode path after the hand-off)
  (c) handoff:   prefill(P), then forward([L] + 8 filler tokens)    (prefill path after the hand-off), row 0
Each engine's three should agree up to rounding. A decode path that is systematically flatter or sharper
shows up as a top-1 probability / entropy difference between (b) and (a) that the reference does not have.

  .venv/bin/python tools/decode_consistency.py --engine fast --n 100
  .venv/bin/python tools/decode_consistency.py --engine ref --n 100
  .venv/bin/python tools/decode_consistency.py --compare fast ref
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/quality/probe"
END_MESSAGE = 200010
FILLER = [198] * 8                         # "\n" x 8: enough rows for the prefill kernels (> 8 rows in all)


def summarize_logits(mx, logits) -> dict:
    lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32))
    p = mx.exp(lp)
    entropy = -mx.sum(p * lp)
    order = mx.argsort(-lp)[:20]
    mx.eval(lp, entropy, order)
    top = [[int(i), float(lp[int(i)].item())] for i in order.tolist()]
    return {"top": top, "entropy": float(entropy.item()), "end": float(lp[END_MESSAGE].item()),
            "full_lp": lp}


def run(engine: str, n: int) -> None:
    import mlx.core as mx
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
    letters = {k: tok.encode(k)[0] for k in "ABCD"}
    items = json.loads((ROOT / "data/quality/items.json").read_text())["mmlu"][:n]
    rows = []
    t0 = time.time()
    for item in items:
        ids = tok.encode(render(item["messages"], "none")[0])
        letter = letters[item["gold"]]
        cache = model.new_cache()
        a = summarize_logits(mx, model.prefill(ids + [letter], cache))
        cache = model.new_cache()
        model.prefill(ids, cache)
        b = summarize_logits(mx, model.decode_step(letter, cache, len(ids)))
        cache = model.new_cache()
        model.prefill(ids, cache)
        hidden = model.forward(mx.array([letter] + FILLER, dtype=mx.int32)[None], cache, len(ids))
        c = summarize_logits(mx, model.logits(hidden[:, :1])[0, 0])
        rec = {"id": item["id"]}
        for name, s in (("one_shot", a), ("decode", b), ("handoff", c)):
            rec[name] = {k: v for k, v in s.items() if k != "full_lp"}
        for name, s in (("decode", b), ("handoff", c)):        # KL(one_shot || name), exact over the vocabulary
            pa = mx.exp(a["full_lp"])
            kl = mx.sum(pa * (a["full_lp"] - s["full_lp"]))
            rec[name]["kl_from_one_shot"] = float(kl.item())
        rows.append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"decode-consistency-{engine}.json").write_text(json.dumps(rows))
    print(f"{engine}: {len(rows)} prompts in {time.time() - t0:.0f} s")
    report(engine, rows)


def ci(xs):
    m = statistics.mean(xs)
    return m, 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def report(engine: str, rows: list[dict]) -> None:
    for name in ("decode", "handoff"):
        d_top = [math.exp(r[name]["top"][0][1]) - math.exp(r["one_shot"]["top"][0][1]) for r in rows]
        d_ent = [r[name]["entropy"] - r["one_shot"]["entropy"] for r in rows]
        d_end = [r[name]["end"] - r["one_shot"]["end"] for r in rows]
        kl = [r[name]["kl_from_one_shot"] for r in rows]
        same = sum(r[name]["top"][0][0] == r["one_shot"]["top"][0][0] for r in rows) / len(rows)
        m1, c1 = ci(d_top)
        m2, c2 = ci(d_ent)
        m3, c3 = ci(d_end)
        print(f"  {engine:<5} {name:<8} vs one_shot: argmax same {same:.3f}; top-1 prob {m1:+.4f} ± {c1:.4f}; "
              f"entropy {m2:+.4f} ± {c2:.4f}; log P(end) {m3:+.4f} ± {c3:.4f}; KL mean {statistics.mean(kl):.5f} "
              f"max {max(kl):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["fast", "ref"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--compare", nargs="*")
    a = ap.parse_args()
    if a.compare:
        for engine in a.compare:
            report(engine, json.loads((OUT / f"decode-consistency-{engine}.json").read_text()))
        return
    run(a.engine, a.n)


if __name__ == "__main__":
    main()
