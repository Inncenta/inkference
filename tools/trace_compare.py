#!/usr/bin/env python3
"""Where does our engine's forward pass drift from the reference, and is the drift systematic?

For N MMLU prompts (thinking off) with the correct letter appended, the residual stream's last row is recorded
after each of the 48 layer visits, plus the final hidden state and the logits. The reference run is saved; a
fast run (optionally with kernels disabled through INKFERENCE_FAST_DISABLE) is compared with it per visit:
  noise       mean over prompts of |fast - ref| / |ref|                       (rounding differences)
  systematic  |mean over prompts of (fast - ref)| / (rms |fast - ref| / sqrt(N))
              about 1 for independent noise; well above 1 when the engines differ in a consistent direction.
The final hidden state's mean difference is also pushed through the unembedding, to see which tokens it
favours (e.g. special tokens versus regular ones).

  .venv/bin/python tools/trace_compare.py --engine ref --save --store REF.npz     # the reference, saved once
  .venv/bin/python tools/trace_compare.py --engine fast --store REF.npz            # compare
  INKFERENCE_FAST_DISABLE=flash_attention .venv/bin/python tools/trace_compare.py --engine fast --store REF.npz
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIRST_SPECIAL = 199998


def collect(engine: str, n: int, skip: int) -> dict:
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
    items = json.loads((ROOT / "data/quality/items.json").read_text())["mmlu"][skip:skip + n]
    h = model.embed.shape[1]
    visits, hiddens, logits, ids_out = [], [], [], []
    t0 = time.time()
    for item in items:
        ids = tok.encode(render(item["messages"], "none")[0]) + [letters[item["gold"]]]
        rows = []

        def trace(i, visit, state):
            rows.append(state.partial.reshape(-1, h)[-1].astype(mx.float32))

        cache = model.new_cache()
        hidden = model.forward(mx.array(ids, dtype=mx.int32)[None], cache, 0, trace=trace)
        last = hidden.reshape(-1, h)[-1:]
        lg = model.logits(last.reshape(1, 1, h)).reshape(-1)
        stacked = mx.stack(rows)
        mx.eval(stacked, last, lg)
        visits.append(np.array(stacked))
        hiddens.append(np.array(last.astype(mx.float32)).reshape(-1))
        logits.append(np.array(lg))
        ids_out.append(item["id"])
    print(f"{engine}: {len(items)} prompts in {time.time() - t0:.0f} s "
          f"(INKFERENCE_FAST_DISABLE={os.environ.get('INKFERENCE_FAST_DISABLE', '')!r})", flush=True)
    data = {"visits": np.stack(visits), "hidden": np.stack(hiddens), "logits": np.stack(logits),
            "ids": np.array(ids_out)}
    # projects a hidden-state difference onto the vocabulary (the same bf16 weights in both engines)
    data["project"] = lambda vec: np.array(model.unembed.astype(mx.float32) @ mx.array(vec.astype(np.float32)))
    return data


def compare(fast: dict, ref: dict, brief: bool = False) -> None:
    n = fast["visits"].shape[0]
    if not brief:
        print(f"{'visit':>5}{'noise':>10}{'systematic':>12}")
    per_visit = []
    for v in range(fast["visits"].shape[1]):
        d = fast["visits"][:, v] - ref["visits"][:, v]
        noise = np.mean(np.linalg.norm(d, axis=1) / np.maximum(np.linalg.norm(ref["visits"][:, v], axis=1), 1e-9))
        rms = math.sqrt(np.mean(np.sum(d * d, axis=1)))
        syst = np.linalg.norm(d.mean(axis=0)) / (rms / math.sqrt(n)) if rms > 0 else 0.0
        per_visit.append((noise, syst))
        if not brief:
            print(f"{v:>5}{noise:>10.5f}{syst:>12.2f}")
    if brief:
        dl = fast["logits"] - ref["logits"]
        end = dl[:, 200010] - dl[:, :FIRST_SPECIAL].mean(axis=1)
        d = fast["hidden"] - ref["hidden"]
        rms = math.sqrt(np.mean(np.sum(d * d, axis=1)))
        syst = np.linalg.norm(d.mean(axis=0)) / (rms / math.sqrt(n)) if rms > 0 else 0.0
        noise = np.mean(np.linalg.norm(d, axis=1) / np.linalg.norm(ref["hidden"], axis=1))
        first = next((v for v, (_, s_) in enumerate(per_visit) if s_ > 1.4), None)
        print(f"  noise@11 {per_visit[11][0]:.4f} noise@47 {per_visit[47][0]:.4f} | systematic@11 {per_visit[11][1]:.2f} "
              f"@12 {per_visit[12][1]:.2f} @24 {per_visit[24][1]:.2f} @42 {per_visit[42][1]:.2f} final {syst:.2f} "
              f"(first visit > 1.4: {first}) | final noise {noise:.4f} | end_message shift {end.mean():+.4f} "
              f"± {1.96 * end.std() / math.sqrt(n):.4f}", flush=True)
        return
    d = fast["hidden"] - ref["hidden"]
    rms = math.sqrt(np.mean(np.sum(d * d, axis=1)))
    syst = np.linalg.norm(d.mean(axis=0)) / (rms / math.sqrt(n))
    print(f"final hidden: noise {np.mean(np.linalg.norm(d, axis=1) / np.linalg.norm(ref['hidden'], axis=1)):.5f}, "
          f"systematic {syst:.2f}")
    # the logit shift the mean difference causes (before the softcap), special tokens versus regular ones
    shift = fast["project"](d.mean(axis=0))
    special, regular = shift[FIRST_SPECIAL:], shift[:FIRST_SPECIAL]
    print(f"mean-difference logit shift: special tokens {special.mean():+.4f} (sd {special.std():.4f}), regular "
          f"{regular.mean():+.4f} (sd {regular.std():.4f}); <|end_message|> {shift[200010]:+.4f}")
    # the same from the logits themselves (after softcap), per prompt, special minus regular
    dl = fast["logits"] - ref["logits"]
    gap = dl[:, FIRST_SPECIAL:].mean(axis=1) - dl[:, :FIRST_SPECIAL].mean(axis=1)
    print(f"per-prompt logit gap (special - regular): mean {gap.mean():+.4f} ± {1.96 * gap.std() / math.sqrt(n):.4f}; "
          f"<|end_message|> minus regular {np.mean(dl[:, 200010] - dl[:, :FIRST_SPECIAL].mean(axis=1)):+.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["fast", "ref"], required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="ref: save the run for later comparisons")
    ap.add_argument("--brief", action="store_true", help="fast: one summary line")
    ap.add_argument("--store", type=Path, required=True, help="the saved reference run (.npz)")
    a = ap.parse_args()
    data = collect(a.engine, a.n, a.skip)
    if a.engine == "ref":
        if a.save:
            np.savez(a.store, **{k: v for k, v in data.items() if k != "project"})
            print(f"saved -> {a.store}")
        return
    ref = dict(np.load(a.store))
    if list(ref["ids"]) != list(data["ids"]):
        raise SystemExit("the saved reference run used other prompts (--n / --skip)")
    compare(data, ref, a.brief)


if __name__ == "__main__":
    main()
