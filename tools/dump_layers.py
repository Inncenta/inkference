#!/usr/bin/env python3
"""Per-visit statistics of the residual stream (partial): mean, std, absmax, finite. For localizing bugs.
    .venv/bin/python tools/dump_layers.py --prompt "The capital of France is" --out reports/dump.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from inkference_ref.model import InklingModel  # noqa: E402
from inkference_ref.store import OllamaStore  # noqa: E402
from inkference_ref.tokenizer import InklingTokenizer  # noqa: E402


def visit_stats(model: InklingModel, ids: list[int]) -> list[dict]:
    rows = []

    def trace(i, visit, state):
        p = state.partial.astype(mx.float32)
        mx.eval(p)
        rows.append({"visit": i, "layer": visit.layer, "pass": visit.pass_, "blocks": len(state.blocks),
                     "mean": mx.mean(p).item(), "std": mx.std(p).item(), "absmax": mx.max(mx.abs(p)).item(),
                     "finite": bool(mx.all(mx.isfinite(p)).item())})

    model.forward(mx.array(ids, dtype=mx.int32)[None], model.new_cache(), 0, trace=trace)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports/dump.npz"))
    ap.add_argument("--no-act-quant", action="store_true")
    a = ap.parse_args()
    store = OllamaStore()
    ids = InklingTokenizer(store).encode(a.prompt)
    rows = visit_stats(InklingModel.from_ollama(store, act_quant=not a.no_act_quant), ids)
    print(f"{'visit':>5} {'layer':>5} {'pass':>4} {'blocks':>6} {'mean':>10} {'std':>10} {'absmax':>10} finite")
    for r in rows:
        print(f"{r['visit']:>5} {r['layer']:>5} {r['pass']:>4} {r['blocks']:>6} {r['mean']:>10.4f} "
              f"{r['std']:>10.4f} {r['absmax']:>10.3f} {r['finite']}")
    np.savez(a.out, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
