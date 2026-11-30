"""Prefill profile for inkference_fast: tok/s at several prompt lengths, and a per-component breakdown of
representative layer visits in the first chunk (whole visit, mixing + message gates, attention, experts, convs).

    .venv/bin/python tools/prefill_profile.py --prompts 512,2048 --breakdown

Components are timed in isolation (one evaluation each, median of several), so their sum is a few percent above
the whole visit. Visit counts per kind come from the execution plan.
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
sys.path.insert(0, str(ROOT / "tools"))

import mlx.core as mx  # noqa: E402

from bench import corpus_tokens  # noqa: E402
from inkference_ref.cache import CONV_ATTN_OUT, CONV_FFN_OUT  # noqa: E402
from inkference_ref.residual import ResidualStream  # noqa: E402
from inkference_ref.store import OllamaStore  # noqa: E402


def median_ms(f, n: int = 7, warm: int = 2) -> float:
    for _ in range(warm):
        mx.eval(f())
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(f())
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def prefill_rates(model, ids: list[int], lengths: list[int], runs: int, chunk: int | None) -> dict:
    out = {}
    for n in lengths:
        rates = []
        for _ in range(runs):
            cache = model.new_cache()
            t0 = time.perf_counter()
            mx.eval(model.prefill(ids[:n], cache) if chunk is None else model.prefill(ids[:n], cache, chunk))
            rates.append(n / (time.perf_counter() - t0))
        out[n] = {"best": max(rates), "runs": rates}
        print(f"prefill {n:6d} tokens: best {max(rates):6.1f} tok/s   runs {[round(r, 1) for r in rates]}", flush=True)
    return out


def visit_kinds(model) -> dict[int, str]:
    """First visit of each kind: (global or local) x (messages or not) x (NVFP4 or MXFP8 experts)."""
    cfg, kinds = model.config, {}
    for i, visit in enumerate(model.plan):
        layer = model.layers[visit.layer]
        kind = ("global" if layer.attention.window == 0 else "local") + \
               (", messages" if visit.pass_ > 0 else "") + \
               (", MXFP8" if layer.experts.gate_up.mode == "mxfp8" else "")
        kinds.setdefault(kind, []).append(i)
    return kinds


def breakdown(model, ids: list[int], rows: int) -> dict:
    import inkference_fast.layer as fast_layer
    from inkference_fast.kernels.conv import short_conv, short_conv_residual
    from inkference_fast.kernels.glue import message_gate, mix_norm

    kinds = visit_kinds(model)
    want = {visits[len(visits) // 2]: kind for kind, visits in kinds.items()}   # a mid-stack visit of each kind
    captured, original, count = {}, fast_layer.FastDecoderLayer.__call__, [0]

    def recording(self, state, messages, cache, boundary, cfg, offset):
        i = count[0]
        count[0] += 1
        if i in want:
            captured[i] = (self, state, messages, cache, boundary, cfg, offset)
        return original(self, state, messages, cache, boundary, cfg, offset)

    fast_layer.FastDecoderLayer.__call__ = recording
    try:
        cache = model.new_cache()
        mx.eval(model.forward(mx.array(ids[:rows], dtype=mx.int32)[None], cache, 0))
    finally:
        fast_layer.FastDecoderLayer.__call__ = original

    result, total = {}, {}
    for i, kind in want.items():
        self, state, messages, cache, boundary, cfg, offset = captured[i]
        layer, eps = self.layer, cfg.norm_eps
        sources = state.blocks + [state.partial]
        n = len(kinds[kind])

        def whole():
            cache.length = offset
            return original(self, state, messages, cache, boundary, cfg, offset).partial

        if self.attn_query is None or not state.blocks:           # the reference path (no fused glue)
            ms = median_ms(whole)
            result[kind] = {"visits": n, "whole visit": round(ms, 3)}
            total["whole visit"] = total.get("whole visit", 0.0) + ms * n
            print(f"\n{kind} (visit {i}, {n} visits per chunk): whole visit {ms:.2f} ms (reference glue path)")
            continue

        def attn_in():
            if messages is None:
                return mix_norm(sources, self.attn_query, self.attn_norms, eps, out_mixed=False)[1]
            mixed, _ = mix_norm(sources, self.attn_query, None, eps, out_mixed=True)
            return message_gate(mixed, messages, self.down[0:3], self.gain[0:3], self.forget[0:3], self.attn_norms3,
                                eps, msg_offset=0)

        qkv = attn_in()
        mx.eval(qkv)
        xq = xk = xv = qkv[:, 0][None]
        if qkv.shape[1] == 3:
            xq, xk, xv = (qkv[:, j][None] for j in range(3))

        def attention():
            cache.length = offset
            return layer.attention(xq, xk, xv, cache, offset, qkv=qkv)

        attn = attention()
        mx.eval(attn)
        if boundary:
            conv1 = lambda: short_conv(layer.attention_output, attn, None, cache.conv_tails[CONV_ATTN_OUT])[0]
            sub = ResidualStream(state.blocks + [state.partial], conv1())
        else:
            conv1 = lambda: short_conv_residual(layer.attention_output, attn, cache.conv_tails[CONV_ATTN_OUT],
                                                state.partial, mx.float32)[2]
            sub = ResidualStream(list(state.blocks), conv1())
        mx.eval(sub.partial)
        ffn_sources = sub.blocks + [sub.partial]

        def ffn_in():
            if messages is None:
                return mix_norm(ffn_sources, self.ffn_query, self.ffn_norm, eps, out_mixed=False)[1]
            mixed, _ = mix_norm(ffn_sources, self.ffn_query, None, eps, out_mixed=True)
            return message_gate(mixed, messages, self.down[3:4], self.gain[3:4], self.forget[3:4], self.ffn_norm32,
                                eps, msg_offset=3)

        normed = ffn_in()
        mx.eval(normed)
        x = normed.reshape(1, rows, -1)
        ffn = layer.experts(x)
        mx.eval(ffn)
        parts = {
            "whole visit": median_ms(whole),
            "mixing + message gates": median_ms(attn_in) + median_ms(ffn_in),
            "attention": median_ms(attention),
            "experts": median_ms(lambda: layer.experts(x)),
            "convs + residual": median_ms(conv1) + median_ms(
                lambda: short_conv_residual(layer.ffn_output, ffn, cache.conv_tails[CONV_FFN_OUT], sub.partial,
                                            state.partial.dtype)[2]),
        }
        result[kind] = {"visits": n, **{k: round(v, 3) for k, v in parts.items()}}
        print(f"\n{kind} (visit {i}, {n} visits per chunk)")
        for name, ms in parts.items():
            print(f"  {name:24s} {ms:7.2f} ms")
            total[name] = total.get(name, 0.0) + ms * n
    print(f"\nper {rows}-token chunk (visit times x visit counts):")
    whole_ms = total.pop("whole visit")
    for name, ms in total.items():
        print(f"  {name:24s} {ms:7.1f} ms  ({100 * ms / whole_ms:4.1f}%)")
    print(f"  {'sum of whole visits':24s} {whole_ms:7.1f} ms  -> {rows / whole_ms * 1e3:.0f} tok/s without head/embedding")
    result["per_chunk_ms"] = {"whole visits": round(whole_ms, 1), **{k: round(v, 1) for k, v in total.items()}}
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="512,2048")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=None, help="prefill chunk (default: the model's)")
    ap.add_argument("--breakdown", action="store_true", help="per-component times of one chunk")
    ap.add_argument("--rows", type=int, default=512, help="chunk rows for the breakdown")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from inkference_fast.model import FastModel
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    store = OllamaStore()
    model = FastModel.from_ollama(store)
    lengths = [int(p) for p in a.prompts.split(",") if p]
    ids = corpus_tokens(store, max(lengths + [a.rows]))
    result = {"prefill": prefill_rates(model, ids, lengths, a.runs, a.chunk)}
    if a.breakdown:
        result["breakdown"] = breakdown(model, ids, a.rows)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
