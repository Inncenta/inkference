"""Generate text with the reference model.
    .venv/bin/python -m inkference_ref.generate --prompt "def fibonacci(n):" --max-tokens 64
Raw prompt (no chat template), greedy unless --temperature > 0. Prints one stats line at the end.
"""
from __future__ import annotations

import argparse
import sys
import time

import mlx.core as mx

from .model import InklingModel
from .store import OllamaStore
from .tokenizer import EOS_ID, InklingTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-act-quant", action="store_true")
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()

    mx.random.seed(a.seed)
    store = OllamaStore()
    tok = InklingTokenizer(store)
    model = InklingModel.from_ollama(store, act_quant=not a.no_act_quant)
    ids = tok.encode(a.prompt)
    cache = model.new_cache()

    t0 = time.perf_counter()
    logits = model.prefill(ids, cache, a.chunk)
    mx.eval(logits)
    prefill_s = time.perf_counter() - t0

    def pick(lg: mx.array) -> int:
        if a.temperature <= 0:
            return int(mx.argmax(lg).item())
        return int(mx.random.categorical(lg / a.temperature).item())

    out: list[int] = []
    printed = ""
    t1 = time.perf_counter()
    for step in range(a.max_tokens):
        token = pick(logits)
        out.append(token)
        text = tok.decode(out)
        if not text.endswith("�"):          # don't print half of a multi-byte character
            sys.stdout.write(text[len(printed):])
            sys.stdout.flush()
            printed = text
        if token == EOS_ID or step + 1 == a.max_tokens:
            break
        logits = model.decode_step(token, cache, len(ids) + step)
    decode_s = time.perf_counter() - t1
    steps = max(len(out) - 1, 1)                 # the first token comes from the prefill logits
    print(f"\n\nprompt_tokens={len(ids)} prefill_tok_s={len(ids) / prefill_s:.1f} "
          f"decode_tok_s={steps / decode_s:.1f} ms_per_token={1000 * decode_s / steps:.1f} "
          f"peak_mem_gb={mx.get_peak_memory() / 1e9:.1f}")


if __name__ == "__main__":
    main()
