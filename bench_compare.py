#!/usr/bin/env python3
"""Same-prompt benchmark of engines serving Inkling 2 Mini.

Every engine gets identical chat messages (thinking off) at temperature 0, through its own chat endpoint
(Strata exposes no raw-completion endpoint). Prompt token counts are recorded so you can check that both
engines rendered the same prompt. Prefill and decode speeds come from each server's own timings;
wall-clock time is kept as a cross-check.

  python3 bench_compare.py --engine ollama --label ollama-default
  python3 bench_compare.py --engine strata --label strata-sq20-dspark
  python3 bench_compare.py --table results/*.json        # side-by-side table of saved runs

Only one engine may hold the model at a time on a 36 GB Mac (each needs ~20 GB).
"""
import argparse, glob, json, os, pathlib, statistics, sys, time, urllib.request, uuid

ROOT = pathlib.Path(__file__).resolve().parent
CODE = ROOT / "reference/transformers-inkling2_loop/modeling_inkling2_loop.py"
OLLAMA_LOG = pathlib.Path.home() / ".ollama/logs/server.log"

# Decode prompts: realistic chat requests, so draft acceptance (speculative decoding) is realistic too.
DECODE_PROMPTS = {
    "fib": "Write a Python function that returns the n-th Fibonacci number, with a docstring and a few tests.",
    "lru": "Implement an LRU cache class in Python with get and put methods, and briefly explain the design.",
    "ottoman": "Explain the administrative reforms of the Ottoman Empire in the 19th century.",
    "balat": "İstanbul'daki Balat semtinin tarihini anlat.",
    "train": "A train travels 120 km in 1.5 hours. What is its average speed? Show your reasoning step by step.",
    "json": "Give me a JSON object describing a fictional employee with name, age, skills and address fields.",
}
# Prefill prompts: line-aligned prefixes of a real Python file, sized in characters (~3.3 chars/token for this file).
PREFILL_CHARS = {"p512": 1700, "p2k": 6800, "p8k": 27000}


def post(url: str, payload: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_get(url: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def code_prefix(chars: int) -> str:
    text = CODE.read_text()
    cut = text.rfind("\n", 0, chars)
    return text[: cut + 1]


class Ollama:
    def __init__(self, host: str, model: str, num_ctx: int):
        self.host, self.model, self.num_ctx = host, model, num_ctx

    def _spec_lines(self) -> list[str]:
        if not OLLAMA_LOG.exists():
            return []
        return [l for l in OLLAMA_LOG.read_text(errors="replace").splitlines() if "speculative decode stats" in l]

    def run(self, prompt: str, n_predict: int) -> dict:
        before = len(self._spec_lines())
        t0 = time.time()
        r = post(f"{self.host}/api/chat", {
            "model": self.model, "messages": [{"role": "user", "content": prompt}], "think": False,
            "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_predict": n_predict, "num_ctx": self.num_ctx}})
        wall = time.time() - t0
        msg = r["message"]
        out = {"prompt_tokens": r["prompt_eval_count"], "prefill_s": r["prompt_eval_duration"] / 1e9,
               "cached_tokens": r.get("prompt_eval_cached_count"),
               "gen_tokens": r["eval_count"], "decode_s": r["eval_duration"] / 1e9,
               "load_s": r.get("load_duration", 0) / 1e9, "wall_s": wall, "text": msg.get("content", ""),
               "thinking_chars": len(msg.get("thinking") or "")}
        time.sleep(0.3)
        lines = self._spec_lines()
        if len(lines) > before:   # Ollama logs one line per request: iterations, drafted, accepted
            stats = dict(kv.split("=", 1) for kv in lines[-1].split('stats" ', 1)[1].split() if "=" in kv)
            out["draft_n"], out["draft_accepted"] = int(stats["drafted"]), int(stats["accepted"])
        return out


class Strata:
    """An OpenAI-compatible server with llama.cpp-style timings: Strata, or our own `inkference` server
    (--engine server). temperature > 0 benchmarks sampled decoding."""

    def __init__(self, host: str, temperature: float = 0.0):
        self.host = host
        self.temperature = temperature
        self.model = post_get(f"{host}/v1/models")["data"][0]["id"]

    def run(self, prompt: str, n_predict: int) -> dict:
        t0 = time.time()
        r = post(f"{self.host}/v1/chat/completions", {
            "model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n_predict,
            "temperature": self.temperature, "seed": 0, "stream": False})
        wall = time.time() - t0
        t = r["timings"]
        return {"prompt_tokens": t["prompt_n"], "prefill_s": t["prompt_ms"] / 1e3,
                "gen_tokens": t["predicted_n"], "decode_s": t["predicted_ms"] / 1e3, "wall_s": wall,
                "cached_tokens": t.get("cache_n"), "draft_n": t.get("draft_n"),
                "draft_accepted": t.get("draft_n_accepted"),
                "text": r["choices"][0]["message"].get("content") or ""}


class MLX:
    """In-process mlx-lm (PR #2086 Inkling port). Run with .venv-mlxlm/bin/python.

    The prompt is rendered exactly like Strata's: the official chat template with reasoning_effort="none",
    plus `<|message_model|><|content_text|>` so the answer starts as visible text (no thinking span).
    No speculative decoding: the port does not include the drafter."""

    def __init__(self, path: str, kernels: bool):
        import mlx_lm
        import mlx_lm.models.inkling2.layers as layers
        from mlx_lm.sample_utils import make_sampler
        if not kernels:                      # the port's custom Metal kernels off: plain MLX ops only
            layers._use_kernels = lambda: False
        self.model, self.tok = mlx_lm.load(path)
        self.stream_generate = mlx_lm.stream_generate
        self.sampler = make_sampler(temp=0.0)

    def run(self, prompt: str, n_predict: int) -> dict:
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                            tokenize=False, reasoning_effort="none")
        ids = self.tok.encode(text + "<|message_model|><|content_text|>", add_special_tokens=False)
        t0, last, out = time.time(), None, []
        for r in self.stream_generate(self.model, self.tok, ids, max_tokens=n_predict, sampler=self.sampler):
            out.append(r.text)
            last = r
        return {"prompt_tokens": last.prompt_tokens, "prefill_s": last.prompt_tokens / last.prompt_tps,
                "gen_tokens": last.generation_tokens, "decode_s": last.generation_tokens / last.generation_tps,
                "wall_s": time.time() - t0, "peak_gb": last.peak_memory, "text": "".join(out)}


class Fast:
    """In-process inkference_fast (our engine). Prompts are rendered exactly like Strata's (see MLX). Greedy
    decoding, plain or (--spec) speculative with the built-in drafter; both give the same tokens. Run with
    .venv-mlxlm/bin/python (it has transformers for the chat template and the same MLX version)."""

    STOP = {200006, 200010}                  # <|content_model_end_sampling|>, <|end_message|>

    def __init__(self, tokenizer_path: str, spec: bool = False):
        from transformers import AutoTokenizer
        from inkference_fast.model import FastModel
        import mlx.core as mx
        self.mx = mx
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path)
        self.model = FastModel.from_ollama()
        self.spec = None
        if spec:                                  # speculative decoding with the built-in drafter (lossless)
            from inkference_fast.draft import DraftModel
            from inkference_fast.speculative import SpeculativeDecoder
            self.spec = SpeculativeDecoder(self.model, DraftModel.from_store(self.model))
            self.spec.warmup()

    def run(self, prompt: str, n_predict: int) -> dict:
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                            tokenize=False, reasoning_effort="none")
        ids = self.tok.encode(text + "<|message_model|><|content_text|>", add_special_tokens=False)
        t0 = time.perf_counter()
        if self.spec is not None:
            session = self.spec.start(ids)
            tokens = lambda: self.spec.generate_from(session, n_predict)
        else:
            cache = self.model.new_cache()
            hidden = self.model.prefill_hidden(ids, cache)
            self.mx.eval(hidden)
            tokens = lambda: self.model.generate_from(cache, hidden, len(ids), n_predict)
        t1 = time.perf_counter()
        out, last = [], t1
        for token in tokens():
            last = time.perf_counter()
            out.append(token)
            if token in self.STOP:
                break
        res = {"prompt_tokens": len(ids), "prefill_s": t1 - t0, "gen_tokens": len(out), "decode_s": last - t1,
               "wall_s": last - t0, "text": self.tok.decode(out)}
        if self.spec is not None:
            st = self.spec.stats
            res.update(draft_n=st.drafted, draft_accepted=st.accepted, rounds=st.rounds, plain_steps=st.plain_steps,
                       depths=st.depths)
        return res


def rate(n: float, s: float) -> float:
    return n / s if s else float("nan")


def bench(engine, label: str, runs: int, gen: int) -> dict:
    engine.run("Hello", 8)                                   # warmup (load + first-touch of weights)
    engine.run(DECODE_PROMPTS["fib"], 64)
    engine.run(code_prefix(PREFILL_CHARS["p2k"]), 4)
    res = {"label": label, "prefill": {}, "decode": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    for name, chars in PREFILL_CHARS.items():
        rows = []
        for _ in range(runs):                                # unique first line defeats prefix caching
            rows.append(engine.run(f"[ref {uuid.uuid4().hex[:12]}]\n" + code_prefix(chars)
                                   + "\n\nSummarize what this code does.", 16))
        res["prefill"][name] = {"prompt_tokens": rows[0]["prompt_tokens"],
                                "prefill_tps": statistics.median(rate(r["prompt_tokens"], r["prefill_s"]) for r in rows),
                                "ttft_s": statistics.median(r["prefill_s"] for r in rows), "runs": rows}
        print(f"  prefill {name}: {rows[0]['prompt_tokens']} tok  "
              f"{res['prefill'][name]['prefill_tps']:.1f} tok/s  ttft {res['prefill'][name]['ttft_s']:.2f}s", flush=True)
    for name, prompt in DECODE_PROMPTS.items():
        rows = [engine.run(prompt, gen) for _ in range(runs)]
        d = [r.get("draft_n") for r in rows]
        a = [r.get("draft_accepted") for r in rows]
        acc = (sum(a) / sum(d)) if all(x is not None for x in d + a) and sum(d) else None
        res["decode"][name] = {"decode_tps": statistics.median(rate(r["gen_tokens"], r["decode_s"]) for r in rows),
                               "gen_tokens": rows[0]["gen_tokens"], "acceptance": acc, "runs": rows}
        print(f"  decode {name:<8}: {res['decode'][name]['decode_tps']:5.1f} tok/s  ({rows[0]['gen_tokens']} tok"
              + (f", draft acceptance {acc:.2f}" if acc is not None else "") + ")", flush=True)
    res["decode_mean_tps"] = statistics.mean(v["decode_tps"] for v in res["decode"].values())
    return res


def table(paths: list[str]) -> None:
    rs = [json.load(open(p)) for p in paths]
    w = max(len(r["label"]) for r in rs) + 2
    print("prefill tok/s (TTFT s)".ljust(24) + "".join(r["label"].rjust(w + 6) for r in rs))
    for k in PREFILL_CHARS:
        cells = "".join(f"{r['prefill'][k]['prefill_tps']:>{w - 2}.0f} ({r['prefill'][k]['ttft_s']:5.1f})" for r in rs)
        print(f"  {k} ({rs[0]['prefill'][k]['prompt_tokens']} tok)".ljust(24) + cells)
    print("decode tok/s [acceptance]".ljust(24) + "".join(r["label"].rjust(w + 6) for r in rs))
    for k in DECODE_PROMPTS:
        cells = ""
        for r in rs:
            v = r["decode"][k]
            acc = f"[{v['acceptance']:.2f}]" if v.get("acceptance") is not None else "[ -- ]"
            cells += f"{v['decode_tps']:>{w - 1}.1f} {acc}"
        print(f"  {k}".ljust(24) + cells)
    print("  mean".ljust(24) + "".join(f"{r['decode_mean_tps']:>{w - 1}.1f}       " for r in rs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["ollama", "strata", "server", "mlx", "fast"],
                    help="server: our own `inkference` server over HTTP (at --strata-host)")
    ap.add_argument("--mlx-path", default=str(ROOT / "models/inkling-2-mini-mlx"))
    ap.add_argument("--mlx-no-kernels", action="store_true", help="plain MLX ops only (the port's Metal kernels off)")
    ap.add_argument("--label")
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="inkling-2-mini")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--strata-host", default="http://127.0.0.1:8080", help="Strata's or the inkference server's address")
    ap.add_argument("--temperature", type=float, default=0.0, help="strata/server: sample at this temperature")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--table", nargs="*")
    ap.add_argument("--spec", action="store_true", help="fast engine: speculative decoding with the drafter")
    a = ap.parse_args()
    if a.table:
        return table(a.table)
    if a.engine == "ollama":
        engine = Ollama(a.ollama_host, a.ollama_model, a.num_ctx)
    elif a.engine in ("strata", "server"):
        engine = Strata(a.strata_host, a.temperature)
    elif a.engine == "fast":
        sys.path.insert(0, str(ROOT))
        engine = Fast(a.mlx_path, spec=a.spec)
    else:
        engine = MLX(a.mlx_path, kernels=not a.mlx_no_kernels)
    label = a.label or a.engine
    print(f"== {label}")
    res = bench(engine, label, a.runs, a.gen)
    out = ROOT / "results" / f"{label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"  mean decode {res['decode_mean_tps']:.1f} tok/s  -> {out}")


if __name__ == "__main__":
    main()
