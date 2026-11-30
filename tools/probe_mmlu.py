#!/usr/bin/env python3
"""Probability-level MMLU check: does an engine give the right answer the same probability as the others?

For each MMLU question in data/quality/items.json (prompt rendered by inkference_serve.chat, thinking off, the
same tokens for every engine):
  position 1: the log-probabilities of the letters A-D, and the top 20, for the first answer token;
  position 2: with the correct letter forced as the first token, the log-probability that the reply ends there
              (<|end_message|>) rather than going on.
Accuracy only sees which letter wins. These probabilities move with every small numeric difference, so paired
over 570 questions they detect much smaller losses than accuracy can.

  .venv/bin/python tools/probe_mmlu.py --engine ollama --label ollama-0.40.17   # Ollama holds the model
  .venv/bin/python tools/probe_mmlu.py --engine fast --label inkference-fast        # loads our engine (~22 GB)
  .venv/bin/python tools/probe_mmlu.py --engine ref --label inkference-ref          # the plain reference (slow)
  .venv/bin/python tools/probe_mmlu.py --compare inkference-fast ollama-0.40.17 inkference-ref
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ITEMS = ROOT / "data/quality/items.json"
OUT = ROOT / "results/quality/probe"
END_MESSAGE = 200010
TOP = 20
# --task gsm8k: the first answer token only. "Answer" starts a reply that skips the working ("Answer: N").
FIRST_WORDS = {"Answer": 3256, "We": 1003, "The": 371, "Let": 2918}


def letters_and_tokenizer():
    from inkference_ref.store import OllamaStore
    from inkference_ref.tokenizer import InklingTokenizer
    tok = InklingTokenizer(OllamaStore())
    ids = {}
    for letter in "ABCD":
        enc = tok.encode(letter)
        assert len(enc) == 1, (letter, enc)
        ids[letter] = enc[0]
    return tok, ids


SALT = False


def prompt_text(item: dict) -> str:
    """--salt prefixes the question with a tag unique to the item (the same for every engine), so prompts no
    longer share their first tokens: rounding effects of a shared template then stop being common to all items."""
    from inkference_serve.chat import render
    messages = item["messages"]
    if SALT:
        import hashlib
        tag = hashlib.sha256(item["id"].encode()).hexdigest()[:12]
        if SALT == "first":       # a system message of its own, before the effort line: nothing is shared
            messages = [{"role": "system", "content": f"[ref {tag}]"}] + messages
        else:
            messages = [{**messages[0], "content": f"[ref {tag}]\n" + messages[0]["content"]}] + messages[1:]
    text, thinking = render(messages, "none")
    assert not thinking
    return text


# ------------------------------------------------------------------------------------------------- engines
def probe_ollama(items, tok, letter_ids, host: str, model: str, num_ctx: int, task: str) -> list[dict]:
    def ask(prompt: str) -> list[list]:
        body = {"model": model, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
                "top_logprobs": TOP, "keep_alive": "60m",
                "options": {"temperature": 0, "seed": 0, "num_predict": 1, "num_ctx": num_ctx}}
        req = urllib.request.Request(f"{host}/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            entry = json.loads(r.read())["logprobs"][0]
        return [[tok.id_for(bytes(t["bytes"]), t["token"]), t["logprob"]] for t in entry["top_logprobs"]]

    rows = []
    for n, item in enumerate(items, 1):
        text = prompt_text(item)
        first = ask(text)
        if task == "mmlu":
            second = ask(text + item["gold"])             # the correct letter forced as the first answer token
            rows.append(record(item, first, second, letter_ids, exact=None))
        else:
            rows.append(record_first(item, first, exact=None))
        if n % 50 == 0:
            print(f"  {n}/{len(items)}", flush=True)
    return rows


def probe_mlx(items, tok, letter_ids, engine: str, task: str) -> list[dict]:
    import mlx.core as mx
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    if engine == "fast":
        from inkference_fast.model import FastModel
        model = FastModel.from_ollama()
    else:
        from inkference_ref.model import InklingModel
        model = InklingModel.from_ollama()

    def top_and(logits: mx.array, extra: list[int]) -> tuple[list[list], dict]:
        lp = logits - mx.logsumexp(logits)
        order = mx.argsort(-lp)[:TOP]
        mx.eval(lp, order)
        top = [[int(i), float(lp[int(i)].item())] for i in order.tolist()]
        return top, {i: float(lp[i].item()) for i in extra}

    rows = []
    t0 = time.time()
    for n, item in enumerate(items, 1):
        ids = tok.encode(prompt_text(item))
        cache = model.new_cache()
        if task == "mmlu":
            first, exact1 = top_and(model.prefill(ids, cache), list(letter_ids.values()))
            second, exact2 = top_and(model.decode_step(letter_ids[item["gold"]], cache, len(ids)), [END_MESSAGE])
            rows.append(record(item, first, second, letter_ids, exact={**exact1, **exact2}, prompt_tokens=len(ids)))
        else:
            first, exact1 = top_and(model.prefill(ids, cache), list(FIRST_WORDS.values()))
            rows.append(record_first(item, first, exact1, prompt_tokens=len(ids)))
        if n % 50 == 0:
            print(f"  {n}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
    return rows


def record(item, first, second, letter_ids, exact, prompt_tokens=None) -> dict:
    """Letter and end log-probabilities: exact when the engine gives the whole distribution, else from its top
    20 (None when not in it)."""
    def lp(top, token):
        if exact is not None and token in exact:
            return exact[token]
        return next((p for i, p in top if i == token), None)
    return {"id": item["id"], "gold": item["gold"], "prompt_tokens": prompt_tokens,
            "letters": {k: lp(first, v) for k, v in letter_ids.items()}, "first_top": first[:5],
            "argmax": first[0][0], "end_after_gold": lp(second, END_MESSAGE), "second_top": second[:5],
            "floor1": first[-1][1], "floor2": second[-1][1]}


def record_first(item, first, exact, prompt_tokens=None) -> dict:
    def lp(token):
        if exact is not None and token in exact:
            return exact[token]
        return next((p for i, p in first if i == token), None)
    return {"id": item["id"], "prompt_tokens": prompt_tokens, "first_top": first, "argmax": first[0][0],
            "words": {w: lp(i) for w, i in FIRST_WORDS.items()}, "floor1": first[-1][1]}


# ------------------------------------------------------------------------------------------------- compare
def compare_first(labels: list[str]) -> None:
    """GSM8K prompts: how alike are the engines' first-token distributions, and how likely is "Answer"?"""
    data = {lab: {r["id"]: r for r in json.loads((OUT / f"{lab}-gsm8k.json").read_text())} for lab in labels}

    def word_lp(r, w):
        v = r["words"][w]
        return v if v is not None else r["floor1"]

    print(f"{'engine':<22}{'items':>6}{'first = Answer':>16}{'mean P(Answer)':>16}{'mean P(We)':>12}"
          f"{'mean P(The)':>13}{'mean P(Let)':>13}")
    answer = FIRST_WORDS["Answer"]
    for lab in labels:
        rows = list(data[lab].values())
        means = [statistics.mean(math.exp(word_lp(r, w)) for r in rows) for w in ("Answer", "We", "The", "Let")]
        print(f"{lab:<22}{len(rows):>6}{sum(r['argmax'] == answer for r in rows):>16}{means[0]:>16.4f}"
              f"{means[1]:>12.4f}{means[2]:>13.4f}{means[3]:>13.4f}")
    print("\npaired differences A - B (mean, 95% interval):")
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            common = sorted(set(data[a]) & set(data[b]))
            ra, rb = data[a], data[b]
            same = sum(ra[x]["argmax"] == rb[x]["argmax"] for x in common) / len(common)
            d_lp = [word_lp(ra[x], "Answer") - word_lp(rb[x], "Answer") for x in common]
            d_p = [math.exp(word_lp(ra[x], "Answer")) - math.exp(word_lp(rb[x], "Answer")) for x in common]
            tv = []
            for x in common:                 # total variation over the union of the two top-20 lists
                pa = {t: math.exp(p) for t, p in ra[x]["first_top"][:TOP]}
                pb = {t: math.exp(p) for t, p in rb[x]["first_top"][:TOP]}
                tv.append(0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in set(pa) | set(pb)))
            m1, c1 = mean_ci(d_lp)
            m2, c2 = mean_ci(d_p)
            print(f"  {a} - {b} ({len(common)} items): first token same {same:.3f}; mean TV {statistics.mean(tv):.4f} "
                  f"(max {max(tv):.3f}); log P(Answer) {m1:+.4f} ± {c1:.4f}; P(Answer) {m2:+.4f} ± {c2:.4f}")


def mean_ci(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    return m, 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")


def compare(labels: list[str]) -> None:
    _, letter_ids = letters_and_tokenizer()
    by_id = {v: k for k, v in letter_ids.items()}
    data = {lab: {r["id"]: r for r in json.loads((OUT / f"{lab}.json").read_text())} for lab in labels}

    def gold_lp(r):                 # log P(correct letter); a letter outside the top 20 counts at the 20th's level
        v = r["letters"][r["gold"]]
        return v if v is not None else r["floor1"]

    def norm_gold(r):               # P(correct letter) among the four letters
        ps = {k: math.exp(v if v is not None else r["floor1"]) for k, v in r["letters"].items()}
        return ps[r["gold"]] / sum(ps.values())

    def end_lp(r):
        v = r["end_after_gold"]
        return v if v is not None else r["floor2"]

    print(f"{'engine':<22}{'items':>6}{'greedy acc':>11}{'mean P(right)':>15}{'P(right|A-D)':>14}"
          f"{'mean P(end after right)':>25}")
    for lab in labels:
        rows = list(data[lab].values())
        acc = sum(by_id.get(r["argmax"]) == r["gold"] for r in rows) / len(rows)
        print(f"{lab:<22}{len(rows):>6}{acc:>11.4f}{statistics.mean(math.exp(gold_lp(r)) for r in rows):>15.4f}"
              f"{statistics.mean(norm_gold(r) for r in rows):>14.4f}"
              f"{statistics.mean(math.exp(end_lp(r)) for r in rows):>25.4f}")
    print("\npaired differences A - B (mean, 95% interval):")
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            common = sorted(set(data[a]) & set(data[b]))
            ra, rb = data[a], data[b]
            d_lp = [gold_lp(ra[x]) - gold_lp(rb[x]) for x in common]
            d_p = [math.exp(gold_lp(ra[x])) - math.exp(gold_lp(rb[x])) for x in common]
            d_n = [norm_gold(ra[x]) - norm_gold(rb[x]) for x in common]
            d_end = [end_lp(ra[x]) - end_lp(rb[x]) for x in common]
            agree = sum(ra[x]["argmax"] == rb[x]["argmax"] for x in common) / len(common)
            abs_lp = statistics.mean(abs(v) for v in d_lp)
            m1, c1 = mean_ci(d_lp)
            m2, c2 = mean_ci(d_p)
            m3, c3 = mean_ci(d_n)
            m4, c4 = mean_ci(d_end)
            print(f"  {a} - {b} ({len(common)} items): first token same {agree:.4f}; "
                  f"log P(right) {m1:+.4f} ± {c1:.4f} (mean |diff| {abs_lp:.4f}); P(right) {m2:+.4f} ± {c2:.4f}; "
                  f"P(right|A-D) {m3:+.4f} ± {c3:.4f}; log P(end after right) {m4:+.4f} ± {c4:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["ollama", "fast", "ref"])
    ap.add_argument("--label")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="inkling-2-mini")
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--task", choices=["mmlu", "gsm8k"], default="mmlu",
                    help="gsm8k: first-token distributions of the GSM8K prompts")
    ap.add_argument("--compare", nargs="*")
    ap.add_argument("--salt", nargs="?", const="question", choices=["question", "first"],
                    help="a unique tag before each question, or (first) in a system message before everything")
    a = ap.parse_args()
    global SALT
    SALT = a.salt
    if a.compare:
        return compare(a.compare) if a.task == "mmlu" else compare_first(a.compare)
    items = json.loads(ITEMS.read_text())[a.task][:a.limit]
    tok, letter_ids = letters_and_tokenizer()
    t0 = time.time()
    if a.engine == "ollama":
        rows = probe_ollama(items, tok, letter_ids, a.ollama_host, a.ollama_model, a.num_ctx, a.task)
    else:
        rows = probe_mlx(items, tok, letter_ids, a.engine, a.task)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"{a.label or a.engine}.json" if a.task == "mmlu" else f"{a.label or a.engine}-gsm8k.json")
    path.write_text(json.dumps(rows))
    print(f"{len(rows)} items in {time.time() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main()
