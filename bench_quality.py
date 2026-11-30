#!/usr/bin/env python3
"""Answer quality of Inkling 2 Mini on different engines: does ours answer as well as Ollama and Strata?

Every engine gets the same questions as the same prompt tokens, with greedy decoding (temperature 0) and
thinking off:
  mmlu    knowledge: 10 multiple-choice questions from each of MMLU's 57 subjects (570). Reply = one letter.
  gsm8k   math word problems: 200 from GSM8K's test set (a fixed random sample). A worked answer, then
          "Answer: N".
  needle  long context: five "secret word" facts hidden in 6k / 14k / 28k tokens of filler text (GSM8K
          training questions). Asks for the one at 10%, 50% or 90% depth (9 cases).

Engines (one at a time: each needs ~22 GB):
  server  our `inkference` server (OpenAI chat endpoint, --host).
  strata  Strata's OpenAI chat endpoint. It renders the same prompt tokens as ours.
  ollama  Ollama's /api/generate in raw mode, given OUR rendered prompt, so it reads exactly the same tokens.
          Its own chat renderer differs from the official template.

  python bench_quality.py --prepare RAW_DIR         # once: data/quality/items.json from the raw downloads
  python bench_quality.py --engine server --label inkference-server
  python bench_quality.py --engine ollama --label ollama
  python bench_quality.py --report inkference-server ollama strata

Answers are appended to results/quality/<label>/<task>.jsonl as they arrive, so a run can be stopped and
resumed. Scoring happens in --report: accuracy with 95% intervals, and, for each pair of engines, the
questions only one of them got right, with McNemar's exact test on those.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ITEMS = ROOT / "data/quality/items.json"
RESULTS = ROOT / "results/quality"
TASKS = ("mmlu", "needle", "gsm8k")

MMLU_PROMPT = ("Answer the following multiple choice question about {subject}. Reply with only the letter "
               "(A, B, C or D) of the correct answer.\n\n{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}")
GSM8K_PROMPT = ("Solve the following math word problem. Work it out step by step, then give the final answer on "
                "the last line as \"Answer: <number>\".\n\n{question}")
NEEDLE_FACT = "The secret word for the {color} vault is \"{word}\"."
NEEDLE_QUESTION = ("\n\nAccording to the text above, what is the secret word for the {color} vault? "
                   "Reply with only the word.")
COLORS = ["red", "blue", "green", "orange", "purple", "silver", "golden", "black", "white", "yellow", "brown", "pink"]
WORDS = ["marigold", "lantern", "harbor", "violin", "cinnamon", "glacier", "falcon", "meadow", "compass", "orchid",
         "saffron", "quartz", "tundra", "pebble", "juniper", "anchor", "velvet", "thimble"]
NEEDLE_DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)          # where the five facts sit; the question asks about one of them


# ---------------------------------------------------------------------------------------------- the questions
def prepare(raw: Path) -> None:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "models/inkling-2-mini-mlx/tokenizer.json"))
    rng = random.Random(1234)
    items: dict[str, list] = {"mmlu": [], "gsm8k": [], "needle": []}

    mmlu = [json.loads(line) for line in (raw / "mmlu_test.jsonl").open()]
    by_subject: dict[str, list[int]] = {}
    for i, row in enumerate(mmlu):
        by_subject.setdefault(row["subject"], []).append(i)
    for subject in sorted(by_subject):
        for i in sorted(rng.sample(by_subject[subject], 10)):
            row = mmlu[i]
            a, b, c, d = row["choices"]
            text = MMLU_PROMPT.format(subject=subject.replace("_", " "), question=row["question"].strip(),
                                      a=a, b=b, c=c, d=d)
            items["mmlu"].append({"id": f"mmlu-{i}", "subject": subject, "max_tokens": 16,
                                  "gold": "ABCD"[row["answer"]], "messages": [{"role": "user", "content": text}]})

    gsm = [json.loads(line) for line in (raw / "gsm8k_test.jsonl").open()]
    for i in sorted(rng.sample(range(len(gsm)), 200)):
        gold = gsm[i]["answer"].split("####")[-1].strip().replace(",", "")
        text = GSM8K_PROMPT.format(question=gsm[i]["question"].strip())
        items["gsm8k"].append({"id": f"gsm8k-{i}", "max_tokens": 1024, "gold": gold,
                               "messages": [{"role": "user", "content": text}]})

    filler = [json.loads(line)["question"].strip() for line in (raw / "gsm8k_train.jsonl").open()]
    case = 0
    for length in (6000, 14000, 28000):
        for depth in (0.1, 0.5, 0.9):
            r = random.Random(1000 + case)
            case += 1
            paras, sizes, total = [], [], 0
            for j in r.sample(range(len(filler)), 1500):
                n = len(tok.encode(filler[j] + "\n\n", add_special_tokens=False).ids)
                if total + n > length:
                    break
                paras.append(filler[j])
                sizes.append(n)
                total += n
            colors, words = r.sample(COLORS, 5), r.sample(WORDS, 5)
            cum = [0]
            for n in sizes:
                cum.append(cum[-1] + n)
            spots = [next(k for k, c in enumerate(cum) if c >= at * total) for at in NEEDLE_DEPTHS]
            for k, color, word in sorted(zip(spots, colors, words), reverse=True):
                paras.insert(k, NEEDLE_FACT.format(color=color, word=word))
            target = NEEDLE_DEPTHS.index(depth)
            text = "\n\n".join(paras) + NEEDLE_QUESTION.format(color=colors[target])
            items["needle"].append({"id": f"needle-{length // 1000}k-{round(depth * 100)}", "max_tokens": 24,
                                    "gold": words[target], "others": [w for w in words if w != words[target]],
                                    "messages": [{"role": "user", "content": text}]})
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text(json.dumps(items, ensure_ascii=False))
    for task, rows in items.items():
        print(f"{task}: {len(rows)} items")
    print(f"-> {ITEMS}")


def load_items() -> dict[str, list]:
    if not ITEMS.exists():
        raise SystemExit(f"{ITEMS} is missing; run --prepare first")
    return json.loads(ITEMS.read_text())


# ------------------------------------------------------------------------------------------------- scoring
def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").replace("$", "").strip().rstrip("."))
    except ValueError:
        return None


def predict(task: str, item: dict, text: str):
    """The answer a reply gives (None when it gives none)."""
    if task == "mmlu":
        t = text.strip()
        m = re.match(r"^[\s*(\[]*([ABCD])(?=[\s.:)\]*]|$)", t)
        m = m or re.search(r"answer is[\s:*(\[]*([ABCD])\b", t)
        m = m or re.search(r"\b([ABCD])\b", t)
        return m.group(1) if m else None
    if task == "gsm8k":
        found = re.findall(r"Answer:\s*\**\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
        found = found or re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        return _number(found[-1]) if found else None
    if task == "needle":
        t = text.lower()
        for word in [item["gold"], *item["others"]]:
            if re.search(rf"\b{word}\b", t):
                return word
        return None
    raise ValueError(task)


def clean_format(task: str, text: str) -> bool:
    """The reply has the asked-for shape (a lone letter; a final "Answer:" line; a lone word)."""
    t = text.strip()
    if task == "mmlu":
        return bool(re.fullmatch(r"[*(\[]*[ABCD][.)\]*]*", t))
    if task == "gsm8k":
        return bool(re.search(r"Answer:\s*\**\s*\$?\s*-?\d[\d,]*(?:\.\d+)?\**\s*\.?\s*$", t, re.IGNORECASE))
    return bool(re.fullmatch(r"[\"'*]*[A-Za-z]+[\"'*.]*", t))


def correct(task: str, item: dict, pred) -> bool:
    if pred is None:
        return False
    if task == "gsm8k":
        return abs(pred - float(item["gold"])) < 1e-6
    return pred == item["gold"]


# ------------------------------------------------------------------------------------------------- engines
def post(url: str, payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(url: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class OpenAIChat:
    """Our server or Strata: OpenAI chat completions, greedy."""

    def __init__(self, host: str, effort: str | None = None):
        self.host = host.rstrip("/")
        self.model = get(f"{self.host}/v1/models")["data"][0]["id"]
        self.effort = effort

    def describe(self) -> dict:
        info = {"host": self.host, "model": self.model, "effort": self.effort}
        try:
            info["health"] = get(f"{self.host}/health")
        except Exception:                                          # Strata may not have /health
            pass
        return info

    def run(self, item: dict) -> dict:
        body = {"model": self.model, "messages": item["messages"], "max_tokens": item["max_tokens"],
                "temperature": 0, "seed": 0, "stream": False}
        if self.effort:
            body["reasoning_effort"] = self.effort
        t0 = time.time()
        r = post(f"{self.host}/v1/chat/completions", body)
        choice, usage = r["choices"][0], r.get("usage") or {}
        return {"text": choice["message"].get("content") or "",
                "reasoning_chars": len(choice["message"].get("reasoning_content") or ""),
                "finish": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"), "seconds": round(time.time() - t0, 3)}


class OllamaRaw:
    """Ollama, raw mode: the prompt is rendered by our template code (inkference_serve.chat, which matches the
    official template token for token), so Ollama reads exactly the tokens our server reads."""

    ENDS = re.compile(r"<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>")
    SPECIAL = re.compile(r"<\|[a-z_]+\|>")

    def __init__(self, host: str, model: str, num_ctx: int, num_batch: int | None = None):
        sys.path.insert(0, str(ROOT))
        from inkference_serve.chat import render
        self.render, self.host, self.model, self.num_ctx = render, host.rstrip("/"), model, num_ctx
        self.num_batch = num_batch

    def describe(self) -> dict:
        return {"host": self.host, "model": self.model, "num_ctx": self.num_ctx, "num_batch": self.num_batch,
                "version": get(f"{self.host}/api/version").get("version")}

    def run(self, item: dict) -> dict:
        prompt, thinking = self.render(item["messages"], "none")
        assert not thinking
        options = {"temperature": 0, "seed": 0, "num_predict": item["max_tokens"], "num_ctx": self.num_ctx}
        if self.num_batch:
            options["num_batch"] = self.num_batch
        t0 = time.time()
        r = post(f"{self.host}/api/generate", {
            "model": self.model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "60m",
            "options": options})
        # Raw mode stops only at <|content_model_end_sampling|> (its "stop" option does not match special tokens),
        # so a reply can run on past the text segment's <|end_message|>, where our server stops. The answer is
        # the text segment; a reply that reached its end counts as a normal stop.
        raw = r.get("response") or ""
        text = self.SPECIAL.sub("", self.ENDS.split(raw)[0])
        finish = "stop" if self.ENDS.search(raw) else r.get("done_reason")
        return {"text": text, "raw_tail": raw[-40:], "thinking_chars": len(r.get("thinking") or ""),
                "finish": finish, "prompt_tokens": r.get("prompt_eval_count"),
                "completion_tokens": r.get("eval_count"), "seconds": round(time.time() - t0, 3)}


def salted(item: dict) -> dict:
    """The item with a system message holding a tag unique to it (the same on every engine), so no two prompts
    share their first tokens. A fixed template's rounding then stops tilting every answer the same way."""
    import hashlib
    tag = hashlib.sha256(item["id"].encode()).hexdigest()[:12]
    return {**item, "messages": [{"role": "system", "content": f"[ref {tag}]"}] + item["messages"]}


def run(engine, label: str, tasks: list[str], limit: int | None, max_tokens: int | None = None,
        salt: bool = False) -> None:
    items = load_items()
    if max_tokens:                                   # e.g. room for thinking before the answer
        items = {task: [{**it, "max_tokens": max_tokens} for it in rows] for task, rows in items.items()}
    if salt:
        items = {task: [salted(it) for it in rows] for task, rows in items.items()}
    out_dir = RESULTS / label
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "meta.json"
    if not meta.exists():
        meta.write_text(json.dumps({"label": label, "engine": type(engine).__name__, **engine.describe(),
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1, default=str))
    for task in tasks:
        path = out_dir / f"{task}.jsonl"
        done = {json.loads(line)["id"] for line in path.open()} if path.exists() else set()
        todo = [it for it in items[task] if it["id"] not in done]
        if limit is not None:
            todo = todo[:max(0, limit - len(done))]
        print(f"== {label} {task}: {len(done)} done, {len(todo)} to go", flush=True)
        right = tokens = 0
        seconds = 0.0
        t_start = time.time()
        with path.open("a") as f:
            for n, item in enumerate(todo, 1):
                try:
                    rec = {"id": item["id"], **engine.run(item)}
                except urllib.error.HTTPError as e:        # e.g. the engine ran out of memory: leave it unanswered
                    print(f"  {item['id']}: HTTP {e.code} {e.reason}; skipped (not recorded)", flush=True)
                    continue
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                right += correct(task, item, predict(task, item, rec["text"]))
                tokens += rec.get("completion_tokens") or 0
                seconds += rec["seconds"]
                if n % 10 == 0 or n == len(todo) or task == "needle":
                    print(f"  {n}/{len(todo)}  accuracy so far {right / n:.3f}  ({tokens} tokens, "
                          f"{seconds:.0f} s, {time.time() - t_start:.0f} s wall)  last: {item['id']} "
                          f"prompt {rec.get('prompt_tokens')} -> {rec['text'][:60]!r}", flush=True)


# -------------------------------------------------------------------------------------------------- report
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test: how surprising is a b:c split of the disagreements if neither engine is
    better?"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_answers(label: str, task: str, items: dict) -> dict:
    path = RESULTS / label / f"{task}.jsonl"
    if not path.exists():
        return {}
    rows = {}
    for line in path.open():
        rec = json.loads(line)
        item = items[rec["id"]]
        rec["pred"] = predict(task, item, rec["text"])
        rec["ok"] = correct(task, item, rec["pred"])
        rows[rec["id"]] = rec
    return rows


def report(labels: list[str], out: Path | None) -> None:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "models/inkling-2-mini-mlx/tokenizer.json"))
    all_items = load_items()
    summary: dict = {"labels": labels, "tasks": {}}
    for task in TASKS:
        items = {it["id"]: it for it in all_items[task]}
        answers = {label: load_answers(label, task, items) for label in labels}
        if not any(answers.values()):
            continue
        print(f"\n### {task} ({len(items)} items)")
        print(f"{'engine':<28}{'answered':>9}{'correct':>9}{'accuracy':>10}   95% interval   no answer  "
              f"cut at max  mean tokens  clean format")
        task_sum: dict = {"engines": {}, "pairs": {}}
        for label in labels:
            rows = answers[label]
            if not rows:
                continue
            n, k = len(rows), sum(r["ok"] for r in rows.values())
            lo, hi = wilson(k, n)
            unparsed = sum(r["pred"] is None for r in rows.values())
            cut = sum(r.get("finish") == "length" for r in rows.values())
            # answer length re-tokenized from the text, the same way for every engine (Ollama's raw-mode count
            # includes tokens past the text segment)
            toks = [len(tok.encode(r["text"], add_special_tokens=False).ids) for r in rows.values()]
            tidy = sum(clean_format(task, r["text"]) for r in rows.values())
            print(f"{label:<28}{n:>9}{k:>9}{k / n:>10.3f}   [{lo:.3f}, {hi:.3f}]  {unparsed:>9}  {cut:>10}  "
                  f"{statistics.mean(toks):>11.1f}  {tidy / n:>12.3f}")
            task_sum["engines"][label] = {"n": n, "correct": k, "accuracy": k / n, "ci95": [lo, hi],
                                          "no_answer": unparsed, "cut_at_max": cut, "mean_tokens": statistics.mean(toks),
                                          "clean_format": tidy / n}
        print(f"{'pair (A vs B)':<40}{'common':>7}{'both':>6}{'A only':>8}{'B only':>8}{'neither':>9}{'McNemar p':>11}"
              f"{'same answer':>13}{'same text':>11}{'same prompt':>13}")
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                common = sorted(set(answers[a]) & set(answers[b]))
                if not common:
                    continue
                ra, rb = answers[a], answers[b]
                both = sum(ra[x]["ok"] and rb[x]["ok"] for x in common)
                a_only = sum(ra[x]["ok"] and not rb[x]["ok"] for x in common)
                b_only = sum(rb[x]["ok"] and not ra[x]["ok"] for x in common)
                neither = len(common) - both - a_only - b_only
                same_answer = sum(ra[x]["pred"] == rb[x]["pred"] for x in common) / len(common)
                same_text = sum(ra[x]["text"].strip() == rb[x]["text"].strip() for x in common) / len(common)
                with_counts = [x for x in common if ra[x].get("prompt_tokens") and rb[x].get("prompt_tokens")]
                same_prompt = (sum(ra[x]["prompt_tokens"] == rb[x]["prompt_tokens"] for x in with_counts)
                               / len(with_counts)) if with_counts else float("nan")
                p = mcnemar_p(a_only, b_only)
                print(f"{a + ' vs ' + b:<40}{len(common):>7}{both:>6}{a_only:>8}{b_only:>8}{neither:>9}{p:>11.3f}"
                      f"{same_answer:>13.3f}{same_text:>11.3f}{same_prompt:>13.3f}")
                task_sum["pairs"][f"{a} vs {b}"] = {
                    "common": len(common), "both": both, "a_only": a_only, "b_only": b_only, "neither": neither,
                    "mcnemar_p": p, "same_answer": same_answer, "same_text": same_text, "same_prompt": same_prompt}
        summary["tasks"][task] = task_sum
    if out:
        out.write_text(json.dumps(summary, indent=1))
        print(f"\n-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", type=Path, metavar="RAW_DIR",
                    help="build data/quality/items.json from mmlu_test.jsonl, gsm8k_test.jsonl, gsm8k_train.jsonl")
    ap.add_argument("--engine", choices=["server", "strata", "ollama"])
    ap.add_argument("--label")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=TASKS)
    ap.add_argument("--limit", type=int, help="answer at most this many items per task (for smoke tests)")
    ap.add_argument("--host", default="http://127.0.0.1:8080", help="server/strata address")
    ap.add_argument("--effort", help="server only: reasoning_effort for every request (default: thinking off)")
    ap.add_argument("--max-tokens", type=int, help="override every item's max_tokens (room for thinking)")
    ap.add_argument("--salt", action="store_true", help="a system message with a tag unique to each item, first")
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="inkling-2-mini")
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--num-batch", type=int, help="ollama: prompt tokens per forward pass (Ollama's num_batch)")
    ap.add_argument("--report", nargs="*", metavar="LABEL")
    ap.add_argument("--out", type=Path, help="--report: also save the summary as JSON here")
    a = ap.parse_args()
    if a.prepare:
        return prepare(a.prepare)
    if a.report:
        return report(a.report, a.out)
    if not a.engine:
        ap.error("give --engine, --report or --prepare")
    if a.engine == "ollama":
        engine = OllamaRaw(a.ollama_host, a.ollama_model, a.num_ctx, a.num_batch)
    else:
        engine = OpenAIChat(a.host, a.effort)
    run(engine, a.label or a.engine, a.tasks, a.limit, a.max_tokens, a.salt)


if __name__ == "__main__":
    main()
