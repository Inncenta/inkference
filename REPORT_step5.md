# Step 5: the `inkference` server and CLI

The fast engine can now be used day to day. `inkference launch` starts an OpenAI-compatible server that keeps the model loaded. Its flags follow Strata's, and it serves on Strata's port 8080, so apps set up for Strata work unchanged.

Every conversation turn reuses the rows already in the cache, so only new tokens are read. Requests can sample with a temperature while drafting stays on. With rejection sampling, the output follows the same distribution as plain sampling.

**Status: done and checked with the model (2026-11-25/26).**
- All tests pass: 236 quick, 32 chat-format, 34 model-level engine tests, and the model-level server test.
- Speed through the server is within 2% of in-process.
- Answer quality was compared with Ollama and Strata on MMLU, GSM8K and long-context retrieval (§6). No loss from the optimizations was found; probability-level probes resolve differences under 1 percentage point.

## 1. How to use

```sh
inkference launch                      # background server: loads the model (~20–30 s), prints the address
inkference status                      # state, memory, the last request's speeds
inkference logs -f                     # follow the log (Strata-style progress lines)
inkference stop
```

- **Clients:**
  - **Base URL:** `http://127.0.0.1:8080/v1`
  - **Model:** `inkling-2-mini` (any name is accepted)
  - **Endpoint:** OpenAI chat completions, streaming or not.
- **Request fields:**
  - `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `max_tokens`
  - `presence_penalty`, `frequency_penalty`, `repetition_penalty`
  - `reasoning_effort` (`none` … `max`)
  - `stream_options.include_usage`
- **Responses:** OpenAI `usage`, which includes `prompt_tokens_details.cached_tokens`, plus Strata's llama.cpp-style `timings`.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Merhaba!"}],"stream":true}'
```

| Flag (Strata's name where it has one) | Default | |
|---|---|---|
| `--context SIZE` | 32k | 8k–128k or a number. Memory is reserved at start. Above 32k is untested. |
| `--drafting on\|off` | on | |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | greedy | Defaults for requests that leave them out. Strata is also greedy for Inkling. |
| `--max-tokens N` | rest of the context | |
| `--effort LEVEL` | none | Thinking; reasoning streams as `reasoning_content`. Strata always uses none. |
| `--access local\|lan`, `--listen ADDR`, `--port N` | local, 8080 | `lan` needs `--api-key`, `--api-key-env NAME` or `--no-api-key`. |
| `--idle-unload MIN` | off | Frees the ~22 GB when idle and reloads on the next request. |
| `--preset NAME`, `--save-preset NAME` | | Saved in `~/.config/inkference/presets/`. API keys are stored only as env-var names. |
| `launch`: `--restart`, `--plan`, `--status`, `--stop`, `--list-presets`, `--delete-preset` | | As in `strata launch`. |

- **`inkference serve`** is the foreground form; Ctrl+C stops it.
- **State and log files:** `~/.local/state/inkference/server.json` and `server.log`.
- **Install:** `pyproject.toml` declares the console script. `uv pip install -e .` ran, and `~/.local/bin/inkference` is a symlink to `.venv/bin/inkference`.
- **Guard:** `launch` refuses to start while Ollama has the model loaded or Strata is running. Two copies don't fit in memory.

## 2. What was built

### M1. Engine sessions (`inkference_fast/session.py`; small changes in `cache.py`, `draft.py`, `model.py`, `speculative.py`)
- **`Session`** keeps one conversation cache, and `ids` records exactly the tokens it holds. For each prompt, `prepare()` takes the longest common prefix L with those ids, then:
  - **Extend:** when L equals the cache length (the common case: the previous prompt and reply, then a new message).
  - **Rewind to the last prompt's checkpoint:** a regenerate, a re-tokenized or stop-truncated reply, or dropped reasoning.
  - **Full prefill from 0:** everything else.
- **Checkpoint** (taken at every prompt end):
  - the position and last hidden state;
  - references to the conv tails. They are replaced, never written in place, so the references are snapshots;
  - the drafter's length and feature;
  - an evaluated copy of each ring's last 1,024 positions (about 168 MB).
- **Why a rewind is exact:**
  - Linear KV buffers and the drafter context never rewrite rows below their length.
  - A ring still holds the window as long as at most 2,112 later positions were written. After a longer reply, the saved copy is written back.
- **Exact bookkeeping:**
  - A stop or the token budget inside an accepted draft burst now keeps cache rows only through that token. Before, up to 6 extra rows stayed.
  - Generators record what they produced, so `ids == (prompt + produced)[:cache length]`.
- **Also new:**
  - an offset-aware `SpeculativeDecoder.prefill`;
  - per-chunk progress and cancel callbacks;
  - `stop_ids` parameters;
  - KV reservation for the whole context (`new_cache(capacity)`, `new_state(capacity)`), so there is no grow-and-copy at long contexts.
- **Checked with the model** (before M4):
  - an offset prefill split at 2,048 is bit-identical to a one-shot prefill, for both the target and the drafter context;
  - regenerating gives identical tokens;
  - rewinding after a 2,412-token "reply" that overwrote the window restores the target and the drafter exactly;
  - the cache length matches the tokens produced, for budgets of 1, 2, 3, 9 and 40;
  - turn 2 reuses all rows. Its state is bit-identical to rebuilding by plain single steps.
  - Against a fresh prefill of the whole conversation, the total variation was 0.15, with the same argmax. Decode-computed and prefill-computed rows round differently, as step 4 measured.

### M2. Chat format (`inkference_serve/chat.py`)
- **`render()`:** a port of the checkpoint's `chat_template.jinja` for text conversations.
  - Effort line rules, `reasoning_content`, text parts and assistant names.
  - `developer` is mapped to `system`, as Strata does.
  - Tools, images and audio are refused with a 400.
  - **Opener:** `<|message_model|><|content_text|>` with thinking off, as Strata and `bench_compare.py` do; `<|message_model|>` with thinking on.
  - **Parity:** over 14 conversations, our text and token ids are identical to transformers' rendering of the real template. These include multi-turn, reasoning, Turkish/emoji, empty content and numeric efforts.
- **`OutputParser`:** a token-level state machine following the checkpoint's `response_template`.
  - `<|content_thinking|>` segments go to `reasoning_content`; `<|content_text|>` segments go to `content`.
  - The answer ends at the text segment's `<|end_message|>` or at EOS.
- **`DecodeStream`:** streams text, with incomplete UTF-8 held back.
- **`StopMatcher`:** handles OpenAI `stop` strings, holding back text that may be the start of one.

### M3. Server and CLI (`inkference_serve/server.py`, `engine.py`, `cli.py`, `settings.py`)
- **HTTP:** the standard library's `ThreadingHTTPServer`; no new dependencies.
- **One worker thread owns MLX** and answers requests in arrival order.
- **Endpoints:**
  - `GET /v1/models`
  - `POST /v1/chat/completions`
  - `GET /health`
  - `OPTIONS` for CORS
- **Requests and responses:**
  - SSE with `: keep-alive` comments while long prompts are read.
  - A client disconnect cancels the request.
  - Context fit follows Strata's rule: `max_tokens` is shortened to fit, and a prompt that alone overflows gets a 400.
  - API key via `Authorization: Bearer` or `x-api-key`.
- **Console lines** follow Strata's style: `reading the prompt: …`, `answering: … tok/s`, and a `done:` line with prompt speed, reused tokens and draft acceptance.
- **Engines:**
  - `FastEngine` wraps the model, drafter and session. Its warm-up compiles both expert-GEMM tile variants, verify rows, and the sampled and penalized paths, so the first request isn't slowed by compiles.
  - `MockEngine` streams scripted tokens through the real tokenizer, so the HTTP layer is tested without loading the model.
- **`bench_compare.py --engine server [--temperature T]`** benchmarks the server over HTTP with the same client used for Strata.

### M4. Sampling with drafting (`inkference_fast/sampling.py`, `draft.py`, `speculative.py`, `model.py`)
- **`process()`:**
  - top-k, then top-p, then min-p on the temperature-1 distribution, renormalized after each cut;
  - then temperature (llama.cpp's order);
  - temperature 0 never gets here: the greedy argmax paths are untouched.
- **Plain sampling** stays pipelined. Keys derive from (seed, position, purpose).
- **Speculative sampling:**
  - The drafter samples each row from its processed scores and returns q.
  - Verify rows give the target's p, bit-identical to single steps, so p is what plain sampling uses.
  - Each draft is accepted if u·q(d) ≤ p(d). At the first rejection, the token is drawn from normalize(max(p − q, 0)); if all k pass, a bonus token is drawn from p_k.
  - The test simulates 200k rounds on synthetic p and q. Emitted tokens at every depth follow p, and first-draft acceptance equals Σ min(p₀, q₀).
- **Seeded requests** use a depth schedule that ignores timing (`DepthPolicy(timing=False)`), so the same seed repeats.
- **Penalties** (presence, frequency, repetition; last 64 tokens; special tokens excluded) run on plain steps. They depend on the tokens before each row, which drafted rows don't have yet.

## 3. Defaults compared with Strata
- **Same:**
  - greedy unless a request sets a temperature;
  - thinking off by default;
  - port 8080;
  - OpenAI chat completions with llama.cpp `timings`;
  - shared-prefix reuse.
- **Differences:**
  - Ours can think (`--effort`, `reasoning_effort`). Strata forces effort 0 for Inkling.
  - We have no Anthropic API, tool calls, browser page or TUI monitor; none were chosen for this step.
  - We keep one conversation cache. Alternating between two conversations re-reads the prompt each time.

## 4. Notes and risks
- **top-p sorts the whole 200k vocabulary**, per row, per step. That is up to 15 sorts per drafted round. The cost hasn't been measured yet; if it shows, a top-k-limited nucleus is the fix.
- **Thinking mode has never run on this model here.** The parser follows the template's `response_template`, so the first `reasoning_effort: high` request should be watched.
- **Re-tokenized replies:** if clients' re-tokenization of our replies breaks prefix reuse often, the fallback is to reuse our exact ids for assistant messages whose text matches a reply we produced. The slow server test asserts full reuse on a real reply.
- **Weights still come from Ollama's store.** Deleting Ollama's Inkling model breaks this engine, as before.

## 5. Model checks (2026-11-25/26; Roblox Studio closed, Ollama and Strata stopped)

**Tests:**
- **`pytest -m slow tests/fast`: 34 passed (9 min).** Covers losslessness, sessions, sampling (top-k 1 equals greedy, seeds repeat, drafted sampling matches plain sampling's statistics) and golden.
- **`pytest -m slow tests/serve`: passed (1.5 min).**
  - The server's greedy answers with drafting on equal those with drafting off, on all 6 prompts.
  - Regenerate rewinds; turn 2 reuses the conversation.
  - Seeded sampling repeats; penalized requests run without drafting.
- **Golden, the token-level check (`reports/golden_report_fast_step5.json`):**
  - The step-5 engine gives exactly the step-4 numbers: 0.0000 difference at all 448 positions. Sessions, KV reservation and sampling changed nothing in the greedy math.
  - Against the reference implementation: argmax agreement 0.978; mean |Δlogprob| 0.027; signed mean −0.0006, so no tilt either way.
  - All six targets pass.
- **Thinking mode, first run on this engine:**
  - 13 of 13 GSM8K problems correct: 10 at effort `low`, 3 at `high`.
  - The reasoning (143–3,124 characters) came back as `reasoning_content`, followed by a clean "Answer: N", stopping normally.

**Speed (`results/inkference-*-step5*.json`, chat benchmark, same session):**

| | In-process | Server | Target |
|---|---|---|---|
| Greedy decode, drafting (mean of 6 prompts) | 30.7 tok/s | 30.1 tok/s (−2.0%) | within 3% ✓ |
| Prefill 512 / 2k / 8k | 414 / 452 / 449 tok/s | 410 / 449 / 447 (−0.4 to −1.0%) | within 3% ✓ |
| Temperature 1, drafting on / off | | 30.1 / 20.5 tok/s (1.47×) | drafting faster ✓ |

- **Short answers:** they lose a little more over HTTP: 59 and 68 tokens ran 3.7–4.2% slower than in-process. The per-request overhead weighs more there.
- **Sampling cost:** none. Sampling with drafting off (20.5) matches greedy with drafting off (20.6).
- **Acceptance at temperature 1:** 0.15–0.73 per prompt, close to greedy's 0.12–0.66.

**Startup and memory (`--context 32k`):**
- **Launch to ready:** 13.4 s with drafting off, 15.5 s with drafting on. Loading takes about 5 s and warm-up about 7 s.
- **In use when ready:** 20.7 GB with drafting off, 22.0 GB with drafting on.
- **Peak: 24.1 GB, after 28k-token prompts.** The target was ≤ 24 GB, so it's marginally over; 36 GB leaves room.

## 6. Answer quality: our engine vs Ollama and Strata

**Bottom line: the optimizations cost no measurable quality.**
- Our engine answers as well as Ollama, Strata and our plain reference implementation.
- The sensitive checks resolve differences down to about 1 percentage point.
- Once prompts no longer share an identical template, every measure agrees within noise. That covers accuracy, the probability given to the right answer, how readily a reply ends, and how likely the official GSM8K solutions are.
- At first our engine looked 1–3 points worse on two benchmarks. That turned out to be a property of the fixed prompt template, not of the engine (§6.3).

### 6.1 How it was measured (`bench_quality.py`, `data/quality/items.json`)
- **Tasks:** greedy decoding, thinking off, identical questions on every engine.
  - **MMLU:** 570 questions, 10 from each of the 57 subjects. The reply is one letter.
  - **GSM8K:** 200 problems, a fixed random sample. A worked answer, then "Answer: N", graded on the number.
  - **Long context:** 9 cases. Five "secret word" facts are hidden in 6k, 14k or 28k tokens of filler, and the question asks for the one at 10%, 50% or 90% depth.
- **Engines:**
  - **Ours:** through the `inkference` server.
  - **Ollama 0.40.17:** raw `/api/generate` with our rendered prompt, because its own chat renderer differs from the official template.
  - **Strata v0.2.20:** its SQ-20 pack with fp16 KV and DSpark drafting, through its chat endpoint.
- **Same input everywhere:** every engine read exactly the same prompt token counts on all 779 items.
- **Pairwise comparisons:** for each pair of engines, McNemar's exact test on the questions only one of them got right.

### 6.2 Results

| | Ours | Ollama | Strata | Ours vs Ollama (only-one-right split) | Ours vs Strata |
|---|---|---|---|---|---|
| MMLU, 570 | 78.4% | 79.6% | 78.6% | 11 vs 18, p = 0.27 | 16 vs 17, p = 1.0 |
| Long context, 9 | 9/9 | 8/8 (one 28k case: out of memory) | 9/9 | identical answers | identical answers |
| GSM8K, 200 | 91.5% | 94.5% | 94.5% | 4 vs 10, p = 0.18 | 3 vs 9, p = 0.15 |
| **GSM8K, unique tag per question** | **96.0%** | n/a | 94.0% | n/a | **4 vs 0**, p = 0.13 |

- **Agreement between engines:** any two engines give the same final answer on 92–98% of questions. The rest are near-ties that fall differently.
- **Baseline for that noise:** just adding a tag flips 9 of Strata's own 200 GSM8K outcomes, 5 one way and 4 the other.
- **Format with thinking off:** on calculation-heavy questions the model sometimes echoes the options or reasons in the reply. That happened in 4–8% of MMLU replies on every engine: ours 92.1% clean, Strata 91.9%, Ollama 96.1%.

### 6.3 Why the first runs looked slightly worse for us
**The symptoms:**
- **GSM8K:** our engine began 14 replies with "Answer: N", skipping the working, and 7 of those were wrong. Ollama did that 3 times, Strata 6.
- **MMLU:** our engine wandered past the letter more often.
- **Probability probe on the original prompts:** after the answer letter, our engine was less sure the reply should end. P(end) was 0.898, against 0.941 for the reference and 0.950 for Ollama. That looked significant.

**The cause: every question shared the same instruction text.** Each engine rounds that fixed text in its own way, and the small perturbation is inherited by every question, so one engine's answers all tilt slightly in one direction. The 570 questions are not independent samples of the engine; they are closer to one sample of "this engine rounding this template". The tilt is a property of any finite-precision engine with a fixed prompt. Ours, Ollama's and the reference's point in different directions.

**The evidence, from the investigation tools in `tools/`:**
- **Within each engine:** a token produced by a generation step and the same token read in a prefill give the same distribution, in ours and in the reference (`decode_consistency.py`).
- **Kernel bisection:** switching groups of custom kernels off with `INKFERENCE_FAST_DISABLE` moved the tilt (`probe_mmlu.py`, `trace_compare.py`). It moved most when the residual-mixing ("glue") kernels were off. Yet on real activations those kernels match the reference math, with one-ulp differences on 0.008% of elements and no scale bias. Changing the rounding pattern changed the tilt; no kernel was wrong.
- **A unique tag at the start of each prompt** (`--salt first`) gives every question its own rounding pattern. The tilt then disappears completely, as the next table shows.
- **On GSM8K,** the tag took our engine from 91.5% to 96.0% and its "Answer:"-first replies from 14 to 2. Our tagged and untagged runs differ: 12 vs 3, p = 0.035.

### 6.4 Probability-level checks (no shared template)

| Ours minus the reference implementation | Result |
|---|---|
| MMLU, 400 questions, tag first: probability of the right letter | +0.003 ± 0.013 |
| … greedy accuracy | 80.0% vs 79.3% |
| … probability of ending the reply after the letter | −0.001 ± 0.008 |
| … top-token probability after the letter | −0.002 ± 0.005 |
| Golden, 448 positions on 10 distinct prompts: argmax agreement / signed log-probability | 0.978 / −0.0006 |
| GSM8K official solutions, 17,555 tokens: mean negative log-likelihood per token | 0.9860 vs 0.9862 nats; per problem +0.0004 ± 0.0063 |
| … the solution's next token is the engine's top choice | 78.9% vs 79.0% |

- **The reference and Ollama agree just as closely** on the original prompts.

### 6.5 Other findings
- **Ollama runs out of GPU memory on 28k-token prompts** on this 36 GB Mac ("Insufficient Memory"). With `num_batch 2048`, two of the three cases ran; the third failed twice. Our server read the same prompts with a 24.1 GB peak, 2.7× faster: 69 s against about 185 s.
- **Ollama's raw mode** stops only at `<|content_model_end_sampling|>`. Its `stop` option doesn't match special tokens, so the harness cuts replies at the end of the text segment, where our server stops.
- **New tools:**
  - `bench_quality.py`: benchmarks, report, `--salt`.
  - `tools/probe_mmlu.py`: probability probes, `--salt first`.
  - `tools/decode_consistency.py`, `tools/trace_compare.py`: drift and bisection.
  - `tools/solution_nll.py`.
- **Results:** in `results/quality/`; `report.json` holds the summary.

```sh
.venv/bin/python bench_quality.py --engine server --label inkference-server           # inkference launch first
.venv/bin/python bench_quality.py --engine ollama --label ollama-0.40.17           # Ollama holds the model
.venv/bin/python bench_quality.py --engine strata --label strata-sq20              # strata launch first
.venv/bin/python bench_quality.py --report inkference-server ollama-0.40.17 strata-sq20
.venv/bin/python tools/probe_mmlu.py --engine fast --label F --salt first --limit 400
```

Commands, for rerunning:

```sh
.venv/bin/python -m pytest -q -m slow tests/fast
.venv/bin/python -m pytest -q -m slow tests/serve -s
inkference launch && .venv-mlxlm/bin/python bench_compare.py --engine server --label inkference-server-step5
.venv-mlxlm/bin/python bench_compare.py --engine server --temperature 1 --label inkference-server-step5-t1
inkference launch --drafting off --restart && .venv-mlxlm/bin/python bench_compare.py --engine server \
    --temperature 1 --label inkference-server-step5-t1-plain
```
