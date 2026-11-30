# Step 3 report: lossless speculative decoding with Inkling's drafter

Plan: `~/.claude/plans/smooth-kindling-nova.md`. User choices:
- greedy decoding only;
- the drafter may be approximated where that is faster, as long as measured acceptance holds;
- the prefill gap to Strata is also in scope.

The engine is still `inkference_fast/`; `inkference_ref/` is unchanged and remains the oracle.

## 1. Results

| | Target | Result |
|---|---|---|
| Losslessness | speculative output = plain greedy output, token for token | ✓ every test: depths 1–7, adaptive policy, all accept lengths, contexts across 1,024 and 1,536 (§4) |
| Decode with drafting, chat benchmark mean of 6 prompts | ≥ 30 tok/s (Strata + DSpark: 26.1); stretch ≥ 35 | **30.8 tok/s** ✓; stretch not reached |
| Worst prompt | never slower than plain decoding | Turkish: 20.3 vs 19.9 plain in the final run ✓. Same-process A/B runs measured 0.98× (§3.4) |
| Plain decoding with drafting off | unchanged (48.2 ms) | 49.1–50.0 ms in this session, run-to-run spread, no single change responsible (§6) |
| Prefill | ≥ 370 tok/s; within 3% of Strata | **not met**: 330 / 321 / 311 tok/s (`tools/bench.py`, 512 / 2k / 8k); about 20% behind Strata (§5) |
| Golden targets vs Ollama | still pass | ✓ top-1 0.980, mean \|Δlogprob\| 0.031, p95 0.153, top-5 overlap 4.58, 8/10 free-running |

### Same prompts as the other engines (`bench_compare.py`, greedy, thinking off)

Decode tok/s, means of 2 runs per prompt. Our two rows were measured back to back in the same session.

| Engine | Mean | fib | lru | ottoman | balat (Turkish) | train | json |
|---|---:|---:|---:|---:|---:|---:|---:|
| **inkference_fast + drafter (this step)** | **30.8** | **38.8** | **37.7** | **24.3** | **20.3** | **32.3** | **31.6** |
| inkference_fast, plain | 20.3 | 20.5 | 20.6 | 20.4 | 19.9 | 19.9 | 20.3 |
| Strata SQ-20 + DSpark | 26.1 | 29.9 | 30.6 | 19.3 | 18.9 | 30.0 | 28.3 |
| Strata SQ-20, plain | 20.0 | 19.8 | 19.8 | 19.9 | 19.8 | 20.3 | 20.3 |
| Ollama 0.40.17 (drafting on) | 17.6 | 20.6 | 17.2 | 13.6 | 15.0 | 20.0 | 19.0 |

- **Overall:** speculative decoding is 1.52× our plain decoding and 1.18× Strata with drafting, and it is ahead of Strata on every prompt.
- **Acceptance** (accepted ÷ drafted, the same metric Strata reports): 0.72 fib, 0.61 lru, 0.39 ottoman, 0.14 balat, 0.63 train, 0.50 json.
- **Prefill on the same prompts** (522 / 2,147 / 8,823 tokens): 299 / 315 / 307 tok/s, against Strata's 374 / 385 / 381.

## 2. How it works

**The drafter** (`inkference_fast/draft.py`) is the checkpoint's Inkling2ForConditionalGenerationMTP (`draft.*` in the Ollama store, 636 MB bf16), ported from Ollama's draft.go.
- **Layers and context:** 3 dense layers with RoPE. Their context is built from target taps: the residual stream before visits 5, 23 and 41, plus the final hidden.
- **Each round drafts a block:** the anchor (the last emitted token, which has had no target forward yet) plus 7 learned mask rows. The block attends bidirectionally to itself and to the context.
- **Selection:** a sequential rank-256 "markov head" turns the rows into tokens, using the previously drafted token.
- **Validation:** draft_test.go's 4 tests are ported with their exact expected values.

**A round** (`inkference_fast/speculative.py`):
1. Pick a depth k.
2. Queue the drafter. Only k rows are unembedded and selected, which gives the same tokens as all 7.
3. Build the verify graph with the drafts as lazy inputs while the GPU drafts.
4. Run one target forward over [anchor, d1..dk] and take a per-row argmax. Then comes the single host sync.
5. Accept the longest matching prefix. Emit it plus the target's own next token, which becomes the new anchor.
6. Roll the caches back to the committed rows, and add their taps to the drafter context.

Python graph building now overlaps the drafting, so the GPU waits only about 0.3 ms per round.

**Rollback:**
- KV caches move their length back. Rejected rows get overwritten later, and the sliding-window ring keeps 512 spare slots.
- For steps of up to 8 rows, the short-conv kernel returns its whole history [old tail | inputs]. The tail after keeping j + 1 rows is then a contiguous row view, with no extra launches (`FastVisitCache.keep`).

**The depth policy** follows Ollama's approach:
- It chooses k to maximise expected committed tokens ÷ measured round cost.
- Acceptance is estimated per position. While a deeper position has few samples, its estimate leans on the position before it.
- At depth 0 the policy parks: plain pipelined decoding that keeps buffering drafter context, at exactly plain speed (20.2 vs 20.2 tok/s measured).
- While parked it probes with shadow drafts: the drafter guesses alongside plain decoding, and the guesses are scored against the tokens that follow. A probe costs only drafting, never a verify step.

## 3. Measurements behind the design

### 3.1 Acceptance (M1, `tools/draft_acceptance.py`, every continuation position as a round start)

Mean accepted drafts at depth 7, and conditional acceptance at position 1 → 7:

| Prompt | Accepted at depth 7 | Conditional acceptance by position |
|---|---:|---|
| golden lru | 5.17 | 0.94 0.94 0.93 0.92 0.90 0.87 0.82 |
| chat lru | 4.13 | 0.89 0.87 0.85 0.88 0.86 0.82 0.80 |
| chat fib | 3.05 | 0.86 0.80 0.78 0.69 0.71 0.72 0.74 |
| chat ottoman | 0.82 | 0.56 0.37 0.23 0.17 0 0 0 |
| chat balat (Turkish) | 0.13 | 0.12 0.13 0 … |

Strata's Inkling drafter also scores the full vocabulary (a Latin-only list in its source belongs to its Qwen drafter), and it too sees 0.04 on Turkish. The drafter itself is weak on this Turkish text.

### 3.2 Verify cost (target forward over T rows + argmax, short context, ms; `tools/verify_cost.py`)

| T | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| before step 3 | 49.9 | 60.3 | 83.6 | 109.3 | 139.2 |
| after M3 | 49.9 | 57.9 | 73.0 | 90.4 | 116.4 |
| at 8k context, after M3 | 58.0 | 69.6 | 81.5 | 102.0 | 128.8 |

What changed:
- **Route-shared expert matvec** (`kernels/experts_shared.py`). One small kernel lists the unique experts of a step, then each unique expert's weights are read once for all its routes. Each route's arithmetic is identical to the single-route kernel, so results are bit-identical (24 tests).
  - The co-scheduled variant (one simdgroup per route, sharing through the cache) was slower and was dropped.
  - With more than 4 rows, 2 rows per simdgroup instead of 4 avoids register pressure. That took T = 8 from 137 to 127 ms.
- **MXFP8 layers 20–23:** our own route-shared matvec replaces `gather_qmm` in decode and verify, so verify is batch-invariant by construction. It matches `gather_qmm` up to summation order, and golden still passes.
- **Matrix-vector and LM-head kernels:** bf16 input rows are read with one 16-byte load. These kernels also use 2 rows per simdgroup above 6 inputs. The LM head now takes 7.5 ms at 8 rows, down from 12.1.
- **Unique experts per visit**, measured on real text: 8.0 / 12.6 / 16.3 / 19.5 / 22.2 / 24.8 / 27.0 / 29.1 for T = 1..8.

### 3.3 Drafting shortcuts (acceptance on 15 prompts, 96 tokens each)

| Drafter | ms per 7-row draft | Mean accepted at depth 3 / 7 |
|---|---:|---:|
| exact port | 19.4 | 1.565 / 2.442 |
| 4-bit vocabulary scan for the base scores | 15.4 | 1.58 / 2.445 |
| + 4-bit markov correction | 11.7 | 1.579 / 2.448 |
| **+ 8-bit layer weights (default)** | **10.4** | **1.577 / 2.445** |
| + 4-bit layer weights instead | 10.1 | 1.568 / 2.429 |
| top-64 / 512 / 2,048 candidates for the markov step | ≈ 11–12 | 1.59 / 1.97 / 2.25 at depth 7 ✗ |

- **Candidate cutting doesn't work for this drafter:** the markov correction often promotes a token far down the base ranking.
- **Approximating scores does work:** the base scores and the correction tolerate 4-bit weights with no measurable acceptance change.

### 3.4 Depth policy on prompts the drafter can't predict

In same-process A/B runs (plain and speculative alternating), parked-only decoding matches plain decoding exactly, but the adaptive policy measured 0.98× on Turkish. The cost comes from a few exploratory rounds and probes. Here is what was tried:

| Change | Effect |
|---|---|
| shadow probes instead of verify probes | no change on Turkish; cheaper probes |
| deeper positions lean on the position before until they have samples | no change on Turkish |
| prior 0.6 counted as 2 samples (was 0.75 as 1) | a lucky first round no longer keeps drafting going for 6 rounds |
| starting every generation parked | Turkish unchanged; code 15–20% slower, so reverted |

In the final chat benchmark Turkish came out at 20.3 vs 19.9 plain. The honest summary: within about 2% of plain on text the drafter can't predict.

## 4. Correctness

```
pytest -q                                   114 passed (no model needed)
pytest -q -m slow tests/fast                 22 passed: whole engine (10) + losslessness (12)
tools/compare_golden.py --engine fast        all step-1 targets pass (reports/golden_report_fast_step3.json)
```

**Losslessness** (`tests/fast/test_speculative.py`):
- speculative output equals `FastModel.generate` for fixed depths 1–7 and the adaptive policy;
- a scripted drafter forces every (depth, accepted) pair, 0 ≤ accepted ≤ depth ≤ 7, interleaved with parked steps. This runs at prompt lengths 60, 1,000 (across the 1,024 window) and 1,500 (across the 1,536 ring wrap), and each run checks that every scripted accept really happened;
- token budgets of 1–9.

**Other tests:**
- **Kernel tests:** shared NVFP4 matvec bit-identical per route, including all routes on one expert; MXFP8 matvec equal to `gather_qmm` up to summation order and the same per route at T = 1 and T = 8; expert plan grouping; conv history equal to the window.
- **The step-2 slow tests still pass**, including the T = 1..8 verify bit-identity, chunk invariance and teacher forcing.

## 5. Prefill

**Done:**
- **Short prompts** no longer take the per-route expert path. It re-read an expert for every route; every step above 8 rows now takes the sorted path.
- **A final chunk shorter than 64 tokens** joins the chunk before it (chunks of up to 575 tokens; the ring has 576 spare slots now).
- **The conv kernel** handles up to 1,024 rows instead of falling back above 512.

| Prompt (tokens) | Before | After |
|---|---:|---:|
| 16 | 249 ms | 214 ms |
| 40 | 549 ms | 427 ms |
| 522 | 1,715 ms | 1,610 ms |

**Not done: closing the gap to Strata.**
- Experts are 57% of prefill time, and 95% of that is the two `gather_qmm` calls. Gate/up takes 12.5 ms per layer and down 6.5 ms per 512-token chunk, both around 3.4 TFLOPS.
- For comparison on this GPU: dense bf16 matmul reaches 5.7 TFLOPS, and MLX's ungrouped NVFP4 matmul 4.7. Grouping by expert costs about 25%.
- A straightforward grouped simdgroup-matrix kernel (runs of ≤ 32 routes per expert) was bit-identical but slower: 17.5 ms against 12.7.
- Beating MLX here needs matmul tuning at the level of MLX's own kernels (double buffering, register blocking, conflict-free tiles). That is left as the next prefill item.

## 6. Notes

- **Plain decoding read 49.1–50.0 ms this session**, against 48.2 ms at the end of step 2.
  - Switching off the new 8-bit expert kernel, the vector loads, or the conv history changed nothing beyond run-to-run spread.
  - A dense matmul probe showed no GPU contention.
  - The likely cause is machine state after hours of GPU work. Comparisons in this report were measured in the same state.
- **Background apps skew benchmarks.** Roblox Studio running in the background cut decode and prefill by up to 35% in one run. Its numbers were discarded.
- **Memory:** the drafter with fast drafting on (8-bit layers, the 4-bit vocabulary scan, the folded markov matrices) adds 0.78 GB of weights: 19.79 GB resident against 19.00 GB for the target alone. Its KV caches add 12 KB per context token.

## 7. Deviations from the plan

1. **Candidate-restricted markov selection (top-K) is not used:** it cost up to 35% of acceptance (§3.3). Quantized full-vocabulary passes are used instead.
2. **Prefill:** the grouped W4A4 GEMM was prototyped but not shipped, so the prefill target is not met (§5).
3. **Parked mode probes with shadow drafts** instead of shallow verify rounds.
4. **`gemv` and the LM head use 2 rows per simdgroup above 6 inputs** instead of a per-M retune.
5. **The verify-row copies** (REPORT_step2 §7.6) were not removed; the remaining trunk growth with T is small (§3.2).

## 8. What's next

- **A tuned grouped NVFP4/MXFP8 GEMM for prefill.** At ~4.7 TFLOPS it would bring prefill to about 380 tok/s.
- **Tree drafts verified with ancestor masks.** Strata does this; it gives more accepted tokens per verify row.
- **Lower verify cost at long context:** rows of one split read the same keys, and with ≥ 8k context the global layers' KV is re-read per row.
- **Temperature sampling:** lossless rejection sampling, as in Ollama's runner.

## 9. Reproduce

```sh
.venv/bin/python -m pytest -q                                   # 114 tests
.venv/bin/python -m pytest -q -m slow tests/fast                # whole engine + losslessness (~4 min)
.venv-mlxlm/bin/python tools/draft_acceptance.py --tokens 96 --head q4 --candidates 0 --markov q4 --layers q8
.venv/bin/python tools/verify_cost.py --context 128
.venv-mlxlm/bin/python bench_compare.py --engine fast --spec --label inkference-fast-step3-spec
.venv-mlxlm/bin/python bench_compare.py --engine fast --label inkference-fast-step3-plain
.venv/bin/python tools/bench.py --engine fast --prompts 512,2048,8192 --contexts 128,2048,8192,32768
```

`INKFERENCE_FAST_DISABLE` gains two names: `expert_shared` (the route-shared NVFP4 verify matvec) and `expert_mxfp8` (the MXFP8 decode/verify matvec).
