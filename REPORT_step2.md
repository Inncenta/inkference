# Step 2 report: fast plain decoding and prefill for Inkling 2 Mini

Plan: `~/.claude/plans/smooth-kindling-nova.md`, approved with these choices:
- plain speed first, with speculative decoding left for step 3;
- Python plus custom Metal kernels (`mx.fast.metal_kernel`);
- faithful W4A4 numerics (the model's official 4-bit activations);
- contexts up to 32k.

The new engine is `inkference_fast/`. `inkference_ref/` from step 1 is unchanged and remains the oracle.

## 1. Results

| | Target | Result |
|---|---|---|
| Decode, short context | ≤ 50 ms/token (≥ 20 tok/s); stretch ≤ 45 ms | **48.2 ms (20.7 tok/s)** ✓; stretch not reached |
| Decode, 32k context | ≤ 60 ms/token | **57.3 ms (17.5 tok/s)** ✓ |
| Prefill, 512–8k tokens | ≥ 300 tok/s | **335 / 327 / 316 tok/s** at 512 / 2k / 8k ✓ |
| Golden targets vs Ollama | the step-1 targets | all pass ✓ (§3) |
| Agreement with `inkference_ref` | mean \|Δlogprob\| ≤ 0.03, top-1 ≥ 0.97 | 0.029 and 0.980 ✓ |

Plain decoding is **1.8× faster than step 1** (88 → 48 ms per token). In the same chat benchmark it is slightly
faster than Strata without drafting (20.7 vs 20.0 tok/s), and it keeps the 4-bit activation quantization that
Strata skips. Prefill is 2.5× step 1 but still about 20% behind Strata.

### Benchmark (`tools/bench.py`, `reports/bench_fast_step2_final.json`)

| Context | Decode ms/token | tok/s |
|---:|---:|---:|
| 128 | 48.2 | 20.7 |
| 2,048 | 50.0 | 20.0 |
| 8,192 | 51.4 | 19.4 |
| 32,768 | 57.3 | 17.5 |

| Prompt length | Prefill tok/s |
|---:|---:|
| 512 | 335.3 |
| 2,048 | 326.8 |
| 8,192 | 316.0 |
| 32,768 | 283 (`reports/bench_fast_long.json`, measured before M5; M5 did not slow prefill at 512–8k) |

- Load takes 5.1 s; peak memory is 21.3 GB.
- Measured on an idle machine. Run-to-run noise is then about ±0.5 ms. Other GPU work during a run, or
  sustained load just before it, shifts the results more (see the chat benchmark below).
- Prompts are real code (the vendored reference sources). Decode time is the median gap between consecutive
  greedy tokens.

### Same prompts as the other engines (`bench_compare.py --table results/*.json`)

Chat prompts with thinking off, greedy decoding. The prompt rendering is identical to Strata's (same token
counts).

| Engine | Decode, mean of 6 prompts | Prefill p512 / p2k / p8k (tok/s) |
|---|---:|---:|
| **inkference_fast (this), W4A4, no drafting** | **20.7 tok/s** | 292 / 312 / 310 |
| Strata SQ-20, no drafting (no activation quantization) | 20.0 | 374 / 385 / 381 |
| Strata SQ-20 with DSpark drafting | 26.1 | 368 / 383 / 378 |
| mlx-lm PR #2086 port with its kernels (W4A16) | 19.0 | 311 / 345 / 347 |
| Plain MLX ops (W4A16) | 18.3 | 268 / 223 / 188 |
| Ollama 0.40.17 (drafting always on) | 17.6 | 186 / 194 / 186 |

- Our decode speed is the same on every prompt (20.7 tok/s on all six). Engines that draft vary with how
  predictable the text is: Strata with DSpark ranges from 18.9 tok/s (Turkish) to 30.6 (code).
- Prefill here is lower than in `tools/bench.py` (292 vs 335 tok/s at ~512 tokens). The chat prompts end in a
  partial chunk (522 = 512 + 10 tokens), and a short chunk runs at small-batch efficiency.
- Measure on an idle machine. Run right after minutes of sustained GPU load, the same code measured up to 20%
  lower prefill (251 tok/s at p2k), while decode was unaffected.

### How we got here

Decode at context 128 and 2k in ms/token; prefill at 512 tokens in tok/s. Values marked ~ were measured
during development and not saved.

| Stage | Decode | Decode at 2k | Prefill |
|---|---:|---:|---:|
| `inkference_ref` (step 1) | 88.0 | | 132 |
| M1: fused 4-over-6 and MXFP8 quantizers; top-k routing kernel; bf16 LM head with fused argmax; pipelined decode loop | 61.1 | 72.1 | 166 |
| M2: expert epilogues (`swiglu_quantize`, `expert_sum`) | 59.3 | 70.6 | 185 |
| M3: one fused input GEMV, attention prep, split-K decode attention, in-place KV caches | 58.0 | 61.6 | 185 |
| M3: fused glue (`mix_norm`, message gates, conv + residual) | 57.0 | 60.4 | 199 |
| M3: finer attention splits (32 keys per split instead of 256) | ~53.6 | | |
| M3: custom NVFP4 expert matvec | 52.1 | 55.4 | 204 |
| M3: message gates spread over many threadgroups; one reduction round in `mix_norm` | ~49.4 | | |
| M4: MXFP8 layers on the sorted prefill path | | | 305 |
| M4: flash relative attention for prefill | | | 332 |
| M4: decode attention keeps 8 keys in flight | 48.7 | 50.5 | 332 |
| M5: batch-invariant router and attention splits (§3) | 48.8–49.2 | 50.6 | 332 |
| M5: no placeholder fills or index copies (~1,890 → ~1,220 launches per token, §2) | 48.2 | 50.0 | 335 |

## 2. Where the time goes

One decode step reads about 5.4 GB at short context:

| What is read | Per token |
|---|---:|
| bf16 attention projections (48 visits × 54 MB) | 2.58 GB |
| Experts (44 NVFP4 visits × 8 × 4.5 MB; 4 MXFP8 visits × 8 × 8.2 MB) | 1.84 GB |
| bf16 unembed | 0.92 GB |
| Router, message gates, convs, norms | < 0.1 GB |
| KV cache at context 128 / 32k | ≈ 0 / 1.24 GB |

- At 48 ms that is about 112 GB/s, roughly 75% of the M3 Pro's 150 GB/s.
- The kernels themselves stream at 120–128 GB/s (GEMV, expert matvec, decode attention), which accounts for
  about 43 ms.
- The rest is gaps between dependent launches and the small glue kernels.
- At 32k context, the 8 global-attention visits read 1.07 GB of KV, plus 0.17 GB for the local visits. That
  matches the measured +9 ms over context 128.

**Launches.** Counted from the exported graph of one decode step (`mx.export_to_dot`), excluding views:

| Primitive | Per token | |
|---|---:|---|
| Custom kernels | 976 | about 20 per layer visit, mostly a dependent chain |
| KV-cache slice writes | 96 | |
| RMS norms and their weight multiply (MLX ops, mostly in the message gates) | 102 | |
| Everything else | ~50 | |
| **Total** | **~1,220** | was ~1,890 before the M5 cleanup |

The cleanup removed about 670 launches that changed nothing:
- 353 fills: a fresh `mx.zeros((1,))` placeholder for unused kernel inputs on every call;
- 237 copies: in MLX, integer indexing such as `x[0]` or `x[:, i]` is a gather, not a view;
- 79 small ops: the per-step tau computation of the global layers, and casts.

Removing them saved only ~0.4 ms, so independent tiny launches cost well under 1 µs each. The overhead that
matters is the chain of ~976 dependent kernels: each waits for the previous one, which costs several µs.

## 3. Correctness

### Golden comparison vs Ollama 0.40.17 (`reports/golden_report_fast_step2.json`)

| Aggregate | `inkference_ref` (step 1) | `inkference_fast` | Target |
|---|---:|---:|---|
| Top-1 agreement | 0.982 | 0.980 | ≥ 0.97 ✓ |
| Agreement where Ollama's margin ≥ 0.1 | 0.9885 | 0.984 | ≥ 0.98 ✓ |
| Mean / p95 / max \|Δlogprob\| | 0.029 / 0.150 / 0.433 | 0.031 / 0.153 / 0.438 | ≤ 0.05 / ≤ 0.20 ✓ |
| Top-5 overlap | 4.57 | 4.58 | ≥ 4.5 ✓ |
| Free-running cases matching ≥ 16 tokens | 7/10 | 8/10 | ≥ 7 ✓ |

| Case | Top-1, ref / fast | Mean \|Δlogprob\|, ref / fast | Free-run match, ref / fast |
|---|---:|---:|---:|
| balat (Turkish) | 44 / 45 of 48 | 0.071 / 0.056 | 16 / 23 |
| capital | 47 / 48 | 0.045 / 0.044 | 7 / 7 |
| fib | 48 / 47 | 0.015 / 0.019 | 38 / 38 |
| french | 48 / 47 | 0.024 / 0.027 | 48 / 21 |
| json | 48 / 48 | 0.023 / 0.030 | 48 / 48 |
| long_1500 | 32 / 32 of 32 | 0.003 / 0.002 | 32 / 32 |
| long_9000 | 31 / 32 of 32 | 0.025 / 0.019 | 32 / 23 |
| lru | 48 / 47 | 0.018 / 0.026 | 48 / 33 |
| ottoman | 47 / 45 | 0.032 / 0.044 | 7 / 7 |
| train | 47 / 48 | 0.027 / 0.033 | 11 / 48 |

The fast engine vs the reference on the same 448 teacher-forced positions (`tools/compare_reports.py`):
- mean \|Δlogprob\| 0.029, p95 0.150, max 0.31;
- the same argmax at 98.0% of positions.

That distance is as large as the reference's own distance to Ollama. It is the batch-shape noise found in step 1
(REPORT_step1 §9): different kernels round differently, the per-layer bf16 rounding of the residual stream
amplifies it, and MoE routing flips at near-ties. Free-running matches move in both directions for the same
reason (train 11 → 48, french 48 → 21).

### Tests

```
pytest -q                            86 passed (31 reference + 55 fast-path kernel tests), no model needed
pytest -m slow -s tests/fast         10 passed in 2 min: the whole fast engine
pytest -m slow -s --ignore=tests/fast  4 passed in 3.3 min: the reference engine (step 1)
```

**Kernel tests** check each kernel against its `inkference_ref` op:
- **bit-identical:** the activation quantizers; the short convs, also when a sequence is processed in chunks
  through the conv tails; the expert epilogues; the NVFP4 expert matvec, also for a whole expert block;
- **`route_topk`:** the same experts are chosen; weights are equal up to the last bits;
- **GEMV, LM head, attention prep:** within bf16 rounding (≤ 8e-3 relative);
- **decode attention:** ≤ 1e-2 on bf16 outputs, covering the window edge, ring wrap-around and 1–8 splits;
- **flash prefill attention:** relative L2 error below 1e-3.

**Slow tests** run the whole model:
- the golden targets above;
- verify vs single-token decoding: bit-identical (next subsection);
- the same 1,300-token prompt in chunks of 512, 256 and 97: same argmax, top-5 overlap 5;
- decode steps vs teacher forcing: same argmax at 10/10 positions; every token above e^-5 (0.7%) within
  0.12 nats;
- the pipelined `generate()` emits the same tokens as a plain synchronous loop;
- no NaN or Inf at any of the 48 visits.

A fixture guard refuses to load a second model while one is still in memory, because two do not fit in
36 GB. That is why the reference and fast-engine slow tests run in separate pytest invocations.

### Batch invariance (prerequisite for step 3)

Speculative decoding checks k drafted tokens with one forward pass over k + 1 rows. Greedy speculative
decoding is lossless only if that pass computes every row exactly as plain decoding would.

The decode/verify path (up to 8 rows) now does this: a forward over T rows reproduces T single-token steps bit
for bit. `test_fast_verify_matches_single_decode` checks T = 3 and 8 at positions 60, 200, 1020 and 1300.

This needed two fixes in M5. Before them, at position 60 all 8 rows differed (logits up to 2.8 apart; a variant
run also flipped an argmax), and at position 200 three rows differed.
1. **Router.** MLX's matmul picks its kernel, and with it the summation order, by row count. The router now
   uses the fixed-order GEMV kernel with fp32 output. It reads the bf16 weights the checkpoint stores, which
   is exact and half the bytes of the reference's fp32 copy.
2. **Attention splits.** The number of key splits came from the step's last row, so a verify row could be
   split differently from the same row in plain decoding. Each row now picks its split count from its own key
   span, inside the kernel. Splits a row doesn't need stay empty and merge as exact zeros.

Neither change costs speed. In an A/B run the router GEMV measured the same as MLX's matmul (48.8 vs
48.7–48.8 ms), and decode speed after both changes was unchanged.

## 4. What was built

| File | Lines | Purpose |
|---|---:|---|
| `inkference_fast/model.py` | 300 | `FastModel`: the `InklingModel` API plus `prefill_hidden`, `next_token`, `generate`, `generate_from`; fused expert path; weight preparation at load |
| `inkference_fast/layer.py` | 95 | `FastDecoderLayer`: one layer visit with the residual glue fused |
| `inkference_fast/attention.py` | 142 | `FastAttention`: decode/verify through the kernels, prefill with flash attention; input projections concatenated per layer |
| `inkference_fast/cache.py` | 79 | in-place KV caches. Sliding-window layers use a ring of window + 512 slots; global layers grow in 4k steps |
| `inkference_fast/kernels/*.py` | 1,437 | 10 kernel modules, listed below |
| `tests/fast/*.py` | 506 | 55 kernel tests and 10 slow whole-model tests |
| `tools/bench.py` | 108 | prefill and decode benchmark at several lengths, `--engine ref\|fast` |
| `tools/compare_reports.py` | 19 | position-by-position comparison of two golden reports |
| `tools/compare_golden.py`, `bench_compare.py` | | gained `--engine fast` |

Every kernel can be switched back to the reference ops for A/B tests and bisection:
`INKFERENCE_FAST_DISABLE=name,...` or `=all`. The names are `gemv`, `router_gemv`, `attention_decode`,
`flash_attention`, `short_conv`, `glue`, `route_topk`, `expert_qmv`, `expert_epilogue` and `lm_head`.

| Kernel | Replaces | Numerics | Notes |
|---|---|---|---|
| `nvfp4_quantize` | ~30 graph ops of the 4-over-6 activation quantizer | bit-identical | port of Ollama's kernel; 19–36× faster at prefill shapes |
| `mxfp8_quantize` | MXFP8 activation fake-quantization | bit-identical | one thread per 32-value block |
| `route_topk` | ~9 ops: sigmoid, bias, top-8, normalization | same experts; weights equal to the last bits | one simdgroup per token |
| `gemv` | 7 projection matmuls per visit → 1; also the output projection and the router | fp32 accumulation in a fixed order | up to 3 input groups per launch; batch-invariant; bf16 or fp32 output |
| `lm_head_logits`, `lm_head_argmax` | fp32 unembed matmul (1.84 GB/token) | fp32 accumulation | reads bf16 weights (0.92 GB); argmax fused, softcap skipped since it is monotonic |
| `short_conv`, `short_conv_residual` | ~8 ops per conv, 4 convs per visit | bit-identical | static and dynamic convs; residual add fused |
| `attention_prep` | L2 clips of q, k and r; RMS of v | within bf16 rounding | one launch |
| `relative_attention_decode` + `attention_merge` | dense bias + SDPA | fp32 online softmax | split-K at 32 keys per split (≤ 64 splits); each K/V read serves 3 query heads; bias table in threadgroup memory; 8 keys in flight; gate fused into the merge; per-row splits |
| `flash_relative_attention` | dense [H, T, S] bias + SDPA in prefill | half-precision tiles, fp32 accumulation | port of mlx-lm's kernel, with fp32 output; 3.5–4× faster; no O(T·S) bias memory |
| `expert_qmv_nvfp4` | MLX `gather_qmm` at decode | bit-identical | branch-free E2M1/E4M3 decoding; ~120 GB/s vs ~105 |
| `swiglu_quantize_nvfp4/mxfp8` | ~16 ops: outer scale, bf16 roundings, softcapped SwiGLU, route weight, quantization of the down input | bit-identical | |
| `expert_sum_nvfp4/mxfp8` | per-route outer scale, rounding and sum | bit-identical | |
| `mix_norm` | depth-wise residual attention (~12 ops) plus up to 3 RMS norms | fp32 reduction order | one reduction round; 512 threads per row |
| `gate_down`, `gate_apply` | loop message gates | fp32 reduction order | spread over many threadgroups |

## 5. Findings

1. **Launch latency dominates small kernels.** Each dependent kernel launch costs about 9 µs in MLX, so a
   kernel that runs on a single threadgroup is latency-bound however little work it does. The first
   message-gate kernel took ~190 µs per call for exactly this reason; spreading it over many threadgroups
   fixed it. Independent launches are cheap: removing 670 of them saved only ~0.4 ms (§2). The lever is the
   length of the dependent chain, so the next gains come from fusing consecutive kernels.
2. **Decode attention is latency-bound too.** With one threadgroup per KV head, a split has only 8
   threadgroups.
   - Splitting the keys finely (32 per split instead of 256) saved about 4 ms/token.
   - Issuing 8 keys' loads before using any of them raised K/V streaming from ~72 to ~128 GB/s at 32k.
3. **Expert matvec.** Decoding E2M1 and E4M3 with bit tricks (no lookup table, no branches) reached
   ~120 GB/s, against ~105 GB/s for MLX's `gather_qmm`, with identical results.
4. **MXFP8 prefill.** Ollama sends MXFP8 layers through the unsorted path. For a 512-token chunk that re-reads
   a 12 MB expert for each of ~4,096 routes, about 50 GB per visit. The sorted path gave +54% prefill.
5. **Pipelined decode loop.** Building the next step's graph while the GPU runs the current one hides about
   10 ms of Python per token.
6. **Faithful numerics are not what limits speed.** W4A4 adds two cheap quantization passes per visit, and
   plain decoding still matches Strata, which skips activation quantization.

## 6. Deviations from the plan

1. **MXFP8 layers also use the sorted (grouped) prefill path.** Ollama uses it for NVFP4 layers only. MXFP8
   sums are not order-exact, so results change at the rounding level. It gave +54% prefill.
2. **Flash prefill attention uses half-precision tiles** for Q, K, V and the probabilities, with fp32
   accumulation. Its relative error is about 2e-4 against the reference's fp32 attention, well within the
   golden targets.
3. **Routing weights are computed as sigmoid / sum** instead of softmax of log-sigmoid. The selected experts
   are identical; weights can differ in the last bits.
4. **Decode projections are not padded to 8 rows** as in Ollama. The padding exists to give each row the same
   arithmetic at any row count, and our GEMV already does that.
5. **Residual blocks are not pre-normalized when stored** (the mlx-lm trick in the plan). `mix_norm` computes
   the norms and dot products in a single reduction round instead.
6. **The plan's `short_gather_qmm` with route sharing was not built.**
   - Decode uses a per-route NVFP4 matvec; the 4 MXFP8 visits stay on MLX's `gather_qmm`.
   - With one row, all 8 routes use different experts, so sharing only matters for verify. It moves to step 3.
7. **`tools/profile_decode.py` was not added.** Profiling was done ad hoc: isolated kernels at decode shapes,
   and A/B runs with `INKFERENCE_FAST_DISABLE`.
8. **Cache rollback was not built.** The plan listed it as a step-3 prerequisite; see §7.
9. **The stretch target (≤ 45 ms) was not reached.**

## 7. Notes for step 3 (DSpark speculative decoding)

**Ready:**
- The verify pass (up to 8 rows) is bit-identical to plain decoding.
- `FastModel.forward` already runs 1–8 rows through the decode kernels.
- Caches can be cloned.

**To build:**
1. **The DSpark drafter.** It ships in the checkpoint; Ollama's version is
   `reference/ollama-v0.40.17-inkling2/draft.go`. For reference, Strata's DSpark gets acceptance 0.56–0.64 on
   code and English prompts but 0.04 on the Turkish prompt.
2. **Cache rollback after a partial accept.**
   - KV caches only need their length reset. Rejected positions are overwritten by the next step, and the
     ring's 512 spare slots keep the window intact.
   - The 4 conv tails per visit must be rebuilt for the accepted position from the verify step's conv inputs.
3. **Route sharing in the verify expert matvec.** With k + 1 rows, many routes share experts. Reading each
   unique expert once per step decides the verify cost: in Strata's model each extra unique expert costs about
   1.85 ms.
4. **A custom MXFP8 decode matvec**, so the whole verify path is invariant by construction. MLX's
   `gather_qmm` was invariant in every test, but nothing guarantees it.
5. **A shorter kernel chain.** Fusing the router with top-k, the convs with attention prep, and the expert sum
   with the FFN conv and residual (as Strata does) shortens the ~20-kernel chain per visit. That helps plain
   and speculative decoding alike.
6. **No copies for verify rows.** With more than one row, the decode path slices the fused projection output
   into strided column ranges (q, r, gate, sink, k, v). The kernels need row-contiguous inputs, so MLX
   copies them first. Passing the whole output plus column offsets, as the GEMV and message-gate kernels now
   do for their inputs, would remove those copies.

## 8. Reproduce

Ollama and Strata must not hold the model: each needs about 20 GB, and `from_ollama` refuses to load
otherwise.

```sh
.venv/bin/python -m pytest -q                                    # 86 tests, no model needed
.venv/bin/python -m pytest -q -m slow -s tests/fast              # fast engine, whole model (~2 min)
.venv/bin/python -m pytest -q -m slow -s --ignore=tests/fast     # reference engine (~3.5 min)
.venv/bin/python tools/bench.py --engine fast --prompts 512,2048,8192 --contexts 128,2048,8192,32768
.venv/bin/python tools/compare_golden.py --engine fast --out reports/golden_report_fast_step2.json
.venv/bin/python tools/compare_reports.py reports/golden_report.json reports/golden_report_fast_step2.json
.venv-mlxlm/bin/python bench_compare.py --engine fast --label inkference-fast-step2   # needs transformers
INKFERENCE_FAST_DISABLE=expert_qmv .venv/bin/python tools/bench.py --contexts 128   # A/B one kernel
```
