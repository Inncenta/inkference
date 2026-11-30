# Step 1 — Inkling 2 Mini reference implementation in MLX (Python)

You are building the first piece of a custom inference engine for **Inkling 2 Mini** (Thinking Machines,
26.4B params, 5.4B active, MoE + looped layers, native NVFP4) on Apple Silicon.

**Goal of this step:** a *correct, readable* MLX-Python implementation of the text model that
1. loads weights **directly from Ollama's local model store** (no download, no conversion),
2. reproduces Ollama's outputs (Ollama v0.40.17 is our golden reference), and
3. comes with a test suite and a golden-data harness that later, optimized engines will be checked against.

Correctness first. **Do not optimize** beyond avoiding pathological slowness. Later steps will replace hot
paths with custom Metal kernels and compare them against *this* implementation, so clarity and faithful
numerics matter more than speed.

Your work will be reviewed. The review checks: faithfulness to the reference numerics (dtype casts in the
right places), meaningful tests (not tautological), memory safety, golden-data metrics, and code clarity.

---

## 0. Hard constraints — read first

- **Machine:** MacBook Pro, Apple M3 Pro (18-core GPU), **36 GB unified memory**, macOS (Darwin 25).
- **Memory:** the model weights are ~20 GB. **Ollama, when it has the model loaded, uses ~22 GB.** Never run
  the MLX model while Ollama has `inkling-2-mini` loaded, or the machine will swap to death.
  - Capture golden data first (needs Ollama), then unload it:
    `curl -s http://127.0.0.1:11434/api/generate -d '{"model":"inkling-2-mini","keep_alive":0}'`
    and confirm `ollama ps` lists nothing.
  - `InklingModel.from_ollama()` must call a guard that queries `GET http://127.0.0.1:11434/api/ps` and
    **raises** if `inkling-2-mini` is loaded. If Ollama isn't running, the guard passes.
- **Disk:** only ~24 GB free. **Do not download model weights** (no Hugging Face checkpoints, no
  mlx-community conversions), and **do not write converted or dequantized weights to disk.**
- **Never dequantize whole expert banks** (that's 24.5B params, ~49 GB in bf16). Use `mx.gather_qmm` on the
  packed tensors. Never materialize a `[sequence, vocab]` logits matrix for long sequences.
- **Do not modify** anything under `reference/` or the existing `bench_ollama.py`.
- **Python environment** (system Python is 3.14; use 3.12 with uv):
  ```bash
  cd /Users/eymenoguzergun/inkling
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python "mlx==0.32.4" "tokenizers==0.23.3" numpy pytest
  ```
  Put these pins in `pyproject.toml`.
- No network access is needed except to the local Ollama at `127.0.0.1:11434`.

---

## 1. Facts already verified on this machine (don't re-derive; do assert them in code/tests)

### 1.1 Model config (`config.json` → `text_config`)
| field | value | field | value |
|---|---|---|---|
| num_hidden_layers | 24 | hidden_size | 2304 |
| num_attention_heads / num_key_value_heads | 24 / 8 | head_dim | 128 |
| n_routed_experts / num_experts_per_tok | 128 / 8 | intermediate_size (per expert) | 1152 |
| n_shared_experts | 0 | route_scale | 8.0 (router `use_gate_bias`: true) |
| local_layer_ids (sliding window) | all except **5, 11, 17, 23** | sliding_window_size | 1024 |
| d_rel / rel_extent | 16 / 1024 | sconv_kernel_size | 4 |
| qk_l2_clip_threshold | 22.627416997969522 | rel_l2_clip_threshold | 8.0 |
| log_scaling_alpha / log_scaling_n_floor | 0.1 / 8192 | rms_norm_eps | 1e-6 |
| mlp_gate_softcap / mlp_up_softcap | 4.0 / 25.0 | final_logit_softcapping | 30.0 |
| n_layers_per_attn_res_block | 6 | attn_res_normalize_values | true |
| loop_config | core_start 6, core_end 18, num_passes 3, gate_rank 64 | vocab_size / unpadded_vocab_size | 201024 / 200058 |

**Execution plan = 48 layer visits**, in this order: layers `0..17` (pass 0), `6..17` (pass 1),
`6..17` (pass 2), then `18..23`. Every visit has **its own** KV cache and conv caches; all passes of a
physical layer share its weights. Residual-block boundaries are at physical layer `% 6 == 0`.
Global (full-attention) layers: 5, 11, 17, 23. Loop-core layers 6..17 carry `controllers.*` (message gates).

### 1.2 Where the weights are and how they're stored
- Manifest: `~/.ollama/models/manifests/registry.ollama.ai/library/inkling-2-mini/latest` (JSON).
  `layers[]` entries have `mediaType`, `digest`, `size`, `name`.
  - `application/vnd.ollama.image.tensor`: `name` is the tensor name. The blob path is
    `~/.ollama/models/blobs/<digest with ':' replaced by '-'>`. Each blob is a **safetensors file**.
  - `application/vnd.ollama.image.json`: config files, with `name` = `config.json`, `tokenizer.json`,
    `tokenizer_config.json`, `generation_config.json`, `hf_quant_config.json`, `processor_config.json`,
    `draft/config.json`.
- Loading works with stock MLX: `mx.load(blob_path, format="safetensors")` returns a dict.
  **Expert-bank blobs contain two tensors** (`<name>` and `<name>_scale`).
  Use the keys exactly as `mx.load` returns them. The blobs keep the publisher's names, e.g.
  `model.llm.layers.0.attn.q_l2_clip.scale` (bf16 `[24,128]`) and `...rel_l2_clip.scale` (bf16 `[24,16]`).
  (Ollama's Go loader renames these to `_scale` internally, so `weights.go` says `q_l2_clip_scale`. Don't copy
  that rename.)
- Load only `model.llm.*`. Skip `model.visual.*` (vision) and `draft.*` (speculative-decoding drafter).
- Expert banks:
  | layers | tensors | dtype / shape |
  |---|---|---|
  | 0–19 (NVFP4) | `mlp.experts.w13_weight` / `_scale` | U32 `[128,2304,288]` / U8 `[128,2304,144]` (E4M3 scale per 16) |
  | | `mlp.experts.w2_weight` / `_scale` | U32 `[128,2304,144]` / U8 `[128,2304,72]` |
  | | `..._weight_amax` | F32 `[128]` (per-expert amax) |
  | | `..._weight_outer_scale_denominator` | F32 `[1]`, value **2688.0** (= 6 × 448) |
  | 20–23 (MXFP8) | `w13_weight` / `_scale` | U32 `[128,2304,576]` / U8 `[128,2304,72]` (E8M0 scale per 32) |
  | | `w2_weight` / `_scale` | U32 `[128,2304,288]` / U8 `[128,2304,36]`; no amax/denominator |
- `w13` output rows are **interleaved**: gate = even rows (0,2,4,…), up = odd rows. That's Ollama's
  `splitGateUp`. (The Hugging Face PyTorch code uses `chunk(2)` because its parameter layout differs from
  the raw checkpoint. Don't follow it for this.)
- Everything else is BF16, except F32: `attn_res.*` queries, `middle_cycle_cross_pass_{queries,kv_queries}`
  `[24,2304]`, and `mlp.gate.bias` `[128]`.

### 1.3 Verified MLX 0.32.4 calls
```python
y = mx.gather_qmm(x, W, S, None, rhs_indices=idx, transpose=True, group_size=16, bits=4, mode="nvfp4")  # layers 0-19
y = mx.gather_qmm(x, W, S, None, rhs_indices=idx, transpose=True, group_size=32, bits=8, mode="mxfp8")  # layers 20-23
w = mx.dequantize(W[e], S[e], None, group_size=16, bits=4, mode="nvfp4")  # for tests only, a few experts at a time
```
- `gather_qmm` matches `x @ dequantize(W[e]).T` to ~3e-3 relative.
- Packing: 8 E2M1 nibbles per uint32, low nibble first. A manual NumPy decode equals `mx.dequantize` exactly.
- `mx.to_fp8`, `mx.from_fp8`, `mx.fast.metal_kernel`, and
  `mx.fast.scaled_dot_product_attention(..., mask=..., sinks=...)` all exist.

### 1.4 Tokenizer
- `tokenizers.Tokenizer.from_file(<tokenizer.json blob path>)` reproduces Ollama's raw-mode token counts.
  **Ollama raw mode adds no BOS.**
- Byte-level BPE. Map a token's raw bytes to its id via the GPT-2 `bytes_to_unicode()` table, then
  `tokenizer.json["model"]["vocab"]`. Verified: `b" Paris"→152717`, `b"."→13`, `b"\n\n"→68014`.
  Special tokens come from `added_tokens` (by content string).
- EOS = 200006 `<|content_model_end_sampling|>`. Also `<|endoftext|>` = 199999,
  `<|begin_of_text|>` = 200028. Only the first 200058 logits are real.

### 1.5 Ollama API (golden source)
- `POST /api/generate` with `"raw": true, "logprobs": true, "top_logprobs": 5` returns
  `logprobs: [{token, logprob, bytes, top_logprobs: [{token, logprob, bytes}, ...]}, ...]` plus
  `prompt_eval_count`.
- It returns **no token ids**, no `context`, and has no tokenize endpoint, so ids must be reconstructed from
  `bytes`.
- Ollama always runs speculative decoding for this model, using its built-in drafter. It can't be disabled
  through request options or a Modelfile parameter. At temperature 0 the emitted tokens are still the target
  model's argmax.

---

## 2. Reference sources (already in the repo) and their authority

1. **`reference/ollama-v0.40.17-inkling2/*.go` — THE numerics and structure spec.** This is the code that
   produced our golden data. Read `config.go`, `model.go`, `attention.go`, `conv.go`, `experts.go`,
   `residual.go`, `projection.go`, `weights.go`, and the `*_test.go` files.
2. **`reference/ollama-v0.40.17-mlx-kernels/*.go`** — Ollama's custom MLX kernels (fast paths). Wherever
   Ollama's code (in either directory) has a fast custom-kernel path **and** a pure-graph fallback,
   **port the fallback**:
   - `nvfp4_activation.go`: `quantizeNVFP4Blocks` + `roundE2M1` (the Metal kernel there is the same math).
   - `residual.go`: `mixResiduals` graph path (not `BlockResidualMix`).
   - `attention.go`: `relativeBiasGraph` + `relativeWindowSDPA` semantics (not `RelativePositionAttention*`
     / `RelativePositionDecodeBias`).
   - `experts.go`: plain `GatherQMM` (not `GatherNVFP4QMV/QMM`). Plain `Linear` instead of the packed
     controller / `CompactOutput` / `MatmulBF16Weight` paths.
   - `projection.go` pads ≤8-row inputs to 8 rows only to keep decode and verify numerics identical.
     **Do not replicate it** in this step; just mention it in the report.
3. **`reference/transformers-inkling2_loop/modeling_inkling2_loop.py`** — official PyTorch implementation.
   Use it as a semantic cross-check. Known layout difference: gate/up split, see 1.2.
4. **`reference/mlx-lm-pr2086/*.py`** — community MLX port. Useful for MLX idioms, **but not the numerics
   spec**: it skips activation quantization (W4A16) and applies routing weights after the down projection.

Port map (keep this structure; put `# port of <file>:<func>` in each ported function's docstring):

| Go source | Python module |
|---|---|
| `config.go` (`textConfig`, `loopConfig`, `executionPlan`) | `inkference_ref/config.py` |
| `weights.go` (names, shapes, `expertBank`, `shortConv` weight layout) | `inkference_ref/weights.py` |
| `model.go` (`Forward`, `decoderLayer.forward`, `embedTokens`, `Unembed`, `modelRMS`) | `inkference_ref/model.py` |
| `residual.go` (`mixResiduals`, `residualStream`, `messageGate`) | `inkference_ref/residual.py` |
| `attention.go` (`selfAttention.forward`, `clipL2Tensors`, `relativeBiasGraph`, window/sink semantics) | `inkference_ref/attention.py` |
| `conv.go` (`shortConv.forward`, `convTaps`) | `inkference_ref/conv.py` |
| `experts.go` (`routeExperts`, `routedExperts`, `expertBank.project`, `mxfp8ExpertInput`, `weightedSwiGLU`, gate/up epilogue) | `inkference_ref/experts.py` |
| `nvfp4_activation.go` (`quantizeNVFP4Blocks`, `roundE2M1`) | `inkference_ref/quant.py` |
| new | `inkference_ref/store.py`, `cache.py`, `tokenizer.py`, `generate.py` |

---

## 3. Numerics rules (summary — the Go code is authoritative when they disagree)

1. Activations between ops are **bf16** unless stated otherwise. Batch size is always 1.
2. `modelRMS`: RMSNorm in fp32 with an fp32 weight, then cast to bf16. Unweighted RMS norms (residual
   mixing, message gates) use eps 1e-6. The value norm (`v`) uses `rms_norm_eps` with no weight.
3. Embedding: bf16 lookup → `modelRMS(embed_norm)`.
4. Residual stream (`residualStream`):
   - `partial` accumulates in **fp32 within a block** (`afterAttention`).
   - After the FFN, add in fp32, then cast to the dtype the layer's input `partial` had.
   - At a boundary layer (`layer % 6 == 0`): push `partial` into `blocks`, and `partial = attention_out`.
5. Attention inputs come from the depth mix:
   - Local layers: one query `[2304]`. Global layers: three queries `[3,2304]` → separate q/k/v inputs.
   - Layer 0 has no query and uses `partial` directly.
   - Input norm: local layers use `attn_norm` for all three inputs; global layers use
     `q_input_norm`, `k_input_norm`, `v_input_norm`.
6. Attention (`selfAttention.forward`):
   - `q = wq·xq`; `k = KeyConv(wk·xk, cond=xk)`; `v = ValueConv(wv·xv, cond=xv)`; `r = wr·xq` reshaped to
     `[heads,16]`; `sink = attn_sink_proj·xq` (one logit per head per token).
   - `tau` applies **only in global layers**: `tau = 1 + 0.1·ln(max((offset+i+1)/8192, 1))`, positions 1-based.
   - Clipping:
     - `q = clipL2(q, q_l2_clip.scale, tau, 22.6274…)`
     - `k = clipL2(k, None, None, 22.6274…)`
     - `v = RMSNorm(v)` with no weight
     - `r = clipL2(r, rel_l2_clip.scale, tau, 8.0)`
   - `clipL2`, all in fp32: `v = x·scale`; `v *= min(thr/(‖v‖₂+1e-6), 1)`; then `v *= tau`; cast back to x's dtype.
   - Bias: `table = r @ rel_logits_proj.proj` → `[heads, q, 1024]`. For distance `d = q_pos − k_pos`, the
     bias is `table[..., d]` if `0 ≤ d < 1024`, else 0.
   - Score `= (q·k)/√128 + bias`, causal. Local layers also require `d < 1024` (1024 keys including self).
   - The sink is one extra softmax logit per (head, query): `p_j = exp(s_j)/(exp(sink) + Σ_k exp(s_k))`.
     Ollama implements this as additive mask `bias − sink` plus `sinks = zeros(heads)` in SDPA; either form is fine.
   - Attention math is **fp32** (q, k, v widened to fp32).
   - Output: `attended(fp32) · sigmoid(gate_attn·xq)(fp32)` → bf16 → `wo_ud` → then `attn_sconv`
     (a static conv on the attention output, with its own cache).
7. Short convolutions (`convTaps`), fp32 math, then cast back:
   - Static: weight `[C,1,4]` → `[4,C]`, **chronological** (tap 0 = oldest, t−3; tap 3 = current).
     `out = (Σ taps + x)/√5`.
   - Dynamic (global layers' k/v): `coef[lag] = static_w[lag] + weight_proj(cond)[head, lag]`, shared by a
     KV head's 128 channels. **Tap index = lag** (lag 0 = current). `out = (Σ + x)/√9`.
   - Conv caches store the last 3 **pre-conv inputs**: projected K (1024), projected V (1024),
     attention output after `wo` (2304), FFN output (2304).
8. Router, all fp32 (router weight cast to fp32):
   - `sel = sigmoid(logits) + bias`; take the top-8 by `sel`.
   - `w = softmax(log(sigmoid(chosen_logits)))·8`, i.e. normalized sigmoids × route_scale.
9. NVFP4 experts (layers 0–19), emulating W4A4:
   - `inner, amax = quantizeNVFP4Blocks(x, max_product=1536)` (4-over-6 scale selection).
   - `y = gather_qmm(inner_fp32, W, S, mode nvfp4)`.
   - `y *= amax · expert_amax[e] / (2688 · 1536)`.
   - Gate/up: interleaved split. Round `gate` and `up` to bf16, then back to fp32.
     `act = softcap(gate,4)·sigmoid(gate)·softcap(up,25)`. Multiply by the routing weight, then cast to bf16.
     **Routing weights apply before the down projection.**
   - Down: same NVFP4 path (re-quantize the activation), then bf16. Sum over the 8 experts in fp32, then bf16.
10. MXFP8 experts (layers 20–23):
    - `x' = mxfp8ExpertInput(x)` (fp32 fake-quant: E8M0 scale per 32 with the exponent rounded up, clip ±448,
      E4M3 round). Then `gather_qmm(x', W, S, mode mxfp8)` → bf16. No outer scale.
    - Same SwiGLU (pair cast to fp32), routing weight, bf16 cast, down projection, fp32 sum.
11. Loop (`model.go Forward`):
    - At visit `layer == 6, pass 0`: save `prelude = state`.
    - At `layer == 6, pass > 0`: `previous = state.blocks[len(prelude.blocks)+1:] + [state.partial]`,
      then `state = prelude`.
    - In passes > 0, each layer computes `messages = mixResiduals(previous, MessageQueries[4,2304])`.
      `MessageQueries` rows are `[q, kv[0], kv[1], ffn]`, taken from the cross-pass tensors at
      `row = 2·(layer−6)`; see `weights.go`.
    - A message gate is applied to each of the attention inputs (attn/q, k, v) and to the MLP input:
      - `c = down_weight · concat(norm(input), norm(message))` (bf16 matmul) → fp32.
      - `gain = tanh(gain_weight·c)`, `forget = tanh(forget_weight·c)`, with gain/forget weights in fp32.
      - `out = input·(1−forget) + message·gain`.
12. Output: `hidden = modelRMS(mix(blocks+[partial], output_query), norm)`.
    `logits = softcap(hidden_fp32 @ unembed[:200058]_fp32ᵀ, 30)`, in fp32. It's fine to keep an fp32 copy of
    the unembed (1.85 GB).
13. `act_quant=False` mode (W4A16, for comparison only): skip activation quantization. NVFP4 becomes
    `gather_qmm(x_bf16, W, S) · expert_amax[e]/2688`; MXFP8 feeds `x` directly. Everything else is unchanged.

---

## 4. What to build

Repo root: `/Users/eymenoguzergun/inkling`.

```
pyproject.toml         # package "inkference-ref", python ==3.12.*, pinned deps above, pytest marker "slow"
NOTICE                 # "Portions ported from Ollama v0.40.17 (MIT)"; include Ollama's MIT license text;
                       # mention transformers (Apache-2.0) and mlx-lm PR #2086 (MIT) as references
inkference_ref/
  __init__.py
  store.py  config.py  tokenizer.py  weights.py  quant.py  conv.py  attention.py
  experts.py  residual.py  cache.py  model.py  generate.py
tools/
  capture_golden.py  compare_golden.py  bench_ref.py  dump_layers.py
tests/
  conftest.py  test_store.py  test_plan.py  test_quant.py  test_conv.py  test_attention.py
  test_residual.py  test_experts.py  test_model_consistency.py  test_golden.py
golden/ollama-0.40.17/*.json
reports/               # generated outputs
REPORT_step1.md
```

### 4.1 Required public API (keep these signatures)
```python
# store.py
class OllamaStore:
    def __init__(self, model: str = "inkling-2-mini", tag: str = "latest",
                 root: Path = Path.home() / ".ollama/models"): ...
    manifest_digest: str                                   # sha256 of the manifest file (record in reports)
    def config_json(self, name: str) -> dict               # e.g. "config.json"
    def config_path(self, name: str) -> Path               # e.g. blob path of "tokenizer.json"
    def tensor_blob_paths(self) -> dict[str, Path]         # manifest tensor name -> blob path
    def load_tensors(self, prefixes: tuple[str, ...] = ("model.llm.",)) -> dict[str, mx.array]
def assert_ollama_unloaded(model: str = "inkling-2-mini", host: str = "http://127.0.0.1:11434") -> None

# config.py
@dataclass(frozen=True) class LoopConfig: start: int; end: int; passes: int; gate_rank: int
@dataclass(frozen=True) class TextConfig: ...            # every field used; from_dict(); validate() like config.go
@dataclass(frozen=True) class LayerVisit: layer: int; pass_: int; local: bool
def execution_plan(cfg: TextConfig) -> list[LayerVisit]

# quant.py
def round_e2m1(x: mx.array) -> mx.array
def nvfp4_activation_4over6(x: mx.array, max_product: int = 1536) -> tuple[mx.array, mx.array]
    # -> (inner fp32, same shape as x; amax fp32, shape x.shape[:-1] + (1,))
def mxfp8_activation(x: mx.array) -> mx.array             # fp32 fake-quant, same shape

# cache.py
@dataclass
class VisitCache:                       # one per plan entry, 48 total
    keys: mx.array | None               # bf16 [1, 8, S, 128]; local visits keep only the last 1024 positions
    values: mx.array | None
    first_pos: int                      # absolute position of keys[..., 0, :]
    conv_tails: list[mx.array | None]   # [k, v, attn_out, ffn_out], each [1, 3, C] (pre-conv inputs)

# model.py
@dataclass
class PositionScore:
    target_id: int; target_logprob: float; argmax_id: int; top: list[tuple[int, float]]

class InklingModel:
    config: TextConfig
    plan: list[LayerVisit]
    @classmethod
    def from_ollama(cls, store: "OllamaStore | None" = None, *, act_quant: bool = True) -> "InklingModel"
    def new_cache(self) -> list[VisitCache]
    def forward(self, ids: mx.array, cache: list[VisitCache], offset: int) -> mx.array
        # ids [1,T] int32 -> final hidden [1,T,2304] bf16; updates cache in place
    def logits(self, hidden: mx.array) -> mx.array      # -> fp32 [1,T,200058], softcapped
    def prefill(self, ids: list[int], cache: list[VisitCache], chunk: int = 512) -> mx.array
        # chunked; returns logits of the LAST position only, [200058] fp32
    def decode_step(self, token: int, cache: list[VisitCache], offset: int) -> mx.array   # -> [200058] fp32
    def score(self, prompt_ids: list[int], continuation_ids: list[int],
              chunk: int = 512, top_k: int = 5) -> list[PositionScore]
        # teacher forcing over prompt+continuation in chunks; returns one PositionScore per continuation
        # token; never materializes [T, vocab] for the whole sequence
```
- Chunked prefill must give the same results as one-shot (see tests). Within a chunk:
  - local layers attend to the cached last ≤1024 keys plus the chunk;
  - global layers attend to everything;
  - after the chunk, trim local caches to the last 1024 positions.
- Call `mx.eval` once per chunk or token, not after every op.

### 4.2 CLIs
```bash
python -m inkference_ref.generate --prompt "def fibonacci(n):" --max-tokens 64 [--temperature 0] [--seed 0] \
       [--no-act-quant] [--chunk 512]
# streams the decoded text, then prints one line:
# prompt_tokens=.. prefill_tok_s=.. decode_tok_s=.. ms_per_token=.. peak_mem_gb=..
python tools/capture_golden.py --out golden/ollama-0.40.17           # needs Ollama running
python tools/compare_golden.py --golden golden/ollama-0.40.17 --out reports/golden_report.json [--no-act-quant]
python tools/bench_ref.py --out reports/bench.json
python tools/dump_layers.py --prompt "..." --out reports/dump.npz   # per-visit stats of partial: mean/std/absmax, NaN check
```

---

## 5. Golden data (`tools/capture_golden.py`)

Request body (per prompt):
```json
{"model":"inkling-2-mini","prompt":"<text>","raw":true,"stream":false,"logprobs":true,"top_logprobs":5,
 "keep_alive":"10m","options":{"temperature":0,"seed":0,"num_predict":N,"num_ctx":16384}}
```

| name | prompt | N |
|---|---|---|
| capital | `The capital of France is` | 48 |
| fib | `def fibonacci(n):` | 48 |
| ottoman | `The history of the Ottoman Empire's administrative reforms in the 19th century` | 48 |
| balat | `İstanbul'un en eski semtlerinden biri olan Balat,` | 48 |
| train | `Question: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nAnswer:` | 48 |
| json | `{"name": "Alice", "age": 30, "skills": [` | 48 |
| lru | `class LRUCache:\n    """A least-recently-used cache with a fixed capacity."""\n\n    def __init__(self, capacity: int):` | 48 |
| french | `Translate to French: "The weather is nice today."\nFrench:` | 48 |
| long_1500 | longest line-aligned prefix of `reference/transformers-inkling2_loop/modeling_inkling2_loop.py` with ≤ 1500 tokens (crosses the 1024 window and bias extent) | 32 |
| long_9000 | same file, ≤ 9000 tokens (positions > 8192 exercise `tau` in global layers) | 32 |

For each prompt:
- **Run it twice** and record `deterministic` (identical token lists).
- Map every emitted token, and every `top_logprobs` entry, to an id via `bytes` (1.4). Fail loudly if one
  doesn't map.
- Assert `len(tokenizer.encode(prompt)) == prompt_eval_count`, and that `decode(ids) == response`
  (report it if not).

Save `golden/ollama-0.40.17/<name>.json`:
```json
{"name":"capital","ollama_version":"0.40.17","manifest_digest":"...","captured_at":"...","request":{...},
 "prompt":"...","prompt_ids":[...],"prompt_eval_count":5,"response":"...","done_reason":"length",
 "deterministic":true,
 "tokens":[{"id":152717,"text":" Paris","logprob":-1.2587,"top":[[152717,-1.2587],[167815,-2.9413],...]}, ...]}
```
At the end, unload the model (`keep_alive: 0`) and wait until `GET /api/ps` no longer lists it.

---

## 6. Tests

Use pytest. Fast tests may load single blobs via `OllamaStore.load_tensors(prefixes=(...))`. Tests needing the
whole model are marked `@pytest.mark.slow` and share one session-scoped model.

**All reference implementations in tests must be independently written (NumPy, plain loops).
Never compare a function to a copy of itself.**

1. `test_store.py`:
   - Every tensor that `weights.go` expects is present with the right shape and dtype (generate the expected
     list from the config, per section 1.2).
   - Layers 0–19 have `_amax` and a denominator equal to 2688.0; layers 20–23 have no `_amax`.
2. `test_plan.py`:
   - 48 visits in the exact order of 1.1, with correct `local` flags.
   - Boundary visits (`layer % 6 == 0`) are 0, 6, 12, 18 in pass 0, and 6, 12 in passes 1–2.
3. `test_quant.py`:
   - `nvfp4_activation_4over6` against a NumPy fp32 port of the Metal kernel in `nvfp4_activation.go`
     (`round_e4m3` bit trick, `round_e2m1` tie rules, 4-vs-6 selection by L1 error, ties pick 6).
     Inputs:
     - random bf16 `[4,2304]`;
     - an all-zero row (assert no NaN);
     - a row with one huge outlier;
     - values exactly at E2M1 midpoints.
     Require `amax` identical and `inner` identical in ≥ 99.99% of elements; any mismatch must be exactly one
     E2M1 level apart (report the count).
   - Sanity: `inner·amax/1536 ≈ x` with relative L2 < 0.1.
   - `mxfp8_activation` against a NumPy port: identical in ≥ 99.99% of elements.
   - `mx.to_fp8`/`mx.from_fp8` agree with NumPy E4M3 round-to-nearest-even on a sweep over [2⁻¹⁰, 448].
4. `test_conv.py`: static and dynamic conv
   - against a naive NumPy loop;
   - chunked with cache (chunk sizes 1, 3, 7) vs one-shot: static must be exactly equal in fp32; dynamic
     ≤ 1e-4 max abs, because its `weight_proj` matmul runs with different shapes.
5. `test_attention.py`: using real layer-0 (local) and layer-5 (global) weights with random bf16 inputs:
   - **Attention core vs a naive per-query NumPy float64 loop** for T = 1100 (crosses the window). Feed both
     the *same* projected tensors `q, k, v, r, sink`; the core covers clipping, `tau`, relative bias, sink,
     causal/window mask, softmax and PV. Max abs diff ≤ 2e-3. (Testing from projected tensors keeps bf16
     matmul rounding out of this comparison.)
   - Full attention module, incremental (prefill 1090, then 10 single steps) vs one-shot: ≤ 1e-2 max abs;
     report the actual value.
   - A unit test of the `tau` values.
6. `test_residual.py`:
   - `mix_residuals` vs NumPy for 1–4 sources, with single and 4-row queries;
   - message gate vs NumPy.
7. `test_experts.py`: real layer 0 (NVFP4) and layer 20 (MXFP8), 4 random tokens. Compare the full expert
   forward against a slow path that
   - dequantizes **only the selected experts** with `mx.dequantize`,
   - applies the same activation fake-quant and epilogue in fp32.
   Require relative L2 < 1e-2. Also check the router against NumPy.
8. `test_model_consistency.py` (slow):
   - (a) A 1300-token prompt with chunk = 1300 vs 256 vs 97: same argmax at the last position, top-5 overlap
     ≥ 4, report max |Δlogprob|.
   - (b) Prefill 1290 tokens, then decode 10 true next tokens one by one, vs `score()` over the same
     sequence: same criteria.
   - (c) No NaN/Inf anywhere (use `dump_layers`).
9. `test_golden.py` (slow): runs the comparison below and asserts the thresholds.

**Golden comparison (`compare_golden.py`)**, for each case and in aggregate:
- Teacher-forced, using `score(prompt_ids, golden_ids)`:
  - `top1_agree` — fraction where argmax == the golden token;
  - `decisive_agree` — the same, restricted to positions where the golden top1−top2 logprob margin ≥ 0.1;
  - `|Δlogprob|` of the golden token — mean, p95, max;
  - `top5_overlap` — mean overlap of the top-5 sets.
- Free-running: our greedy continuation from the prompt; report the index of the first divergence from the
  golden tokens.

**Targets with `act_quant=True`:**

| metric | target |
|---|---|
| aggregate `top1_agree` | ≥ 0.97 |
| `decisive_agree` | ≥ 0.99 |
| mean \|Δlogprob\| | ≤ 0.05 |
| p95 \|Δlogprob\| | ≤ 0.20 |
| mean `top5_overlap` | ≥ 4.5 |
| free-running | ≥ 7 of 10 cases match ≥ 16 tokens (or up to EOS) |

Also run with `--no-act-quant` and report the same metrics (no targets); this shows how much activation
quantization matters.

Real bugs (wrong conv tap order, wrong gate/up split, wrong loop reset) show up as **gross** failures
(agreement < 50%). If you're near the targets but slightly off, **do not tweak numerics to chase Ollama**.
Investigate with `dump_layers`, then report what you found.

---

## 7. Benchmark (`tools/bench_ref.py`)

Run with Ollama unloaded and other GPU-heavy apps closed. Optionally use `mx.set_wired_limit` with
`mx.device_info()["max_recommended_working_set_size"]` (28.1 GiB on this machine), as mlx-lm does.
(`mx.metal.device_info` is deprecated.)

Report to `reports/bench.json` and as a table:
- **Load time:** `from_ollama` plus first evaluation of all weights.
- **Prefill tok/s:** for 512- and 2048-token prompts (chunk 512), median of 3.
- **Decode:** a 128-token prompt, then 128 greedy single-token steps. Report median ms/token and tok/s,
  with `act_quant` on and off.
- **Peak memory:** `mx.get_peak_memory()`.

There is no speed target for this step. If decode is < 3 tok/s, find out why and explain it (likely Python
loops over experts or materialized dequantization).

For context, measured on this machine with the same chat prompts (`bench_compare.py`, `results/`):

| engine | plain decode | decode with drafting | prefill |
|---|---|---|---|
| Ollama 0.40.17 | ~13 tok/s (≈77 ms/forward, estimated) | 13.6–20.6 tok/s, mean 17.6 | ~190 tok/s |
| Strata 0.2.20, SQ-20 pack (custom Metal engine) | **20.0 tok/s (≈50 ms/forward)** | 18.9–30.6 tok/s, mean 26.1 | ~380 tok/s |
| mlx-lm PR #2086 port, its Metal kernels on (W4A16, no activation quant) | 19.0 tok/s | n/a | 311–347 tok/s |
| same port, plain MLX ops only (W4A16) | 18.3 tok/s | n/a | 268 → 188 tok/s as prompts grow |

Strata's plain decode already uses ~74% of the M3 Pro's 150 GB/s. Your reference adds NVFP4/MXFP8
activation quantization and fp32 attention, so expect it to be somewhat slower than the plain-ops row.

**Debugging aid already set up on this machine.** The mlx-lm port runs against the same Ollama blobs:
- `.venv-mlxlm/bin/python` with `mlx_lm` pinned to PR commit `e2b5bbd`;
- model folder `models/inkling-2-mini-mlx/` (symlinks to the Ollama blobs, plus the official `config.json`).

Its numerics are W4A16. To localize a bug, compare its per-layer outputs with yours under `act_quant=False`.
Never load it while your model or Ollama is loaded.

---

## 8. Out of scope for step 1
Vision, the draft/MTP model and speculative decoding, chat templates, sampling beyond greedy + temperature,
batch > 1, servers/APIs, custom Metal kernels, C++, `mx.compile` tuning, and any performance work beyond
avoiding pathologies.

---

## 9. How to work

Milestones — finish and test each before moving on:
1. **M1:** environment, `store.py`, `tokenizer.py`, `config.py`, `capture_golden.py`. Capture golden data
   while Ollama runs, then unload Ollama.
2. **M2:** `quant`, `conv`, `attention`, `residual`, `experts`, and their unit tests passing.
3. **M3:** full `model.py`, `cache.py`, consistency tests, golden comparison.
4. **M4:** `generate.py`, `bench_ref.py`, `REPORT_step1.md`.

Rules:
- Show real command output for every claim of "passes".
- **No silent fallbacks:** a missing tensor, shape mismatch or unmapped token raises.
- No `try/except` that swallows errors.
- Never lower a threshold or skip a failing test without saying so in the report.
- If you're stuck on a failing golden metric after a reasonable investigation, stop and document it.
- Code style: type hints; docstrings citing the Go source (`port of attention.go:clipL2Tensors`); explicit
  dtype casts, each mirroring a Go cast; no global mutable state.

## 10. `REPORT_step1.md` (deliverable for review)
1. Environment: versions, manifest digest, how you ensured Ollama was unloaded.
2. Files created, with a one-line purpose and line count for each.
3. Exact commands to reproduce everything.
4. `pytest -q` and `pytest -q -m slow` output (summary lines plus any failures).
5. Golden results table per case (`act_quant` on and off) and the aggregate vs targets.
6. Consistency test results.
7. Benchmark table vs the Ollama numbers above.
8. Every deviation from this spec, and why.
9. Known issues and open questions; anything in the Go reference you found ambiguous.
