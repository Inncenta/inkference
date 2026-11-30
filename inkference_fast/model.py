"""FastModel: inkference_ref's model with hot paths replaced by custom kernels. Same public API as InklingModel.

M1:
- Fused 4-over-6 / MXFP8 activation quantizers.
- One-launch top-k routing.
- bf16 LM head with fp32 accumulation (no fp32 weight copy).
- Fused GEMV + argmax for greedy decode.
- A decode loop that builds the next step's graph while the GPU runs the current one.
"""
from __future__ import annotations

import dataclasses
from typing import Iterator

import mlx.core as mx

from inkference_ref.config import TextConfig, execution_plan
from inkference_ref.experts import ExpertBank, RoutedExperts
from inkference_ref.model import DecoderLayer, InklingModel, collect_arrays
from inkference_ref.quant import NVFP4_ACTIVATION_MAX_PRODUCT
from inkference_ref.store import OllamaStore, assert_ollama_unloaded
from inkference_ref.tokenizer import EOS_ID
from inkference_ref.weights import TEXT, WeightReader, read_layer_parts

from inkference_ref.model import model_rms
from inkference_ref.residual import ResidualStream

from .attention import DECODE_ROWS, FastAttention, FastShortConv
from .cache import FastVisitCache
from .kernels import enabled
from .kernels.glue import mix_norm
from .layer import FastDecoderLayer
from .kernels.gemv import gemv
from .kernels.experts import (expert_qmv_nvfp4, expert_sum_mxfp8, expert_sum_nvfp4, swiglu_quantize_mxfp8,
                              swiglu_quantize_nvfp4)
from .kernels.experts_shared import expert_plan, expert_qmv_mxfp8_shared, expert_qmv_nvfp4_shared
from .kernels.prefill_moe import expert_offsets, grouped_qmm, grouped_tiles
from .kernels.lm_head import lm_head_argmax, lm_head_logits
from .kernels.quant import mxfp8_quantize, nvfp4_quantize
from .kernels.routing import route_topk


def _fields(obj) -> dict:
    """Shallow field dict (dataclasses.asdict would deep-copy the weight arrays)."""
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


class FastExpertBank(ExpertBank):
    def project(self, x: mx.array, indices: mx.array, act_quant: bool, sorted_indices: bool = False,
                input_rows: mx.array | None = None) -> mx.array:
        """inkference_ref.experts.ExpertBank.project with the fused quantizers (bit-identical results)."""
        if self.mode == "mxfp8":
            values = mxfp8_quantize(x) if act_quant else x
            if input_rows is not None:
                values = mx.take(values, input_rows, axis=0)
            y = mx.gather_qmm(values, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                              group_size=32, bits=8, mode="mxfp8", sorted_indices=sorted_indices)
            return y.astype(x.dtype)
        weight_max = mx.expand_dims(mx.take(self.amax, indices, axis=0), (-1, -2))
        if act_quant:
            values, activation_max = nvfp4_quantize(x, NVFP4_ACTIVATION_MAX_PRODUCT)
            if input_rows is not None:
                values = mx.take(values, input_rows, axis=0)
                activation_max = mx.take(activation_max, input_rows, axis=0)
            y = mx.gather_qmm(values, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", sorted_indices=sorted_indices)
            outer = (activation_max * weight_max) / (self.denominator * NVFP4_ACTIVATION_MAX_PRODUCT)
        else:
            values = x if input_rows is None else mx.take(x, input_rows, axis=0)
            y = mx.gather_qmm(values, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", sorted_indices=sorted_indices)
            outer = weight_max / self.denominator
        return (y * outer).astype(x.dtype)


class FastRoutedExperts(RoutedExperts):
    router16: mx.array | None = None          # bf16 copy of the router (exact: the checkpoint stores bf16)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, width = x.shape
        flat = x.reshape(b * t, width)
        if b * t <= DECODE_ROWS and self.router16 is not None and flat.dtype == mx.bfloat16 and enabled("router_gemv"):
            # Decode/verify: fixed per-row summation order, so 1..8 rows route identically (MLX's matmul picks
            # its kernel, and so its summation order, by row count). Products are exact in fp32 either way.
            logits = gemv(flat, self.router16, out_dtype=mx.float32)
        else:
            logits = flat.astype(mx.float32) @ self.router.T
        indices, weights = route_topk(logits, self.bias, self.top_k, self.route_scale)
        # Unlike experts.go (NVFP4 only), the MXFP8 layers 20-23 also take the sorted path: unsorted, a 512-token
        # chunk re-reads a 12 MB expert for every one of its ~4096 routes (~50 GB per visit). MXFP8 sums are not
        # order-exact, so this changes results at the rounding level only.
        # Prefill (more than DECODE_ROWS rows) always takes the sorted path, which reads each expert once per run
        # of routes; the unsorted path re-reads an expert for every route (a 40-token prompt took 0.55 s).
        grouped = b * t > DECODE_ROWS
        return self._combine(flat, indices, weights, grouped).reshape(b, t, width)

    def _combine(self, flat: mx.array, indices: mx.array, weights: mx.array, grouped: bool) -> mx.array:
        """inkference_ref.experts.RoutedExperts._combine with the two fused epilogues (bit-identical results):
        gather_qmm(gate/up) -> swiglu_quantize -> gather_qmm(down) -> expert_sum."""
        gu, dn = self.gate_up, self.down
        if not self.act_quant or not enabled("expert_epilogue") or gu.mode != dn.mode:
            return super()._combine(flat, indices, weights, grouped)
        rows, width = flat.shape
        k = self.top_k
        routes = rows * k
        if grouped:                                          # routes sorted by expert (prefill)
            flat_indices = indices.reshape(-1)
            order = mx.argsort(flat_indices)
            sum_order = mx.argsort(order).astype(mx.uint32)
            token_of_route = (order // k).astype(mx.uint32)
            route_ids = mx.take(flat_indices, order)
            route_scores = mx.take(weights.reshape(-1), order)
            gather_idx = route_ids.reshape(-1, 1)
            down_shape = (routes, 1, 1, -1)
        else:                                                # route r = token * k + slot
            route_ids = indices.reshape(-1)
            route_scores = weights.reshape(-1)
            token_of_route, sum_order = _route_constants(routes, k)
            gather_idx = indices
            down_shape = (rows, k, 1, -1)
        x = flat[:, None, None, :]
        if gu.mode == "nvfp4" and grouped and enabled("prefill_moe"):
            # prefill: our grouped NVFP4 matmul (kernels/prefill_moe.py), same bits as gather_qmm; fp16 values
            # (exact) and no gather copy of the activations
            xq, xmax = nvfp4_quantize(x, values_dtype=mx.float16)
            offsets = expert_offsets(route_ids, gu.weight.shape[0])
            tiles = grouped_tiles(routes, gu.weight.shape[0])
            inner = grouped_qmm(xq, token_of_route, gu.weight, gu.scales, offsets, routes, tiles, "nvfp4")
            down_in, down_amax = swiglu_quantize_nvfp4(inner, xmax.reshape(-1), token_of_route, gu.amax,
                                                       gu.denominator, route_ids, route_scores, self.gate_cap,
                                                       self.up_cap, values_dtype=mx.float16)
            down = grouped_qmm(down_in, None, dn.weight, dn.scales, offsets, routes, tiles, "nvfp4")
            return expert_sum_nvfp4(down, down_amax, dn.amax, dn.denominator, route_ids, sum_order, k)
        if gu.mode == "nvfp4":
            xq, xmax = nvfp4_quantize(x)
            decode = not grouped and enabled("expert_qmv")       # custom matvec: same bits, ~13% more bandwidth
            plan = None
            if decode and 1 < rows <= DECODE_ROWS and enabled("expert_shared"):
                # verify steps: read each unique expert once for all its routes (same bits per route)
                plan = expert_plan(route_ids, self.router.shape[0], rows)
            if decode and plan is not None:
                inner = expert_qmv_nvfp4_shared(xq.reshape(rows, width), token_of_route, gu.weight, gu.scales, plan)
            elif decode:
                inner = expert_qmv_nvfp4(xq.reshape(rows, width), token_of_route, gu.weight, gu.scales, route_ids)
            else:
                values = mx.take(xq, token_of_route, axis=0) if grouped else xq
                inner = mx.gather_qmm(values, gu.weight, gu.scales, None, rhs_indices=gather_idx, transpose=True,
                                      group_size=16, bits=4, mode="nvfp4", sorted_indices=grouped)
            down_in, down_amax = swiglu_quantize_nvfp4(inner.reshape(routes, -1), xmax.reshape(-1), token_of_route,
                                                       gu.amax, gu.denominator, route_ids, route_scores,
                                                       self.gate_cap, self.up_cap)
            if decode and plan is not None:
                down = expert_qmv_nvfp4_shared(down_in, _route_constants(routes, k)[1], dn.weight, dn.scales, plan)
            elif decode:
                down = expert_qmv_nvfp4(down_in, _route_constants(routes, k)[1], dn.weight, dn.scales, route_ids)
            else:
                down = mx.gather_qmm(down_in.reshape(down_shape), dn.weight, dn.scales, None, rhs_indices=gather_idx,
                                     transpose=True, group_size=16, bits=4, mode="nvfp4", sorted_indices=grouped)
            return expert_sum_nvfp4(down.reshape(routes, width), down_amax, dn.amax, dn.denominator, route_ids,
                                    sum_order, k)
        if grouped and enabled("prefill_moe"):
            # prefill: the grouped matmul with bf16 values (exact for MXFP8), same bits as gather_qmm
            xq = mxfp8_quantize(x, values_dtype=mx.bfloat16)
            offsets = expert_offsets(route_ids, gu.weight.shape[0])
            tiles = grouped_tiles(routes, gu.weight.shape[0])
            inner = grouped_qmm(xq, token_of_route, gu.weight, gu.scales, offsets, routes, tiles, "mxfp8")
            down_in = swiglu_quantize_mxfp8(inner, route_scores, self.gate_cap, self.up_cap, values_dtype=mx.bfloat16)
            down = grouped_qmm(down_in, None, dn.weight, dn.scales, offsets, routes, tiles, "mxfp8")
            return expert_sum_mxfp8(down, sum_order, k)
        xq = mxfp8_quantize(x)
        if not grouped and rows <= DECODE_ROWS and enabled("expert_mxfp8"):
            # decode/verify: our route-shared matvec, so 1..8 rows compute each route identically by construction
            plan = expert_plan(route_ids, self.router.shape[0], rows)
            inner = expert_qmv_mxfp8_shared(xq.reshape(rows, width), token_of_route, gu.weight, gu.scales, plan)
            down_in = swiglu_quantize_mxfp8(inner, route_scores, self.gate_cap, self.up_cap)
            down = expert_qmv_mxfp8_shared(down_in, _route_constants(routes, k)[1], dn.weight, dn.scales, plan)
            return expert_sum_mxfp8(down, sum_order, k)
        values = mx.take(xq, token_of_route, axis=0) if grouped else xq
        inner = mx.gather_qmm(values, gu.weight, gu.scales, None, rhs_indices=gather_idx, transpose=True,
                              group_size=32, bits=8, mode="mxfp8", sorted_indices=grouped)
        down_in = swiglu_quantize_mxfp8(inner.reshape(routes, -1), route_scores, self.gate_cap, self.up_cap)
        down = mx.gather_qmm(down_in.reshape(down_shape), dn.weight, dn.scales, None, rhs_indices=gather_idx,
                             transpose=True, group_size=32, bits=8, mode="mxfp8", sorted_indices=grouped)
        return expert_sum_mxfp8(down.reshape(routes, width), sum_order, k)


_ROUTES: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}


def _route_constants(routes: int, k: int) -> tuple[mx.array, mx.array]:
    """(token of each route, identity order) for the decode layout, built once per shape."""
    if (routes, k) not in _ROUTES:
        order = mx.arange(routes, dtype=mx.uint32)
        _ROUTES[(routes, k)] = (order // k, order)
        mx.eval(_ROUTES[(routes, k)])
    return _ROUTES[(routes, k)]


def fast_layer(parts: dict) -> DecoderLayer:
    experts = parts["experts"]
    parts = dict(parts)
    parts["experts"] = FastRoutedExperts(**{**_fields(experts),
                                            "gate_up": FastExpertBank(**_fields(experts.gate_up)),
                                            "down": FastExpertBank(**_fields(experts.down))})
    parts["experts"].router16 = experts.router.astype(mx.bfloat16)
    parts["attention"] = FastAttention(parts["attention"])
    parts["attention_output"] = FastShortConv(**_fields(parts["attention_output"]))
    parts["ffn_output"] = FastShortConv(**_fields(parts["ffn_output"]))
    return DecoderLayer(**parts)


PREFILL_CHUNK = 2048    # default prefill chunk: 411 tok/s at 2k and 395 at 8k, against 368 / 354 with 512-token
                        # chunks (expert matmuls get more rows per expert); 4096 gave +2% for +1 GB peak memory
MIN_TAIL = 64           # a final prefill chunk shorter than this is merged into the chunk before it
MAX_CHUNK = PREFILL_CHUNK + MIN_TAIL   # prefill chunk limit (sets the spare capacity of the sliding-window KV rings)


def chunk_bounds(n: int, chunk: int = PREFILL_CHUNK) -> list[tuple[int, int]]:
    """Prefill chunks [start, end) of at most `chunk` tokens, except that a short final chunk (< MIN_TAIL) joins
    the one before it: a 10-token tail would run at small-batch efficiency (522 tokens took 185 ms longer than
    512)."""
    bounds = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < MIN_TAIL:
        bounds[-2:] = [(bounds[-2][0], n)]
    return bounds


class FastModel(InklingModel):
    """`unembed` holds bf16 weights [unpadded_vocab, H]; logits are still fp32 (fp32 accumulation)."""

    @classmethod
    def from_ollama(cls, store: OllamaStore | None = None, *, act_quant: bool = True) -> "FastModel":
        assert_ollama_unloaded()
        store = store or OllamaStore()
        cfg = TextConfig.from_dict(store.config_json("config.json")["text_config"])
        cfg.validate()
        plan = execution_plan(cfg)
        tensors = store.load_tensors((TEXT,))
        r = WeightReader(tensors)
        h = cfg.hidden_size
        embed = r.tensor(TEXT + "embed.weight", (cfg.vocab_size, h))
        unembed = r.tensor(TEXT + "unembed.weight", (cfg.vocab_size, h))[:cfg.unpadded_vocab]
        cross_q = cross_kv = None
        if cfg.loop is not None:
            rows = 2 * (cfg.loop.end - cfg.loop.start)
            cross_q = r.tensor(TEXT + "middle_cycle_cross_pass_queries", (rows, h))
            cross_kv = r.tensor(TEXT + "middle_cycle_cross_pass_kv_queries", (rows, h))
        layers = [fast_layer(read_layer_parts(r, cfg, i, cfg.is_local(i), cross_q, cross_kv, act_quant))
                  for i in range(cfg.num_layers)]
        model = cls(cfg, plan, embed, r.tensor(TEXT + "embed_norm.weight", (h,)),
                    r.tensor(TEXT + "norm.weight", (h,)), r.tensor(TEXT + "attn_res.output_query", (h,)),
                    unembed, layers)
        if r.unused():
            raise ValueError(f"checkpoint tensors not used by the model: {r.unused()[:10]} ...")
        del tensors, r
        model.fast_layers = [FastDecoderLayer(layer) for layer in layers]
        model.output_query32 = model.output_query[None].astype(mx.float32)
        mx.eval(model.parameters())
        return model

    def parameters(self) -> list[mx.array]:
        out = [self.embed, self.embed_norm, self.output_norm, self.output_query, self.unembed]
        for layer in self.layers:
            for f in dataclasses.fields(layer):
                value = getattr(layer, f.name)
                if isinstance(value, FastAttention):
                    out += value.parameters()
                else:
                    collect_arrays(value, out)
        for fast in getattr(self, "fast_layers", []):
            out += fast.parameters()
        out += [layer.experts.router16 for layer in self.layers if getattr(layer.experts, "router16", None) is not None]
        if getattr(self, "output_query32", None) is not None:
            out.append(self.output_query32)
        return out

    tap_visits = (5, 23, 41)      # drafter taps: the residual partial before these visits (plus the final hidden)

    def forward(self, ids: mx.array, cache, offset: int, trace=None, taps: bool = False):
        """inkference_ref.model.InklingModel.forward with fused layers: messages and the output mix use mix_norm.
        With taps=True returns (hidden, taps) where taps [T, 4*H] bf16 holds the residual partial before each of
        tap_visits and the final hidden (model.go:targetModel.Forward's auxHidden, read by the drafter)."""
        cfg = self.config
        eps = cfg.norm_eps
        state = ResidualStream([], model_rms(mx.take(self.embed, ids, axis=0), self.embed_norm, eps))
        prelude, previous = None, None
        captured = []
        for i, visit in enumerate(self.plan):
            if cfg.loop is not None and visit.layer == cfg.loop.start:
                if visit.pass_ == 0:
                    prelude = state
                else:
                    previous = state.blocks[len(prelude.blocks) + 1:] + [state.partial]
                    state = prelude
            if taps and i in self.tap_visits:
                captured.append(state.partial)
            layer = self.fast_layers[visit.layer]
            messages = None
            if visit.pass_ > 0:
                messages, _ = mix_norm(previous, layer.msg_queries, None, eps, out_mixed=True)
            state = layer(state, messages, cache[i], visit.layer % cfg.residual_block_size == 0, cfg, offset)
            if trace is not None:
                trace(i, visit, state)
        _, hidden = mix_norm(state.blocks + [state.partial], self.output_query32, self.output_norm[None], eps,
                             out_mixed=False)
        hidden = hidden.reshape(1, hidden.shape[0], -1)                  # [T, 1, H] -> [1, T, H], a view
        if not taps:
            return hidden
        rows = hidden.shape[1]
        feats = [p.reshape(rows, -1).astype(mx.bfloat16) for p in captured] + [hidden.reshape(rows, -1)]
        return hidden, mx.concatenate(feats, axis=-1)

    def new_cache(self, capacity: int = 0) -> list[FastVisitCache]:
        """capacity > 0 reserves the KV buffers for that many positions now (rings always hold window + MAX_CHUNK)."""
        caches = []
        for visit in self.plan:
            attention = self.layers[visit.layer].attention
            window = attention.window
            caches.append(FastVisitCache(window=window, ring=window + MAX_CHUNK if window else 0,
                                         kv_heads=attention.kv_heads, head_dim=attention.head_dim))
        if capacity > 0:
            for c in caches:
                c.reserve(capacity)
            mx.eval([a for c in caches for a in c.arrays()])
        return caches

    def prefill(self, ids: list[int], cache, chunk: int = PREFILL_CHUNK, offset: int = 0) -> mx.array:
        """Logits of the last prompt position [vocab] fp32 (chunked like prefill_hidden)."""
        return self.logits(self.prefill_hidden(ids, cache, chunk, offset))[0, 0]

    def logits(self, hidden: mx.array) -> mx.array:
        return lm_head_logits(hidden, self.unembed, self.config.logit_cap)

    def next_token(self, hidden: mx.array) -> mx.array:
        """Greedy token for the last position of hidden [1, T, H], as a lazy uint32 scalar."""
        return lm_head_argmax(hidden[:, -1], self.unembed)

    def prefill_hidden(self, ids: list[int], cache, chunk: int = PREFILL_CHUNK, offset: int = 0,
                       on_chunk=None) -> mx.array:
        """Chunked prefill of ids at positions offset..; returns the last position's hidden state [1, 1, H].
        on_chunk(done) is called after each chunk is evaluated (done = tokens of ids prefilled so far); it may
        raise to stop between chunks (the cache then holds the chunks done)."""
        if not ids:
            raise ValueError("prefill needs at least one token")
        if chunk + MIN_TAIL - 1 > MAX_CHUNK:
            raise ValueError(f"prefill chunk {chunk} exceeds MAX_CHUNK {MAX_CHUNK} - MIN_TAIL + 1")
        hidden = None
        for start, end in chunk_bounds(len(ids), chunk):
            hidden = self.forward(mx.array(ids[start:end], dtype=mx.int32)[None], cache, offset + start)
            mx.eval([hidden] + [a for c in cache for a in c.arrays()])
            if on_chunk is not None:
                on_chunk(end)
        return hidden[:, -1:]

    def generate(self, prompt_ids: list[int], max_tokens: int, chunk: int = PREFILL_CHUNK) -> Iterator[int]:
        """Greedy decoding from a prompt."""
        cache = self.new_cache()
        hidden = self.prefill_hidden(prompt_ids, cache, chunk)
        return self.generate_from(cache, hidden, len(prompt_ids), max_tokens)

    def generate_from(self, cache, hidden: mx.array, position: int, max_tokens: int,
                      stop_ids=(EOS_ID,), record: list | None = None, sampler=None) -> Iterator[int]:
        """Greedy decoding after a prefill (`hidden` = last prompt hidden, `position` = prompt length), or sampled
        decoding with a sampler (inkference_fast.sampling.Sampler). Step i+1's graph is built and queued
        (mx.async_eval) before step i's token is read back, so the Python graph construction overlaps the GPU work.
        A stop token is yielded, then generation ends. `record` gets every token produced (the cache holds rows for
        all of them except possibly the last)."""
        def pick(h: mx.array, pos: int) -> mx.array:
            return self.next_token(h) if sampler is None else sampler.token(self.logits(h[:, -1:]), pos)

        token = pick(hidden, position)
        mx.async_eval(token)
        for i in range(max_tokens):
            following = None
            if i + 1 < max_tokens:
                following = pick(self.forward(token.reshape(1, 1), cache, position + i), position + i + 1)
                mx.async_eval(following)
            value = int(token.item())
            if record is not None:
                record.append(value)
            yield value
            if value in stop_ids or following is None:
                return
            token = following
