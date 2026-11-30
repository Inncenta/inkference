"""The Inkling 2 Mini text model: embedding, 48 layer visits (layers 6-17 run three times), output head.

Port of model.go (targetModel.Forward, decoderLayer.forward, embedTokens, Unembed, modelRMS).
Batch size 1 everywhere.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable

import mlx.core as mx

from .attention import Attention
from .cache import CONV_ATTN_OUT, CONV_FFN_OUT, VisitCache
from .config import LayerVisit, TextConfig, execution_plan
from .conv import ShortConv
from .experts import RoutedExperts, softcap
from .residual import MessageGate, ResidualStream, mix_residuals
from .store import OllamaStore, assert_ollama_unloaded
from .weights import TEXT, WeightReader, read_layer_parts


def model_rms(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Port of model.go:modelRMS: RMSNorm in fp32 with an fp32 weight, then bf16."""
    return mx.fast.rms_norm(x.astype(mx.float32), weight.astype(mx.float32), eps).astype(mx.bfloat16)


@dataclass
class DecoderLayer:
    """Weights of one physical layer (shared by all of its visits). Port of model.go:decoderLayer."""
    attention: Attention
    attention_norms: list[mx.array]
    attention_query: mx.array | None
    attention_output: ShortConv
    experts: RoutedExperts
    ffn_norm: mx.array
    ffn_query: mx.array
    ffn_output: ShortConv
    message_gates: list[MessageGate] | None
    message_queries: mx.array | None

    def __call__(self, state: ResidualStream, messages: mx.array | None, cache: VisitCache, boundary: bool,
                 cfg: TextConfig, offset: int) -> ResidualStream:
        """Port of model.go:decoderLayer.forward."""
        inputs = [state.partial] * 3
        if state.blocks and self.attention_query is not None:
            mixed = state.mix(self.attention_query, cfg.normalize_residual_values)
            inputs = [mixed] * 3 if self.attention_query.ndim == 1 else [mixed[..., i, :] for i in range(3)]
        normed = []
        for i, inp in enumerate(inputs):
            if messages is not None:
                inp = self.message_gates[i](inp, messages[..., i, :])
            normed.append(model_rms(inp, self.attention_norms[i], cfg.norm_eps))
        attention = self.attention(normed[0], normed[1], normed[2], cache, offset)
        attention, cache.conv_tails[CONV_ATTN_OUT] = self.attention_output(attention, None, cache.conv_tails[CONV_ATTN_OUT])
        subtotal = state.after_attention(attention, boundary)
        ffn_input = subtotal.mix(self.ffn_query, cfg.normalize_residual_values)
        if messages is not None:
            ffn_input = self.message_gates[3](ffn_input, messages[..., 3, :])
        ffn = self.experts(model_rms(ffn_input, self.ffn_norm, cfg.norm_eps))
        ffn, cache.conv_tails[CONV_FFN_OUT] = self.ffn_output(ffn, None, cache.conv_tails[CONV_FFN_OUT])
        partial = (subtotal.partial.astype(mx.float32) + ffn.astype(mx.float32)).astype(state.partial.dtype)
        return ResidualStream(subtotal.blocks, partial)


@dataclass
class PositionScore:
    target_id: int
    target_logprob: float
    argmax_id: int
    top: list[tuple[int, float]]


def collect_arrays(obj, out: list[mx.array]) -> list[mx.array]:
    """Every mx.array reachable from dataclasses / lists (for one mx.eval of all weights)."""
    if isinstance(obj, mx.array):
        out.append(obj)
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            collect_arrays(getattr(obj, f.name), out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            collect_arrays(item, out)
    return out


class InklingModel:
    def __init__(self, config: TextConfig, plan: list[LayerVisit], embed: mx.array, embed_norm: mx.array,
                 output_norm: mx.array, output_query: mx.array, unembed: mx.array, layers: list[DecoderLayer]):
        self.config = config
        self.plan = plan
        self.embed = embed
        self.embed_norm = embed_norm
        self.output_norm = output_norm
        self.output_query = output_query
        self.unembed = unembed            # fp32 [unpadded_vocab, H]
        self.layers = layers

    @classmethod
    def from_ollama(cls, store: OllamaStore | None = None, *, act_quant: bool = True) -> "InklingModel":
        """Port of model.go:newModel + weights.go:LoadWeights. Loads every model.llm.* tensor (~20 GB)."""
        assert_ollama_unloaded()
        store = store or OllamaStore()
        cfg = TextConfig.from_dict(store.config_json("config.json")["text_config"])
        cfg.validate()
        plan = execution_plan(cfg)
        fp32_output = any("model.llm.unembed.weight" in g["tensors"] and g.get("fwd_output_dtype") == "float32"
                          for g in store.config_json("hf_quant_config.json")["model"]["parameter_groups"])
        tensors = store.load_tensors((TEXT,))
        r = WeightReader(tensors)
        h = cfg.hidden_size
        embed = r.tensor(TEXT + "embed.weight", (cfg.vocab_size, h))
        unembed = r.tensor(TEXT + "unembed.weight", (cfg.vocab_size, h))[:cfg.unpadded_vocab]
        if fp32_output:
            unembed = unembed.astype(mx.float32)
        cross_q = cross_kv = None
        if cfg.loop is not None:
            rows = 2 * (cfg.loop.end - cfg.loop.start)
            cross_q = r.tensor(TEXT + "middle_cycle_cross_pass_queries", (rows, h))
            cross_kv = r.tensor(TEXT + "middle_cycle_cross_pass_kv_queries", (rows, h))
        layers = [DecoderLayer(**read_layer_parts(r, cfg, i, cfg.is_local(i), cross_q, cross_kv, act_quant))
                  for i in range(cfg.num_layers)]
        model = cls(cfg, plan, embed,
                    r.tensor(TEXT + "embed_norm.weight", (h,)),
                    r.tensor(TEXT + "norm.weight", (h,)),
                    r.tensor(TEXT + "attn_res.output_query", (h,)),
                    unembed, layers)
        if r.unused():
            raise ValueError(f"checkpoint tensors not used by the model: {r.unused()[:10]} ...")
        del tensors, r
        mx.eval(model.parameters())
        return model

    def parameters(self) -> list[mx.array]:
        return collect_arrays([self.embed, self.embed_norm, self.output_norm, self.output_query,
                               self.unembed, self.layers], [])

    def new_cache(self) -> list[VisitCache]:
        return [VisitCache(window=self.layers[v.layer].attention.window) for v in self.plan]

    def forward(self, ids: mx.array, cache: list[VisitCache], offset: int,
                trace: Callable[[int, LayerVisit, ResidualStream], None] | None = None) -> mx.array:
        """ids [1, T] -> final hidden [1, T, H] bf16. `offset` is the absolute position of ids[0, 0].
        Port of model.go:targetModel.Forward (without the draft-model taps)."""
        cfg = self.config
        state = ResidualStream([], model_rms(mx.take(self.embed, ids, axis=0), self.embed_norm, cfg.norm_eps))
        prelude: ResidualStream | None = None
        previous: list[mx.array] | None = None
        for i, visit in enumerate(self.plan):
            if cfg.loop is not None and visit.layer == cfg.loop.start:
                if visit.pass_ == 0:
                    prelude = state
                else:   # restart the loop core from the prelude; the last pass's blocks become messages
                    previous = state.blocks[len(prelude.blocks) + 1:] + [state.partial]
                    state = prelude
            layer = self.layers[visit.layer]
            messages = mix_residuals(previous, layer.message_queries, True) if visit.pass_ > 0 else None
            state = layer(state, messages, cache[i], visit.layer % cfg.residual_block_size == 0, cfg, offset)
            if trace is not None:
                trace(i, visit, state)
        mixed = state.mix(self.output_query, cfg.normalize_residual_values)
        return model_rms(mixed, self.output_norm, cfg.norm_eps)

    def logits(self, hidden: mx.array) -> mx.array:
        """Port of model.go:Unembed (fp32 output path): fp32 [.., unpadded_vocab], softcapped."""
        return softcap(hidden.astype(mx.float32) @ self.unembed.T, self.config.logit_cap)

    def prefill(self, ids: list[int], cache: list[VisitCache], chunk: int = 512, offset: int = 0) -> mx.array:
        """Run ids through the model in chunks; returns logits of the last position [vocab] fp32."""
        if not ids:
            raise ValueError("prefill needs at least one token")
        hidden = None
        for start in range(0, len(ids), chunk):
            part = mx.array(ids[start:start + chunk], dtype=mx.int32)[None]
            hidden = self.forward(part, cache, offset + start)
            mx.eval([hidden] + [a for c in cache for a in c.arrays()])
        return self.logits(hidden[:, -1:])[0, 0]

    def decode_step(self, token: int, cache: list[VisitCache], offset: int) -> mx.array:
        hidden = self.forward(mx.array([[token]], dtype=mx.int32), cache, offset)
        return self.logits(hidden)[0, -1]

    @staticmethod
    def score_logits(logits: mx.array, targets: list[int], top_k: int = 5) -> list[PositionScore]:
        """logits [n, vocab] fp32 for n positions whose next tokens are `targets`."""
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        target = mx.take_along_axis(logprobs, mx.array(targets, dtype=mx.int32)[:, None], axis=-1)[:, 0]
        best = mx.argmax(logprobs, axis=-1)
        top = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[:, :top_k]
        top_lp = mx.take_along_axis(logprobs, top, axis=-1)
        mx.eval(target, best, top, top_lp)
        out = []
        for i, t in enumerate(targets):
            pairs = sorted(zip(top[i].tolist(), top_lp[i].tolist()), key=lambda p: -p[1])
            out.append(PositionScore(t, float(target[i].item()), int(best[i].item()), pairs))
        return out

    def score(self, prompt_ids: list[int], continuation_ids: list[int], chunk: int = 512,
              top_k: int = 5) -> list[PositionScore]:
        """Teacher forcing: one PositionScore per continuation token. The prompt is prefilled in chunks, then
        the continuation (minus its last token) runs as one more forward, like decode/verify would."""
        cache = self.new_cache()
        last = self.prefill(prompt_ids, cache, chunk)
        scores = self.score_logits(last[None], continuation_ids[:1], top_k)
        rest = continuation_ids[:-1]
        if len(continuation_ids) > 1:
            hidden = self.forward(mx.array(rest, dtype=mx.int32)[None], cache, len(prompt_ids))
            scores += self.score_logits(self.logits(hidden)[0], continuation_ids[1:], top_k)
        return scores
