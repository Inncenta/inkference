"""Inkling 2 Mini's built-in drafter (Inkling2ForConditionalGenerationMTP), for greedy speculative decoding.
Port of Ollama v0.40.17 draft.go (MIT, see NOTICE); runner behaviour follows mlxrunner/dflash.go.

One round drafts a block of 8 rows at positions pos..pos+7: the anchor (the last emitted token, which has not
been through the target yet) and 7 learned mask rows. The block attends bidirectionally to itself and to context
K/V built from the target taps of every committed position (< pos). The 7 mask rows are unembedded with the
target's vocabulary matrix (raw scores, rounded to bf16), then a sequential rank-256 "markov head" corrects
each row's scores using the previously drafted token and picks that row's token greedily.

Target taps (FastModel.forward(taps=True)): the residual stream's running block before visits 5, 23 and 41,
and the final hidden state, concatenated as [T, 4 * 2304].

Drafter numerics only change which tokens get proposed. Verification by the target keeps the output exact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mlx.core as mx

from inkference_ref.experts import softcap
from inkference_ref.model import model_rms
from inkference_ref.store import OllamaStore
from inkference_ref.weights import WeightReader

PREFIX = "draft."
GROW = 4096              # context buffer growth (rows)
FLUSH_ROWS = 256         # buffered context rows written eagerly (Ollama's dflashPendingFlushTokens)
SCRATCH = 8              # buffer rows past the context that hold the block's own K/V during a draft


@dataclass(frozen=True)
class DraftConfig:
    width: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ff_width: int
    local_layers: tuple[int, ...]
    window: int
    rope_theta: float
    eps: float
    block: int
    state_width: int
    taps: tuple[int, ...]

    @classmethod
    def from_dict(cls, d: dict) -> "DraftConfig":
        if d.get("markov_head_type") != "rnn_hidden" or d.get("q_bias") or d.get("o_bias"):
            raise ValueError("unsupported Inkling2 drafter configuration")
        return cls(width=d["hidden_size"], layers=d["num_hidden_layers"], heads=d["num_attention_heads"],
                   kv_heads=d["num_key_value_heads"], head_dim=d["head_dim"], ff_width=d["intermediate_size"],
                   local_layers=tuple(d["local_layer_ids"]), window=d["sliding_window_size"],
                   rope_theta=float(d["rope_theta"]), eps=float(d["rms_norm_eps"]), block=d["block_size"],
                   state_width=d["markov_rank"], taps=tuple(d["target_layer_ids"]))


@dataclass
class DraftLayer:
    local: bool
    input_norm: mx.array
    ff_norm: mx.array
    context_norm: mx.array          # dflare_norm: RMS weight of this layer's fused context
    q_norm: mx.array
    k_norm: mx.array
    ctx_k_norm: mx.array
    q: mx.array                     # [out, in] bf16 weights
    k: mx.array
    v: mx.array
    k_ctx: mx.array
    v_ctx: mx.array
    o: mx.array
    gate: mx.array
    up: mx.array
    down: mx.array


@dataclass
class DraftState:
    """Per-request drafter caches: context K/V per layer ([1, kv_heads, capacity, head_dim] bf16, rows =
    absolute positions 0..length-1), the fused tap of the last committed row, and taps not yet written."""
    keys: list
    values: list
    length: int = 0
    feature: mx.array | None = None
    pending: list = field(default_factory=list)
    pending_rows: int = 0


def linear(x: mx.array, w, b: mx.array | None = None) -> mx.array:
    """x @ w.T (+ b); w is a bf16 [out, in] matrix or a quantized (weights, scales, biases, args) tuple."""
    if isinstance(w, tuple):
        y = mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, **w[3])
    else:
        y = x @ w.T
    return y if b is None else y + b


def residual_sum(residual: mx.array, update: mx.array) -> mx.array:
    """draft.go:draftResidualSum: the residual is rounded to bf16, the sum stays fp32 (normalised unrounded)."""
    return residual.astype(mx.bfloat16).astype(mx.float32) + update.astype(mx.float32)


def head_rms(x: mx.array, weight: mx.array, heads: int, dim: int, eps: float) -> mx.array:
    """modelRMS over each head of x [T, heads*dim] -> [T, heads, dim] bf16."""
    return model_rms(x.reshape(x.shape[0], heads, dim), weight, eps)


class DraftModel:
    def __init__(self, cfg: DraftConfig, layers: list[DraftLayer], fuse: mx.array, mask: mx.array, norm: mx.array,
                 recurrent_norm: mx.array, previous: mx.array, rnn_w: mx.array, rnn_b: mx.array,
                 folded_w: mx.array, folded_b: mx.array, embed: mx.array, embed_norm: mx.array, embed_eps: float,
                 unembed: mx.array, logit_cap: float):
        self.cfg = cfg
        self.layers = layers
        self.fuse = fuse                    # [layers + 1, taps] bf16, already softmaxed per row
        self.mask = mask                    # [W]
        self.norm = norm                    # final norm [W]
        self.recurrent_norm = recurrent_norm
        self.previous = previous            # markov_w1 [padded vocab, S]
        self.rnn_w, self.rnn_b = rnn_w, rnn_b          # [3S, 2(S+W)], [3S]
        self.folded_w, self.folded_b = folded_w, folded_b  # unembed @ hidden_out: [V, S], [V]
        self.embed, self.embed_norm, self.embed_eps = embed, embed_norm, embed_eps   # the target's
        self.unembed = unembed              # the target's bf16 vocabulary matrix [V, W]
        self.logit_cap = logit_cap
        self.scan = None                    # optional quantized copy of `unembed` (enable_candidate_head)
        self.folded_q = None                # optional quantized copy of folded_w (enable_quantized_markov)

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_store(cls, target, store: OllamaStore | None = None) -> "DraftModel":
        """Load draft.* next to an already loaded FastModel `target` (shares its embedding and unembedding)."""
        store = store or OllamaStore()
        cfg = DraftConfig.from_dict(store.config_json("draft/config.json"))
        tcfg = target.config
        if cfg.width != tcfg.hidden_size or cfg.taps[-1] != len(target.plan) or cfg.block != 8:
            raise ValueError(f"drafter does not match the target: {cfg}")
        if tuple(cfg.taps[:-1]) != tuple(target.tap_visits):
            raise ValueError(f"drafter taps {cfg.taps} differ from the target's tap visits {target.tap_visits}")
        r = WeightReader(store.load_tensors((PREFIX,)))
        w, kv = cfg.width, cfg.kv_heads * cfg.head_dim
        p = PREFIX
        layers = []
        for i in range(cfg.layers):
            l, a = f"{p}layers.{i}.", f"{p}layers.{i}.self_attn."
            layers.append(DraftLayer(
                local=i in cfg.local_layers,
                input_norm=r.tensor(l + "input_layernorm.weight", (w,)),
                ff_norm=r.tensor(l + "post_attention_layernorm.weight", (w,)),
                context_norm=r.tensor(l + "dflare_norm.weight", (w,)),
                q_norm=r.tensor(a + "q_norm.weight", (cfg.head_dim,)),
                k_norm=r.tensor(a + "k_norm.weight", (cfg.head_dim,)),
                ctx_k_norm=r.tensor(a + "k_norm_ctx.weight", (cfg.head_dim,)),
                q=r.tensor(a + "q_proj.weight", (cfg.heads * cfg.head_dim, w)),
                k=r.tensor(a + "k_proj.weight", (kv, w)),
                v=r.tensor(a + "v_proj.weight", (kv, w)),
                k_ctx=r.tensor(a + "k_proj_ctx.weight", (kv, w)),
                v_ctx=r.tensor(a + "v_proj_ctx.weight", (kv, w)),
                o=r.tensor(a + "o_proj.weight", (w, cfg.heads * cfg.head_dim)),
                gate=r.tensor(l + "mlp.gate_proj.weight", (cfg.ff_width, w)),
                up=r.tensor(l + "mlp.up_proj.weight", (cfg.ff_width, w)),
                down=r.tensor(l + "mlp.down_proj.weight", (w, cfg.ff_width))))
        s = cfg.state_width
        fuse = r.tensor(p + "fuse_weight", (cfg.layers + 1, len(cfg.taps)))
        fuse = mx.softmax(fuse.astype(mx.float32), axis=-1, precise=True).astype(mx.bfloat16)
        hm = p + "markov_head."
        hidden_out_w = r.tensor(hm + "hidden_out.weight", (w, s))
        hidden_out_b = r.tensor(hm + "hidden_out.bias", (w,))
        model = cls(cfg, layers, fuse,
                    mask=r.tensor(p + "mask_embed", (w,)), norm=r.tensor(p + "norm.weight", (w,)),
                    recurrent_norm=r.tensor(hm + "dflare_norm.weight", (w,)),
                    previous=r.tensor(hm + "markov_w1.weight", (tcfg.vocab_size, s)),
                    rnn_w=r.tensor(hm + "rnn_proj.weight", (3 * s, 2 * (s + w))),
                    rnn_b=r.tensor(hm + "rnn_proj.bias", (3 * s,)),
                    folded_w=None, folded_b=None,
                    embed=target.embed, embed_norm=target.embed_norm, embed_eps=tcfg.norm_eps,
                    unembed=target.unembed, logit_cap=tcfg.logit_cap)
        if r.unused():
            raise ValueError(f"drafter tensors not used: {r.unused()[:10]}")
        model.folded_w, model.folded_b = fold_head(target.unembed, hidden_out_w, hidden_out_b)
        mx.eval(model.parameters())
        return model

    def parameters(self) -> list[mx.array]:
        out = [self.fuse, self.mask, self.norm, self.recurrent_norm, self.previous, self.rnn_w, self.rnn_b,
               self.folded_w, self.folded_b]
        if self.scan is not None:
            out += list(self.scan)
        if self.folded_q is not None:
            out += list(self.folded_q)
        for l in self.layers:
            out += [l.input_norm, l.ff_norm, l.context_norm, l.q_norm, l.k_norm, l.ctx_k_norm]
            for w in (l.q, l.k, l.v, l.k_ctx, l.v_ctx, l.o, l.gate, l.up, l.down):
                out += list(w[:3]) if isinstance(w, tuple) else [w]
        return out

    # ---------------------------------------------------------------- context
    def new_state(self, capacity: int = 0) -> DraftState:
        """capacity > 0 reserves context rows for that many positions now (no grow-and-copy later)."""
        state = DraftState(keys=[None] * self.cfg.layers, values=[None] * self.cfg.layers)
        if capacity > 0:
            shape = (1, self.cfg.kv_heads, (capacity + SCRATCH + GROW - 1) // GROW * GROW, self.cfg.head_dim)
            state.keys = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(self.cfg.layers)]
            state.values = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(self.cfg.layers)]
            mx.eval(state.keys, state.values)
        return state

    def rewind(self, state: DraftState, length: int, feature: mx.array | None) -> None:
        """Go back to a state whose context held `length` positions (rows below it are never rewritten), with
        that state's fused feature (flush first when taking it: pending rows are not part of a saved state)."""
        if length > state.length:
            raise ValueError(f"cannot rewind to {length}: only {state.length} context rows are written")
        state.pending, state.pending_rows = [], 0
        state.length = length
        state.feature = feature

    def extend_context(self, state: DraftState, taps: mx.array, start: int) -> None:
        """Buffer the taps [n, taps*W] of committed positions start..start+n-1 (written on the next draft or
        once FLUSH_ROWS are waiting)."""
        if start != state.length + state.pending_rows:
            raise ValueError(f"context holds {state.length + state.pending_rows} positions, got rows at {start}")
        state.pending.append(taps)
        state.pending_rows += taps.shape[0]
        if state.pending_rows >= FLUSH_ROWS:
            self.flush(state)

    def mix(self, taps: mx.array, row: int, weight: mx.array) -> mx.array:
        """draft.go:mix: fuse the taps [n, taps*W] with softmaxed weights, then modelRMS -> bf16 [n, W]."""
        n, w = taps.shape[0], self.cfg.width
        x = taps.reshape(n, len(self.cfg.taps), w).astype(mx.float32)
        fused = mx.sum(x * self.fuse[row].astype(mx.float32)[None, :, None], axis=1)
        return model_rms(fused, weight, self.cfg.eps)

    def flush(self, state: DraftState) -> None:
        if not state.pending:
            return
        cfg = self.cfg
        taps = state.pending[0] if len(state.pending) == 1 else mx.concatenate(state.pending, axis=0)
        n, start = taps.shape[0], state.length
        for i, layer in enumerate(self.layers):
            ctx = self.mix(taps, i, layer.context_norm)
            k = head_rms(linear(ctx, layer.k_ctx), layer.ctx_k_norm, cfg.kv_heads, cfg.head_dim, cfg.eps)
            k = mx.fast.rope(k.transpose(1, 0, 2)[None], cfg.head_dim, traditional=False, base=cfg.rope_theta,
                             scale=1.0, offset=start)
            v = linear(ctx, layer.v_ctx).reshape(n, cfg.kv_heads, cfg.head_dim).transpose(1, 0, 2)[None]
            self._write(state, i, k, v, start)
        state.feature = self.mix(taps[-1:], cfg.layers, self.recurrent_norm)[0]
        state.length = start + n
        state.pending, state.pending_rows = [], 0

    def _write(self, state: DraftState, i: int, k: mx.array, v: mx.array, start: int) -> None:
        """Write k/v [1, kv_heads, n, D] at rows start.. (in place), growing the buffer when needed."""
        need = start + k.shape[2] + SCRATCH
        keys = state.keys[i]
        if keys is None or keys.shape[2] < need:
            cap = (need + GROW - 1) // GROW * GROW
            grown_k = mx.zeros((1, self.cfg.kv_heads, cap, self.cfg.head_dim), dtype=mx.bfloat16)
            grown_v = mx.zeros_like(grown_k)
            if keys is not None and start:
                grown_k[:, :, :start] = keys[:, :, :start]
                grown_v[:, :, :start] = state.values[i][:, :, :start]
            state.keys[i], state.values[i] = grown_k, grown_v
        end = start + k.shape[2]
        state.keys[i][:, :, start:end] = k
        state.values[i][:, :, start:end] = v

    # ---------------------------------------------------------------- drafting
    def propose(self, state: DraftState, anchor, pos: int, count: int | None = None, sampler=None):
        """Draft the tokens after `anchor` (an int or a 1-element int array) at position `pos`. The context must
        hold exactly the positions before `pos`. The whole block always runs (its attention is bidirectional, so
        the 7 mask rows shape each other), but only the first `count` rows are unembedded and selected: their
        tokens are the same as with all 7. Returns int32 [count], lazily evaluated. With a sampler
        (inkference_fast.sampling.Sampler) each row's token is sampled from its processed scores q instead, and the
        result is (tokens, q log-probs [count, V]) for speculative sampling."""
        count = self.cfg.block - 1 if count is None else count
        self.flush(state)
        if state.length != pos:
            raise ValueError(f"drafter context ends at {state.length}, anchor is at {pos}")
        if state.feature is None:
            raise ValueError("the drafter needs at least one committed context row")
        hidden = self.block_hidden(state, anchor, pos)                      # [8, W] bf16
        rows = hidden[1:1 + count]                                          # the first `count` mask rows
        anchor_id = anchor if isinstance(anchor, mx.array) else mx.array([anchor], dtype=mx.int32)
        anchor_id = anchor_id.reshape(1).astype(mx.int32)
        if self.scan is not None and self.candidates:                      # approximate head (drafting only)
            if sampler is not None:
                raise ValueError("sampled drafting needs full-vocabulary scores (candidates=0)")
            return self.select_candidates(rows, state.feature, anchor_id)
        if self.scan is not None:                                           # approximate base scores only
            wq, scales, biases = self.scan
            base = mx.quantized_matmul(rows, wq, scales, biases, transpose=True, **self.scan_args)
        else:
            base = linear(rows, self.unembed)                               # [count, V] bf16 (fp32 accumulation)
        return self.select(rows, base, state.feature, anchor_id, sampler=sampler, pos=pos)

    # ---------------------------------------------------------------- approximate head
    def enable_candidate_head(self, bits: int = 4, group_size: int = 64, candidates: int = 64) -> None:
        """Drafting shortcut (output stays exact; only proposals can change): score the vocabulary with a
        `bits`-bit copy of the vocabulary matrix, keep the top `candidates` per row, rescore those exactly with the
        bf16 rows, and run the markov head on the candidates only (no full-vocabulary pass per step).
        candidates=0: only the base scores come from the quantized copy; the markov head stays full-vocabulary."""
        self.scan = mx.quantize(self.unembed, group_size=group_size, bits=bits)
        self.scan_args = dict(group_size=group_size, bits=bits)
        self.candidates = candidates
        mx.eval(self.scan)

    def enable_fast_drafting(self) -> None:
        """The measured-safe drafting shortcuts (REPORT_step3): a 4-bit copy of the vocabulary matrix for the base
        scores, a 4-bit markov correction and 8-bit layer weights. On 15 prompts the mean accepted length at depth
        7 stayed at 2.445 (exact drafter 2.442) while a 7-row draft went from 19.4 to 10.4 ms."""
        self.enable_candidate_head(bits=4, candidates=0)
        self.enable_quantized_markov(bits=4)
        self.enable_quantized_layers(bits=8)

    def enable_quantized_layers(self, bits: int = 8, group_size: int = 64) -> None:
        """Drafting shortcut: the drafter layers' projections read a `bits`-bit copy of their weights."""
        args = dict(group_size=group_size, bits=bits)
        for layer in self.layers:
            for name in ("q", "k", "v", "k_ctx", "v_ctx", "o", "gate", "up", "down"):
                w = getattr(layer, name)
                if not isinstance(w, tuple):
                    q = mx.quantize(w, **args)
                    mx.eval(q)
                    setattr(layer, name, (*q, args))

    def enable_quantized_markov(self, bits: int = 4, group_size: int = 64) -> None:
        """Drafting shortcut: the markov head's per-step full-vocabulary correction (Folded, [V, 256]) reads a
        `bits`-bit copy instead of 102 MB of bf16 per drafted token."""
        self.folded_q = mx.quantize(self.folded_w, group_size=group_size, bits=bits)
        self.folded_args = dict(group_size=group_size, bits=bits)
        mx.eval(self.folded_q)

    def select_candidates(self, rows: mx.array, feature: mx.array, anchor: mx.array) -> mx.array:
        n, k = rows.shape[0], self.candidates
        wq, scales, biases = self.scan
        approx = mx.quantized_matmul(rows, wq, scales, biases, transpose=True, **self.scan_args)   # [n, V]
        cand = mx.argpartition(-approx, kth=k - 1, axis=-1)[:, :k]                               # [n, K]
        flat = cand.reshape(-1)
        exact = mx.take(self.unembed, flat, axis=0).reshape(n, k, -1)                            # [n, K, W] bf16
        base = (exact.astype(mx.float32) @ rows.astype(mx.float32)[:, :, None])[..., 0].astype(mx.bfloat16)
        fw = mx.take(self.folded_w, flat, axis=0).reshape(n, k, -1)                              # [n, K, S]
        fb = mx.take(self.folded_b, flat, axis=0).reshape(n, k)
        return self.select(rows, base, feature, anchor, cand=cand, folded=(fw, fb))

    def block_hidden(self, state: DraftState, anchor, pos: int) -> mx.array:
        cfg = self.cfg
        ids = anchor if isinstance(anchor, mx.array) else mx.array([anchor], dtype=mx.int32)
        first = model_rms(mx.take(self.embed, ids.reshape(1), axis=0), self.embed_norm, self.embed_eps)
        x = mx.concatenate([first, mx.broadcast_to(self.mask, (cfg.block - 1, cfg.width))], axis=0)
        for i, layer in enumerate(self.layers):
            x = self.layer_forward(state, i, layer, x, pos)
        return model_rms(x, self.norm, cfg.eps)

    def layer_forward(self, state: DraftState, i: int, layer: DraftLayer, x: mx.array, pos: int) -> mx.array:
        """draft.go:draftLayer.forward for the block rows. The block's own K/V go into the scratch rows right
        after the context (not committed), so attention reads one contiguous range of the buffer."""
        cfg = self.cfg
        n = x.shape[0]
        xn = model_rms(x, layer.input_norm, cfg.eps)
        q = head_rms(linear(xn, layer.q), layer.q_norm, cfg.heads, cfg.head_dim, cfg.eps)
        q = mx.fast.rope(q.transpose(1, 0, 2)[None], cfg.head_dim, traditional=False, base=cfg.rope_theta,
                         scale=1.0, offset=pos)
        k = head_rms(linear(xn, layer.k), layer.k_norm, cfg.kv_heads, cfg.head_dim, cfg.eps)
        k = mx.fast.rope(k.transpose(1, 0, 2)[None], cfg.head_dim, traditional=False, base=cfg.rope_theta,
                         scale=1.0, offset=pos)
        v = linear(xn, layer.v).reshape(n, cfg.kv_heads, cfg.head_dim).transpose(1, 0, 2)[None]
        self._write(state, i, k, v, pos)                   # scratch rows pos..pos+n-1, overwritten later
        end = pos + n
        lo = max(0, end - n - cfg.window) if layer.local else 0
        keys = state.keys[i][:, :, lo:end]
        values = state.values[i][:, :, lo:end]
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=1.0 / math.sqrt(cfg.head_dim))
        attention = linear(out[0].transpose(1, 0, 2).reshape(n, cfg.heads * cfg.head_dim), layer.o)
        residual = residual_sum(x, attention)
        ff = model_rms(residual, layer.ff_norm, cfg.eps)
        g, u = linear(ff, layer.gate), linear(ff, layer.up)
        return residual_sum(residual, linear(nn_silu(g) * u, layer.down))

    def select(self, rows: mx.array, base: mx.array, feature: mx.array, anchor: mx.array,
               cand: mx.array | None = None, folded: tuple | None = None, sampler=None, pos: int = 0):
        """draft.go:Select with a greedy choice: the markov head's state runs over the rows in order; each row's
        bf16 scores are base + folded(latent), softcapped and rounded to bf16 again; ties pick the lower id.
        With `cand` [n, K], base [n, K] and folded = ([n, K, S], [n, K]) hold only those candidates' rows.
        With a sampler, row i's token (position pos + 1 + i) is sampled from its processed scores, the markov state
        follows the sampled token, and the result is (tokens, q log-probs [n, V])."""
        s = self.cfg.state_width
        state = mx.zeros((1, s), dtype=mx.bfloat16)
        last = anchor
        out = []
        qs = []
        for i in range(rows.shape[0]):
            prev = mx.take(self.previous, last, axis=0)                     # [1, S]
            gates = linear(mx.concatenate([state, prev, rows[i:i + 1], feature[None]], axis=-1),
                           self.rnn_w, self.rnn_b)
            keep = mx.sigmoid(gates[:, :s])
            update = mx.tanh(gates[:, s:2 * s])
            latent = mx.tanh(gates[:, 2 * s:])
            state = keep * state + (keep * -1 + 1) * update
            if cand is None and self.folded_q is not None:
                wq, scales, biases = self.folded_q
                correction = mx.quantized_matmul(latent, wq, scales, biases, transpose=True,
                                                 **self.folded_args) + self.folded_b               # [1, V]
            elif cand is None:
                correction = linear(latent, self.folded_w, self.folded_b)          # [1, V]
            else:
                correction = linear(latent, folded[0][i], folded[1][i])            # [1, K]
            corrected = base[i:i + 1] + correction
            scores = softcap(corrected.astype(mx.float32), self.logit_cap).astype(mx.bfloat16)
            if sampler is not None:
                last, lq = sampler.draft_token(scores, pos + 1 + i)
                qs.append(lq)
            else:
                best = mx.argmax(scores, axis=-1)
                last = (best if cand is None else mx.take(cand[i], best)).astype(mx.int32)
            out.append(last)
        if sampler is not None:
            return mx.concatenate(out), mx.concatenate(qs, axis=0)
        return mx.concatenate(out)


def nn_silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def fold_head(unembed: mx.array, hidden_out_w: mx.array, hidden_out_b: mx.array, rows: int = 32768):
    """draft.go:150-157: Folded = unembed @ hidden_out (bf16 values, fp32 accumulation), in row chunks so the
    temporary fp32 copy of the vocabulary matrix stays small. Returns ([V, S], [V]) bf16."""
    w32 = hidden_out_w.astype(mx.float32)
    b32 = hidden_out_b.astype(mx.float32)
    ws, bs = [], []
    for start in range(0, unembed.shape[0], rows):
        chunk = unembed[start:start + rows].astype(mx.float32)
        ws.append((chunk @ w32).astype(mx.bfloat16))
        bs.append((chunk @ b32).astype(mx.bfloat16))
        mx.eval(ws[-1], bs[-1])
    return mx.concatenate(ws, axis=0), mx.concatenate(bs, axis=0)
