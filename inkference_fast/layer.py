"""FastDecoderLayer: inkference_ref.model.DecoderLayer.forward with the residual-stream glue fused.

Per layer visit:
1. mix + RMSNorm (+ message gates);
2. attention;
3. conv + residual add;
4. mix + RMSNorm (+ message gate);
5. experts;
6. conv + residual update.
"""
from __future__ import annotations

import mlx.core as mx

from inkference_ref.cache import CONV_ATTN_OUT, CONV_FFN_OUT
from inkference_ref.model import DecoderLayer, model_rms
from inkference_ref.residual import ResidualStream

from .kernels import enabled
from .kernels.conv import short_conv, short_conv_residual
from .kernels.glue import message_gate, mix_norm


class FastDecoderLayer:
    def __init__(self, layer: DecoderLayer):
        self.layer = layer
        query = layer.attention_query
        self.attn_query = None if query is None else (query[None] if query.ndim == 1 else query).astype(mx.float32)
        norms = layer.attention_norms
        self.attn_norms = norms[0][None] if self.attn_query is not None and self.attn_query.shape[0] == 1 else mx.stack(norms)
        self.attn_norms3 = mx.stack(norms).astype(mx.float32)  # per input index (q, k, v), for the gated path
        self.ffn_query = layer.ffn_query[None].astype(mx.float32)
        self.ffn_norm = layer.ffn_norm[None]
        self.ffn_norm32 = self.ffn_norm.astype(mx.float32)
        self.msg_queries = None
        if layer.message_gates is not None:
            gates = layer.message_gates
            self.down = mx.stack([g.down for g in gates])       # [4, rank, 2H] bf16
            # bf16 holds the reference's fp32 gain/forget values exactly (they were cast up from bf16 storage)
            self.gain = mx.stack([g.gain for g in gates]).astype(mx.bfloat16)      # [4, H, rank]
            self.forget = mx.stack([g.forget for g in gates]).astype(mx.bfloat16)
            self.msg_queries = layer.message_queries.astype(mx.float32)

    def parameters(self) -> list[mx.array]:
        out = [a for a in (self.attn_query, self.attn_norms, self.attn_norms3, self.ffn_query, self.ffn_norm,
                           self.ffn_norm32, self.msg_queries) if a is not None]
        if self.msg_queries is not None:
            out += [self.down, self.gain, self.forget]
        return out

    def __call__(self, state: ResidualStream, messages: mx.array | None, cache, boundary: bool, cfg,
                 offset: int) -> ResidualStream:
        layer = self.layer
        if not enabled("glue") or self.attn_query is None or not state.blocks:
            return layer(state, None if messages is None else messages[None], cache, boundary, cfg, offset)
        eps = cfg.norm_eps
        t = state.partial.shape[1]
        sources = state.blocks + [state.partial]

        # 1. attention inputs as one [T, Q, H] array: Q = 1 when q, k and v share their input, else 3. The
        # decode path reads it in place; xq, xk, xv are views for the prefill path (never computed in decode).
        if messages is None:
            _, qkv = mix_norm(sources, self.attn_query, self.attn_norms, eps, out_mixed=False)
        else:
            mixed, _ = mix_norm(sources, self.attn_query, None, eps, out_mixed=True)    # [T, 1 or 3, H]
            qkv = message_gate(mixed, messages, self.down[0:3], self.gain[0:3], self.forget[0:3],
                               self.attn_norms3, eps, msg_offset=0)
        if qkv.shape[1] == 1:
            xq = xk = xv = qkv[:, 0][None]
        else:
            xq, xk, xv = (qkv[:, i][None] for i in range(3))

        # 2. attention, then 3. attention-output conv + residual
        attention = layer.attention(xq, xk, xv, cache, offset, qkv=qkv)
        if boundary:
            y, cache.conv_tails[CONV_ATTN_OUT] = short_conv(layer.attention_output, attention, None,
                                                            cache.conv_tails[CONV_ATTN_OUT])
            sub = ResidualStream(state.blocks + [state.partial], y)
        else:
            _, cache.conv_tails[CONV_ATTN_OUT], total = short_conv_residual(
                layer.attention_output, attention, cache.conv_tails[CONV_ATTN_OUT], state.partial, mx.float32)
            sub = ResidualStream(list(state.blocks), total)

        # 4. FFN input, 5. experts, 6. FFN-output conv + residual update
        ffn_sources = sub.blocks + [sub.partial]
        if messages is None:
            _, normed = mix_norm(ffn_sources, self.ffn_query, self.ffn_norm, eps, out_mixed=False)
        else:
            mixed, _ = mix_norm(ffn_sources, self.ffn_query, None, eps, out_mixed=True)
            normed = message_gate(mixed, messages, self.down[3:4], self.gain[3:4], self.forget[3:4],
                                  self.ffn_norm32, eps, msg_offset=3)
        ffn = layer.experts(normed.reshape(1, t, -1))                     # [T, 1, H] -> [1, T, H], a view
        _, cache.conv_tails[CONV_FFN_OUT], partial = short_conv_residual(
            layer.ffn_output, ffn, cache.conv_tails[CONV_FFN_OUT], sub.partial, state.partial.dtype)
        return ResidualStream(sub.blocks, partial)
