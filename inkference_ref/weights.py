"""Tensor names, shapes and layouts -> model components. Port of weights.go.

Every tensor is checked for shape (and dtype where it matters); `WeightReader.unused()` lets the loader
prove that nothing in the checkpoint was ignored."""
from __future__ import annotations

import mlx.core as mx

from .attention import Attention
from .config import TextConfig
from .conv import ShortConv
from .experts import ExpertBank, RoutedExperts
from .residual import MessageGate

TEXT = "model.llm."


class WeightReader:
    def __init__(self, tensors: dict[str, mx.array]):
        self.tensors = tensors
        self.used: set[str] = set()

    def tensor(self, name: str, shape: tuple[int, ...], dtype: mx.Dtype | None = None) -> mx.array:
        t = self.tensors.get(name)
        if t is None:
            raise KeyError(f"Inkling2 tensor {name!r} is missing")
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"Inkling2 tensor {name!r} has shape {tuple(t.shape)}, want {tuple(shape)}")
        if dtype is not None and t.dtype != dtype:
            raise ValueError(f"Inkling2 tensor {name!r} has dtype {t.dtype}, want {dtype}")
        self.used.add(name)
        return t

    def has(self, name: str) -> bool:
        return name in self.tensors

    def unused(self) -> list[str]:
        return sorted(set(self.tensors) - self.used)


def read_conv(r: WeightReader, prefix: str, taps: int, channels: int, heads: int, input_width: int) -> ShortConv:
    """Port of weights.go:shortConv. Static weights are stored [C, 1, taps] and used as [taps, C]."""
    if heads > 0:
        return ShortConv(weight=r.tensor(prefix + ".static_w", (taps, channels)),
                         dynamic=r.tensor(prefix + ".weight_proj", (heads * taps, input_width)), heads=heads)
    return ShortConv(weight=r.tensor(prefix + ".weight", (channels, 1, taps)).squeeze(1).transpose(1, 0))


def read_attention(r: WeightReader, cfg: TextConfig, prefix: str, local: bool) -> Attention:
    """Port of weights.go:attention."""
    if local:
        dim, heads, kv_heads = cfg.local_head_dim, cfg.local_heads, cfg.local_kv_heads
        rel_range, window, dynamic_heads = cfg.window, cfg.window, 0
    else:
        dim, heads, kv_heads = cfg.head_dim, cfg.heads, cfg.kv_heads
        rel_range, window, dynamic_heads = cfg.rel_extent, 0, kv_heads
    h, width, kv_width = cfg.hidden_size, dim * heads, dim * kv_heads
    return Attention(
        wq=r.tensor(prefix + "wq_du.weight", (width, h)),
        wk=r.tensor(prefix + "wk_dv.weight", (kv_width, h)),
        wv=r.tensor(prefix + "wv_dv.weight", (kv_width, h)),
        wo=r.tensor(prefix + "wo_ud.weight", (h, width)),
        wr=r.tensor(prefix + "wr_du.weight", (heads * cfg.rel_dim, h)),
        wgate=r.tensor(prefix + "gate_attn.weight", (width, h)),
        wsink=r.tensor(prefix + "attn_sink_proj.weight", (heads, h)),
        position_projection=r.tensor(prefix + "rel_logits_proj.proj", (cfg.rel_dim, rel_range)),
        q_scale=r.tensor(prefix + "q_l2_clip.scale", (heads, dim)),
        r_scale=r.tensor(prefix + "rel_l2_clip.scale", (heads, cfg.rel_dim)),
        key_conv=read_conv(r, prefix + "k_sconv", cfg.conv_taps, kv_width, dynamic_heads, h),
        value_conv=read_conv(r, prefix + "v_sconv", cfg.conv_taps, kv_width, dynamic_heads, h),
        head_dim=dim, heads=heads, kv_heads=kv_heads, window=window, eps=cfg.norm_eps,
        qk_clip=cfg.qk_clip, rel_clip=cfg.rel_clip, log_floor=cfg.log_floor, log_alpha=cfg.log_alpha,
    )


def read_bank(r: WeightReader, name: str, experts: int, rows: int, cols: int) -> ExpertBank:
    """Port of weights.go:expertBank. NVFP4 banks have per-expert amax + a denominator; MXFP8 banks do not."""
    if r.has(name + "_amax"):
        return ExpertBank(weight=r.tensor(name, (experts, rows, cols // 8), mx.uint32),
                          scales=r.tensor(name + "_scale", (experts, rows, cols // 16), mx.uint8),
                          mode="nvfp4",
                          amax=r.tensor(name + "_amax", (experts,), mx.float32),
                          denominator=r.tensor(name + "_outer_scale_denominator", (1,), mx.float32))
    return ExpertBank(weight=r.tensor(name, (experts, rows, cols // 4), mx.uint32),
                      scales=r.tensor(name + "_scale", (experts, rows, cols // 32), mx.uint8), mode="mxfp8")


def read_layer_parts(r: WeightReader, cfg: TextConfig, index: int, local: bool,
                     cross_queries: mx.array | None, cross_kv_queries: mx.array | None, act_quant: bool) -> dict:
    """Port of weights.go:layer. Returns the keyword arguments of model.DecoderLayer."""
    p = f"{TEXT}layers.{index}."
    h = cfg.hidden_size
    parts = {
        "attention": read_attention(r, cfg, p + "attn.", local),
        "attention_output": read_conv(r, p + "attn_sconv", cfg.conv_taps, h, 0, 0),
        "ffn_norm": r.tensor(p + "mlp_norm.weight", (h,)),
        "ffn_query": r.tensor(f"{TEXT}attn_res.mlp_queries.{index}", (h,)),
        "ffn_output": read_conv(r, p + "mlp_sconv", cfg.conv_taps, h, 0, 0),
        "experts": RoutedExperts(
            router=r.tensor(p + "mlp.gate.weight", (cfg.experts, h)).astype(mx.float32),
            bias=r.tensor(p + "mlp.gate.bias", (cfg.experts,), mx.float32) if cfg.gate_bias else None,
            gate_up=read_bank(r, p + "mlp.experts.w13_weight", cfg.experts, 2 * cfg.expert_width, h),
            down=read_bank(r, p + "mlp.experts.w2_weight", cfg.experts, h, cfg.expert_width),
            top_k=cfg.top_k, route_scale=cfg.route_scale, gate_cap=cfg.gate_cap, up_cap=cfg.up_cap,
            act_quant=act_quant),
        "attention_query": None,
        "message_gates": None,
        "message_queries": None,
    }
    if local:
        norm = r.tensor(p + "attn_norm.weight", (h,))
        parts["attention_norms"] = [norm, norm, norm]
    else:
        parts["attention_norms"] = [r.tensor(p + f"{x}_input_norm.weight", (h,)) for x in ("q", "k", "v")]
    if index > 0:
        parts["attention_query"] = r.tensor(f"{TEXT}attn_res.attn_queries.{index - 1}", (h,) if local else (3, h))
    loop = cfg.loop
    if loop is not None and loop.start <= index < loop.end:
        row = 2 * (index - loop.start)
        parts["message_queries"] = mx.concatenate(
            [cross_queries[row:row + 1], cross_kv_queries[row:row + 2], cross_queries[row + 1:row + 2]], axis=0)
        gates = []
        for name in ("attn", "k", "v", "mlp"):
            stem = p + f"controllers.{name}."
            gates.append(MessageGate(
                down=r.tensor(stem + "down_weight", (loop.gate_rank, 2 * h)),
                gain=r.tensor(stem + "gain_weight", (h, loop.gate_rank)).astype(mx.float32),
                forget=r.tensor(stem + "forget_weight", (h, loop.gate_rank)).astype(mx.float32)))
        parts["message_gates"] = gates
    return parts
