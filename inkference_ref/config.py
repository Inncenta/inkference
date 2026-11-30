"""Model configuration and the looped execution plan. Port of config.go."""
from __future__ import annotations

from dataclasses import dataclass

MAX_LAYER_COUNT = 1024


@dataclass(frozen=True)
class LoopConfig:
    start: int
    end: int
    passes: int
    gate_rank: int


@dataclass(frozen=True)
class LayerVisit:
    layer: int
    pass_: int
    local: bool


@dataclass(frozen=True)
class TextConfig:
    """Port of config.go:textConfig (same fields, Python names)."""
    num_layers: int
    local_layers: tuple[int, ...]
    residual_block_size: int
    normalize_residual_values: bool
    loop: LoopConfig | None
    hidden_size: int
    vocab_size: int
    unpadded_vocab: int
    context: int
    head_dim: int
    heads: int
    kv_heads: int
    local_head_dim: int
    local_heads: int
    local_kv_heads: int
    rel_dim: int
    rel_extent: int
    window: int
    conv_taps: int
    experts: int
    shared_experts: int
    top_k: int
    expert_width: int
    norm_eps: float
    qk_clip: float
    rel_clip: float
    log_floor: float
    log_alpha: float
    route_scale: float
    gate_cap: float
    up_cap: float
    logit_cap: float
    gate_bias: bool
    value_norm: bool
    q_bias: bool
    o_bias: bool

    @classmethod
    def from_dict(cls, d: dict) -> "TextConfig":
        loop = d.get("loop_config")
        if loop is not None and loop.get("is_varloop", False):
            raise ValueError("variable Inkling2 loops are unsupported")
        return cls(
            num_layers=d["num_hidden_layers"],
            local_layers=tuple(d["local_layer_ids"]),
            residual_block_size=d["n_layers_per_attn_res_block"],
            normalize_residual_values=d["attn_res_normalize_values"],
            loop=None if loop is None else LoopConfig(loop["core_start"], loop["core_end"],
                                                      loop["num_passes"], loop["gate_rank"]),
            hidden_size=d["hidden_size"],
            vocab_size=d["vocab_size"],
            unpadded_vocab=d["unpadded_vocab_size"],
            context=d["model_max_length"],
            head_dim=d["head_dim"],
            heads=d["num_attention_heads"],
            kv_heads=d["num_key_value_heads"],
            local_head_dim=d["swa_head_dim"],
            local_heads=d["swa_num_attention_heads"],
            local_kv_heads=d["swa_num_key_value_heads"],
            rel_dim=d["d_rel"],
            rel_extent=d["rel_extent"],
            window=d["sliding_window_size"],
            conv_taps=d["sconv_kernel_size"],
            experts=d["n_routed_experts"],
            shared_experts=d["n_shared_experts"],
            top_k=d["num_experts_per_tok"],
            expert_width=d["intermediate_size"],
            norm_eps=d["rms_norm_eps"],
            qk_clip=d["qk_l2_clip_threshold"],
            rel_clip=d["rel_l2_clip_threshold"],
            log_floor=d["log_scaling_n_floor"],
            log_alpha=d["log_scaling_alpha"],
            route_scale=d["route_scale"],
            gate_cap=d["mlp_gate_softcap"],
            up_cap=d["mlp_up_softcap"],
            logit_cap=d["final_logit_softcapping"],
            gate_bias=d["use_gate_bias"],
            value_norm=d["use_value_norm_no_gamma"],
            q_bias=d["q_bias"],
            o_bias=d["o_bias"],
        )

    def validate(self) -> None:
        """Port of config.go:textConfig.validate."""
        if self.hidden_size <= 0 or self.unpadded_vocab <= 0 or self.unpadded_vocab > self.vocab_size or self.context <= 0:
            raise ValueError("invalid Inkling2 hidden size, vocabulary or context")
        if (self.head_dim <= 0 or self.kv_heads <= 0 or self.heads <= 0 or self.heads % self.kv_heads
                or self.local_head_dim <= 0 or self.local_kv_heads <= 0 or self.local_heads <= 0
                or self.local_heads % self.local_kv_heads):
            raise ValueError("invalid Inkling2 attention dimensions")
        if (self.conv_taps <= 0 or self.rel_dim <= 0 or self.rel_extent <= 0 or self.window <= 0
                or self.norm_eps <= 0 or self.qk_clip <= 0 or self.rel_clip <= 0):
            raise ValueError("invalid Inkling2 convolution, attention or normalization settings")
        if (self.top_k <= 0 or self.top_k > self.experts or self.expert_width <= 0 or self.route_scale <= 0
                or self.gate_cap < 0 or self.up_cap < 0 or self.logit_cap < 0):
            raise ValueError("invalid Inkling2 expert routing or softcap settings")
        if self.shared_experts != 0 or self.q_bias or self.o_bias or not self.value_norm:
            raise ValueError("unsupported Inkling2 expert, attention bias or value normalization configuration")
        if self.loop is not None:
            lp = self.loop
            if lp.start < 0 or lp.end > self.num_layers or lp.start >= lp.end or lp.passes < 2 or lp.gate_rank <= 0:
                raise ValueError(f"invalid Inkling2 loop {lp}")
            if lp.start % self.residual_block_size or lp.end % self.residual_block_size or not self.normalize_residual_values:
                raise ValueError("Inkling2 looping requires aligned residual blocks and normalized residual values")

    def is_local(self, layer: int) -> bool:
        return layer in self.local_layers


def execution_plan(cfg: TextConfig) -> list[LayerVisit]:
    """Port of config.go:executionPlan: [0, end) pass 0, then the loop core again for passes 1.., then the rest."""
    if cfg.num_layers <= 0 or cfg.num_layers > MAX_LAYER_COUNT or cfg.residual_block_size <= 0 \
            or cfg.residual_block_size > cfg.num_layers:
        raise ValueError("invalid Inkling2 decoder depth or residual block size")
    local = [False] * cfg.num_layers
    for layer in cfg.local_layers:
        if layer < 0 or layer >= cfg.num_layers or local[layer]:
            raise ValueError(f"invalid or duplicate Inkling2 local attention layer {layer}")
        local[layer] = True
    end = cfg.loop.end if cfg.loop is not None else cfg.num_layers
    plan = [LayerVisit(layer, 0, local[layer]) for layer in range(end)]
    if cfg.loop is not None:
        for p in range(1, cfg.loop.passes):
            plan += [LayerVisit(layer, p, local[layer]) for layer in range(cfg.loop.start, cfg.loop.end)]
    plan += [LayerVisit(layer, 0, local[layer]) for layer in range(end, cfg.num_layers)]
    return plan
