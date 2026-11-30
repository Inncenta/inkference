import mlx.core as mx

from inkference_ref.config import execution_plan  # noqa: F401  (import check)

T = "model.llm."


def expected_tensors(cfg) -> dict[str, tuple[tuple[int, ...], mx.Dtype | None]]:
    """Every model.llm.* tensor weights.go reads, with shape and (where fixed) dtype."""
    h, e, i = cfg.hidden_size, cfg.experts, cfg.expert_width
    out = {
        T + "embed.weight": ((cfg.vocab_size, h), mx.bfloat16),
        T + "unembed.weight": ((cfg.vocab_size, h), mx.bfloat16),
        T + "embed_norm.weight": ((h,), None),
        T + "norm.weight": ((h,), None),
        T + "attn_res.output_query": ((h,), mx.float32),
        T + "middle_cycle_cross_pass_queries": ((24, h), mx.float32),
        T + "middle_cycle_cross_pass_kv_queries": ((24, h), mx.float32),
    }
    for layer in range(cfg.num_layers):
        p = f"{T}layers.{layer}."
        local = cfg.is_local(layer)
        heads, kvh, dim = (cfg.local_heads, cfg.local_kv_heads, cfg.local_head_dim) if local else (cfg.heads, cfg.kv_heads, cfg.head_dim)
        out.update({
            p + "attn.wq_du.weight": ((heads * dim, h), mx.bfloat16),
            p + "attn.wk_dv.weight": ((kvh * dim, h), mx.bfloat16),
            p + "attn.wv_dv.weight": ((kvh * dim, h), mx.bfloat16),
            p + "attn.wo_ud.weight": ((h, heads * dim), mx.bfloat16),
            p + "attn.wr_du.weight": ((heads * cfg.rel_dim, h), mx.bfloat16),
            p + "attn.gate_attn.weight": ((heads * dim, h), mx.bfloat16),
            p + "attn.attn_sink_proj.weight": ((heads, h), mx.bfloat16),
            p + "attn.rel_logits_proj.proj": ((cfg.rel_dim, cfg.window if local else cfg.rel_extent), mx.bfloat16),
            p + "attn.q_l2_clip.scale": ((heads, dim), mx.bfloat16),
            p + "attn.rel_l2_clip.scale": ((heads, cfg.rel_dim), mx.bfloat16),
            p + "attn_sconv.weight": ((h, 1, 4), mx.bfloat16),
            p + "mlp_sconv.weight": ((h, 1, 4), mx.bfloat16),
            p + "mlp_norm.weight": ((h,), None),
            p + "mlp.gate.weight": ((e, h), mx.bfloat16),
            p + "mlp.gate.bias": ((e,), mx.float32),
            T + f"attn_res.mlp_queries.{layer}": ((h,), mx.float32),
        })
        if layer > 0:
            out[T + f"attn_res.attn_queries.{layer - 1}"] = (((h,) if local else (3, h)), mx.float32)
        if local:
            out[p + "attn_norm.weight"] = ((h,), None)
            out[p + "attn.k_sconv.weight"] = ((kvh * dim, 1, 4), mx.bfloat16)
            out[p + "attn.v_sconv.weight"] = ((kvh * dim, 1, 4), mx.bfloat16)
        else:
            for x in "qkv":
                out[p + f"{x}_input_norm.weight"] = ((h,), None)
            for x in "kv":
                out[p + f"attn.{x}_sconv.static_w"] = ((4, kvh * dim), mx.bfloat16)
                out[p + f"attn.{x}_sconv.weight_proj"] = ((kvh * 4, h), mx.bfloat16)
        if layer < 20:
            for name, rows, cols in (("w13_weight", 2 * i, h), ("w2_weight", h, i)):
                out[p + f"mlp.experts.{name}"] = ((e, rows, cols // 8), mx.uint32)
                out[p + f"mlp.experts.{name}_scale"] = ((e, rows, cols // 16), mx.uint8)
                out[p + f"mlp.experts.{name}_amax"] = ((e,), mx.float32)
                out[p + f"mlp.experts.{name}_outer_scale_denominator"] = ((1,), mx.float32)
        else:
            for name, rows, cols in (("w13_weight", 2 * i, h), ("w2_weight", h, i)):
                out[p + f"mlp.experts.{name}"] = ((e, rows, cols // 4), mx.uint32)
                out[p + f"mlp.experts.{name}_scale"] = ((e, rows, cols // 32), mx.uint8)
        if cfg.loop.start <= layer < cfg.loop.end:
            for c in ("attn", "k", "v", "mlp"):
                out[p + f"controllers.{c}.down_weight"] = ((cfg.loop.gate_rank, 2 * h), mx.bfloat16)
                out[p + f"controllers.{c}.gain_weight"] = ((h, cfg.loop.gate_rank), mx.bfloat16)
                out[p + f"controllers.{c}.forget_weight"] = ((h, cfg.loop.gate_rank), mx.bfloat16)
    return out


def test_every_tensor_present_with_shape_and_dtype(store, cfg):
    tensors = store.load_tensors((T,))
    want = expected_tensors(cfg)
    assert sorted(set(want) - set(tensors)) == [], "missing tensors"
    assert sorted(set(tensors) - set(want)) == [], "unexpected tensors"
    for name, (shape, dtype) in want.items():
        assert tuple(tensors[name].shape) == shape, name
        if dtype is not None:
            assert tensors[name].dtype == dtype, name


def test_expert_bank_scales(store):
    for layer in (0, 19):
        t = store.load_tensors((f"{T}layers.{layer}.mlp.experts",))
        for name in ("w13_weight", "w2_weight"):
            denom = t[f"{T}layers.{layer}.mlp.experts.{name}_outer_scale_denominator"]
            assert denom.item() == 2688.0
            amax = t[f"{T}layers.{layer}.mlp.experts.{name}_amax"]
            assert mx.all(amax > 0).item()
    t = store.load_tensors((f"{T}layers.20.mlp.experts",))
    assert not any(k.endswith("_amax") for k in t)


def test_global_layers(cfg):
    assert [layer for layer in range(cfg.num_layers) if not cfg.is_local(layer)] == [5, 11, 17, 23]
