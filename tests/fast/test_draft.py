"""The drafter port against Ollama v0.40.17 draft_test.go (same tiny models, same expected values)."""
import mlx.core as mx

from inkference_fast.draft import DraftConfig, DraftLayer, DraftModel, residual_sum
from inkference_ref.model import model_rms

BF16 = mx.bfloat16


def tiny_config(**kw) -> DraftConfig:
    base = dict(width=2, layers=0, heads=1, kv_heads=1, head_dim=2, ff_width=2, local_layers=(), window=2,
                rope_theta=10000.0, eps=1e-6, block=2, state_width=1, taps=(0,))
    base.update(kw)
    return DraftConfig(**base)


def tiny_model(cfg: DraftConfig, layers=(), **kw) -> DraftModel:
    ones = mx.ones((cfg.width,), dtype=BF16)
    args = dict(fuse=mx.ones((1, 1), dtype=BF16), mask=ones, norm=ones, recurrent_norm=ones,
                previous=mx.zeros((2, cfg.state_width), dtype=BF16),
                rnn_w=mx.zeros((3 * cfg.state_width, 2 * (cfg.state_width + cfg.width)), dtype=BF16), rnn_b=None,
                folded_w=mx.zeros((2, cfg.state_width), dtype=BF16), folded_b=None,
                embed=mx.ones((1, cfg.width), dtype=BF16), embed_norm=mx.array([0.0, 2.0]), embed_eps=1e-6,
                unembed=mx.zeros((2, cfg.width), dtype=BF16), logit_cap=30.0)
    args.update(kw)
    return DraftModel(cfg, list(layers), **args)


def test_draft_embeds_anchor_with_target_norm():
    """TestDraftEmbedsAnchorWithTargetNorm: the target norm maps the anchor to [0, 2]; the final draft norm gives
    [0, sqrt(2)] rounded to bf16 and leaves the unit mask at [1, 1]."""
    cfg = tiny_config()
    model = tiny_model(cfg)
    hidden = model.block_hidden(model.new_state(), 0, 1)
    assert hidden.astype(mx.float32).tolist() == [[0.0, 1.4140625], [1.0, 1.0]]


def test_draft_block_keeps_full_preceding_window():
    """TestDraftBlockKeepsFullPrecedingWindow: with a window of 2, both block rows see the two preceding context
    rows plus both block rows; the first of those values contributes 16/4 to each output."""
    cfg = tiny_config(layers=1, local_layers=(0,))
    zero = mx.zeros((2, 2), dtype=BF16)
    norm = mx.ones((2,), dtype=BF16)
    layer = DraftLayer(local=True, input_norm=norm, ff_norm=norm, context_norm=norm, q_norm=norm, k_norm=norm,
                       ctx_k_norm=norm, q=zero, k=zero, v=zero, k_ctx=zero, v_ctx=zero,
                       o=mx.eye(2, dtype=BF16), gate=zero, up=zero, down=zero)
    model = tiny_model(cfg, [layer])
    state = model.new_state()
    keys = mx.zeros((1, 1, 3, 2), dtype=BF16)
    values = mx.array([64.0, 0, 16, 0, 0, 0]).reshape(1, 1, 3, 2).astype(BF16)
    model._write(state, 0, keys, values, 0)
    state.length = 3
    out = model.layer_forward(state, 0, layer, mx.zeros((2, 2), dtype=BF16), 3)
    assert out.astype(mx.float32).tolist() == [[4.0, 0.0], [4.0, 0.0]]


def test_draft_normalizes_unrounded_residual_sum():
    """TestDraftNormalizesUnroundedResidualSum."""
    residual = mx.array([[1.0, 1.0]]).astype(BF16)
    update = mx.array([[1.0 / 256, -1.0 / 128]]).astype(BF16)
    total = residual_sum(residual, update)
    assert model_rms(total, mx.array([1.0, 1.0]), 1e-6).astype(mx.float32).tolist() == [[1.0078125, 0.9921875]]
    assert residual_sum(total, update).tolist() == [[1.00390625, 0.984375]]


def test_draft_rounds_corrected_scores_to_bf16():
    """TestDraftRoundsCorrectedScoresToBF16: both scores round to 2 in the bf16 head, so the tie goes to token 0
    (an fp32 sum would keep the 1/256 bias and pick token 1)."""
    cfg = tiny_config(width=1, state_width=1)
    model = tiny_model(cfg, folded_w=mx.zeros((2, 1), dtype=BF16),
                       folded_b=mx.array([0.0, 1.0 / 256]).astype(BF16),
                       rnn_w=mx.zeros((3, 4), dtype=BF16), previous=mx.zeros((2, 1), dtype=BF16))
    rows = mx.zeros((1, 1), dtype=BF16)
    base = mx.array([[2.0, 2.0]]).astype(BF16)
    tokens = model.select(rows, base, mx.zeros((1,), dtype=BF16), mx.array([0], dtype=mx.int32))
    assert tokens.tolist() == [0]
