"""M1 kernels vs the reference ops (fast tests, no full model)."""
import mlx.core as mx
import numpy as np
import pytest

from inkference_ref.experts import route_experts
from inkference_ref.quant import mxfp8_activation, nvfp4_activation_4over6
from inkference_fast.kernels.lm_head import lm_head_argmax, lm_head_logits
from inkference_fast.kernels.quant import mxfp8_quantize, nvfp4_quantize
from inkference_fast.kernels.routing import route_topk


def activations(shape, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape).astype(np.float32)
    flat = x.reshape(-1, shape[-1])
    flat[0] = 0.0                                   # an all-zero row
    if flat.shape[0] > 1:
        flat[1, 5] = 4000.0                         # an outlier
    return mx.array(x).astype(mx.bfloat16)


@pytest.mark.parametrize("shape", [(1, 1, 1, 2304), (1, 8, 1, 1152), (300, 2304), (64, 8, 1, 1152)])
def test_nvfp4_quantize_bit_identical(shape):
    x = activations(shape, sum(shape))
    a, am = nvfp4_quantize(x)
    b, bm = nvfp4_activation_4over6(x)
    assert a.shape == b.shape and am.shape == bm.shape
    assert mx.array_equal(a, b).item() and mx.array_equal(am, bm).item()


@pytest.mark.parametrize("shape", [(1, 1, 1, 2304), (1, 8, 1, 1152), (300, 2304)])
def test_mxfp8_quantize_bit_identical(shape):
    x = activations(shape, 7 + sum(shape))
    scaled = mx.concatenate([x[..., :768] * 1e-4, x[..., 768:1536], x[..., 1536:] * 300], axis=-1).astype(mx.bfloat16)
    a, b = mxfp8_quantize(scaled), mxfp8_activation(scaled)
    assert mx.array_equal(a, b).item(), f"{mx.sum(a != b).item()} values differ"


def test_route_topk_matches_reference():
    rng = np.random.default_rng(3)
    logits = mx.array(rng.standard_normal((257, 128)).astype(np.float32) * 3)
    bias = mx.array(rng.standard_normal(128).astype(np.float32) * 0.05)
    idx, w = route_topk(logits, bias, 8, 8.0)
    ridx, rw = route_experts(logits, bias, 8, 8.0)
    idx, w, ridx, rw = (np.array(a) for a in (idx, w, ridx, rw))
    for row in range(idx.shape[0]):
        assert set(idx[row]) == set(ridx[row]), row
        mine = dict(zip(idx[row], w[row]))
        for e, weight in zip(ridx[row], rw[row]):
            assert abs(mine[e] - weight) <= 1e-6 * 8, (row, e)
    assert all(list(r) == sorted(r, key=lambda e: -(1 / (1 + np.exp(-np.array(logits)[i][e])) + np.array(bias)[e]))
               for i, r in enumerate(idx[:8]))           # highest selection score first


def test_lm_head_logits_and_batch_invariance():
    rng = np.random.default_rng(4)
    w = mx.array(rng.standard_normal((1000, 2304)).astype(np.float32) * 0.03).astype(mx.bfloat16)
    h = mx.array(rng.standard_normal((11, 2304)).astype(np.float32)).astype(mx.bfloat16)
    got = lm_head_logits(h, w, 30.0)
    ref = mx.tanh((h.astype(mx.float32) @ w.astype(mx.float32).T) / 30.0) * 30.0
    assert mx.max(mx.abs(got - ref)).item() <= 1e-4
    for m in range(1, 9):                                 # each row identical whatever the tile size
        assert mx.array_equal(lm_head_logits(h[:m], w, 30.0), got[:m]).item(), m


def test_lm_head_argmax_matches_logits_and_breaks_ties_low():
    rng = np.random.default_rng(5)
    w_np = rng.standard_normal((1000, 2304)).astype(np.float32) * 0.03
    w = mx.array(w_np).astype(mx.bfloat16)
    for seed in range(5):
        h = mx.array(np.random.default_rng(seed).standard_normal((1, 1, 2304)).astype(np.float32)).astype(mx.bfloat16)
        assert lm_head_argmax(h[:, 0], w).item() == mx.argmax(lm_head_logits(h, w, 30.0)[0, 0]).item()
    w_np[123] = w_np[777] = w_np[999] = 0.5               # exact three-way tie, best by construction
    h = mx.ones((1, 2304), dtype=mx.bfloat16)
    assert lm_head_argmax(h, mx.array(w_np).astype(mx.bfloat16)).item() == 123
