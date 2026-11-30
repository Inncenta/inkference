import math

import mlx.core as mx
import numpy as np

from inkference_ref.conv import ShortConv


def naive_static(x, w):
    """x [T, C], w [taps, C] chronological; zero history."""
    taps, (t, c) = w.shape[0], x.shape
    padded = np.concatenate([np.zeros((taps - 1, c)), x])
    out = np.zeros((t, c))
    for i in range(t):
        out[i] = sum(w[j] * padded[i + j] for j in range(taps)) + x[i]
    return out / math.sqrt(taps + 1)


def naive_dynamic(x, cond, static_w, proj, heads):
    """Taps by lag (0 = current); per-token per-head coefficient added to the static weight."""
    taps, (t, c) = static_w.shape[0], x.shape
    dyn = (cond @ proj.T).reshape(t, heads, taps)
    padded = np.concatenate([np.zeros((taps - 1, c)), x])
    out = np.zeros((t, c))
    for i in range(t):
        for lag in range(taps):
            coef = static_w[lag] + np.repeat(dyn[i, :, lag], c // heads)
            out[i] += coef * padded[i + taps - 1 - lag]
        out[i] += x[i]
    return out / math.sqrt(2 * taps + 1)


def run_chunked(conv, x, cond, sizes):
    tail, outs, start = None, [], 0
    for size in sizes:
        c = None if cond is None else cond[:, start:start + size]
        y, tail = conv(x[:, start:start + size], c, tail)
        outs.append(y)
        start += size
    return mx.concatenate(outs, axis=1)


def test_static_conv_matches_naive_and_chunks():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 13, 64)).astype(np.float32)
    w = rng.standard_normal((4, 64)).astype(np.float32)
    conv = ShortConv(weight=mx.array(w))
    one_shot, _ = conv(mx.array(x), None, None)
    np.testing.assert_allclose(np.array(one_shot)[0], naive_static(x[0], w), rtol=1e-5, atol=1e-5)
    for sizes in ([1] * 13, [3, 3, 3, 3, 1], [7, 6]):
        np.testing.assert_array_equal(np.array(run_chunked(conv, mx.array(x), None, sizes)), np.array(one_shot))


def test_dynamic_conv_matches_naive_and_chunks():
    rng = np.random.default_rng(1)
    heads, taps, c, cin = 4, 4, 64, 32
    x = rng.standard_normal((1, 13, c)).astype(np.float32)
    cond = rng.standard_normal((1, 13, cin)).astype(np.float32)
    static_w = rng.standard_normal((taps, c)).astype(np.float32)
    proj = (rng.standard_normal((heads * taps, cin)) * 0.1).astype(np.float32)
    conv = ShortConv(weight=mx.array(static_w), dynamic=mx.array(proj), heads=heads)
    one_shot, _ = conv(mx.array(x), mx.array(cond), None)
    np.testing.assert_allclose(np.array(one_shot)[0], naive_dynamic(x[0], cond[0], static_w, proj, heads), rtol=1e-4, atol=1e-4)
    for sizes in ([1] * 13, [3, 3, 3, 3, 1], [7, 6]):
        chunked = np.array(run_chunked(conv, mx.array(x), mx.array(cond), sizes))
        assert np.abs(chunked - np.array(one_shot)).max() <= 1e-4


def test_real_static_weight_layout(layer_tensors):
    """Stored [C, 1, taps] must become [taps, C] with tap 0 = oldest (PyTorch conv1d semantics)."""
    from inkference_ref.weights import WeightReader, read_conv
    r = WeightReader(layer_tensors(0))
    conv = read_conv(r, "model.llm.layers.0.attn_sconv", 4, 2304, 0, 0)
    stored = np.array(layer_tensors(0)["model.llm.layers.0.attn_sconv.weight"].astype(mx.float32))
    np.testing.assert_array_equal(np.array(conv.weight.astype(mx.float32)), stored[:, 0, :].T)
