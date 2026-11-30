import math

import mlx.core as mx
import numpy as np
import np_ref
import pytest

from inkference_ref.attention import log_tau, relative_attention
from inkference_ref.cache import VisitCache
from inkference_ref.weights import WeightReader, read_attention


def random_core_inputs(t, s, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((1, 24, t, 128)).astype(np.float32)
    k = rng.standard_normal((1, 8, s, 128)).astype(np.float32)
    v = rng.standard_normal((1, 8, s, 128)).astype(np.float32)
    table = rng.standard_normal((1, 24, t, 1024)).astype(np.float32)
    sink = rng.standard_normal((1, 24, t, 1)).astype(np.float32)
    return q, k, v, table, sink


@pytest.mark.parametrize("window", [1024, 0])
def test_core_matches_naive_across_window(window):
    t = s = 1100
    q, k, v, table, sink = random_core_inputs(t, s, seed=window)
    scale = 1 / math.sqrt(128)
    got = np.array(relative_attention(*map(mx.array, (q, k, v, table, sink)), 0, 0, window, scale))
    want = np_ref.attention_core(q, k, v, table, sink, 0, 0, window, scale)
    assert np.abs(got - want).max() <= 2e-3


def test_core_single_query_at_window_edge():
    """Decode at position 1099 with 1100 cached keys: a sliding layer sees keys 76..1099 only."""
    q, k, v, table, sink = random_core_inputs(1, 1100, seed=3)
    scale = 1 / math.sqrt(128)
    got = np.array(relative_attention(*map(mx.array, (q, k, v, table, sink)), 1099, 0, 1024, scale))
    want = np_ref.attention_core(q, k, v, table, sink, 1099, 0, 1024, scale)
    assert np.abs(got - want).max() <= 2e-3
    # and truncating the history to the window changes nothing
    got_trimmed = np.array(relative_attention(*map(mx.array, (q, k[:, :, 76:], v[:, :, 76:], table, sink)),
                                              1099, 76, 1024, scale))
    assert np.abs(got_trimmed - got).max() <= 1e-5


def test_log_tau():
    tau = np.array(log_tau(9000, 3, 8192, 0.1)).reshape(-1)
    want = [1 + 0.1 * math.log(p / 8192) for p in (9001, 9002, 9003)]
    np.testing.assert_allclose(tau, want, rtol=1e-6)
    np.testing.assert_array_equal(np.array(log_tau(0, 4, 8192, 0.1)).reshape(-1), 1.0)


@pytest.mark.parametrize("layer", [0, 5])
def test_incremental_equals_one_shot(cfg, layer_tensors, layer):
    attn = read_attention(WeightReader(layer_tensors(layer)), cfg, f"model.llm.layers.{layer}.attn.", cfg.is_local(layer))
    rng = np.random.default_rng(layer)
    xs = [mx.array(rng.standard_normal((1, 1100, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(3)]
    one = VisitCache(window=attn.window)
    full = attn(*xs, one, 0)
    inc = VisitCache(window=attn.window)
    outs = [attn(*(x[:, :1090] for x in xs), inc, 0)]
    for i in range(1090, 1100):
        outs.append(attn(*(x[:, i:i + 1] for x in xs), inc, i))
    stepped = mx.concatenate(outs, axis=1)
    diff = mx.abs(stepped[:, 1090:].astype(mx.float32) - full[:, 1090:].astype(mx.float32)).max().item()
    scale = mx.abs(full[:, 1090:].astype(mx.float32)).max().item()
    print(f"layer {layer}: incremental vs one-shot max abs diff {diff:.4g} (output max {scale:.3g})")
    assert diff <= 1e-2 * max(1.0, scale)
    if attn.window:
        assert inc.keys.shape[2] == attn.window and inc.first_pos == 1100 - attn.window
