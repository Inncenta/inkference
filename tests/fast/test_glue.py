"""Fused residual-stream glue vs the reference ops."""
import mlx.core as mx
import numpy as np
import pytest

from inkference_ref.model import model_rms
from inkference_ref.residual import mix_residuals
from inkference_ref.weights import WeightReader, read_layer_parts
from inkference_fast.kernels.conv import short_conv_residual
from inkference_fast.kernels.glue import message_gate, mix_norm
from inkference_fast.attention import FastShortConv


def rel_err(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.linalg.norm(a - b) / mx.linalg.norm(b)).item()


@pytest.mark.parametrize("n_sources", [1, 2, 3, 5])
@pytest.mark.parametrize("n_queries", [1, 3, 4])
def test_mix_norm_matches_reference(n_sources, n_queries):
    rng = np.random.default_rng(n_sources * 10 + n_queries)
    t = 3
    sources = [mx.array(rng.standard_normal((1, t, 2304)).astype(np.float32) * (s + 1))
               for s in range(n_sources)]
    sources = [s.astype(mx.bfloat16) if i % 2 == 0 else s for i, s in enumerate(sources)]   # mixed dtypes
    query = mx.array(rng.standard_normal((n_queries, 2304)).astype(np.float32))
    norm_w = mx.array(rng.uniform(0.5, 1.5, (n_queries, 2304)).astype(np.float32)).astype(mx.bfloat16)
    mixed, normed = mix_norm(sources, query, norm_w, 1e-6, out_mixed=True)
    want = mix_residuals(sources, query, True)                   # [1, t, Q, H]
    assert rel_err(mixed, want[0]) < 1e-5
    for q in range(n_queries):
        want_n = model_rms(want[0, :, q], norm_w[q], 1e-6)
        diff = mx.abs(normed[:, q].astype(mx.float32) - want_n.astype(mx.float32))
        assert (diff <= 1e-2 * mx.abs(want_n.astype(mx.float32)) + 1e-3).all().item()


@pytest.mark.parametrize("t", [2, 9, 64, 300])
def test_message_gate_matches_reference(cfg, store, t):
    """t <= 8 takes the decode kernels, more rows the prefill-row kernels."""
    tensors = store.load_tensors(("model.llm.layers.6.", "model.llm.attn_res.", "model.llm.middle_cycle"))
    q = tensors["model.llm.middle_cycle_cross_pass_queries"]
    kv = tensors["model.llm.middle_cycle_cross_pass_kv_queries"]
    parts = read_layer_parts(WeightReader(tensors), cfg, 6, True, q, kv, True)
    gates = parts["message_gates"]
    rng = np.random.default_rng(6)
    x = mx.array(rng.standard_normal((t, 4, 2304)).astype(np.float32))
    msg = mx.array(rng.standard_normal((t, 4, 2304)).astype(np.float32))
    norms = mx.stack(parts["attention_norms"] + [parts["ffn_norm"]])
    got = message_gate(x, msg, mx.stack([g.down for g in gates]), mx.stack([g.gain for g in gates]),
                       mx.stack([g.forget for g in gates]), norms, 1e-6)
    for c, g in enumerate(gates):
        want = model_rms(g(x[:, c][None], msg[:, c][None]), norms[c], 1e-6)[0]
        assert rel_err(got[:, c], want) < 5e-3, c


@pytest.mark.parametrize("sum_dtype", [mx.float32, mx.bfloat16])
def test_conv_residual(sum_dtype):
    rng = np.random.default_rng(7)
    conv = FastShortConv(weight=mx.array(rng.standard_normal((4, 2304)).astype(np.float32)).astype(mx.bfloat16))
    x = mx.array(rng.standard_normal((1, 3, 2304)).astype(np.float32)).astype(mx.bfloat16)
    tail = mx.array(rng.standard_normal((1, 3, 2304)).astype(np.float32)).astype(mx.bfloat16)
    resid = mx.array(rng.standard_normal((1, 3, 2304)).astype(np.float32))
    y, new_tail, total = short_conv_residual(conv, x, tail, resid, sum_dtype)
    want_y, want_tail = conv(x, None, tail)
    want_total = resid + want_y.astype(mx.float32)
    assert mx.array_equal(y, want_y).item() and mx.array_equal(new_tail, want_tail).item()
    assert mx.array_equal(total, want_total.astype(sum_dtype)).item()


@pytest.mark.parametrize("t", [9, 33, 512])
@pytest.mark.parametrize("controllers, shared_x, offset", [(3, True, 0), (3, False, 0), (1, True, 3)])
def test_message_gate_rows_match_decode_kernels(t, controllers, shared_x, offset):
    """The prefill-row kernels give the decode kernels' values up to fp32 summation order (a bf16 rounding of
    `compressed` can flip, so a few outputs differ by one bf16 step)."""
    from inkference_fast.kernels import glue
    rng = np.random.default_rng(t + controllers)
    h, rank = 2304, 64
    x = mx.array(rng.standard_normal((t, 1 if shared_x else controllers, h)).astype(np.float32))
    msg = mx.array(rng.standard_normal((t, 4, h)).astype(np.float32))
    down = mx.array((rng.standard_normal((controllers, rank, 2 * h)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    gain = mx.array((rng.standard_normal((controllers, h, rank)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    forget = mx.array((rng.standard_normal((controllers, h, rank)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    norm_w = mx.array((rng.standard_normal((controllers, h)) * 0.1 + 1).astype(np.float32))
    rows = glue._message_gate_rows(x, msg, down, gain, forget, norm_w, 1e-6, offset)
    saved, glue.GATE_ROWS = glue.GATE_ROWS, 1 << 30
    try:
        want = glue.message_gate(x, msg, down, gain, forget, norm_w, 1e-6, msg_offset=offset)
    finally:
        glue.GATE_ROWS = saved
    assert rows.shape == want.shape and rows.dtype == mx.bfloat16
    assert rel_err(rows, want) < 3e-4
    assert (rows.astype(mx.float32) != want.astype(mx.float32)).astype(mx.float32).mean().item() < 5e-3
