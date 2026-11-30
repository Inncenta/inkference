"""M3 kernels vs the reference ops (fast tests)."""
import math

import mlx.core as mx
import numpy as np
import pytest

from inkference_ref.attention import clip_l2, relative_attention
from inkference_ref.conv import ShortConv
from inkference_fast.kernels.attention import attention_prep, relative_attention_decode
from inkference_fast.kernels.conv import short_conv
from inkference_fast.kernels.gemv import gemv


def bf16(a):
    return mx.array(np.asarray(a, dtype=np.float32)).astype(mx.bfloat16)


def close_bf16(a, b, rel=1e-2, abs_=1e-2):
    a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
    return np.all(np.abs(a - b) <= abs_ + rel * np.abs(b)), float(np.abs(a - b).max())


def test_gemv_groups_and_batch_invariance():
    rng = np.random.default_rng(0)
    n0, n1, n2 = 6552, 1056, 1056
    w = bf16(rng.standard_normal((n0 + n1 + n2, 2304)) * 0.02)
    x = bf16(rng.standard_normal((3, 8, 2304)))
    xs = [x[0], x[1], x[2]]
    got = gemv(xs, w, (n0, n0 + n1))
    want = mx.concatenate([x[0] @ w[:n0].T, x[1] @ w[n0:n0 + n1].T, x[2] @ w[n0 + n1:].T], axis=-1)
    ok, worst = close_bf16(got, want, rel=8e-3, abs_=1e-3)
    assert ok, worst
    for m in range(1, 8):
        assert mx.array_equal(gemv([a[:m] for a in xs], w, (n0, n0 + n1)), got[:m]).item(), m


@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_bit_identical_and_chunked(dynamic):
    rng = np.random.default_rng(1)
    c, heads = 1024, 8
    weight = bf16(rng.standard_normal((4, c)))
    conv = ShortConv(weight=weight, dynamic=bf16(rng.standard_normal((32, 2304)) * 0.1) if dynamic else None,
                     heads=heads if dynamic else 0)
    x = bf16(rng.standard_normal((1, 7, c)))
    dyn = mx.array(rng.standard_normal((7, heads, 4)).astype(np.float32)) if dynamic else None
    tail = bf16(rng.standard_normal((1, 3, c)))
    # reference: conv_taps over [tail | x]
    from inkference_ref.conv import conv_taps
    window = mx.concatenate([tail, x], axis=1)
    want = conv_taps(window, x, conv.weight, None if dyn is None else dyn.reshape(1, 7, heads, 4))
    got, new_tail = short_conv(conv, x, dyn, tail)
    assert mx.array_equal(got, want).item()
    assert mx.array_equal(new_tail, window).item()          # short steps return the whole history [tail | x]
    # chunked through the kernel's tails
    t1 = tail
    outs = []
    for s, e in ((0, 1), (1, 4), (4, 7)):
        y, t1 = short_conv(conv, x[:, s:e], None if dyn is None else dyn[s:e], t1)
        outs.append(y)
    assert mx.array_equal(mx.concatenate(outs, axis=1), want).item()


@pytest.mark.parametrize("t", [9, 17, 100, 512, 1500, 2048])
@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_long_steps_bit_identical(dynamic, t):
    """Prefill-sized steps (several token blocks per channel, beyond the old 1,024-row limit) equal conv_taps
    exactly, the new tail is the last 3 positions, and the residual sums are exact."""
    from inkference_ref.conv import conv_taps
    from inkference_fast.kernels.conv import short_conv_residual
    rng = np.random.default_rng(t)
    c, heads = 1024, 8
    conv = ShortConv(weight=bf16(rng.standard_normal((4, c))),
                     dynamic=bf16(rng.standard_normal((32, 2304)) * 0.1) if dynamic else None, heads=heads if dynamic else 0)
    x = bf16(rng.standard_normal((1, t, c)))
    dyn = mx.array(rng.standard_normal((t, heads, 4)).astype(np.float32)) if dynamic else None
    tail = bf16(rng.standard_normal((1, 3, c)))
    window = mx.concatenate([tail, x], axis=1)
    want = conv_taps(window, x, conv.weight, None if dyn is None else dyn.reshape(1, t, heads, 4))
    got, new_tail = short_conv(conv, x, dyn, tail)
    assert mx.array_equal(got, want).item()
    assert mx.array_equal(new_tail, window[:, -3:]).item()
    if not dynamic:
        resid = mx.array(rng.standard_normal((1, t, c)).astype(np.float32))
        y, _, total = short_conv_residual(conv, x, tail, resid, mx.float32)
        assert mx.array_equal(y, want).item() and mx.array_equal(total, resid + want.astype(mx.float32)).item()


@pytest.mark.parametrize("window,keys,queries", [(1024, 1536, 512), (0, 600, 37)])
def test_flash_gate_epilogue_bit_identical(window, keys, queries):
    """The gated epilogue equals the separate fp32 ops bf16(attention * sigmoid(gate)), with the gate read from a
    column slice of a wider projection (strided rows)."""
    from inkference_fast.kernels.prefill_attention import flash_relative_attention
    rng = np.random.default_rng(keys * 3 + queries)
    q = bf16(rng.standard_normal((1, 24, queries, 128)))
    k = bf16(rng.standard_normal((1, 8, keys, 128)) * 0.3)
    v = bf16(rng.standard_normal((1, 8, keys, 128)))
    rel = bf16(rng.standard_normal((1, queries, 24, 1024)))
    sink = bf16(rng.standard_normal((1, queries, 24)))
    proj = bf16(rng.standard_normal((queries, 5000)) * 3)
    gate = proj[:, 1000:1000 + 3072]
    scale = 1 / math.sqrt(128)
    attended = flash_relative_attention(q, k, v, rel, sink, scale, window).reshape(queries, 3072)
    want = (attended * mx.sigmoid(gate.astype(mx.float32))).astype(mx.bfloat16)
    got = flash_relative_attention(q, k, v, rel, sink, scale, window, gate=gate)
    assert got.dtype == mx.bfloat16
    assert mx.array_equal(got.reshape(queries, 3072), want).item()


def test_attention_prep_matches_reference():
    rng = np.random.default_rng(2)
    t = 3
    q, k, v = bf16(rng.standard_normal((t, 3072)) * 3), bf16(rng.standard_normal((t, 1024)) * 40), bf16(rng.standard_normal((t, 1024)))
    r = bf16(rng.standard_normal((t, 384)) * 4)
    q_scale, r_scale = bf16(rng.uniform(0.5, 2, (24, 128))), bf16(rng.uniform(0.5, 2, (24, 16)))
    tau = mx.array([1.0, 1.01, 1.2], dtype=mx.float32)
    qc, kc, vn, rc = attention_prep(q, k, v, r, q_scale, r_scale, tau, 22.627416997969522, 8.0, 1e-6)
    tau4 = tau.reshape(1, t, 1, 1)
    want_q = clip_l2(q.reshape(1, t, 24, 128), q_scale, tau4, 22.627416997969522).reshape(t, 3072)
    want_k = clip_l2(k.reshape(1, t, 8, 128), None, None, 22.627416997969522).reshape(t, 1024)
    want_v = mx.fast.rms_norm(v.reshape(1, t, 8, 128), None, 1e-6).reshape(t, 1024)
    want_r = clip_l2(r.reshape(1, t, 24, 16), r_scale, tau4, 8.0).reshape(t, 384)
    for name, a, b in (("q", qc, want_q), ("k", kc, want_k), ("v", vn, want_v), ("r", rc, want_r)):
        ok, worst = close_bf16(a, b, rel=8e-3, abs_=1e-6)
        assert ok, (name, worst)


def reference_attention(q, r, proj, sink, gate, keys_ordered, values_ordered, q_pos, k_first, window):
    """inkference_ref math for T query rows: q [T,3072], keys [S,8,128] in position order from k_first."""
    t = q.shape[0]
    q4 = q.reshape(1, t, 24, 128).transpose(0, 2, 1, 3)
    table = (r.reshape(1, t, 24, 16) @ proj).transpose(0, 2, 1, 3)
    sink4 = sink.reshape(1, t, 24).transpose(0, 2, 1)[..., None]
    k4 = keys_ordered.transpose(1, 0, 2)[None]
    v4 = values_ordered.transpose(1, 0, 2)[None]
    att = relative_attention(q4, k4, v4, table, sink4, q_pos, k_first, window, 1 / math.sqrt(128))
    att = att.transpose(0, 2, 1, 3).reshape(t, 3072)
    return (att * mx.sigmoid(gate.astype(mx.float32))).astype(mx.bfloat16)


@pytest.mark.parametrize("window,keys,queries", [(1024, 1536, 512), (0, 2048, 512), (1024, 700, 300), (0, 600, 37)])
def test_flash_prefill_attention_matches_reference(window, keys, queries):
    from inkference_fast.kernels.prefill_attention import flash_relative_attention
    rng = np.random.default_rng(keys + queries)
    q = bf16(rng.standard_normal((1, 24, queries, 128)))
    k = bf16(rng.standard_normal((1, 8, keys, 128)) * 0.3)
    v = bf16(rng.standard_normal((1, 8, keys, 128)))
    rel = bf16(rng.standard_normal((1, queries, 24, 1024)))
    sink = bf16(rng.standard_normal((1, queries, 24)))
    scale = 1 / math.sqrt(128)
    got = flash_relative_attention(q, k, v, rel, sink, scale, window)
    want = relative_attention(q, k, v, rel.transpose(0, 2, 1, 3), sink.transpose(0, 2, 1)[..., None],
                              keys - queries, 0, window, scale).transpose(0, 2, 1, 3)
    assert (mx.linalg.norm(got - want) / mx.linalg.norm(want)).item() < 1e-3      # half-precision tiles


@pytest.mark.parametrize("window,ring,length,t,parts", [(1024, 1536, 1500, 1, 4), (1024, 1536, 1500, 4, 4),
                                                        (1024, 1536, 300, 1, 1), (0, 0, 2000, 1, 8),
                                                        (0, 0, 2000, 3, 1), (0, 0, 40, 1, 8)])
def test_decode_attention_matches_reference(window, ring, length, t, parts):
    rng = np.random.default_rng(length + t + parts)
    q = bf16(rng.standard_normal((t, 3072)))
    r = bf16(rng.standard_normal((t, 384)))
    proj = bf16(rng.standard_normal((16, 1024)) * 0.5)
    sink = bf16(rng.standard_normal((t, 24)))
    gate = bf16(rng.standard_normal((t, 3072)))
    keys = bf16(rng.standard_normal((length, 8, 128)) * 0.3)          # positions 0..length-1
    values = bf16(rng.standard_normal((length, 8, 128)))
    q_pos = length - t                                                  # the last t positions are the queries
    if ring:
        slots = np.arange(length) % ring
        kc = np.zeros((ring, 8, 128), np.float32); vc = np.zeros((ring, 8, 128), np.float32)
        kc[slots] = np.array(keys.astype(mx.float32)); vc[slots] = np.array(values.astype(mx.float32))
        k_cache, v_cache = bf16(kc), bf16(vc)
    else:
        k_cache, v_cache = keys, values
    got = relative_attention_decode(q, r, proj, sink, gate, k_cache, v_cache, q_pos, window, ring, parts)
    k_first = max(0, length - t - window + 1) if window else 0           # history the reference needs
    want = reference_attention(q, r, proj, sink, gate, keys[k_first:], values[k_first:], q_pos, k_first, window)
    ok, worst = close_bf16(got, want, rel=1e-2, abs_=1e-2)
    print(f"window={window} ring={ring} len={length} t={t} parts={parts}: max |diff| {worst:.4f}")
    assert ok, worst


def test_gemv_fp32_output_router_shape():
    """The decode router: bf16 inputs and weights, fp32 logits, the same bits for any row count."""
    rng = np.random.default_rng(3)
    w = bf16(rng.standard_normal((128, 2304)) * 0.02)
    x = bf16(rng.standard_normal((8, 2304)))
    got = gemv(x, w, out_dtype=mx.float32)
    assert got.dtype == mx.float32
    want = np.array(x.astype(mx.float32)) @ np.array(w.astype(mx.float32)).T
    assert np.allclose(np.array(got), want, rtol=1e-5, atol=1e-5), float(np.abs(np.array(got) - want).max())
    for m in range(1, 8):
        assert mx.array_equal(gemv(x[:m], w, out_dtype=mx.float32), got[:m]).item(), m


@pytest.mark.parametrize("window,ring,q_pos", [(1024, 1536, 60), (1024, 1536, 1020), (1024, 1536, 1900),
                                               (0, 0, 28), (0, 0, 60), (0, 0, 1020), (0, 0, 2040)])
def test_decode_attention_batch_invariant(window, ring, q_pos):
    """A verify step of 8 rows gives each row exactly the bits of a one-row decode at its position, also when
    the rows' key spans straddle a split-count boundary (32, 64, ..., 1024 keys)."""
    from inkference_fast.kernels.attention import decode_parts
    rng = np.random.default_rng(q_pos + window)
    t, length = 8, q_pos + 8
    q = bf16(rng.standard_normal((t, 3072)))
    r = bf16(rng.standard_normal((t, 384)))
    proj = bf16(rng.standard_normal((16, 1024)) * 0.5)
    sink = bf16(rng.standard_normal((t, 24)))
    gate = bf16(rng.standard_normal((t, 3072)))
    slots = ring if ring else length
    kc = bf16(rng.standard_normal((slots, 8, 128)) * 0.3)
    vc = bf16(rng.standard_normal((slots, 8, 128)))
    span = lambda pos: min(window, pos + 1) if window else pos + 1
    multi = relative_attention_decode(q, r, proj, sink, gate, kc, vc, q_pos, window, ring, decode_parts(span(q_pos + t - 1)))
    for j in range(t):
        one = relative_attention_decode(q[j:j + 1], r[j:j + 1], proj, sink[j:j + 1], gate[j:j + 1], kc, vc, q_pos + j,
                                        window, ring, decode_parts(span(q_pos + j)))
        assert mx.array_equal(one[0], multi[j]).item(), (j, decode_parts(span(q_pos + j)))
