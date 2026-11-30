import mlx.core as mx
import numpy as np
import np_ref
import pytest

from inkference_ref.residual import MessageGate, mix_residuals


@pytest.mark.parametrize("n_sources", [1, 2, 3, 4])
@pytest.mark.parametrize("queries", [None, 4])
def test_mix_residuals_matches_numpy(n_sources, queries):
    rng = np.random.default_rng(n_sources * 10 + (queries or 0))
    sources = [rng.standard_normal((1, 5, 64)).astype(np.float32) * (i + 1) for i in range(n_sources)]
    query = rng.standard_normal((64,) if queries is None else (queries, 64)).astype(np.float32)
    got = np.array(mix_residuals([mx.array(s) for s in sources], mx.array(query), True))
    want = np_ref.mix_residuals(sources, query, True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-5)


def test_message_gate_matches_numpy():
    rng = np.random.default_rng(7)
    h, rank = 64, 8
    inp = rng.standard_normal((1, 5, h)).astype(np.float32)
    msg = rng.standard_normal((1, 5, h)).astype(np.float32)
    down = np_ref.to_bf16(rng.standard_normal((rank, 2 * h)).astype(np.float32) * 0.1)
    gain = rng.standard_normal((h, rank)).astype(np.float32) * 0.3
    forget = rng.standard_normal((h, rank)).astype(np.float32) * 0.3
    gate = MessageGate(down=mx.array(down).astype(mx.bfloat16), gain=mx.array(gain), forget=mx.array(forget))
    got = np.array(gate(mx.array(inp), mx.array(msg)))
    # reference: unweighted RMS in fp32 -> bf16, bf16 matmul (fp32 accumulate, bf16 result), fp32 expansions
    paired = np.concatenate([np_ref.to_bf16(np_ref.rms(inp).astype(np.float32)),
                             np_ref.to_bf16(np_ref.rms(msg).astype(np.float32))], axis=-1)
    compressed = np_ref.to_bf16((paired @ down.T).astype(np.float32)).astype(np.float64)
    g, f = np.tanh(compressed @ gain.T), np.tanh(compressed @ forget.T)
    want = inp * (1 - f) + msg * g
    np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)
