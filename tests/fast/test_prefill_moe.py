"""Grouped NVFP4 expert matmul (prefill) vs MLX's gather_qmm: bit-identical outputs."""
import mlx.core as mx
import numpy as np
import pytest

from inkference_fast.kernels.prefill_moe import SMALL_TILES, TILES, expert_offsets, grouped_qmm, grouped_qmm_nvfp4
from inkference_fast.kernels.quant import mxfp8_quantize, nvfp4_quantize

EXPERTS, N, K = 8, 256, 256


def _weights(seed: int, mode: str = "nvfp4"):
    rng = np.random.default_rng(seed)
    w = mx.array(rng.standard_normal((EXPERTS, N, K)).astype(np.float32) * 0.05)
    if mode == "mxfp8":
        w = w * mx.array(2.0 ** rng.integers(-6, 7, (EXPERTS, N, 1)).astype(np.float32))    # spread the E8M0 scales
        return mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    return mx.quantize(w, group_size=16, bits=4, mode="nvfp4")[:2]


def _routes(kind: str, routes: int, rng) -> np.ndarray:
    if kind == "random":                      # experts 2 and 5 get nothing
        ids = rng.choice([0, 1, 3, 4, 6, 7], size=routes)
    elif kind == "one_expert":
        ids = np.full(routes, 6)
    elif kind == "singles":                   # one route on most experts, the rest on expert 0
        ids = np.concatenate([np.arange(1, EXPERTS), np.zeros(routes - EXPERTS + 1, dtype=np.int64)])
    else:
        raise ValueError(kind)
    return np.sort(ids)


@pytest.mark.parametrize("kind", ["random", "one_expert", "singles"])
@pytest.mark.parametrize("tiles", [TILES, SMALL_TILES], ids=["tiles32", "tiles16"])
@pytest.mark.parametrize("values_dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("indirect", [True, False])
def test_grouped_qmm_matches_gather_qmm(kind, tiles, values_dtype, indirect):
    rng = np.random.default_rng(len(kind) * 7 + tiles["bm"])
    wq, scales = _weights(tiles["bm"])
    tokens = 37
    routes = tokens * 8 if indirect else 301
    ids = mx.array(_routes(kind, routes, rng), dtype=mx.uint32)
    rows = tokens if indirect else routes
    x = mx.array(rng.standard_normal((rows, K)).astype(np.float32)).astype(mx.bfloat16)
    values, _ = nvfp4_quantize(x[:, None, None, :], values_dtype=values_dtype)       # [rows, 1, 1, K]
    values32, _ = nvfp4_quantize(x[:, None, None, :])
    assert mx.array_equal(values.astype(mx.float32), values32).item()               # exact in fp16
    tok = mx.array(rng.integers(0, tokens, routes), dtype=mx.uint32) if indirect else None
    gathered = mx.take(values32, tok, axis=0) if indirect else values32
    want = mx.gather_qmm(gathered, wq, scales, None, rhs_indices=ids[:, None], transpose=True, group_size=16,
                         bits=4, mode="nvfp4", sorted_indices=True).reshape(routes, N)
    got = grouped_qmm_nvfp4(values, tok, wq, scales, expert_offsets(ids, EXPERTS), routes, tiles)
    assert got.shape == (routes, N) and got.dtype == mx.float32
    assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("kind", ["random", "one_expert", "singles"])
@pytest.mark.parametrize("tiles", [TILES, SMALL_TILES], ids=["tiles32", "tiles16"])
@pytest.mark.parametrize("values_dtype", [mx.float32, mx.bfloat16])
def test_grouped_qmm_mxfp8_matches_gather_qmm(kind, tiles, values_dtype):
    rng = np.random.default_rng(len(kind) * 3 + tiles["bm"])
    wq, scales = _weights(tiles["bm"] + 1, "mxfp8")
    tokens, routes = 29, 29 * 8
    ids = mx.array(_routes(kind, routes, rng), dtype=mx.uint32)
    x = mx.array(rng.standard_normal((tokens, K)).astype(np.float32) * 300).astype(mx.bfloat16)
    values = mxfp8_quantize(x[:, None, None, :], values_dtype=values_dtype)
    values32 = mxfp8_quantize(x[:, None, None, :])
    assert mx.array_equal(values.astype(mx.float32), values32).item()                  # exact in bf16
    tok = mx.array(rng.integers(0, tokens, routes), dtype=mx.uint32)
    want = mx.gather_qmm(mx.take(values32, tok, axis=0), wq, scales, None, rhs_indices=ids[:, None], transpose=True,
                         group_size=32, bits=8, mode="mxfp8", sorted_indices=True).reshape(routes, N)
    got = grouped_qmm(values, tok, wq, scales, expert_offsets(ids, EXPERTS), routes, tiles, "mxfp8")
    assert mx.array_equal(got, want).item()


def test_expert_offsets():
    ids = mx.array([0, 0, 2, 2, 2, 5, 7, 7], dtype=mx.uint32)
    assert expert_offsets(ids, EXPERTS).tolist() == [0, 2, 2, 5, 5, 5, 6, 6, 8]
