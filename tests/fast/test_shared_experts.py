"""Route-shared expert matvec: bit-identical per route to the single-route kernel, for any sharing pattern."""
import numpy as np
import mlx.core as mx
import pytest

from inkference_fast.kernels.experts import expert_qmv_nvfp4
from inkference_fast.kernels.experts_shared import expert_plan, expert_qmv_nvfp4_shared


def routes_for(rng, tokens: int, experts: int, mode: str) -> np.ndarray:
    if mode == "same":                       # every token picks the same 8 experts: T routes per expert
        pick = rng.choice(experts, 8, replace=False)
        return np.stack([rng.permutation(pick) for _ in range(tokens)]).reshape(-1)
    return np.stack([rng.choice(experts, 8, replace=False) for _ in range(tokens)]).reshape(-1)


@pytest.mark.parametrize("tokens", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("mode", ["random", "same"])
@pytest.mark.parametrize("per_route_input", [False, True])
def test_shared_matches_single_route(tokens, mode, per_route_input):
    rng = np.random.default_rng(tokens * 10 + (mode == "same") + 2 * per_route_input)
    experts, n, k = 16, 64, 512
    w = mx.array(rng.integers(0, 2 ** 32, (experts, n, k // 8), dtype=np.uint64).astype(np.uint32))
    s = mx.array(rng.integers(0, 120, (experts, n, k // 16), dtype=np.uint8))       # positive E4M3 codes
    ids = routes_for(rng, tokens, experts, mode)
    r = ids.size
    route_ids = mx.array(ids.astype(np.uint32))
    if per_route_input:                       # down projection: one input row per route
        x = mx.array(rng.standard_normal((r, k)).astype(np.float32))
        xrow = mx.arange(r, dtype=mx.uint32)
    else:                                     # gate/up: routes of a token share its input row
        x = mx.array(rng.standard_normal((tokens, k)).astype(np.float32))
        xrow = (mx.arange(r, dtype=mx.uint32) // 8).astype(mx.uint32)
    want = expert_qmv_nvfp4(x, xrow, w, s, route_ids)
    got = expert_qmv_nvfp4_shared(x, xrow, w, s, expert_plan(route_ids, experts, tokens))
    assert mx.array_equal(got, want).item()


def test_plan_groups_routes_by_expert():
    ids = np.array([3, 1, 2, 9, 1, 3, 4, 2], dtype=np.uint32)       # 2 tokens x 4 routes
    slot_expert, slot_count, slot_routes = expert_plan(mx.array(ids), 16, 2)
    count = np.array(slot_count)
    used = count > 0
    assert np.array(slot_expert)[used].tolist() == [1, 2, 3, 4, 9]
    assert count[used].tolist() == [2, 2, 2, 1, 1]
    routes = np.array(slot_routes).reshape(-1, 2)
    assert routes[used].tolist() == [[1, 4], [2, 7], [0, 5], [6, 0], [3, 0]]
    assert count[~used].tolist() == [0, 0, 0]


@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_mxfp8_shared_matches_gather_qmm(tokens):
    """The MXFP8 matvec equals MLX's gather_qmm up to fp32 summation order, and a route's result does not depend
    on which other routes share its expert (one token alone == the same token inside a verify step)."""
    from inkference_fast.kernels.experts_shared import expert_qmv_mxfp8_shared
    rng = np.random.default_rng(tokens)
    experts, n, k = 16, 64, 512
    dense = mx.array(rng.standard_normal((experts, n, k)).astype(np.float32) * 0.05)
    w, s = mx.quantize(dense, group_size=32, bits=8, mode="mxfp8")[:2]
    ids = routes_for(rng, tokens, experts, "random")
    route_ids = mx.array(ids.astype(np.uint32))
    x = mx.array(rng.standard_normal((tokens, k)).astype(np.float32))
    xrow = (mx.arange(ids.size, dtype=mx.uint32) // 8).astype(mx.uint32)
    got = expert_qmv_mxfp8_shared(x, xrow, w, s, expert_plan(route_ids, experts, tokens))
    want = mx.gather_qmm(x[:, None, None, :], w, s, None, rhs_indices=route_ids.reshape(tokens, 8), transpose=True,
                         group_size=32, bits=8, mode="mxfp8").reshape(ids.size, n)
    assert mx.allclose(got, want, rtol=1e-4, atol=1e-4).item()
    last = expert_qmv_mxfp8_shared(x[-1:], mx.zeros((8,), dtype=mx.uint32), w, s,
                                   expert_plan(route_ids[-8:], experts, 1))
    assert mx.array_equal(last, got[-8:]).item()
