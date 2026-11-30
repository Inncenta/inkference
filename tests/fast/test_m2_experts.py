"""M2: fused expert epilogues vs the reference expert block on real weights (same routing for both)."""
import mlx.core as mx
import numpy as np
import pytest

from inkference_ref.experts import route_experts
from inkference_ref.weights import WeightReader, read_layer_parts
from inkference_fast.model import fast_layer


def blocks(cfg, layer_tensors, layer):
    parts = read_layer_parts(WeightReader(layer_tensors(layer)), cfg, layer, cfg.is_local(layer), None, None, True)
    return parts["experts"], fast_layer(parts).experts


@pytest.mark.parametrize("layer,tokens,grouped", [(0, 1, False), (0, 5, False), (0, 80, True),
                                                  (20, 1, False), (20, 80, False)])
def test_fused_epilogues_bit_identical(cfg, layer_tensors, layer, tokens, grouped):
    ref, fast = blocks(cfg, layer_tensors, layer)
    rng = np.random.default_rng(layer * 100 + tokens)
    flat = mx.array(rng.standard_normal((tokens, 2304)).astype(np.float32)).astype(mx.bfloat16)
    indices, weights = route_experts(flat.astype(mx.float32) @ ref.router.T, ref.bias, ref.top_k, ref.route_scale)
    want = ref._combine(flat, indices, weights, grouped)
    got = fast._combine(flat, indices, weights, grouped)
    differ = mx.sum(want != got).item()
    print(f"layer {layer} tokens {tokens} grouped={grouped}: {differ} of {want.size} bf16 outputs differ")
    assert got.dtype == mx.bfloat16 and got.shape == want.shape
    assert differ == 0


def test_full_block_matches_reference(cfg, layer_tensors):
    """Routing kernel + epilogues together: same experts chosen, outputs within bf16 noise of the reference."""
    ref, fast = blocks(cfg, layer_tensors, 0)
    rng = np.random.default_rng(9)
    x = mx.array(rng.standard_normal((1, 6, 2304)).astype(np.float32)).astype(mx.bfloat16)
    a, b = ref(x).astype(mx.float32), fast(x).astype(mx.float32)
    rel = (mx.linalg.norm(a - b) / mx.linalg.norm(a)).item()
    print(f"full block relative L2 {rel:.2e}")
    assert rel < 1e-2
