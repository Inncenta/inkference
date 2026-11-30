import mlx.core as mx
import numpy as np
import np_ref
import pytest

from inkference_ref.quant import mxfp8_activation, nvfp4_activation_4over6
from inkference_ref.weights import WeightReader, read_layer_parts


def experts_for(cfg, layer_tensors, layer):
    # read_layer_parts needs the loop's cross-pass queries only for layers 6..17; 0 and 20 are outside the loop
    return read_layer_parts(WeightReader(layer_tensors(layer)), cfg, layer, cfg.is_local(layer), None, None, True)["experts"]


def numpy_routing(x, experts):
    logits = x.astype(np.float64) @ np.array(experts.router).astype(np.float64).T
    sel = 1 / (1 + np.exp(-logits)) + np.array(experts.bias)
    idx = np.argsort(-sel, axis=-1)[:, :experts.top_k]
    sig = 1 / (1 + np.exp(-np.take_along_axis(logits, idx, axis=-1)))
    return idx, sig / sig.sum(-1, keepdims=True) * experts.route_scale


def slow_reference(x, experts, idx, weights):
    """Per token and expert: dequantize only that expert (mx.dequantize), fake-quantize activations,
    fp32 matmuls, bf16 roundings where the model rounds. Independent of gather_qmm and outer-scale plumbing."""
    def dequant(bank, e):
        if bank.mode == "nvfp4":
            w = mx.dequantize(bank.weight[e], bank.scales[e], None, group_size=16, bits=4, mode="nvfp4")
            return np.array(w.astype(mx.float32)) * (np.array(bank.amax)[e] / np.array(bank.denominator)[0])
        w = mx.dequantize(bank.weight[e], bank.scales[e], None, group_size=32, bits=8, mode="mxfp8")
        return np.array(w.astype(mx.float32))

    def act(bank, v):
        v = mx.array(v)[None].astype(mx.bfloat16)
        if bank.mode == "nvfp4":
            inner, amax = nvfp4_activation_4over6(v)
            return np.array(inner)[0] * np.array(amax)[0] / 1536
        return np.array(mxfp8_activation(v))[0]

    out = np.zeros_like(x, dtype=np.float32)
    for n in range(x.shape[0]):
        total = np.zeros(x.shape[1], np.float64)
        xq = act(experts.gate_up, x[n])
        for e, w in zip(idx[n], weights[n]):
            y = np_ref.to_bf16((xq @ dequant(experts.gate_up, e).T).astype(np.float32))
            gate, up = y[0::2].astype(np.float64), y[1::2].astype(np.float64)
            a = np.tanh(gate / 4) * 4 / (1 + np.exp(-gate)) * np.tanh(up / 25) * 25
            a = np_ref.to_bf16((a * w).astype(np.float32))
            d = np_ref.to_bf16((act(experts.down, a) @ dequant(experts.down, e).T).astype(np.float32))
            total += d
        out[n] = np_ref.to_bf16(total.astype(np.float32))
    return out


@pytest.mark.parametrize("layer", [0, 20])
def test_experts_match_slow_reference(cfg, layer_tensors, layer):
    experts = experts_for(cfg, layer_tensors, layer)
    rng = np.random.default_rng(layer)
    x = np_ref.to_bf16(rng.standard_normal((4, 2304)).astype(np.float32))
    idx, weights = numpy_routing(x, experts)
    got_idx = np.array(mx.argpartition(-(mx.sigmoid(mx.array(x) @ experts.router.T) + experts.bias), 7, axis=-1)[:, :8])
    assert all(set(a) == set(b) for a, b in zip(got_idx, idx)), "routing differs from numpy"
    got = np.array(experts(mx.array(x)[None].astype(mx.bfloat16))[0].astype(mx.float32))
    want = slow_reference(x, experts, idx, weights)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    print(f"layer {layer} ({experts.gate_up.mode}): relative L2 vs slow reference {rel:.2e}")
    assert rel < 1e-2


def test_grouped_path_equals_per_token_path(cfg, layer_tensors):
    """t >= 64 sorts (token, expert) pairs and un-sorts the results; it must agree with the per-token path."""
    experts = experts_for(cfg, layer_tensors, 0)
    rng = np.random.default_rng(5)
    x = mx.array(rng.standard_normal((1, 80, 2304)).astype(np.float32)).astype(mx.bfloat16)
    grouped = experts(x)
    flat = x.reshape(80, 2304)
    from inkference_ref.experts import route_experts
    indices, weights = route_experts(flat.astype(mx.float32) @ experts.router.T, experts.bias, 8, experts.route_scale)
    plain = experts._combine(flat, indices, weights, grouped=False).reshape(1, 80, 2304)
    a, b = np.array(grouped.astype(mx.float32)), np.array(plain.astype(mx.float32))
    rel = np.linalg.norm(a - b) / np.linalg.norm(b)
    print(f"grouped vs per-token relative L2 {rel:.2e}")
    assert rel < 1e-2
