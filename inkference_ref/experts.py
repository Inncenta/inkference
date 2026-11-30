"""Routed experts: sigmoid top-8 routing, NVFP4 (layers 0-19) or MXFP8 (layers 20-23) expert banks with
activation fake-quantization, softcapped SwiGLU, routing weights applied before the down projection.

Port of experts.go (routeExperts, routedExperts.forward/combine, expertBank.project, weightedSwiGLU).
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from .quant import NVFP4_ACTIVATION_MAX_PRODUCT, mxfp8_activation, nvfp4_activation_4over6


def softcap(x: mx.array, cap: float) -> mx.array:
    if cap <= 0:
        return x
    return mx.tanh(x / cap) * cap


@dataclass
class ExpertBank:
    """Packed weights [E, out, in*bits/32] uint32 and block scales [E, out, in/group] uint8.
    NVFP4 banks also carry per-expert amax [E] and the bank denominator [1] (outer scale = amax / denominator)."""
    weight: mx.array
    scales: mx.array
    mode: str                         # "nvfp4" or "mxfp8"
    amax: mx.array | None = None
    denominator: mx.array | None = None

    def project(self, x: mx.array, indices: mx.array, act_quant: bool, sorted_indices: bool = False,
                input_rows: mx.array | None = None) -> mx.array:
        """x @ W[e].T for the experts in `indices`, returned in x's dtype. Port of expertBank.project.

        x: [rows, 1|k, 1, in]; indices: [rows, k]. With input_rows (grouped path), x is quantized once per
        token and then gathered to the sorted (token, expert) rows, as experts.go does."""
        if self.mode == "mxfp8":
            values = mxfp8_activation(x) if act_quant else x
            if input_rows is not None:
                values = mx.take(values, input_rows, axis=0)
            y = mx.gather_qmm(values, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                              group_size=32, bits=8, mode="mxfp8", sorted_indices=sorted_indices)
            return y.astype(x.dtype)
        weight_max = mx.expand_dims(mx.take(self.amax, indices, axis=0), (-1, -2))       # [rows, k, 1, 1]
        if act_quant:
            values, activation_max = nvfp4_activation_4over6(x, NVFP4_ACTIVATION_MAX_PRODUCT)
            if input_rows is not None:
                values = mx.take(values, input_rows, axis=0)
                activation_max = mx.take(activation_max, input_rows, axis=0)
            y = mx.gather_qmm(values, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", sorted_indices=sorted_indices)
            outer = (activation_max * weight_max) / (self.denominator * NVFP4_ACTIVATION_MAX_PRODUCT)
        else:   # W4A16 comparison mode: weights dequantized with their outer scale, activations untouched
            values = x if input_rows is None else mx.take(x, input_rows, axis=0)
            y = mx.gather_qmm(values, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", sorted_indices=sorted_indices)
            outer = weight_max / self.denominator
        return (y * outer).astype(x.dtype)


def route_experts(logits: mx.array, bias: mx.array | None, top_k: int, scale: float) -> tuple[mx.array, mx.array]:
    """Port of experts.go:routeExperts. Select by sigmoid(logits)+bias; weight by normalized sigmoid(logits)."""
    selection = mx.sigmoid(logits)
    if bias is not None:
        selection = selection + bias
    indices = mx.argpartition(-selection, kth=top_k - 1, axis=-1)[:, :top_k]
    chosen = mx.take_along_axis(logits, indices, axis=-1)
    log_weights = -mx.logaddexp(-chosen, 0.0)                    # -softplus(-x) = log(sigmoid(x))
    return indices.astype(mx.uint32), mx.softmax(log_weights, axis=-1, precise=True) * scale


@dataclass
class RoutedExperts:
    """Port of experts.go:routedExperts."""
    router: mx.array                  # fp32 [E, H]
    bias: mx.array | None             # fp32 [E]
    gate_up: ExpertBank               # w13: rows interleave gate (even) and up (odd)
    down: ExpertBank                  # w2
    top_k: int
    route_scale: float
    gate_cap: float
    up_cap: float
    act_quant: bool = True

    def __call__(self, x: mx.array) -> mx.array:
        b, t, width = x.shape
        flat = x.reshape(b * t, width)
        logits = flat.astype(mx.float32) @ self.router.T
        indices, weights = route_experts(logits, self.bias, self.top_k, self.route_scale)
        # experts.go reuses each expert across tokens (sorted gather) only for long NVFP4 batches.
        grouped = (self.gate_up.mode == "nvfp4" and self.down.mode == "nvfp4" and t >= 64
                   and b * t * self.top_k // self.router.shape[0] >= 4)
        return self._combine(flat, indices, weights, grouped).reshape(b, t, width)

    def _combine(self, flat: mx.array, indices: mx.array, weights: mx.array, grouped: bool) -> mx.array:
        """Port of experts.go:combine + gateUpInput + weightedSwiGLU."""
        rows, width = flat.shape
        input_rows = inverse = None
        if grouped:
            flat_indices = indices.reshape(-1)
            order = mx.argsort(flat_indices)
            inverse = mx.argsort(order)
            input_rows = order // self.top_k
            indices = mx.take(flat_indices, order).reshape(-1, 1)
            weights = mx.take(weights.reshape(-1), order).reshape(-1, 1)
        x = flat[:, None, None, :]                                              # [rows, 1, 1, H]
        paired = self.gate_up.project(x, indices, self.act_quant, grouped, input_rows).astype(mx.float32)
        gate, up = paired[..., 0::2], paired[..., 1::2]
        activated = softcap(gate, self.gate_cap) * mx.sigmoid(gate) * softcap(up, self.up_cap)
        weighted = (activated * weights[..., None, None]).astype(flat.dtype)    # routing weight before down proj
        down = self.down.project(weighted, indices, self.act_quant, grouped).squeeze(2).astype(mx.float32)
        if grouped:
            down = mx.take(down.reshape(-1, width), inverse, axis=0).reshape(rows, self.top_k, width)
        return mx.sum(down, axis=1).astype(flat.dtype)
