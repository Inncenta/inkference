"""Activation fake-quantization for the expert matmuls (the model was trained with NVFP4/MXFP8 activations).

NVFP4: port of mlx/nvfp4_activation.go (quantizeNVFP4Blocks + roundE2M1, the pure-graph fallback).
MXFP8: port of mlxrunner/model/inkling2/experts.go:mxfp8ExpertInput.
"""
from __future__ import annotations

import mlx.core as mx

FLT_MAX = 3.4028234663852886e38
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_ACTIVATION_MAX_PRODUCT = 1536   # experts.go:nvfp4ActivationDenominator (SGLang reference: row max / 1536)


def round_e2m1(x: mx.array) -> mx.array:
    """Round to the FP4 E2M1 grid, ties to even. Port of nvfp4_activation.go:roundE2M1."""
    magnitude = mx.abs(x)
    result = mx.zeros_like(x)
    for i in range(1, len(E2M1_LEVELS)):
        midpoint = (E2M1_LEVELS[i - 1] + E2M1_LEVELS[i]) / 2
        # Odd levels (0.5, 1.5, 3, 6) win ties by strict '>', even levels (1, 2, 4) by '>='.
        select = magnitude >= midpoint if i % 2 == 0 else magnitude > midpoint
        result = mx.where(select, E2M1_LEVELS[i], result)
    return mx.where(x < 0, -result, result)


def nvfp4_activation_4over6(x: mx.array, max_product: int = NVFP4_ACTIVATION_MAX_PRODUCT) -> tuple[mx.array, mx.array]:
    """NVFP4 'four over six' activation quantization.

    Returns (inner, amax): `inner` is fp32 E2M1 values times their E4M3 block scales (same shape as x), and
    `amax` is the fp32 per-row absolute maximum (shape x.shape[:-1] + (1,)). `inner * amax / max_product`
    reconstructs x. Each block of 16 uses the scale from the 6 range or the 4 range, whichever has the smaller
    L1 reconstruction error; ties pick 6. Port of nvfp4_activation.go:QuantizeNVFP4Activation4Over6's graph path.
    """
    shape = x.shape
    width = shape[-1]
    if width % 16:
        raise ValueError("NVFP4 activations need rows of complete 16-value blocks")
    blocks = x.reshape(-1, width // 16, 16).astype(mx.float32)
    block_max = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
    maxima = mx.max(block_max, axis=-2, keepdims=True)
    normalizer = mx.minimum(mx.array(float(max_product), mx.float32) / maxima, FLT_MAX)
    decoder = 1.0 / normalizer
    outer = maxima * mx.array(1.0 / max_product, mx.float32)

    def candidate(limit: float) -> tuple[mx.array, mx.array]:
        scale = block_max * (normalizer * mx.array(1.0 / limit, mx.float32))
        scale = mx.minimum(scale, 448.0)
        scale = mx.from_fp8(mx.to_fp8(scale), mx.float32)             # round to E4M3
        inverse = mx.minimum(1.0 / (scale * decoder), FLT_MAX)
        values = round_e2m1(blocks * inverse) * scale
        error = mx.sum(mx.abs(blocks - values * outer), axis=-1, keepdims=True)
        return values, error

    full, full_error = candidate(6.0)
    alternate, alternate_error = candidate(4.0)
    values = mx.where(alternate_error < full_error, alternate, full)
    return values.reshape(shape), maxima.reshape(shape[:-1] + (1,))


def mxfp8_activation(x: mx.array) -> mx.array:
    """MXFP8 activation fake-quant: E8M0 (power-of-two) scale per 32 values, exponent rounded up, then E4M3.

    Returns fp32 values with the scale already applied. Port of experts.go:mxfp8ExpertInput."""
    shape = x.shape
    width = shape[-1]
    if width % 32:
        raise ValueError("MXFP8 activations need rows of complete 32-value blocks")
    blocks = x.astype(mx.float32).reshape(-1, width // 32, 32)
    raw_scale = mx.max(mx.abs(blocks), axis=-1, keepdims=True) * mx.array(1.0 / 448, mx.float32)
    bits = raw_scale.view(mx.int32)
    exponent = mx.right_shift(bits, 23)
    fraction = mx.bitwise_and(bits, (1 << 23) - 1)
    exponent = exponent + (fraction > 0).astype(mx.int32)
    exponent = mx.minimum(exponent, 254)
    minimum = mx.array(2.0 ** -127, mx.float32)
    exponent = mx.where(raw_scale > minimum, exponent, 0)
    encoded = (exponent * (1 << 23)).view(mx.float32)
    scale = mx.maximum(encoded, minimum)
    inverse = mx.where(exponent == 0, mx.array(2.0 ** 127, mx.float32), 1.0 / scale)
    scaled = mx.clip(blocks * inverse, -448.0, 448.0)
    return (mx.from_fp8(mx.to_fp8(scaled), mx.float32) * scale).reshape(shape)
