"""Independent NumPy reference implementations used by the tests. Written from the Metal kernel / Go code
semantics, not from inkference_ref, so a shared bug cannot make a test pass."""
from __future__ import annotations

import numpy as np

F32 = np.float32
FLT_MAX = np.float32(3.4028234663852886e38)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round fp32 to bf16 (round to nearest even), returned as fp32."""
    bits = np.asarray(x, dtype=F32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(F32)


def round_e4m3(x: np.ndarray) -> np.ndarray:
    """Nonnegative fp32 -> nearest E4M3FN value (ties to even). The Metal kernel's round_e4m3 bit trick."""
    x = np.asarray(x, dtype=F32)
    exponent = (x.view(np.uint32) >> 23) & 255
    spacing = ((np.maximum(exponent, 121) - 3).astype(np.uint32) << 23).view(F32)
    return (np.rint(x / spacing) * spacing).astype(F32)


def round_e2m1(x: np.ndarray) -> np.ndarray:
    """Nearest E2M1 value, ties to even, as written in the Metal kernel."""
    m = np.abs(x)
    q = np.where(m > 0.25, 0.5, 0.0)
    q = np.where(m >= 0.75, 1.0, q)
    q = np.where(m > 1.25, 1.5, q)
    q = np.where(m >= 1.75, 2.0, q)
    q = np.where(m > 2.5, 3.0, q)
    q = np.where(m >= 3.5, 4.0, q)
    q = np.where(m > 5.0, 6.0, q)
    return np.where(x < 0, -q, q).astype(F32)


def nvfp4_4over6(x: np.ndarray, max_product: int = 1536) -> tuple[np.ndarray, np.ndarray]:
    """Per row: (inner values [same shape], row amax [rows, 1]). Mirrors the Metal kernel line by line."""
    x = np.asarray(x, dtype=F32)
    rows, width = x.reshape(-1, x.shape[-1]).shape
    data = x.reshape(rows, width // 16, 16)
    block_max = np.max(np.abs(data), axis=-1, keepdims=True)
    row_max = np.max(block_max, axis=-2, keepdims=True)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        normalizer = np.minimum(F32(max_product) / row_max, FLT_MAX).astype(F32)
        decoder = (F32(1) / normalizer).astype(F32)
        outer = (row_max * F32(1.0 / max_product)).astype(F32)
        out = []
        errors = []
        for limit in (6.0, 4.0):
            scale = round_e4m3(np.minimum(block_max * (normalizer * F32(1.0 / limit)), F32(448)))
            inverse = np.minimum(F32(1) / (scale * decoder), FLT_MAX).astype(F32)
            values = (round_e2m1(data * inverse) * scale).astype(F32)
            out.append(values)
            errors.append(np.sum(np.abs(data - values * outer), axis=-1, keepdims=True, dtype=F32))
    inner = np.where(errors[1] < errors[0], out[1], out[0])
    return inner.reshape(x.shape), row_max.reshape(rows, 1)


def e4m3_signed(x: np.ndarray) -> np.ndarray:
    return (np.sign(x) * round_e4m3(np.abs(x))).astype(F32)


def mxfp8(x: np.ndarray) -> np.ndarray:
    """MXFP8 fake-quant as in experts.go:mxfp8ExpertInput (E8M0 scale, exponent rounded up, E4M3 values)."""
    x = np.asarray(x, dtype=F32)
    blocks = x.reshape(-1, x.shape[-1] // 32, 32)
    raw = (np.max(np.abs(blocks), axis=-1, keepdims=True) * F32(1.0 / 448)).astype(F32)
    bits = raw.view(np.int32)
    exponent = (bits >> 23) + ((bits & ((1 << 23) - 1)) > 0).astype(np.int32)
    exponent = np.minimum(exponent, 254)
    minimum = F32(2.0 ** -127)
    exponent = np.where(raw > minimum, exponent, 0).astype(np.int32)
    scale = np.maximum((exponent << 23).view(F32), minimum)
    with np.errstate(divide="ignore"):
        inverse = np.where(exponent == 0, F32(2.0 ** 127), F32(1) / scale).astype(F32)
    scaled = np.clip(blocks * inverse, -448, 448).astype(F32)
    return (e4m3_signed(scaled) * scale).astype(F32).reshape(x.shape)


def attention_core(q, k, v, table, sink, q_first, k_first, window, scale):
    """Naive float64 attention with relative bias and a per-(head, query) sink logit, GQA by head groups."""
    q, k, v, table, sink = (np.asarray(a, dtype=np.float64) for a in (q, k, v, table, sink))
    _, heads, t, d = q.shape
    kv_heads, s = k.shape[1], k.shape[2]
    r = table.shape[-1]
    out = np.zeros((1, heads, t, d))
    qpos = q_first + np.arange(t)
    kpos = k_first + np.arange(s)
    dist = qpos[:, None] - kpos[None, :]
    allowed = dist >= 0
    if window > 0:
        allowed &= dist < window
    in_range = (dist >= 0) & (dist < r)
    idx = np.clip(dist, 0, r - 1)
    for h in range(heads):
        kh = h // (heads // kv_heads)
        logits = (q[0, h] @ k[0, kh].T) * scale
        bias = np.where(in_range, np.take_along_axis(table[0, h], idx, axis=-1), 0.0)
        logits = np.where(allowed, logits + bias, -np.inf)
        s_logit = sink[0, h, :, 0][:, None]
        m = np.maximum(np.max(logits, axis=-1, keepdims=True), s_logit)
        p = np.exp(logits - m)
        denom = np.sum(p, axis=-1, keepdims=True) + np.exp(s_logit - m)
        out[0, h] = (p / denom) @ v[0, kh]
    return out


def rms(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def mix_residuals(sources: list[np.ndarray], query: np.ndarray, normalize: bool = True) -> np.ndarray:
    values = np.stack([np.asarray(s, dtype=np.float64) for s in sources], axis=-2)
    keys = rms(values)
    if normalize:
        values = keys
    single = query.ndim == 1
    q = np.asarray(query, dtype=np.float64)[None] if single else np.asarray(query, dtype=np.float64)
    if len(sources) == 1 and single:
        return values[..., 0, :]
    scores = np.einsum("...sh,qh->...qs", keys, q) / np.sqrt(keys.shape[-1])
    w = np.exp(scores - scores.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    mixed = np.einsum("...qs,...sh->...qh", w, values)
    return mixed[..., 0, :] if single else mixed
