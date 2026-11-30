"""Fused glue for the residual stream (one threadgroup per token row).

mix_norm: depth-wise attention over residual blocks (residual.go:mixResiduals, normalized values) for Q
queries, optionally followed by modelRMS with per-query norm weights. One launch replaces about 12 ops plus
3 RMS norms. Same math as inkference_ref.residual.mix_residuals + model.model_rms up to fp32 reduction order.

message_gate: the loop controllers (residual.go:messageGate) for C inputs of one row, then modelRMS:
- gate_down: compressed[c] = bf16(Down_c . [rms_bf16(x_c), rms_bf16(m_c)]);
- gate_apply: x*(1 - tanh(F.c)) + m*tanh(G.c), then RMS norm with weight -> bf16.
Shape of Ollama's loop_controller_down / loop_controller_gate. Those two kernels compute one value per simdgroup
and token (decode, verify). Prefill rows (more than GATE_ROWS) take matrix kernels instead (_message_gate_rows):
the same values up to fp32 summation order.
"""
from __future__ import annotations

import math

import mlx.core as mx

from . import enabled, placeholder, size_input

THREADS = 256

_REDUCE_HELPERS = """
template <uint N>
inline void tg_sum(thread float (&v)[N], threadgroup float* scratch, uint sg, uint lane, uint nsg) {
    for (uint i = 0; i < N; ++i) {
        float s = simd_sum(v[i]);
        if (lane == 0) scratch[i * 32 + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < N; ++i) {
        float total = 0.0f;
        for (uint g = 0; g < nsg; ++g) total += scratch[i * 32 + g];
        v[i] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


def _mix_source(n_sources: int) -> str:
    """One reduction round for all sums of squares and query dot products (score = (x . q) * inv_rms / sqrt(H)),
    a second only when an RMS norm follows. The reference normalizes before the dot product; the two orders
    differ by fp32 rounding only."""
    loads = "\n".join(f"            xs[{s}][j] = float(s{s}[t * H + i]);" for s in range(n_sources))
    return f"""
uint t = threadgroup_position_in_grid.y;
uint tid = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
const uint NSG = {MIX_THREADS} / 32;
const uint PER = (H + {MIX_THREADS} - 1) / {MIX_THREADS};
threadgroup float scratch[32 * 32];
float xs[S][PER];
float red[S + Q * S];                                   // [ss_0..ss_S-1, dot(q, s) for q, s]
for (uint k = 0; k < S + Q * S; ++k) red[k] = 0.0f;
for (uint j = 0; j < PER; ++j) {{
    uint i = tid + j * {MIX_THREADS};
    if (i < H) {{
{loads}
        for (uint s = 0; s < S; ++s) red[s] += xs[s][j] * xs[s][j];
        for (uint q = 0; q < Q; ++q) {{
            float qv = query[q * H + i];
            for (uint s = 0; s < S; ++s) red[S + q * S + s] += xs[s][j] * qv;
        }}
    }} else {{
        for (uint s = 0; s < S; ++s) xs[s][j] = 0.0f;
    }}
}}
tg_sum<S + Q * S>(red, scratch, sg, lane, NSG);
float inv[S];
for (uint s = 0; s < S; ++s) inv[s] = metal::precise::rsqrt(red[s] / float(H) + 1e-6f);
const float qscale = 1.0f / metal::sqrt(float(H));
for (uint q = 0; q < Q; ++q) {{
    float w[S];
    float mx_ = -INFINITY;
    for (uint s = 0; s < S; ++s) {{ w[s] = red[S + q * S + s] * inv[s] * qscale; mx_ = max(mx_, w[s]); }}
    float total = 0.0f;
    for (uint s = 0; s < S; ++s) {{ w[s] = metal::exp(w[s] - mx_); total += w[s]; }}
    for (uint s = 0; s < S; ++s) w[s] = S == 1 ? inv[s] : (w[s] / total) * inv[s];   // fold the source norm in
    float m[PER];
    float sq[1] = {{0.0f}};
    for (uint j = 0; j < PER; ++j) {{
        float acc = 0.0f;
        for (uint s = 0; s < S; ++s) acc += xs[s][j] * w[s];
        m[j] = acc;
        sq[0] += acc * acc;
        uint i = tid + j * {MIX_THREADS};
        if (OUT_MIXED && i < H) mixed[(t * Q + q) * H + i] = acc;
    }}
    if (NORM) {{
        tg_sum<1>(sq, scratch, sg, lane, NSG);
        float n = metal::precise::rsqrt(sq[0] / float(H) + eps[0]);
        for (uint j = 0; j < PER; ++j) {{
            uint i = tid + j * {MIX_THREADS};
            if (i < H) normed[(t * Q + q) * H + i] = bfloat((m[j] * n) * float(norm_w[q * H + i]));
        }}
    }}
}}
"""


MIX_THREADS = 512


_GATE_DOWN = """
// grid: (THREADS, rows, controllers * RANK / ROWS_PER_TG); each simdgroup computes one compressed value
uint t = threadgroup_position_in_grid.y;
uint block = threadgroup_position_in_grid.z;
uint tid = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
const uint NSG = THREADS / 32;
uint c = (block * NSG) / RANK;                       // controller of this threadgroup
threadgroup float scratch[32 * 32];
// inverse RMS of this controller's input and message rows (each threadgroup recomputes them: 2 x H reads)
const device float* xr = x + ((t * XC + (XC == 1 ? 0 : c)) * H);
const device float* mr = msg + ((t * MC + MOFF + c) * H);
float ss[2] = {0.0f, 0.0f};
for (uint i = tid; i < H; i += THREADS) { float a = xr[i], b = mr[i]; ss[0] += a * a; ss[1] += b * b; }
tg_sum<2>(ss, scratch, sg, lane, NSG);
float inv_x = metal::precise::rsqrt(ss[0] / float(H) + 1e-6f);
float inv_m = metal::precise::rsqrt(ss[1] / float(H) + 1e-6f);
uint j = (block * NSG + sg) % RANK;                  // compressed index
const device bfloat16_t* wr = down + ((c * RANK + j) * 2 * H);
float acc = 0.0f;
for (uint i = lane; i < H; i += 32) {
    acc = fma(float(wr[i]), float(bfloat(xr[i] * inv_x)), acc);
    acc = fma(float(wr[H + i]), float(bfloat(mr[i] * inv_m)), acc);
}
float total = simd_sum(acc);
if (lane == 0) compressed[(t * C + c) * RANK + j] = float(bfloat(total));
"""

_GATE_APPLY = """
// out[t, c, e] = x * (1 - tanh(F_c[e] . comp)) + m * tanh(G_c[e] . comp), fp32.
// One simdgroup per output element e (8 per simdgroup); lanes split the RANK-long dots, so the gain/forget
// rows are read coalesced by many threadgroups at once (a single threadgroup per controller was ~190 us).
uint t = threadgroup_position_in_grid.y;
uint tile = threadgroup_position_in_grid.z;            // over C * H / (NSG * EPS)
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
const uint NSG = THREADS / 32;
uint first = (tile * NSG + sg) * EPS;                  // flat (controller, element) index
uint c = first / H;
const device float* cp = compressed + (t * C + c) * RANK;
float cv[RANK / 32];
for (uint j = 0; j < RANK / 32; ++j) cv[j] = cp[lane + 32 * j];
for (uint k = 0; k < EPS; ++k) {
    uint e = first + k - c * H;
    const device bfloat16_t* gr = gain + (c * H + e) * RANK;
    const device bfloat16_t* fr = forget + (c * H + e) * RANK;
    float g = 0.0f, f = 0.0f;
    for (uint j = 0; j < RANK / 32; ++j) {
        g = fma(float(gr[lane + 32 * j]), cv[j], g);
        f = fma(float(fr[lane + 32 * j]), cv[j], f);
    }
    g = simd_sum(g);
    f = simd_sum(f);
    if (lane == 0) {
        float xv = x[(t * XC + (XC == 1 ? 0 : c)) * H + e];
        float mv = msg[(t * MC + MOFF + c) * H + e];
        out[(t * C + c) * H + e] = xv * (metal::precise::tanh(f) * -1.0f + 1.0f) + mv * metal::precise::tanh(g);
    }
}
"""

EPS_GATE = 8                                            # elements per simdgroup in gate_apply

GATE_ROWS = 8                                           # more rows than this take the prefill-row kernels

_GATE_NORM_ROWS = """
// grid: (THREADS, T, C). cat[c, t] = [bf16(x_c * inv_rms(x_c)) | bf16(m_c * inv_rms(m_c))], as gate_down reads them.
const uint T = uint(sizes[0]);                  // rows, at run time (no kernel variant per prompt length)
uint t = threadgroup_position_in_grid.y;
uint c = threadgroup_position_in_grid.z;
uint tid = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
const uint NSG = THREADS / 32;
threadgroup float scratch[32 * 32];
const device float* xr = x + ((size_t(t) * XC + (XC == 1 ? 0 : c)) * H);
const device float* mr = msg + ((size_t(t) * MC + MOFF + c) * H);
float ss[2] = {0.0f, 0.0f};
for (uint i = tid; i < H; i += THREADS) { float a = xr[i], b = mr[i]; ss[0] += a * a; ss[1] += b * b; }
tg_sum<2>(ss, scratch, sg, lane, NSG);
float inv_x = metal::precise::rsqrt(ss[0] / float(H) + 1e-6f);
float inv_m = metal::precise::rsqrt(ss[1] / float(H) + 1e-6f);
device bfloat16_t* out = cat + (size_t(c) * T + t) * (2 * H);
for (uint i = tid; i < H; i += THREADS) {
    out[i] = static_cast<bfloat16_t>(xr[i] * inv_x);
    out[H + i] = static_cast<bfloat16_t>(mr[i] * inv_m);
}
"""

_GATE_APPLY_ROWS = """
// grid: (128, ceil(T / 8), C). One threadgroup: 8 token rows of controller c, all H outputs.
// G, F = comp . gain^T, comp . forget^T with simdgroup matrices (bf16 values, fp32 fragments and sums), then
// v = x * (1 - tanh F) + m * tanh G (fp32, written to scratch) and out = bf16((v * inv_rms(v)) * norm_w).
const int T = sizes[0];                         // rows, at run time
uint tile = threadgroup_position_in_grid.y;
uint c = threadgroup_position_in_grid.z;
uint tid = thread_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
constexpr int BE = 32;                          // output columns per block; simdgroup sg owns 8 of them
constexpr int LD = RANK + 4;
threadgroup float As[8 * LD];
threadgroup float Gs[BE * LD];
threadgroup float Fs[BE * LD];
threadgroup float red[4 * 8];
const int r0 = int(tile) * 8;
const device ushort* cb = (const device ushort*)comp;          // bf16 bits
for (uint i = tid; i < 8 * RANK; i += 128) {
    int r = i / RANK, k = i % RANK;
    ushort bits = r0 + r < T ? cb[(size_t(c) * T + r0 + r) * RANK + k] : ushort(0);
    As[r * LD + k] = as_type<float>(uint(bits) << 16);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
simdgroup_float8x8 a[RANK / 8];
for (int k = 0; k < RANK / 8; ++k) simdgroup_load(a[k], As + k * 8, LD);
const short fm = ((lane / 4) & 4) + (lane / 2) % 4;     // fragment row of this lane's two elements
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2; // fragment column of the first one
const int row = r0 + fm;
const bool row_ok = row < T;
const size_t xrow = (size_t(row_ok ? row : 0) * XC + (XC == 1 ? 0 : c)) * H;
const size_t mrow = (size_t(row_ok ? row : 0) * MC + MOFF + c) * H;
const size_t srow = (size_t(row_ok ? row : 0) * C + c) * H;
const device ushort4* g4 = (const device ushort4*)(gain + size_t(c) * H * RANK);
const device ushort4* f4 = (const device ushort4*)(forget + size_t(c) * H * RANK);
float ss = 0.0f;
for (int e0 = 0; e0 < H; e0 += BE) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BE * RANK / 4; i += 128) {
        int n = (i * 4) / RANK, k = (i * 4) % RANK;
        ushort4 gv = g4[((e0 + n) * RANK + k) / 4], fv = f4[((e0 + n) * RANK + k) / 4];
        for (int j = 0; j < 4; ++j) {
            Gs[n * LD + k + j] = as_type<float>(uint(gv[j]) << 16);
            Fs[n * LD + k + j] = as_type<float>(uint(fv[j]) << 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k = 0; k < RANK / 8; ++k) {
        simdgroup_float8x8 b;
        simdgroup_load(b, Gs + (sg * 8) * LD + k * 8, LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(g, a[k], b, g);
        simdgroup_load(b, Fs + (sg * 8) * LD + k * 8, LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(f, a[k], b, f);
    }
    if (row_ok) {
        for (int e = 0; e < 2; ++e) {
            int col = e0 + int(sg) * 8 + fn + e;
            float v = x[xrow + col] * (metal::precise::tanh(f.thread_elements()[e]) * -1.0f + 1.0f)
                    + msg[mrow + col] * metal::precise::tanh(g.thread_elements()[e]);
            scratch[srow + col] = v;
            ss += v * v;
        }
    }
}
ss += simd_shuffle_xor(ss, 1);                  // the 4 lanes of a fragment row differ in lane bits 0 and 3
ss += simd_shuffle_xor(ss, 8);
if ((lane & 9) == 0) red[sg * 8 + fm] = ss;
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
for (uint i = tid; i < 8 * H; i += 128) {
    int r = i / H, col = i % H;
    if (r0 + r >= T) break;
    float total = ((red[r] + red[8 + r]) + red[16 + r]) + red[24 + r];
    float inv = metal::precise::rsqrt(total / float(H) + eps[0]);
    size_t o = (size_t(r0 + r) * C + c) * H + col;
    out[o] = static_cast<bfloat16_t>((scratch[o] * inv) * norm_w[c * H + col]);
}
"""

_EPS: dict[float, mx.array] = {}
_ROW_KERNELS: dict = {}


def _message_gate_rows(x, msg, down, gain, forget, norm_w, eps: float, msg_offset: int) -> mx.array:
    """message_gate for prefill rows: one row-norm launch, the [C, T, 2H] x [C, 2H, RANK] bf16 matmul (MLX, fp32
    accumulation, bf16 result like gate_down), and one simdgroup-matrix launch for the gain/forget products, the
    gating and the output RMS norm. Same values as the decode kernels up to fp32 summation order."""
    t, xc, h = x.shape
    c, rank = down.shape[0], down.shape[1]
    layout = [("XC", xc), ("MC", msg.shape[1]), ("MOFF", msg_offset)]
    if not _ROW_KERNELS:
        _ROW_KERNELS["norm"] = mx.fast.metal_kernel(name="inkference_gate_norm_rows", input_names=["x", "msg", "sizes"],
                                                    output_names=["cat"], header=_REDUCE_HELPERS,
                                                    source=_GATE_NORM_ROWS)
        _ROW_KERNELS["apply"] = mx.fast.metal_kernel(
            name="inkference_gate_apply_rows", input_names=["comp", "gain", "forget", "x", "msg", "norm_w", "eps", "sizes"],
            output_names=["out", "scratch"], source=_GATE_APPLY_ROWS)
    if eps not in _EPS:
        _EPS[eps] = mx.array([eps], dtype=mx.float32)
        mx.eval(_EPS[eps])
    cat = _ROW_KERNELS["norm"](inputs=[x, msg, size_input(t)], template=[("H", h), ("C", c), ("THREADS", THREADS), *layout],
                               grid=(THREADS, t, c), threadgroup=(THREADS, 1, 1),
                               output_shapes=[(c, t, 2 * h)], output_dtypes=[mx.bfloat16])[0]
    comp = cat @ down.transpose(0, 2, 1)                                     # [C, T, RANK] bf16
    out, _ = _ROW_KERNELS["apply"](
        inputs=[comp, gain.astype(mx.bfloat16), forget.astype(mx.bfloat16), x, msg, norm_w.astype(mx.float32),
                _EPS[eps], size_input(t)],
        template=[("H", h), ("C", c), ("RANK", rank), *layout],
        grid=(128, (t + 7) // 8, c), threadgroup=(128, 1, 1),
        output_shapes=[(t, c, h), (t, c, h)], output_dtypes=[mx.bfloat16, mx.float32])
    return out

_kernels: dict = {}
_NORM_ROUND: dict = {}


def _norm_round(eps: float):
    """model.go:modelRMS with one weight row per controller: (x * rsqrt(mean(x^2) + eps)) * w, then bf16.
    Same fp32 products as mx.fast.rms_norm(x, w); compiled into one launch."""
    if eps not in _NORM_ROUND:
        _NORM_ROUND[eps] = mx.compile(lambda x, w: (mx.fast.rms_norm(x, None, eps) * w).astype(mx.bfloat16))
    return _NORM_ROUND[eps]


def _kernel(name, inputs, outputs, source):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name=f"inkference_{name}", input_names=inputs, output_names=outputs,
                                              header=_REDUCE_HELPERS, source=source)
    return _kernels[name]


def mix_norm(sources: list[mx.array], query: mx.array, norm_w: mx.array | None, eps: float,
             out_mixed: bool) -> tuple[mx.array | None, mx.array | None]:
    """sources: S arrays [1, T, H] (any float dtype); query fp32 [Q, H]; norm_w [Q, H] or None.
    Returns (mixed fp32 [T, Q, H] if out_mixed, normed bf16 [T, Q, H] if norm_w is given)."""
    s = len(sources)
    _, t, h = sources[0].shape
    q = query.shape[0]
    norm = norm_w is not None
    kernel = _kernel(f"mix_norm_{s}", [f"s{i}" for i in range(s)] + ["query", "norm_w", "eps"],
                     ["mixed", "normed"], _mix_source(s))
    mixed, normed = kernel(inputs=[*sources, query, norm_w if norm else placeholder(), mx.array([eps], dtype=mx.float32)],
                           template=[("S", s), ("Q", q), ("H", h), ("NORM", norm), ("OUT_MIXED", out_mixed)],
                           grid=(MIX_THREADS, t, 1), threadgroup=(MIX_THREADS, 1, 1),
                           output_shapes=[(t, q, h) if out_mixed else (1,), (t, q, h) if norm else (1,)],
                           output_dtypes=[mx.float32, mx.bfloat16])
    return (mixed if out_mixed else None), (normed if norm else None)


def message_gate(x: mx.array, msg: mx.array, down: mx.array, gain: mx.array, forget: mx.array, norm_w: mx.array,
                 eps: float, msg_offset: int = 0) -> mx.array:
    """C controllers (C = down.shape[0]). x fp32 [T, C, H], or [T, 1, H] shared by all of them; msg fp32
    [T, MC, H], of which controllers msg_offset .. msg_offset + C - 1 are used (both read in place, no copies);
    down bf16 [C, RANK, 2H]; gain/forget bf16 [C, H, RANK] (exactly the reference's fp32 values); norm_w fp32
    [C, H]. Returns the gated, RMS-normalized inputs, bf16 [T, C, H]."""
    t, xc, h = x.shape
    c, rank = down.shape[0], down.shape[1]
    mc = msg.shape[1]
    if xc not in (1, c) or msg_offset + c > mc:
        raise ValueError(f"x has {xc} rows per token and msg {mc}, for {c} controllers at offset {msg_offset}")
    if t > GATE_ROWS and enabled("gate_rows") and h % 64 == 0 and rank % 8 == 0:
        return _message_gate_rows(x, msg, down, gain, forget, norm_w, eps, msg_offset)
    layout = [("XC", xc), ("MC", mc), ("MOFF", msg_offset)]
    nsg = THREADS // 32
    gain, forget = gain.astype(mx.bfloat16), forget.astype(mx.bfloat16)     # no-ops for the model's weights
    norm_w = norm_w.astype(mx.float32)
    down_k = _kernel("gate_down", ["x", "msg", "down"], ["compressed"], _GATE_DOWN)
    compressed = down_k(inputs=[x, msg, down], template=[("H", h), ("C", c), ("RANK", rank), ("THREADS", THREADS), *layout],
                        grid=(THREADS, t, c * rank // nsg), threadgroup=(THREADS, 1, 1),
                        output_shapes=[(t, c, rank)], output_dtypes=[mx.float32])[0]
    apply_k = _kernel("gate_apply", ["x", "msg", "compressed", "gain", "forget"], ["out"], _GATE_APPLY)
    tiles = c * h // (nsg * EPS_GATE)
    gated = apply_k(inputs=[x, msg, compressed, gain, forget],
                    template=[("H", h), ("C", c), ("RANK", rank), ("THREADS", THREADS), ("EPS", EPS_GATE), *layout],
                    grid=(THREADS, t, tiles), threadgroup=(THREADS, 1, 1),
                    output_shapes=[(t, c, h)], output_dtypes=[mx.float32])[0]
    return _norm_round(eps)(gated, norm_w)
