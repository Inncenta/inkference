"""Grouped NVFP4 / MXFP8 expert matmul for prefill: y[r] = A[row(r)] . W[e(r)]^T over routes sorted by expert.

Structure ported from MLX's fp_quantized.h (fp_qmm_t_impl, QuantizedBlockLoader), steel/gemm (BlockLoader,
BlockMMA) and utils.h (schedule_row_tile) (Copyright © 2023-2026 Apple Inc., MIT; see NOTICE):
- the grid is (N tiles, row tiles); each row tile lies inside one expert's run of routes;
- activations and dequantized weights are staged as half in threadgroup memory. Both are exact in half: NVFP4
  activation values are E2M1 x E4M3 (at most 6 significant bits), and so are the weights. Weights are staged
  times 2^-14 (MLX's E2M1 bit decode) and the fp32 sums are scaled back by 2^14: powers of two, so exact;
- MXFP8 (layers 20-23) stages bf16 bits instead: E4M3 x E8M0 values can leave half's range, and bf16 holds
  them exactly;
- simdgroup fragments are converted to fp32 and accumulated in fp32 over ascending blocks of 8 along K, as MLX
  does. The products are the same as gather_qmm's, in the same order, so results match it bit for bit.

What differs from MLX's gather_qmm (whose grouped kernel is compiled only with 16 x 32 tiles and 2 simdgroups):
tile sizes, half staging of fp32 activations (half the threadgroup memory traffic), and the gathered rows: the
activation loader reads row tok[r] directly, so no `take` copy of the activations is needed.
"""
from __future__ import annotations

import mlx.core as mx

from . import placeholder

_GEMM_SOURCE = """
// FMT 0: NVFP4 (E2M1 nibbles, E4M3 scale per 16), staged as half. FMT 1: MXFP8 (E4M3 bytes, E8M0 scale per 32),
// staged as bf16 bits (E4M3 x 2^k can leave half's range; bf16 holds it exactly).
typedef metal::conditional_t<FMT == 0, half, ushort> ST;
constexpr int NSG = WM * WN;
constexpr int NT = NSG * 32;
constexpr int LDA = BK + 8;                      // staged elements; padding against bank conflicts (MLX: 16 bytes)
constexpr int LDW = BK + 8;
constexpr int TM = BM / (8 * WM);
constexpr int TN = BN / (8 * WN);
constexpr int A_PER = BM * BK / NT;              // activations staged per thread and K block
constexpr int A_TC = BK / A_PER;
constexpr int W_PER = BN * BK / NT;              // weights staged per thread and K block (multiple of 8)
constexpr int W_TC = BK / W_PER;
constexpr int ROW_BYTES = FMT == 0 ? K / 2 : K;
constexpr int GROUP = FMT == 0 ? 16 : 32;
threadgroup ST As[BM * LDA];
threadgroup ST Ws[BN * LDW];
const ushort lane = thread_index_in_simdgroup;
const ushort sg = simdgroup_index_in_threadgroup;
const ushort tid = thread_index_in_threadgroup;
const int R = sizes[0];
const int tile = int(threadgroup_position_in_grid.y);

// This tile's expert and rows (MLX utils.h:schedule_row_tile): each expert's run is cut into tiles of BM rows.
int expert = -1, row0 = 0, rows = 0, tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    const int g = e + lane;
    int start = R, end = R;
    if (g < E) { start = offsets[g]; end = offsets[g + 1]; }
    const int n = (end - start + BM - 1) / BM;
    const int through = tiles_before + simd_prefix_inclusive_sum(n);
    const ushort owner = ushort(simd_sum(int(through <= tile)));
    if (owner < 32) {
        expert = e + owner;
        row0 = simd_shuffle(start, owner) + (tile - simd_shuffle(through - n, owner)) * BM;
        rows = min(BM, simd_shuffle(end, owner) - row0);
        break;
    }
    tiles_before = simd_shuffle(through, 31);
}
if (expert < 0) return;
const int n0 = int(threadgroup_position_in_grid.x) * BN;

const int ar = tid / A_TC, ac = (tid % A_TC) * A_PER;
const bool a_ok = ar < rows;
const device AT* a_src = a + size_t(a_ok ? (INDIRECT ? int(tok[row0 + ar]) : row0 + ar) : 0) * K + ac;
const int wr = tid / W_TC, wc = (tid % W_TC) * W_PER;
const device uchar* w_row = (const device uchar*)w + (size_t(expert) * N + n0 + wr) * ROW_BYTES;
const device uchar* s_row = scales + (size_t(expert) * N + n0 + wr) * (K / GROUP);

const int sm = sg / WN, sn = sg % WN;
const short fm = ((lane / 4) & 4) + (lane / 2) % 4;         // fragment row of this lane's two elements
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;     // fragment column of the first one
simdgroup_float8x8 acc[TM][TN];
#pragma clang loop unroll(full)
for (int i = 0; i < TM; ++i)
    #pragma clang loop unroll(full)
    for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ST* adst = As + ar * LDA + ac;
    #pragma clang loop unroll(full)
    for (int i = 0; i < A_PER; i += 4) {
        vec<ST, 4> v = vec<ST, 4>(0);
        if (a_ok) {
            if constexpr (FMT == 0) {
                v = half4(*(const device vec<AT, 4>*)(a_src + k0 + i));
            } else {                             // MXFP8 values (E4M3 x 2^k) are exact in bf16: keep the top bits
                v = ushort4(as_type<uint4>(float4(*(const device vec<AT, 4>*)(a_src + k0 + i))) >> 16);
            }
        }
        *(threadgroup vec<ST, 4>*)(adst + i) = v;
    }
    threadgroup ST* wdst = Ws + wr * LDW + wc;
    #pragma clang loop unroll(full)
    for (int i = 0; i < W_PER; i += 8) {
        const int k = k0 + wc + i;
        if constexpr (FMT == 0) {
            const uint q = *(const device uint*)(w_row + k / 2);
            const half scale = as_type<half>(ushort(ushort(s_row[k / 16] & 0x7F) << 7)) * 256.0h;  // E4M3, exact
            half4 lo, hi;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                // E2M1 bits placed in a half give value * 2^-14 (MLX fp4.h); times the scale this stays exact
                // (a multiple of 2^-24 with <= 6 significant bits). The sums get the 2^14 back at the end.
                const uint b0 = q >> (4 * j), b1 = q >> (4 * j + 16);
                lo[j] = as_type<half>(ushort(((b0 & 8u) << 12) | ((b0 & 7u) << 9))) * scale;
                hi[j] = as_type<half>(ushort(((b1 & 8u) << 12) | ((b1 & 7u) << 9))) * scale;
            }
            *(threadgroup half4*)(wdst + i) = lo;
            *(threadgroup half4*)(wdst + i + 4) = hi;
        } else {
            const uint2 q = *(const device uint2*)(w_row + k);
            const uint sb = s_row[k / 32];
            // E8M0 scale 2^(sb - 127) (sb = 0: 2^-127), times 2^8 for the E4M3 half decode below
            const float scale = (sb ? as_type<float>(sb << 23) : as_type<float>(0x00400000u)) * 256.0f;
            ushort4 lo, hi;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint b0 = (q.x >> (8 * j)) & 255u, b1 = (q.y >> (8 * j)) & 255u;
                const float v0 = float(as_type<half>(ushort(((b0 & 128u) << 8) | ((b0 & 127u) << 7)))) * scale;
                const float v1 = float(as_type<half>(ushort(((b1 & 128u) << 8) | ((b1 & 127u) << 7)))) * scale;
                lo[j] = ushort(as_type<uint>(v0) >> 16);          // exact: E4M3 has 4 significant bits
                hi[j] = ushort(as_type<uint>(v1) >> 16);
            }
            *(threadgroup ushort4*)(wdst + i) = lo;
            *(threadgroup ushort4*)(wdst + i + 4) = hi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 af[TM], bf[TN];
        #pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
            const threadgroup ST* p = As + ((sm * TM + i) * 8 + fm) * LDA + kk + fn;
            af[i].thread_elements()[0] = FMT == 0 ? float(p[0]) : as_type<float>(uint(p[0]) << 16);
            af[i].thread_elements()[1] = FMT == 0 ? float(p[1]) : as_type<float>(uint(p[1]) << 16);
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            const threadgroup ST* p = Ws + ((sn * TN + j) * 8 + fn) * LDW + kk + fm;
            bf[j].thread_elements()[0] = FMT == 0 ? float(p[0]) : as_type<float>(uint(p[0]) << 16);
            bf[j].thread_elements()[1] = FMT == 0 ? float(p[LDW]) : as_type<float>(uint(p[LDW]) << 16);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
            #pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
}
const float back = FMT == 0 ? 16384.0f : 1.0f;            // NVFP4 weights were staged times 2^-14
#pragma clang loop unroll(full)
for (int i = 0; i < TM; ++i) {
    const int r = (sm * TM + i) * 8 + fm;
    if (r >= rows) continue;
    device float* out = y + size_t(row0 + r) * N + n0;
    #pragma clang loop unroll(full)
    for (int j = 0; j < TN; ++j) {
        const int c = (sn * TN + j) * 8 + fn;
        *(device float2*)(out + c) = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]) * back;
    }
}
"""

_OFFSETS_SOURCE = """
// offsets[e] = first route whose expert is >= e (route ids sorted ascending); offsets[E] = R.
uint e = thread_position_in_grid.x;
if (e > E) return;
const int R = sizes[0];
int lo = 0, hi = R;
while (lo < hi) { int mid = (lo + hi) / 2; if (int(ids[mid]) < int(e)) lo = mid + 1; else hi = mid; }
offsets[e] = lo;
"""

_kernels: dict = {}


def _kernel(name: str, inputs: list[str], outputs: list[str], source: str):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name=f"inkference_{name}", input_names=inputs, output_names=outputs,
                                              source=source)
    return _kernels[name]


def expert_offsets(route_ids: mx.array, experts: int) -> mx.array:
    """route_ids: expert of each route, sorted ascending (int/uint32 [R]) -> int32 [experts + 1] run starts."""
    kernel = _kernel("expert_offsets", ["ids", "sizes"], ["offsets"], _OFFSETS_SOURCE)
    sizes = mx.array([route_ids.size], dtype=mx.int32)
    return kernel(inputs=[route_ids, sizes], template=[("E", experts)],
                  grid=((experts + 1 + 127) // 128 * 128, 1, 1), threadgroup=(128, 1, 1),
                  output_shapes=[(experts + 1,)], output_dtypes=[mx.int32])[0]


TILES = {"bm": 32, "bn": 128, "bk": 32, "wm": 1, "wn": 4}
SMALL_TILES = {"bm": 16, "bn": 64, "bk": 64, "wm": 1, "wn": 4}


def grouped_tiles(routes: int, experts: int) -> dict:
    """Tile shape by routes per expert. Measured on real routing (layer 8, gate/up + down vs gather_qmm): 32 x 128
    tiles 1.19x at 2,048 tokens (128 routes per expert); 16 x 64 tiles with K blocks of 64 1.13x at 512 tokens
    (32 per expert), where taller tiles pad each expert's last tile with more empty rows."""
    return TILES if routes >= 96 * experts else SMALL_TILES


def grouped_qmm(a: mx.array, tok: mx.array | None, weight: mx.array, scales: mx.array, offsets: mx.array,
                routes: int, tiles: dict | None = None, mode: str = "nvfp4") -> mx.array:
    """a: activation values [rows, K] (NVFP4: fp32 or fp16; MXFP8: fp32 or bf16; exact in the staging type);
    tok: uint32 [routes] row of a for each route (None: route r reads row r); weight uint32 [E, N, K/8] (nvfp4)
    or [E, N, K/4] (mxfp8) and scales uint8 per 16 / 32 along K, in MLX's layouts; offsets int32 [E + 1] from
    expert_offsets. Returns fp32 [routes, N], equal to gather_qmm's output."""
    t = {**TILES, **(tiles or {})}
    bm, bn, bk, wm, wn = t["bm"], t["bn"], t["bk"], t["wm"], t["wn"]
    experts, n, kw = weight.shape
    k = kw * (8 if mode == "nvfp4" else 4)
    threads = wm * wn * 32
    if n % bn or k % bk or (bn * bk // threads) % 8 or (bm * bk // threads) % 4:
        raise ValueError(f"tiles {t} do not fit N={n}, K={k}")
    a = a.reshape(-1, k)
    kernel = _kernel("grouped_qmm", ["a", "tok", "w", "scales", "offsets", "sizes"], ["y"], _GEMM_SOURCE)
    sizes = mx.array([routes], dtype=mx.int32)
    max_tiles = (routes + bm - 1) // bm + experts
    return kernel(inputs=[a, tok if tok is not None else placeholder(), weight, scales, offsets, sizes],
                  template=[("FMT", 0 if mode == "nvfp4" else 1), ("AT", a.dtype), ("INDIRECT", tok is not None),
                            ("K", k), ("N", n), ("E", experts), ("BM", bm), ("BN", bn), ("BK", bk), ("WM", wm),
                            ("WN", wn)],
                  grid=(n // bn * threads, max_tiles, 1), threadgroup=(threads, 1, 1),
                  output_shapes=[(routes, n)], output_dtypes=[mx.float32])[0]


def grouped_qmm_nvfp4(a, tok, weight, scales, offsets, routes: int, tiles: dict | None = None) -> mx.array:
    return grouped_qmm(a, tok, weight, scales, offsets, routes, tiles, "nvfp4")
