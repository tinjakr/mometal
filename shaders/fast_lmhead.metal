// ============================================================================
// shaders/fast_lmhead.metal — Metal 3.0 Zero-Calibration Two-Stage FastLmHead
//
// Runtime-compiled Metal 3.0 shader library (ZERO embedded metallib bloat).
// Supports:
//   - Stage-0: FP16 GEMV (M=1) + Split-K 32x32 FP16 simdgroup MMA (M=2..256)
//   - Stage-1: Q2_0x3C00 (2.25 bpw Apple9 magic unpack) & Q4_G64 (4.50 bpw)
//   - Top-K:   100% deterministic zero-global-atomic-contention 10-bit FP16 radix
//   - Stage-2: Bit-exact native Q4_G64 (aligned & unaligned) AND Tile288/Tile272
//                * M=1..4:   Per-token gather
//                * M=5..256: 2-bucket hybrid row-inverted (FP32 sparse + 64x64 MMA vhot)
//   - Tail-Z:  Zero-extra-DRAM EmpSigMGF log(Z_tail) via parallel Chan variance
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct QmmParams {
    uint M;
    uint N;
    uint K;
    uint extra;
};

struct TopkParams {
    uint  M;
    uint  V;
    uint  K;
    uint  words;
    uint  vhot_thr;
    uint  n_tg_x;
    float inv_T;
    uint  flags;
};

struct ActiveRow {
    uint  row;
    uint  pad0;
    uint  pad1;
    uint  pad2;
    uint4 mask_lo; // tokens [0..127]
    uint4 mask_hi; // tokens [128..255]
};
static_assert(sizeof(ActiveRow) == 48u, "ActiveRow must be 48 bytes");

struct ArgmaxOut {
    uint  idx;
    float val;
};
static_assert(sizeof(ArgmaxOut) == 8u, "ArgmaxOut must be 8 bytes");

struct TailZMeta {
    float lse_shortlist;
    float lse_tail_est;
    float sigma_emp;
    float p_tail;
};
static_assert(sizeof(TailZMeta) == 16u, "TailZMeta must be 16 bytes");

struct IndirectArgs {
    uint x;
    uint y;
    uint z;
};

// ----------------------------------------------------------------------------
// Helpers: numeric conversions, safe aligned/unaligned loads, Tile288/Tile272
// ----------------------------------------------------------------------------

inline float bf16f(ushort u) {
    return as_type<float>(uint(u) << 16u);
}

inline bool is_fin(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline half clamp_f16(float x) {
    return is_fin(x) ? half(clamp(x, -65504.0f, 65504.0f)) : half(-65504.0h);
}

inline half2 clamp_f16x2(float2 x) {
    return half2(clamp_f16(x.x), clamp_f16(x.y));
}

inline ushort half_to_sort_key(ushort h) {
    return ((h & 0x8000u) != 0u) ? ushort(~h) : ushort(h ^ 0x8000u);
}

inline ushort ld_u16_safe(const device uchar* base, ulong idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (idx << 1u))));
}

inline uint2 ld_u32x2_safe(const device uchar* base, ulong word_idx, bool a16) {
    const device uchar* p = base + (word_idx << 2u);
    if (a16) {
        return *(const device uint2*)p;
    }
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline uint4 ld_u32x4_safe(const device uchar* base, ulong word_idx, bool a16) {
    const device uchar* p = base + (word_idx << 2u);
    if (a16) {
        return *(const device uint4*)p;
    }
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

// Pure-integer bit-exact BF16 (scale, bias) decoder matching TileQ4Cache / tfc_head.metal.
inline ushort2 unpack_psb(ushort p, uint exp_base) {
    const uint pu  = uint(p);
    const uint s_u = (pu & 0x8000u) | ((exp_base + ((pu >> 12u) & 7u)) << 7u) | ((pu >> 5u) & 0x7Fu);
    const uint c5  = pu & 31u;
    const uint q3  = (c5 * 11u) >> 5u;
    const uint bu  = as_type<uint>(float(6u + q3) * as_type<float>(s_u << 16u));
    const uint b_u = (((bu + 0x7FFFu + ((bu >> 16u) & 1u)) >> 16u) ^ 0x8000u) + c5 - q3 * 3u - 1u;
    return ushort2(ushort(s_u), ushort(b_u));
}

// Loads 32 packed Q4 elements (`uint4`) + (scale, bias) for arbitrary (row, g, half_g) from Tile288/Tile272.
inline void load_tile_row_u32x4(const device uchar* tiles, uint row, uint g, uint h, uint G,
                                bool is_t272, uint exp_base,
                                thread uint4& out_w, thread float& out_sc, thread float& out_bi) {
    const uint slab = row >> 5u;
    const uint t    = (row >> 3u) & 3u;
    const uint fm   = row & 7u;
    const ulong tile_idx = (ulong(slab) * G + g) * 4ul + t;
    const device uchar* tp = tiles + tile_idx * (is_t272 ? 272ul : 288ul);
    const uint lane0 = ((fm & 4u) << 2u) | ((fm & 3u) << 1u) | (h << 3u);
    out_w = *(const device uint4*)(tp + ulong(lane0) * 8ul);
    if (is_t272) {
        const ushort psb = ((const device ushort*)(tp + 256ul))[fm];
        const ushort2 sb = unpack_psb(psb, exp_base);
        out_sc = bf16f(sb.x);
        out_bi = bf16f(sb.y);
    } else {
        const ushort2 sb = ((const device ushort2*)(tp + 256ul))[fm];
        out_sc = bf16f(sb.x);
        out_bi = bf16f(sb.y);
    }
}

// Loads 16 packed Q4 elements (`uint2`) + optional (scale, bias) for (row, g, k_half, bh) from Tile288/Tile272.
inline uint2 load_tile_row_u32x2(const device uchar* tiles, uint row, uint g, uint k_half, uint bh, uint G,
                                 bool is_t272, uint exp_base,
                                 thread float& out_sc, thread float& out_bi, bool load_sb) {
    const uint slab = row >> 5u;
    const uint t    = (row >> 3u) & 3u;
    const uint fm   = row & 7u;
    const ulong tile_idx = (ulong(slab) * G + g) * 4ul + t;
    const device uchar* tp = tiles + tile_idx * (is_t272 ? 272ul : 288ul);
    const uint lane = ((fm & 4u) << 2u) | ((fm & 3u) << 1u) | (k_half << 3u) | bh;
    if (load_sb) {
        if (is_t272) {
            const ushort psb = ((const device ushort*)(tp + 256ul))[fm];
            const ushort2 sb = unpack_psb(psb, exp_base);
            out_sc = bf16f(sb.x);
            out_bi = bf16f(sb.y);
        } else {
            const ushort2 sb = ((const device ushort2*)(tp + 256ul))[fm];
            out_sc = bf16f(sb.x);
            out_bi = bf16f(sb.y);
        }
    }
    return *(const device uint2*)(tp + ulong(lane) * 8ul);
}

inline float dot32_q4_f16(uint4 uq, const thread half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        acc0 = fma(float4(h0.x, h1.x, h2.x, h3.x), float4(xv[2u * t]), acc0);
        acc1 = fma(float4(h0.y, h1.y, h2.y, h3.y), float4(xv[2u * t + 1u]), acc1);
    }
    const float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}

inline void tiled_deq16(uint2 uq, float sc, float bi, threadgroup half4* dst) {
    const uint ws[2] = {uq.x, uq.y};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const uint u = ws[i];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        dst[2u * i + 0u] = half4(fma(float4(h0.x, h1.x, h2.x, h3.x), sc, bi));
        dst[2u * i + 1u] = half4(fma(float4(h0.y, h1.y, h2.y, h3.y), sc, bi));
    }
}

inline void tiled_deq16_q2(uint u, half sc, threadgroup half4* dst) {
    const uint M = 0x03000300u, O = 0x3C003C00u;
    const half bias = -1.375h;
    const half2 h0 = (as_type<half2>(( u         & M) | O) + bias) * sc;
    const half2 h1 = (as_type<half2>(((u >> 2u)  & M) | O) + bias) * sc;
    const half2 h2 = (as_type<half2>(((u >> 4u)  & M) | O) + bias) * sc;
    const half2 h3 = (as_type<half2>(((u >> 6u)  & M) | O) + bias) * sc;
    const half2 h4 = (as_type<half2>(((u << 8u)  & M) | O) + bias) * sc;
    const half2 h5 = (as_type<half2>(((u << 6u)  & M) | O) + bias) * sc;
    const half2 h6 = (as_type<half2>(((u << 4u)  & M) | O) + bias) * sc;
    const half2 h7 = (as_type<half2>(((u << 2u)  & M) | O) + bias) * sc;
    dst[0] = half4(h0, h1);
    dst[1] = half4(h2, h3);
    dst[2] = half4(h4, h5);
    dst[3] = half4(h6, h7);
}

// ============================================================================
// 0. OPTIONAL FP32 -> FP16 INPUT CAST
// ============================================================================

kernel void fast_lmh_cast_f32_to_f16(
    const device float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      cnt [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < cnt) {
        dst[gid] = clamp_f16(src[gid]);
    }
}

// ============================================================================
// 1. STAGE-0: C[M, r] = X[M, D] @ V_r^T
// ============================================================================

kernel void fast_lmh_stage0_proj_m1(
    const device half*  Vr [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device half*        C  [[buffer(2)]],
    constant QmmParams& p  [[buffer(3)]], // N=r, K=D
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint j = tgid * 4u + sg;
    if (j >= p.N) return;
    const uint K4 = p.K >> 2u;
    const device half4* vr = (const device half4*)(Vr + ulong(j) * p.K);
    const device half4* xr = (const device half4*)X;
    float acc = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        acc += dot(float4(vr[k]), float4(xr[k]));
    }
    const float s = simd_sum(acc);
    if (lane == 0u) C[j] = clamp_f16(s);
}

// Split-K 32x32 FP16 simdgroup_half8x8 MMA for Stage-0 (M=2..256, saturates all GPU cores).
kernel void fast_lmh_stage0_proj_mma_splitk(
    const device half*  Vr     [[buffer(0)]], // [r, D]
    const device half*  X      [[buffer(1)]], // [M, D]
    device float*       C_part [[buffer(2)]], // [K_SPLIT, M, r]
    constant QmmParams& p      [[buffer(3)]], // M, N=r, K=D, extra=K_SPLIT
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 32u, ks = tgid.z;
    if (m0 >= p.M || n0 >= p.N || ks >= p.extra) return;

    const uint k_per = (((p.K + p.extra - 1u) / p.extra) + 31u) & ~31u;
    const uint k_beg = ks * k_per;
    const uint k_end = min(p.K, k_beg + k_per);

    threadgroup half sA[32][32];
    threadgroup half sB[32][32];
    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 2u; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m = (sg >> 1u) * 16u, sg_n = (sg & 1u) * 16u;
    const uint lr = tid >> 2u, lc = (tid & 3u) * 8u;
    const uint gm = m0 + lr, gn = n0 + lr;
    const bool mok = gm < p.M, nok = gn < p.N;

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        threadgroup half4* sa = (threadgroup half4*)(&sA[lr][lc]);
        threadgroup half4* sb = (threadgroup half4*)(&sB[lr][lc]);
        if (mok) {
            const device half4* xp = (const device half4*)(X + ulong(gm) * p.K + k0 + lc);
            sa[0] = xp[0]; sa[1] = xp[1];
        } else {
            sa[0] = 0; sa[1] = 0;
        }
        if (nok) {
            const device half4* vp = (const device half4*)(Vr + ulong(gn) * p.K + k0 + lc);
            sb[0] = vp[0]; sb[1] = vp[1];
        } else {
            sb[0] = 0; sb[1] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 32);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 32);
            simdgroup_load(b0, &sB[sg_n + 0u][kk], 32, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[sg_n + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const ulong slice_off = ulong(ks) * ulong(p.M) * p.N;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 2u; ++im) {
        const uint om = m0 + sg_m + 8u * im + fm;
        if (om < p.M) {
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; ++in_) {
                const uint on = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (on + 1u < p.N) {
                    *(device float2*)(C_part + slice_off + ulong(om) * p.N + on) = vv;
                } else if (on < p.N) {
                    C_part[slice_off + ulong(om) * p.N + on] = vv.x;
                }
            }
        }
    }
}

kernel void fast_lmh_stage0_splitk_reduce(
    const device float* C_part [[buffer(0)]],
    device half*        C_out  [[buffer(1)]],
    constant QmmParams& p      [[buffer(2)]], // M, N=r, extra=K_SPLIT
    uint gid [[thread_position_in_grid]]
) {
    const uint total = p.M * p.N;
    if (gid >= total) return;
    float s = 0.0f;
    for (uint ks = 0u; ks < p.extra; ++ks) {
        s += C_part[ulong(ks) * total + gid];
    }
    C_out[gid] = clamp_f16(s);
}

// ============================================================================
// 2. STAGE-1 Q4_G64 & Q2_0x3C00 KERNELS (M=1, M=2..8, M=9..32, M>32)
// ============================================================================

kernel void fast_lmh_s1_q4_m1(
    const device uint4*  W [[buffer(0)]],
    const device ushort* S [[buffer(1)]],
    const device ushort* B [[buffer(2)]],
    const device half*   C [[buffer(3)]],
    device half*         Z [[buffer(4)]],
    constant QmmParams&  p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, KU4 = p.K >> 5u, KG = p.K >> 6u;
    if (KU4 == 8u) {
        // Fast path r=256: 4 rows/SG, 16 rows/TG
        const uint sub = lane >> 3u, sl = lane & 7u, row = tgid * 16u + sg * 4u + sub;
        if (row >= N) return;
        const uint g = sl >> 1u;
        const device half4* xp = (const device half4*)(C + (sl << 5u));
        half4 xv[8]; float xs = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j]; xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        float acc = fma(bf16f(S[ulong(row) * 4ul + g]), dot32_q4_f16(W[ulong(row) * 8ul + sl], xv),
                        bf16f(B[ulong(row) * 4ul + g]) * xs);
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 4);
        if (sl == 0u) Z[row] = clamp_f16(acc);
    } else if (KU4 == 16u) {
        // Fast path r=512: 2 rows/SG, 8 rows/TG
        const uint sub = lane >> 4u, sl = lane & 15u, row = tgid * 8u + sg * 2u + sub;
        if (row >= N) return;
        const uint g = sl >> 1u;
        const device half4* xp = (const device half4*)(C + (sl << 5u));
        half4 xv[8]; float xs = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j]; xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        float acc = fma(bf16f(S[ulong(row) * 8ul + g]), dot32_q4_f16(W[ulong(row) * 16ul + sl], xv),
                        bf16f(B[ulong(row) * 8ul + g]) * xs);
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 8);
        if (sl == 0u) Z[row] = clamp_f16(acc);
    } else {
        // General multiple-of-64 rank path (r=64, 128, 1024, ...): 1 row/SG, 4 rows/TG
        const uint row = tgid * 4u + sg;
        if (row >= N) return;
        const device uint4*  wr = W + ulong(row) * KU4;
        const device ushort* sr = S + ulong(row) * KG;
        const device ushort* br = B + ulong(row) * KG;
        float acc = 0.0f;
        for (uint u = lane; u < KU4; u += 32u) {
            const uint g = u >> 1u;
            const device half4* xp = (const device half4*)(C + (u << 5u));
            half4 xv[8]; float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j]; xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            acc = fma(bf16f(sr[g]), dot32_q4_f16(wr[u], xv), fma(bf16f(br[g]), xs, acc));
        }
        const float v = simd_sum(acc);
        if (lane == 0u) Z[row] = clamp_f16(v);
    }
}

kernel void fast_lmh_s1_q4_mma_m8(
    const device uint*   W [[buffer(0)]],
    const device ushort* S [[buffer(1)]],
    const device ushort* B [[buffer(2)]],
    const device half*   C [[buffer(3)]],
    device half*         Z [[buffer(4)]],
    constant QmmParams&  p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 3u, G = K >> 6u;
    threadgroup float red[4][4][65];
    const uint n0 = tgid * 32u;
    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = C + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = C + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    for (uint g = sg; g < G; g += 4u) {
        uint2 wq0[4]; float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = *(const device uint2*)(W + ulong(n) * KW + 8u * g + 2u * b);
            sc0[t] = bf16f(S[ulong(n) * G + g]);
            bi0[t] = bf16f(B[ulong(n) * G + g]);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint2 wq = wq0[t];
            simdgroup_float8x8 Cmat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x;
                    A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(Cmat, A, Bm[4u * i + tt], Cmat);
                }
            }
            acc0[t][0] = fma(sc0[t], Cmat.thread_elements()[0], fma(bi0[t], s0, acc0[t][0]));
            acc0[t][1] = fma(sc0[t], Cmat.thread_elements()[1], fma(bi0[t], s1, acc0[t][1]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint m = sg + 4u * pass;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            const float acc = red[0][t][r * 8u + m] + red[1][t][r * 8u + m]
                            + red[2][t][r * 8u + m] + red[3][t][r * 8u + m];
            if (gn < N) Z[ulong(m) * N + gn] = clamp_f16(acc);
        }
    }
}

kernel void fast_lmh_s1_q4_m16_dual(
    const device uint*   W [[buffer(0)]],
    const device ushort* S [[buffer(1)]],
    const device ushort* B [[buffer(2)]],
    const device half*   C [[buffer(3)]],
    device half*         Z [[buffer(4)]],
    constant QmmParams&  p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 3u, G = K >> 6u;
    const uint m0 = tgid.y * 16u;
    if (m0 >= p.M) return;
    threadgroup float red[8][4][128];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    bool mok[2][2];
    const device half* xr[2][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        const uint gm0 = m0 + 8u * c + fn, gm1 = gm0 + 1u;
        mok[c][0] = gm0 < p.M; mok[c][1] = gm1 < p.M;
        xr[c][0] = C + ulong(mok[c][0] ? gm0 : 0u) * K;
        xr[c][1] = C + ulong(mok[c][1] ? gm1 : 0u) * K;
    }
    float acc0[4][2][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) { acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f; }
    }

    for (uint g = sg; g < G; g += 8u) {
        uint2 wq0[4]; float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = *(const device uint2*)(W + ulong(n) * KW + 8u * g + 2u * b);
            sc0[t] = bf16f(S[ulong(n) * G + g]);
            bi0[t] = bf16f(B[ulong(n) * G + g]);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[2][8];
        float xs[2][2];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            const half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            const half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            const half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            const half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);
            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
            xs[c][0] = s0; xs[c][1] = s1;
            Bm[c][0].thread_elements()[0] = a0.x; Bm[c][0].thread_elements()[1] = c0.x;
            Bm[c][1].thread_elements()[0] = a0.y; Bm[c][1].thread_elements()[1] = c0.y;
            Bm[c][2].thread_elements()[0] = a0.z; Bm[c][2].thread_elements()[1] = c0.z;
            Bm[c][3].thread_elements()[0] = a0.w; Bm[c][3].thread_elements()[1] = c0.w;
            Bm[c][4].thread_elements()[0] = a1.x; Bm[c][4].thread_elements()[1] = c1.x;
            Bm[c][5].thread_elements()[0] = a1.y; Bm[c][5].thread_elements()[1] = c1.y;
            Bm[c][6].thread_elements()[0] = a1.z; Bm[c][6].thread_elements()[1] = c1.z;
            Bm[c][7].thread_elements()[0] = a1.w; Bm[c][7].thread_elements()[1] = c1.w;
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint2 wq = wq0[t];
            simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x;
                    A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C0, A, Bm[0][4u * i + tt], C0);
                    simdgroup_multiply_accumulate(C1, A, Bm[1][4u * i + tt], C1);
                }
            }
            acc0[t][0][0] = fma(sc0[t], C0.thread_elements()[0], fma(bi0[t], xs[0][0], acc0[t][0][0]));
            acc0[t][0][1] = fma(sc0[t], C0.thread_elements()[1], fma(bi0[t], xs[0][1], acc0[t][0][1]));
            acc0[t][1][0] = fma(sc0[t], C1.thread_elements()[0], fma(bi0[t], xs[1][0], acc0[t][1][0]));
            acc0[t][1][1] = fma(sc0[t], C1.thread_elements()[1], fma(bi0[t], xs[1][1], acc0[t][1][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            red[sg][t][c * 64u + fm * 8u + fn]      = acc0[t][c][0];
            red[sg][t][c * 64u + fm * 8u + fn + 1u] = acc0[t][c][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        const uint gm = m0 + 8u * c + sg;
        if (gm < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float acc = 0.0f;
            const uint ridx = c * 64u + r * 8u + sg;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t][ridx];
            if (gn < N) Z[ulong(gm) * N + gn] = clamp_f16(acc);
        }
    }
}

kernel void fast_lmh_s1_q4_tiled_64x64(
    const device uint*   W [[buffer(0)]],
    const device ushort* S [[buffer(1)]],
    const device ushort* B [[buffer(2)]],
    const device half*   C [[buffer(3)]],
    device half*         Z [[buffer(4)]],
    constant QmmParams&  p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 3u, KG = K >> 6u;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip;
    const uint first_m = strip_id * GROUP_M;
    const uint cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip;
    const uint n_tile = rem / cur_gm;
    const uint m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 64u;
    if (m0 >= p.M) return;

    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar, gn_ld = n0 + br;
    const bool gm_ok = gm_ld < p.M, gn_ok = gn_ld < N;
    const ulong w_row = ulong(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = ulong(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = C + ulong(gm_ok ? gm_ld : 0u) * K;

    float sc_f = 0.0f, bi_f = 0.0f;
    {
        threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa[0] = xp[0]; sa[1] = xp[1]; sa[2] = xp[2]; sa[3] = xp[3];
        } else {
            sa[0] = 0; sa[1] = 0; sa[2] = 0; sa[3] = 0;
        }
        if (gn_ok) {
            sc_f = bf16f(S[s_row]); bi_f = bf16f(B[s_row]);
            tiled_deq16(*(const device uint2*)(W + w_row + bh * 2u), sc_f, bi_f, sb);
        } else {
            sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        half4 px0 = 0, px1 = 0, px2 = 0, px3 = 0;
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + ac);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint2 puq = gn_ok ? *(const device uint2*)(W + w_row + (k0 >> 3u) + 4u + bh * 2u) : uint2(0u);
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        {
            threadgroup half4* sa = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[1][br][bc]);
            sa[0] = px0; sa[1] = px1; sa[2] = px2; sa[3] = px3;
            if (gn_ok) tiled_deq16(puq, sc_f, bi_f, sb); else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0;
        uint2 nuq = uint2(0u);
        ushort ns_r = 0u, nb_r = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                ns_r = S[s_row + (k_nxt >> 6u)];
                nb_r = B[s_row + (k_nxt >> 6u)];
                nuq  = *(const device uint2*)(W + w_row + (k_nxt >> 3u) + bh * 2u);
            }
        }
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
            sa[0] = nx0; sa[1] = nx1; sa[2] = nx2; sa[3] = nx3;
            if (gn_ok) { sc_f = bf16f(ns_r); bi_f = bf16f(nb_r); tiled_deq16(nuq, sc_f, bi_f, sb); }
            else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Z + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < N) {
                    const half2 hv = clamp_f16x2(vv);
                    if (((ulong(gm) * N + gn0) & 1ul) == 0ul) {
                        *(device half2*)(yr + gn0) = hv;
                    } else {
                        yr[gn0]      = hv.x;
                        yr[gn0 + 1u] = hv.y;
                    }
                } else if (gn0 < N) {
                    yr[gn0] = clamp_f16(vv.x);
                }
            }
        }
    }
}

// Q2_0x3C00 M=1 GEMV (fast paths r=512, 1024 + general path for any multiple-of-64 rank)
kernel void fast_lmh_s1_q2_m1(
    const device uint4* W [[buffer(0)]],
    const device half*  S [[buffer(1)]],
    const device half*  C [[buffer(2)]],
    device half*        Z [[buffer(3)]],
    constant QmmParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, KG = p.K >> 6u;
    constexpr uint M = 0x03000300u, O = 0x3C003C00u;
    constexpr half bias = -1.375h;

    if (KG == 8u || KG == 16u) {
        const bool is512 = (KG == 8u);
        const uint sub = is512 ? (lane >> 3u) : (lane >> 4u);
        const uint sl  = is512 ? (lane & 7u)  : (lane & 15u);
        const uint row = is512 ? (tgid * 16u + sg * 4u + sub) : (tgid * 8u + sg * 2u + sub);
        if (row >= N) return;
        const uint4 q = W[ulong(row) * KG + sl];
        const half sc = S[ulong(row) * KG + sl];
        const device half4* xp = (const device half4*)(C + (sl << 6u));
        half2 s0 = 0.0h, s1 = 0.0h, s2 = 0.0h, s3 = 0.0h;
        const uint ws[4] = {q.x, q.y, q.z, q.w};
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint u = ws[i];
            const device half4* xi = xp + i * 4u;
            const half4 x0 = xi[0], x1 = xi[1], x2 = xi[2], x3 = xi[3];
            s0 = fma(as_type<half2>(( u         & M) | O) + bias, x0.xy, s0);
            s1 = fma(as_type<half2>(((u >> 2u)  & M) | O) + bias, x0.zw, s1);
            s2 = fma(as_type<half2>(((u >> 4u)  & M) | O) + bias, x1.xy, s2);
            s3 = fma(as_type<half2>(((u >> 6u)  & M) | O) + bias, x1.zw, s3);
            s0 = fma(as_type<half2>(((u << 8u)  & M) | O) + bias, x2.xy, s0);
            s1 = fma(as_type<half2>(((u << 6u)  & M) | O) + bias, x2.zw, s1);
            s2 = fma(as_type<half2>(((u << 4u)  & M) | O) + bias, x3.xy, s2);
            s3 = fma(as_type<half2>(((u << 2u)  & M) | O) + bias, x3.zw, s3);
        }
        const half2 st = (s0 + s1) + (s2 + s3);
        float acc = (float(st.x) + float(st.y)) * float(sc);
        acc += simd_shuffle_xor(acc, 1);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 4);
        if (!is512) acc += simd_shuffle_xor(acc, 8);
        if (sl == 0u) Z[row] = clamp_f16(acc);
    } else {
        // General multiple-of-64 rank path (r=64, 128, 256, ...): 1 row/SG, 4 rows/TG
        const uint row = tgid * 4u + sg;
        if (row >= N) return;
        float acc = 0.0f;
        for (uint g = lane; g < KG; g += 32u) {
            const uint4 q = W[ulong(row) * KG + g];
            const half sc = S[ulong(row) * KG + g];
            const device half4* xp = (const device half4*)(C + (g << 6u));
            half2 s0 = 0.0h, s1 = 0.0h, s2 = 0.0h, s3 = 0.0h;
            const uint ws[4] = {q.x, q.y, q.z, q.w};
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const uint u = ws[i];
                const device half4* xi = xp + i * 4u;
                const half4 x0 = xi[0], x1 = xi[1], x2 = xi[2], x3 = xi[3];
                s0 = fma(as_type<half2>(( u         & M) | O) + bias, x0.xy, s0);
                s1 = fma(as_type<half2>(((u >> 2u)  & M) | O) + bias, x0.zw, s1);
                s2 = fma(as_type<half2>(((u >> 4u)  & M) | O) + bias, x1.xy, s2);
                s3 = fma(as_type<half2>(((u >> 6u)  & M) | O) + bias, x1.zw, s3);
                s0 = fma(as_type<half2>(((u << 8u)  & M) | O) + bias, x2.xy, s0);
                s1 = fma(as_type<half2>(((u << 6u)  & M) | O) + bias, x2.zw, s1);
                s2 = fma(as_type<half2>(((u << 4u)  & M) | O) + bias, x3.xy, s2);
                s3 = fma(as_type<half2>(((u << 2u)  & M) | O) + bias, x3.zw, s3);
            }
            const half2 st = (s0 + s1) + (s2 + s3);
            acc += (float(st.x) + float(st.y)) * float(sc);
        }
        const float v = simd_sum(acc);
        if (lane == 0u) Z[row] = clamp_f16(v);
    }
}

// Q2_0x3C00 M=2..32 100% Register-MMA (ZERO TG weight/act staging, ZERO K-loop barriers).
kernel void fast_lmh_s1_q2_m16(
    const device uint*  W [[buffer(0)]],
    const device half*  S [[buffer(1)]],
    const device half*  C [[buffer(2)]],
    device half*        Z [[buffer(3)]],
    constant QmmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 4u, G = K >> 6u;
    const uint m0 = tgid.y * 16u;
    if (m0 >= p.M) return;
    const bool two_b = (m0 + 8u) < p.M;
    threadgroup float red[8][4][128];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    bool mok[2][2];
    const device half* xr[2][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        const uint gm0 = m0 + 8u * c + fn, gm1 = gm0 + 1u;
        mok[c][0] = gm0 < p.M; mok[c][1] = gm1 < p.M;
        xr[c][0] = C + ulong(mok[c][0] ? gm0 : 0u) * K;
        xr[c][1] = C + ulong(mok[c][1] ? gm1 : 0u) * K;
    }
    float acc0[4][2][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) { acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f; }
    }

    constexpr uint MASK2 = 0x03000300u;
    constexpr uint OR2   = 0x3C003C00u;
    constexpr half2 BIAS2 = half2(-1.375h);

    for (uint g = sg; g < G; g += 8u) {
        uint wq0[4]; float sc0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = W[ulong(n) * KW + 4u * g + b];
            sc0[t] = float(S[ulong(n) * G + g]);
        }
        const uint kx = 64u * g + 16u * sb;
        simdgroup_half8x8 Bm[2][8];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            if (c == 0u || two_b) {
                const device half4* p0 = (const device half4*)(xr[c][0] + kx);
                const device half4* p1 = (const device half4*)(xr[c][1] + kx);
                const half4 a0 = mok[c][0] ? p0[0] : half4(0.0h), a1 = mok[c][0] ? p0[1] : half4(0.0h);
                const half4 a2 = mok[c][0] ? p0[2] : half4(0.0h), a3 = mok[c][0] ? p0[3] : half4(0.0h);
                const half4 c0 = mok[c][1] ? p1[0] : half4(0.0h), c1 = mok[c][1] ? p1[1] : half4(0.0h);
                const half4 c2 = mok[c][1] ? p1[2] : half4(0.0h), c3 = mok[c][1] ? p1[3] : half4(0.0h);
                if (se == 0u) {
                    Bm[c][0].thread_elements()[0] = a0.x; Bm[c][0].thread_elements()[1] = c0.x;
                    Bm[c][1].thread_elements()[0] = a0.z; Bm[c][1].thread_elements()[1] = c0.z;
                    Bm[c][2].thread_elements()[0] = a1.x; Bm[c][2].thread_elements()[1] = c1.x;
                    Bm[c][3].thread_elements()[0] = a1.z; Bm[c][3].thread_elements()[1] = c1.z;
                    Bm[c][4].thread_elements()[0] = a2.x; Bm[c][4].thread_elements()[1] = c2.x;
                    Bm[c][5].thread_elements()[0] = a2.z; Bm[c][5].thread_elements()[1] = c2.z;
                    Bm[c][6].thread_elements()[0] = a3.x; Bm[c][6].thread_elements()[1] = c3.x;
                    Bm[c][7].thread_elements()[0] = a3.z; Bm[c][7].thread_elements()[1] = c3.z;
                } else {
                    Bm[c][0].thread_elements()[0] = a0.y; Bm[c][0].thread_elements()[1] = c0.y;
                    Bm[c][1].thread_elements()[0] = a0.w; Bm[c][1].thread_elements()[1] = c0.w;
                    Bm[c][2].thread_elements()[0] = a1.y; Bm[c][2].thread_elements()[1] = c1.y;
                    Bm[c][3].thread_elements()[0] = a1.w; Bm[c][3].thread_elements()[1] = c1.w;
                    Bm[c][4].thread_elements()[0] = a2.y; Bm[c][4].thread_elements()[1] = c2.y;
                    Bm[c][5].thread_elements()[0] = a2.w; Bm[c][5].thread_elements()[1] = c2.w;
                    Bm[c][6].thread_elements()[0] = a3.y; Bm[c][6].thread_elements()[1] = c3.y;
                    Bm[c][7].thread_elements()[0] = a3.w; Bm[c][7].thread_elements()[1] = c3.w;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint u = wq0[t];
            const half2 hv[8] = {
                as_type<half2>(( u         & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u >> 2u)  & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u >> 4u)  & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u >> 6u)  & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u << 8u)  & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u << 6u)  & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u << 4u)  & MASK2) | OR2) + BIAS2,
                as_type<half2>(((u << 2u)  & MASK2) | OR2) + BIAS2
            };
            simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint tt = 0u; tt < 8u; ++tt) {
                simdgroup_half8x8 A;
                A.thread_elements()[0] = hv[tt].x;
                A.thread_elements()[1] = hv[tt].y;
                simdgroup_multiply_accumulate(C0, A, Bm[0][tt], C0);
                if (two_b) simdgroup_multiply_accumulate(C1, A, Bm[1][tt], C1);
            }
            acc0[t][0][0] = fma(sc0[t], C0.thread_elements()[0], acc0[t][0][0]);
            acc0[t][0][1] = fma(sc0[t], C0.thread_elements()[1], acc0[t][0][1]);
            if (two_b) {
                acc0[t][1][0] = fma(sc0[t], C1.thread_elements()[0], acc0[t][1][0]);
                acc0[t][1][1] = fma(sc0[t], C1.thread_elements()[1], acc0[t][1][1]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][0][1];
        if (two_b) {
            red[sg][t][64u + fm * 8u + fn]      = acc0[t][1][0];
            red[sg][t][64u + fm * 8u + fn + 1u] = acc0[t][1][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        if (c == 0u || two_b) {
            const uint gm = m0 + 8u * c + sg;
            if (gm < p.M) {
                const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
                float acc = 0.0f;
                const uint ridx = c * 64u + r * 8u + sg;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) acc += red[k][t][ridx];
                if (gn < N) Z[ulong(gm) * N + gn] = clamp_f16(acc);
            }
        }
    }
}

// Q2_0x3C00 M > 32: Double-Buffered 64x64 FP16 MMA
kernel void fast_lmh_s1_q2_tiled_64x64(
    const device uint*  W [[buffer(0)]],
    const device half*  S [[buffer(1)]],
    const device half*  C [[buffer(2)]],
    device half*        Z [[buffer(3)]],
    constant QmmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 4u, KG = K >> 6u;
    const uint m0 = tgid.y * 64u, n0 = tgid.x * 64u;
    if (m0 >= p.M) return;

    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar, gn_ld = n0 + br;
    const bool gm_ok = gm_ld < p.M, gn_ok = gn_ld < N;
    const ulong w_row = ulong(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = ulong(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = C + ulong(gm_ok ? gm_ld : 0u) * K;

    half sc_h = 0.0h;
    {
        threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa[0] = xp[0]; sa[1] = xp[1]; sa[2] = xp[2]; sa[3] = xp[3];
        } else {
            sa[0] = 0; sa[1] = 0; sa[2] = 0; sa[3] = 0;
        }
        if (gn_ok) {
            sc_h = S[s_row];
            tiled_deq16_q2(W[w_row + bh], sc_h, sb);
        } else {
            sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        half4 px0 = 0, px1 = 0, px2 = 0, px3 = 0;
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + ac);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint pu = gn_ok ? W[w_row + (k0 >> 4u) + 2u + bh] : 0u;
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        {
            threadgroup half4* sa = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[1][br][bc]);
            sa[0] = px0; sa[1] = px1; sa[2] = px2; sa[3] = px3;
            if (gn_ok) tiled_deq16_q2(pu, sc_h, sb); else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0;
        uint nu = 0u;
        half ns_h = 0.0h;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                ns_h = S[s_row + (k_nxt >> 6u)];
                nu   = W[w_row + (k_nxt >> 4u) + bh];
            }
        }
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
            sa[0] = nx0; sa[1] = nx1; sa[2] = nx2; sa[3] = nx3;
            if (gn_ok) { sc_h = ns_h; tiled_deq16_q2(nu, sc_h, sb); }
            else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Z + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < N) {
                    const half2 hv = clamp_f16x2(vv);
                    if (((ulong(gm) * N + gn0) & 1ul) == 0ul) {
                        *(device half2*)(yr + gn0) = hv;
                    } else {
                        yr[gn0]      = hv.x;
                        yr[gn0 + 1u] = hv.y;
                    }
                } else if (gn0 < N) {
                    yr[gn0] = clamp_f16(vv.x);
                }
            }
        }
    }
}

// ============================================================================
// 3. DETERMINISTIC ZERO-CPU-SYNC 10-BIT ORDER-PRESERVING FP16 RADIX TOP-K
// ============================================================================

inline ushort4 load_u16x4_safe(const device ushort* row_ptr, bool aligned4, uint idx4) {
    return aligned4
        ? ((const device ushort4*)row_ptr)[idx4]
        : ushort4(*(const device packed_ushort4*)(row_ptr + (idx4 << 2u)));
}

kernel void fast_lmh_topk_zero_state(
    device uint*         row_mask [[buffer(0)]],
    device uint*         counters [[buffer(1)]],
    constant TopkParams& p        [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.V * p.words) row_mask[gid] = 0u;
    if (gid < 2u + p.M)      counters[gid] = 0u;
}

// Zero global atomics: each TG writes its exact local 1024-bin histogram into `tg_hist`.
kernel void fast_lmh_topk_hist10(
    const device ushort* Z_h     [[buffer(0)]],
    device ushort*       tg_hist [[buffer(1)]],
    constant TopkParams& p       [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint lhist[1024];
    for (uint i = tid; i < 1024u; i += 256u) {
        atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = tgid.y;
    const uint V4 = p.V >> 2u;
    const uint chunk = (V4 + n_tg.x - 1u) / n_tg.x;
    const uint s4 = tgid.x * chunk;
    const uint e4 = min(V4, s4 + chunk);
    const ulong row_off = ulong(m) * p.V;
    const device ushort* zrow = Z_h + row_off;
    const bool z_al4 = ((row_off & 3ul) == 0ul);
    for (uint i = s4 + tid; i < e4; i += 256u) {
        const ushort4 v = load_u16x4_safe(zrow, z_al4, i);
        atomic_fetch_add_explicit(&lhist[half_to_sort_key(v.x) >> 6u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&lhist[half_to_sort_key(v.y) >> 6u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&lhist[half_to_sort_key(v.z) >> 6u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&lhist[half_to_sort_key(v.w) >> 6u], 1u, memory_order_relaxed);
    }
    if (tgid.x == 0u && tid < (p.V & 3u)) {
        const ushort v = Z_h[ulong(m) * p.V + (V4 << 2u) + tid];
        atomic_fetch_add_explicit(&lhist[half_to_sort_key(v) >> 6u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* out_h = tg_hist + (ulong(m) * p.n_tg_x + tgid.x) * 1024ul;
    for (uint i = tid; i < 1024u; i += 256u) {
        out_h[i] = ushort(atomic_load_explicit(&lhist[i], memory_order_relaxed));
    }
}

// Merges `tg_hist` -> `g_hist`, finds exact (cut_b, quota, mid_b, h_cut) AND exact per-TG
// deterministic offsets + tie-break quotas (`tg_plan`) in 1 TG per token.
kernel void fast_lmh_topk_find_cut(
    const device ushort* tg_hist  [[buffer(0)]],
    device uint*         g_hist   [[buffer(1)]],
    device uint*         cut_meta [[buffer(2)]],
    device uint2*        tg_plan  [[buffer(3)]],
    constant TopkParams& p        [[buffer(4)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (m >= p.M) return;

    threadgroup uint s_hist[1024];
    threadgroup uint s_gt[32];
    threadgroup uint s_eq[32];
    threadgroup uint s_meta[2];

    const device ushort* mh = tg_hist + ulong(m) * p.n_tg_x * 1024ul;
    device uint* gh = g_hist + ulong(m) * 1024ul;

    for (uint b = tid; b < 1024u; b += 256u) {
        uint sum = 0u;
        for (uint t = 0u; t < p.n_tg_x; ++t) {
            sum += uint(mh[ulong(t) * 1024ul + b]);
        }
        s_hist[b] = sum;
        gh[b] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint half_k = (p.K + 1u) >> 1u;
        uint above = 0u;
        uint cut_b = 0u;
        uint mid_b = 0u;
        bool found_mid = false;
        for (int b = 1023; b >= 0; --b) {
            const uint c = s_hist[uint(b)];
            if (!found_mid && above + c >= half_k) {
                mid_b = uint(b);
                found_mid = true;
            }
            if (above + c >= p.K) {
                cut_b = uint(b);
                break;
            }
            above += c;
        }
        const uint quota = (p.K > above) ? (p.K - above) : 0u;
        s_meta[0] = cut_b;
        s_meta[1] = quota;
        cut_meta[m * 4u + 0u] = cut_b;
        cut_meta[m * 4u + 1u] = quota;
        cut_meta[m * 4u + 2u] = mid_b;
        cut_meta[m * 4u + 3u] = s_hist[cut_b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cut_b = s_meta[0];
    const uint quota = s_meta[1];

    // 8 simdgroups process up to 32 chunks in parallel: count elements with b > cut_b per TG chunk.
    for (uint t = sg; t < p.n_tg_x; t += 8u) {
        const device ushort* th = mh + ulong(t) * 1024ul;
        uint loc_gt = 0u;
        for (uint b = cut_b + 1u + lane; b < 1024u; b += 32u) {
            loc_gt += uint(th[b]);
        }
        loc_gt = simd_sum(loc_gt);
        if (lane == 0u) {
            s_gt[t] = loc_gt;
            s_eq[t] = uint(th[cut_b]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint out_run = 0u;
        uint eq_run  = 0u;
        device uint2* plan = tg_plan + ulong(m) * p.n_tg_x;
        for (uint t = 0u; t < p.n_tg_x; ++t) {
            const uint eq_c = s_eq[t];
            const uint take_eq = (quota > eq_run) ? min(eq_c, quota - eq_run) : 0u;
            // Encode 0xFFFFFFFFu sentinel when taking ALL cut_b elements in this TG (enables zero-barrier mask pass!).
            const uint plan_eq = (eq_c > 0u && take_eq == eq_c) ? 0xFFFFFFFFu : take_eq;
            plan[t] = uint2(out_run, plan_eq);
            eq_run  += eq_c;
            out_run += s_gt[t] + take_eq;
        }
    }
}

inline uint2 tg_prefix_excl_256(uint val, uint lane, uint sg, threadgroup uint* sg_tot) {
    const uint s_excl = simd_prefix_exclusive_sum(val);
    const uint s_sum  = simd_sum(val);
    if (lane == 0u) sg_tot[sg] = s_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u, tg_sum = 0u;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_off += sg_tot[s];
        tg_sum += sg_tot[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return uint2(sg_off + s_excl, tg_sum);
}

// Deterministic, zero-global-atomic per-token compaction for M = 1..4 (strictly ascending vocab IDs!).
kernel void fast_lmh_topk_compact_per_tok(
    const device ushort* Z_h      [[buffer(0)]],
    const device uint*   cut_meta [[buffer(1)]],
    const device uint2*  tg_plan  [[buffer(2)]],
    device uint*         cand_ids [[buffer(3)]],
    constant TopkParams& p        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint cut_b = cut_meta[m * 4u + 0u];
    const uint2 plan = tg_plan[ulong(m) * p.n_tg_x + tgid.x];
    uint out_base = plan.x;
    const uint eq_quota = plan.y;

    const uint V4 = p.V >> 2u;
    const uint chunk = (V4 + n_tg.x - 1u) / n_tg.x;
    const uint s4 = tgid.x * chunk;
    const uint e4 = min(V4, s4 + chunk);
    const ulong row_off = ulong(m) * p.V;
    const device ushort* zrow = Z_h + row_off;
    const bool z_al4 = ((row_off & 3ul) == 0ul);
    device uint* out_r = cand_ids + ulong(m) * p.K;

    threadgroup uint sg_tot[8];
    uint eq_seen = 0u;

    for (uint i0 = s4; i0 < e4; i0 += 256u) {
        const uint i = i0 + tid;
        const bool in_b = (i < e4);
        ushort vs[4] = {0u, 0u, 0u, 0u};
        if (in_b) {
            const ushort4 v = load_u16x4_safe(zrow, z_al4, i);
            vs[0] = v.x; vs[1] = v.y; vs[2] = v.z; vs[3] = v.w;
        }
        bool is_gt[4], is_eq[4];
        uint eq_c = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint b = in_b ? (half_to_sort_key(vs[j]) >> 6u) : 0u;
            is_gt[j] = in_b && (b > cut_b);
            is_eq[j] = in_b && (b == cut_b);
            eq_c += uint(is_eq[j]);
        }
        const uint2 eq_ps = tg_prefix_excl_256(eq_c, lane, sg, sg_tot);
        bool take[4];
        uint loc_eq = 0u, tk_c = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            bool tk = is_gt[j];
            if (is_eq[j]) {
                tk = (eq_quota == 0xFFFFFFFFu) || ((eq_seen + eq_ps.x + loc_eq) < eq_quota);
                ++loc_eq;
            }
            take[j] = tk;
            tk_c += uint(tk);
        }
        eq_seen += eq_ps.y;

        const uint2 tk_ps = tg_prefix_excl_256(tk_c, lane, sg, sg_tot);
        uint loc_tk = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (take[j]) {
                const uint sl = out_base + tk_ps.x + loc_tk++;
                if (sl < p.K) out_r[sl] = i * 4u + j;
            }
        }
        out_base += tk_ps.y;
    }

    if (tgid.x == 0u && (p.V & 3u) != 0u) {
        const bool in_b = tid < (p.V & 3u);
        const uint row  = (V4 << 2u) + tid;
        const uint b    = in_b ? (half_to_sort_key(Z_h[ulong(m) * p.V + row]) >> 6u) : 0u;
        const bool gt   = in_b && (b > cut_b);
        const bool eq   = in_b && (b == cut_b);
        const uint2 eq_ps = tg_prefix_excl_256(uint(eq), lane, sg, sg_tot);
        const bool tk = gt || (eq && ((eq_quota == 0xFFFFFFFFu) || ((eq_seen + eq_ps.x) < eq_quota)));
        const uint2 tk_ps = tg_prefix_excl_256(uint(tk), lane, sg, sg_tot);
        if (tk) {
            const uint sl = out_base + tk_ps.x;
            if (sl < p.K) out_r[sl] = row;
        }
    }
}

// Deterministic row-mask builder for M = 5..256 (zero-barrier fast path for 15/16 TGs!).
kernel void fast_lmh_topk_build_row_mask(
    const device ushort* Z_h      [[buffer(0)]],
    const device uint*   cut_meta [[buffer(1)]],
    const device uint2*  tg_plan  [[buffer(2)]],
    device atomic_uint*  row_mask [[buffer(3)]],
    constant TopkParams& p        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint cut_b = cut_meta[m * 4u + 0u];
    const uint eq_quota = tg_plan[ulong(m) * p.n_tg_x + tgid.x].y;
    const uint word_idx = m >> 5u;
    const uint bit_mask = 1u << (m & 31u);

    const uint V4 = p.V >> 2u;
    const uint chunk = (V4 + n_tg.x - 1u) / n_tg.x;
    const uint s4 = tgid.x * chunk;
    const uint e4 = min(V4, s4 + chunk);
    const ulong row_off = ulong(m) * p.V;
    const device ushort* zrow = Z_h + row_off;
    const bool z_al4 = ((row_off & 3ul) == 0ul);

    if (eq_quota == 0u || eq_quota == 0xFFFFFFFFu) {
        const bool take_all_eq = (eq_quota == 0xFFFFFFFFu);
        for (uint i = s4 + tid; i < e4; i += 256u) {
            const ushort4 v = load_u16x4_safe(zrow, z_al4, i);
            const ushort vs[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint b = half_to_sort_key(vs[j]) >> 6u;
                if ((b > cut_b) || (take_all_eq && b == cut_b)) {
                    atomic_fetch_or_explicit(&row_mask[ulong(i * 4u + j) * p.words + word_idx], bit_mask, memory_order_relaxed);
                }
            }
        }
        if (tgid.x == 0u && tid < (p.V & 3u)) {
            const uint row = (V4 << 2u) + tid;
            const uint b = half_to_sort_key(Z_h[ulong(m) * p.V + row]) >> 6u;
            if ((b > cut_b) || (take_all_eq && b == cut_b)) {
                atomic_fetch_or_explicit(&row_mask[ulong(row) * p.words + word_idx], bit_mask, memory_order_relaxed);
            }
        }
    } else {
        // Boundary TG (at most 1 per token): exact deterministic prefix-sum selection of first `eq_quota` ties.
        threadgroup uint sg_tot[8];
        uint eq_seen = 0u;
        for (uint i0 = s4; i0 < e4; i0 += 256u) {
            const uint i = i0 + tid;
            const bool in_b = (i < e4);
            ushort vs[4] = {0u, 0u, 0u, 0u};
            if (in_b) {
                const ushort4 v = load_u16x4_safe(zrow, z_al4, i);
                vs[0] = v.x; vs[1] = v.y; vs[2] = v.z; vs[3] = v.w;
            }
            bool is_gt[4], is_eq[4];
            uint eq_c = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint b = in_b ? (half_to_sort_key(vs[j]) >> 6u) : 0u;
                is_gt[j] = in_b && (b > cut_b);
                is_eq[j] = in_b && (b == cut_b);
                eq_c += uint(is_eq[j]);
            }
            const uint2 eq_ps = tg_prefix_excl_256(eq_c, lane, sg, sg_tot);
            uint loc_eq = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                bool tk = is_gt[j];
                if (is_eq[j]) {
                    tk = (eq_seen + eq_ps.x + loc_eq) < eq_quota;
                    ++loc_eq;
                }
                if (tk) {
                    atomic_fetch_or_explicit(&row_mask[ulong(i * 4u + j) * p.words + word_idx], bit_mask, memory_order_relaxed);
                }
            }
            eq_seen += eq_ps.y;
        }
        if (tgid.x == 0u && (p.V & 3u) != 0u) {
            const bool in_b = tid < (p.V & 3u);
            const uint row  = (V4 << 2u) + tid;
            const uint b    = in_b ? (half_to_sort_key(Z_h[ulong(m) * p.V + row]) >> 6u) : 0u;
            const bool gt   = in_b && (b > cut_b);
            const bool eq   = in_b && (b == cut_b);
            const uint2 eq_ps = tg_prefix_excl_256(uint(eq), lane, sg, sg_tot);
            if (gt || (eq && (eq_seen + eq_ps.x) < eq_quota)) {
                atomic_fetch_or_explicit(&row_mask[ulong(row) * p.words + word_idx], bit_mask, memory_order_relaxed);
            }
        }
    }
}

kernel void fast_lmh_compact_active_rows(
    const device uint*  row_mask      [[buffer(0)]],
    device ActiveRow*   active_sparse [[buffer(1)]],
    device ActiveRow*   active_hot    [[buffer(2)]],
    device atomic_uint* counters      [[buffer(3)]],
    constant TopkParams& p            [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.V) return;
    const ulong base = ulong(gid) * p.words;
    const uint m0 = row_mask[base + 0u];
    const uint m1 = (p.words > 1u) ? row_mask[base + 1u] : 0u;
    const uint m2 = (p.words > 2u) ? row_mask[base + 2u] : 0u;
    const uint m3 = (p.words > 3u) ? row_mask[base + 3u] : 0u;
    const uint m4 = (p.words > 4u) ? row_mask[base + 4u] : 0u;
    const uint m5 = (p.words > 5u) ? row_mask[base + 5u] : 0u;
    const uint m6 = (p.words > 6u) ? row_mask[base + 6u] : 0u;
    const uint m7 = (p.words > 7u) ? row_mask[base + 7u] : 0u;
    const uint pc = popcount(m0) + popcount(m1) + popcount(m2) + popcount(m3)
                  + popcount(m4) + popcount(m5) + popcount(m6) + popcount(m7);
    if (pc == 0u) return;

    ActiveRow ar;
    ar.row     = gid;
    ar.pad0    = 0u;
    ar.pad1    = 0u;
    ar.pad2    = 0u;
    ar.mask_lo = uint4(m0, m1, m2, m3);
    ar.mask_hi = uint4(m4, m5, m6, m7);
    if (pc < p.vhot_thr) {
        const uint sl = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
        active_sparse[sl] = ar;
    } else {
        const uint sl = atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
        active_hot[sl] = ar;
    }
}

kernel void fast_lmh_finalize_indirect(
    const device uint*   counters [[buffer(0)]],
    device IndirectArgs* ind_sp   [[buffer(1)]],
    device IndirectArgs* ind_hot  [[buffer(2)]],
    constant TopkParams& p        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    const uint ns = counters[0];
    const uint nh = counters[1];
    ind_sp[0]  = IndirectArgs{(ns + 3u) >> 2u, 1u, 1u};
    ind_hot[0] = IndirectArgs{(nh + 63u) >> 6u, (p.M + 63u) >> 6u, 1u};
}

// ============================================================================
// 4. STAGE-2A: EXACT NATIVE RAW Q4_G64 (ALIGNED & UNALIGNED SAFETENSORS)
// ============================================================================

kernel void fast_lmh_s2_gather_per_tok_raw(
    const device uchar* W        [[buffer(0)]],
    const device uchar* S        [[buffer(1)]],
    const device uchar* B        [[buffer(2)]],
    const device half*  X        [[buffer(3)]],
    const device uint*  cand_ids [[buffer(4)]],
    device float*       out_vals [[buffer(5)]],
    device ArgmaxOut*   parts    [[buffer(6)]],
    constant QmmParams& p        [[buffer(7)]], // M, N=K_sh, K=D, extra=aligned16
    uint2 n_tg [[threadgroups_per_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y, idx = tgid.x * 4u + sg;
    const uint KG = p.K >> 6u, KU4 = p.K >> 5u;
    const bool a16 = (p.extra != 0u);
    const device half* xr = X + ulong(m) * p.K;
    float sg_bv = -INFINITY;
    uint  sg_bi = 0u;
    if (idx < p.N) {
        const uint row = cand_ids[ulong(m) * p.N + idx];
        const ulong w_row_words = ulong(row) * (p.K >> 3u);
        const ulong s_row_base  = ulong(row) * KG;
        float acc = 0.0f;
        for (uint u = lane; u < KU4; u += 32u) {
            const uint k0 = u << 5u, g = u >> 1u;
            const device half4* xp = (const device half4*)(xr + k0);
            half4 xv[8];
            float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j]; xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            const uint4 uq = ld_u32x4_safe(W, w_row_words + (u << 2u), a16);
            const float sc = bf16f(ld_u16_safe(S, s_row_base + g));
            const float bi = bf16f(ld_u16_safe(B, s_row_base + g));
            acc = fma(sc, dot32_q4_f16(uq, xv), fma(bi, xs, acc));
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
            out_vals[ulong(m) * p.N + idx] = v;
            if (is_fin(v)) { sg_bv = v; sg_bi = row; }
        }
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_bv; si[sg] = sg_bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY; uint bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            if (is_fin(sv[s]) && (sv[s] > bv || (sv[s] == bv && si[s] < bi))) { bv = sv[s]; bi = si[s]; }
        }
        parts[ulong(m) * n_tg.x + tgid.x] = ArgmaxOut{bi, bv};
    }
}

kernel void fast_lmh_s2_row_inv_sparse_raw(
    const device uchar*     W             [[buffer(0)]],
    const device uchar*     S             [[buffer(1)]],
    const device uchar*     B             [[buffer(2)]],
    const device half*      X             [[buffer(3)]],
    const device ActiveRow* active_sparse [[buffer(4)]],
    device atomic_uint*     counters      [[buffer(5)]],
    device uint*            out_ids       [[buffer(6)]],
    device float*           out_vals      [[buffer(7)]],
    constant QmmParams&     p             [[buffer(8)]], // M, N=K_sh, K=D, extra=aligned16
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n_sp = atomic_load_explicit(&counters[0], memory_order_relaxed);
    const uint idx = tgid * 4u + sg;
    if (idx >= n_sp) return;

    const ActiveRow ar = active_sparse[idx];
    const uint row = ar.row;
    const uint words = (p.M + 31u) >> 5u;
    uint rem[8] = {
        ar.mask_lo.x, ar.mask_lo.y, ar.mask_lo.z, ar.mask_lo.w,
        ar.mask_hi.x, ar.mask_hi.y, ar.mask_hi.z, ar.mask_hi.w
    };

    const uint KG = p.K >> 6u, KU4 = p.K >> 5u;
    const bool a16 = (p.extra != 0u);
    const ulong w_row_words = ulong(row) * (p.K >> 3u);
    const ulong s_row_base  = ulong(row) * KG;

    uint cur_w = 0u;
    while (cur_w < words) {
        uint toks[8];
        uint mc = 0u;
        while (cur_w < words && mc < 8u) {
            const uint bits = rem[cur_w];
            if (bits == 0u) { ++cur_w; continue; }
            const uint b = ctz(bits);
            toks[mc++] = (cur_w << 5u) + b;
            rem[cur_w] = bits & (bits - 1u);
        }
        if (mc == 0u) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint u = lane; u < KU4; u += 32u) {
            const uint k0 = u << 5u, g = u >> 1u;
            const uint4 uq = ld_u32x4_safe(W, w_row_words + (u << 2u), a16);
            const float sc = bf16f(ld_u16_safe(S, s_row_base + g));
            const float bi = bf16f(ld_u16_safe(B, s_row_base + g));
            half4 wh[8];
            const uint qws[4] = {uq.x, uq.y, uq.z, uq.w};
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint q = qws[t];
                const half2 h0 = as_type<half2>(( q         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 h1 = as_type<half2>(((q >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 h2 = as_type<half2>(((q >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 h3 = as_type<half2>(((q >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                wh[2u * t + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                wh[2u * t + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
            for (uint c = 0u; c < mc; ++c) {
                const device half4* xp = (const device half4*)(X + ulong(toks[c]) * p.K + k0);
                float4 qd = float4(0.0f), xs = float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    const float4 xv = float4(xp[j]);
                    qd = fma(float4(wh[j]), xv, qd);
                    xs += xv;
                }
                const float qdot = (qd.x + qd.y) + (qd.z + qd.w);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc[c] = fma(sc, qdot, fma(bi, xsum, acc[c]));
            }
        }
        for (uint c = 0u; c < mc; ++c) {
            const float v = simd_sum(acc[c]);
            if (lane == 0u) {
                const uint m = toks[c];
                const uint sl = atomic_fetch_add_explicit(&counters[2u + m], 1u, memory_order_relaxed);
                if (sl < p.N) {
                    out_ids[ulong(m) * p.N + sl]  = row;
                    out_vals[ulong(m) * p.N + sl] = v;
                }
            }
        }
    }
}

inline bool test_mask_256(uint4 lo, uint4 hi, uint gm) {
    const uint widx = gm >> 5u;
    const uint bit  = 1u << (gm & 31u);
    const uint4 mk  = (widx < 4u) ? lo : hi;
    const uint sub  = widx & 3u;
    const uint mw   = (sub == 0u) ? mk.x : ((sub == 1u) ? mk.y : ((sub == 2u) ? mk.z : mk.w));
    return (mw & bit) != 0u;
}

kernel void fast_lmh_s2_row_inv_vhot_mma64_raw(
    const device uchar*     W          [[buffer(0)]],
    const device uchar*     S          [[buffer(1)]],
    const device uchar*     B          [[buffer(2)]],
    const device half*      X          [[buffer(3)]],
    const device ActiveRow* active_hot [[buffer(4)]],
    device atomic_uint*     counters   [[buffer(5)]],
    device uint*            out_ids    [[buffer(6)]],
    device float*           out_vals   [[buffer(7)]],
    constant QmmParams&     p          [[buffer(8)]], // M, N=K_sh, K=D, extra=aligned16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n_hot = atomic_load_explicit(&counters[1], memory_order_relaxed);
    const uint m0 = tgid.y * 64u, h0 = tgid.x * 64u;
    if (m0 >= p.M || h0 >= n_hot) return;

    const uint K = p.K, KW = K >> 3u, KG = K >> 6u;
    const bool a16 = (p.extra != 0u);
    threadgroup half  sA[2][64][32];
    threadgroup half  sB[2][64][32];
    threadgroup uint  s_rows[64];
    threadgroup uint4 s_masks_lo[64];
    threadgroup uint4 s_masks_hi[64];
    if (tid < 64u) {
        const uint hi = h0 + tid;
        if (hi < n_hot) {
            s_rows[tid]     = active_hot[hi].row;
            s_masks_lo[tid] = active_hot[hi].mask_lo;
            s_masks_hi[tid] = active_hot[hi].mask_hi;
        } else {
            s_rows[tid]     = 0u;
            s_masks_lo[tid] = uint4(0u);
            s_masks_hi[tid] = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = (h0 + br) < n_hot;
    const uint real_row = gn_ok ? s_rows[br] : 0u;
    const ulong w_row = ulong(real_row) * KW, s_row = ulong(real_row) * KG;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    float sc_f = 0.0f, bi_f = 0.0f;
    {
        threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa[0] = xp[0]; sa[1] = xp[1]; sa[2] = xp[2]; sa[3] = xp[3];
        } else {
            sa[0] = 0; sa[1] = 0; sa[2] = 0; sa[3] = 0;
        }
        if (gn_ok) {
            sc_f = bf16f(ld_u16_safe(S, s_row));
            bi_f = bf16f(ld_u16_safe(B, s_row));
            tiled_deq16(ld_u32x2_safe(W, w_row + bh * 2u, a16), sc_f, bi_f, sb);
        } else {
            sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        half4 px0 = 0, px1 = 0, px2 = 0, px3 = 0;
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + ac);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint2 puq = gn_ok ? ld_u32x2_safe(W, w_row + (k0 >> 3u) + 4u + bh * 2u, a16) : uint2(0u);
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        {
            threadgroup half4* sa = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[1][br][bc]);
            sa[0] = px0; sa[1] = px1; sa[2] = px2; sa[3] = px3;
            if (gn_ok) tiled_deq16(puq, sc_f, bi_f, sb); else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0;
        uint2 nuq = uint2(0u);
        ushort ns_r = 0u, nb_r = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                ns_r = ld_u16_safe(S, s_row + (k_nxt >> 6u));
                nb_r = ld_u16_safe(B, s_row + (k_nxt >> 6u));
                nuq  = ld_u32x2_safe(W, w_row + (k_nxt >> 3u) + bh * 2u, a16);
            }
        }
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
            sa[0] = nx0; sa[1] = nx1; sa[2] = nx2; sa[3] = nx3;
            if (gn_ok) { sc_f = bf16f(ns_r); bi_f = bf16f(nb_r); tiled_deq16(nuq, sc_f, bi_f, sb); }
            else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint ln0 = sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (h0 + ln0 < n_hot && test_mask_256(s_masks_lo[ln0], s_masks_hi[ln0], gm)) {
                    const uint sl = atomic_fetch_add_explicit(&counters[2u + gm], 1u, memory_order_relaxed);
                    if (sl < p.N) {
                        out_ids[ulong(gm) * p.N + sl]  = s_rows[ln0];
                        out_vals[ulong(gm) * p.N + sl] = vv.x;
                    }
                }
                if (h0 + ln0 + 1u < n_hot && test_mask_256(s_masks_lo[ln0 + 1u], s_masks_hi[ln0 + 1u], gm)) {
                    const uint sl = atomic_fetch_add_explicit(&counters[2u + gm], 1u, memory_order_relaxed);
                    if (sl < p.N) {
                        out_ids[ulong(gm) * p.N + sl]  = s_rows[ln0 + 1u];
                        out_vals[ulong(gm) * p.N + sl] = vv.y;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. STAGE-2B: EXACT NATIVE TILE288 / TILE272 (`lm_head_.tile`)
// ============================================================================

kernel void fast_lmh_s2_gather_per_tok_tile(
    const device uchar* TILES    [[buffer(0)]],
    const device half*  X        [[buffer(1)]],
    const device uint*  cand_ids [[buffer(2)]],
    device float*       out_vals [[buffer(3)]],
    device ArgmaxOut*   parts    [[buffer(4)]],
    constant QmmParams& p        [[buffer(5)]], // M, N=K_sh, K=D, extra=(is272<<8)|exp_base
    uint2 n_tg [[threadgroups_per_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y, idx = tgid.x * 4u + sg;
    const uint KG = p.K >> 6u, KU4 = p.K >> 5u;
    const bool is_t272 = (p.extra & 0x100u) != 0u;
    const uint eb      = p.extra & 0xFFu;
    const device half* xr = X + ulong(m) * p.K;
    float sg_bv = -INFINITY;
    uint  sg_bi = 0u;
    if (idx < p.N) {
        const uint row = cand_ids[ulong(m) * p.N + idx];
        float acc = 0.0f;
        for (uint u = lane; u < KU4; u += 32u) {
            const uint k0 = u << 5u, g = u >> 1u, h = u & 1u;
            const device half4* xp = (const device half4*)(xr + k0);
            half4 xv[8];
            float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j]; xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            uint4 uq; float sc, bi;
            load_tile_row_u32x4(TILES, row, g, h, KG, is_t272, eb, uq, sc, bi);
            acc = fma(sc, dot32_q4_f16(uq, xv), fma(bi, xs, acc));
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
            out_vals[ulong(m) * p.N + idx] = v;
            if (is_fin(v)) { sg_bv = v; sg_bi = row; }
        }
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_bv; si[sg] = sg_bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY; uint bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            if (is_fin(sv[s]) && (sv[s] > bv || (sv[s] == bv && si[s] < bi))) { bv = sv[s]; bi = si[s]; }
        }
        parts[ulong(m) * n_tg.x + tgid.x] = ArgmaxOut{bi, bv};
    }
}

kernel void fast_lmh_s2_row_inv_sparse_tile(
    const device uchar*     TILES         [[buffer(0)]],
    const device half*      X             [[buffer(1)]],
    const device ActiveRow* active_sparse [[buffer(2)]],
    device atomic_uint*     counters      [[buffer(3)]],
    device uint*            out_ids       [[buffer(4)]],
    device float*           out_vals      [[buffer(5)]],
    constant QmmParams&     p             [[buffer(6)]], // M, N=K_sh, K=D, extra=(is272<<8)|exp_base
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n_sp = atomic_load_explicit(&counters[0], memory_order_relaxed);
    const uint idx = tgid * 4u + sg;
    if (idx >= n_sp) return;

    const ActiveRow ar = active_sparse[idx];
    const uint row = ar.row;
    const uint words = (p.M + 31u) >> 5u;
    uint rem[8] = {
        ar.mask_lo.x, ar.mask_lo.y, ar.mask_lo.z, ar.mask_lo.w,
        ar.mask_hi.x, ar.mask_hi.y, ar.mask_hi.z, ar.mask_hi.w
    };

    const uint KG = p.K >> 6u, KU4 = p.K >> 5u;
    const bool is_t272 = (p.extra & 0x100u) != 0u;
    const uint eb      = p.extra & 0xFFu;

    uint cur_w = 0u;
    while (cur_w < words) {
        uint toks[8];
        uint mc = 0u;
        while (cur_w < words && mc < 8u) {
            const uint bits = rem[cur_w];
            if (bits == 0u) { ++cur_w; continue; }
            const uint b = ctz(bits);
            toks[mc++] = (cur_w << 5u) + b;
            rem[cur_w] = bits & (bits - 1u);
        }
        if (mc == 0u) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint u = lane; u < KU4; u += 32u) {
            const uint k0 = u << 5u, g = u >> 1u, h = u & 1u;
            uint4 uq; float sc, bi;
            load_tile_row_u32x4(TILES, row, g, h, KG, is_t272, eb, uq, sc, bi);
            half4 wh[8];
            const uint qws[4] = {uq.x, uq.y, uq.z, uq.w};
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
                const uint q = qws[t];
                const half2 h0 = as_type<half2>(( q         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 h1 = as_type<half2>(((q >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 h2 = as_type<half2>(((q >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                const half2 h3 = as_type<half2>(((q >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                wh[2u * t + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                wh[2u * t + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
            for (uint c = 0u; c < mc; ++c) {
                const device half4* xp = (const device half4*)(X + ulong(toks[c]) * p.K + k0);
                float4 qd = float4(0.0f), xs = float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    const float4 xv = float4(xp[j]);
                    qd = fma(float4(wh[j]), xv, qd);
                    xs += xv;
                }
                const float qdot = (qd.x + qd.y) + (qd.z + qd.w);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc[c] = fma(sc, qdot, fma(bi, xsum, acc[c]));
            }
        }
        for (uint c = 0u; c < mc; ++c) {
            const float v = simd_sum(acc[c]);
            if (lane == 0u) {
                const uint m = toks[c];
                const uint sl = atomic_fetch_add_explicit(&counters[2u + m], 1u, memory_order_relaxed);
                if (sl < p.N) {
                    out_ids[ulong(m) * p.N + sl]  = row;
                    out_vals[ulong(m) * p.N + sl] = v;
                }
            }
        }
    }
}

kernel void fast_lmh_s2_row_inv_vhot_mma64_tile(
    const device uchar*     TILES      [[buffer(0)]],
    const device half*      X          [[buffer(1)]],
    const device ActiveRow* active_hot [[buffer(2)]],
    device atomic_uint*     counters   [[buffer(3)]],
    device uint*            out_ids    [[buffer(4)]],
    device float*           out_vals   [[buffer(5)]],
    constant QmmParams&     p          [[buffer(6)]], // M, N=K_sh, K=D, extra=(is272<<8)|exp_base
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n_hot = atomic_load_explicit(&counters[1], memory_order_relaxed);
    const uint m0 = tgid.y * 64u, h0 = tgid.x * 64u;
    if (m0 >= p.M || h0 >= n_hot) return;

    const uint K = p.K, KG = K >> 6u;
    const bool is_t272 = (p.extra & 0x100u) != 0u;
    const uint eb      = p.extra & 0xFFu;
    threadgroup half  sA[2][64][32];
    threadgroup half  sB[2][64][32];
    threadgroup uint  s_rows[64];
    threadgroup uint4 s_masks_lo[64];
    threadgroup uint4 s_masks_hi[64];
    if (tid < 64u) {
        const uint hi = h0 + tid;
        if (hi < n_hot) {
            s_rows[tid]     = active_hot[hi].row;
            s_masks_lo[tid] = active_hot[hi].mask_lo;
            s_masks_hi[tid] = active_hot[hi].mask_hi;
        } else {
            s_rows[tid]     = 0u;
            s_masks_lo[tid] = uint4(0u);
            s_masks_hi[tid] = uint4(0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) {
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = (h0 + br) < n_hot;
    const uint real_row = gn_ok ? s_rows[br] : 0u;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    float sc_f = 0.0f, bi_f = 0.0f;
    {
        threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa[0] = xp[0]; sa[1] = xp[1]; sa[2] = xp[2]; sa[3] = xp[3];
        } else {
            sa[0] = 0; sa[1] = 0; sa[2] = 0; sa[3] = 0;
        }
        if (gn_ok) {
            const uint2 uq = load_tile_row_u32x2(TILES, real_row, 0u, 0u, bh, KG, is_t272, eb, sc_f, bi_f, true);
            tiled_deq16(uq, sc_f, bi_f, sb);
        } else {
            sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        const uint g0 = k0 >> 6u;
        half4 px0 = 0, px1 = 0, px2 = 0, px3 = 0;
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + ac);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        float dummy_s = 0.0f, dummy_b = 0.0f;
        const uint2 puq = gn_ok ? load_tile_row_u32x2(TILES, real_row, g0, 1u, bh, KG, is_t272, eb, dummy_s, dummy_b, false) : uint2(0u);
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        {
            threadgroup half4* sa = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[1][br][bc]);
            sa[0] = px0; sa[1] = px1; sa[2] = px2; sa[3] = px3;
            if (gn_ok) tiled_deq16(puq, sc_f, bi_f, sb); else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0;
        uint2 nuq = uint2(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                nuq = load_tile_row_u32x2(TILES, real_row, g0 + 1u, 0u, bh, KG, is_t272, eb, nsc, nbi, true);
            }
        }
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
            sa[0] = nx0; sa[1] = nx1; sa[2] = nx2; sa[3] = nx3;
            if (gn_ok) { sc_f = nsc; bi_f = nbi; tiled_deq16(nuq, sc_f, bi_f, sb); }
            else { sb[0] = 0; sb[1] = 0; sb[2] = 0; sb[3] = 0; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint ln0 = sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (h0 + ln0 < n_hot && test_mask_256(s_masks_lo[ln0], s_masks_hi[ln0], gm)) {
                    const uint sl = atomic_fetch_add_explicit(&counters[2u + gm], 1u, memory_order_relaxed);
                    if (sl < p.N) {
                        out_ids[ulong(gm) * p.N + sl]  = s_rows[ln0];
                        out_vals[ulong(gm) * p.N + sl] = vv.x;
                    }
                }
                if (h0 + ln0 + 1u < n_hot && test_mask_256(s_masks_lo[ln0 + 1u], s_masks_hi[ln0 + 1u], gm)) {
                    const uint sl = atomic_fetch_add_explicit(&counters[2u + gm], 1u, memory_order_relaxed);
                    if (sl < p.N) {
                        out_ids[ulong(gm) * p.N + sl]  = s_rows[ln0 + 1u];
                        out_vals[ulong(gm) * p.N + sl] = vv.y;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. ARGMAX FINALIZERS (WRITE BOTH ARGMAX ID & MAX LOGIT VALUE + COUNTS)
// ============================================================================

kernel void fast_lmh_reduce_argmax2(
    const device ArgmaxOut* parts       [[buffer(0)]],
    device uint*            out_argmax  [[buffer(1)]],
    device float*           out_max_val [[buffer(2)]],
    device uint*            out_counts  [[buffer(3)]],
    constant QmmParams&     p           [[buffer(4)]], // M=M, N=n_parts, K=K_sh
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    if (m >= p.M) return;
    const device ArgmaxOut* pr = parts + ulong(m) * p.N;
    float bv = -INFINITY;
    uint  bi = 0u;
    for (uint i = tid; i < p.N; i += 256u) {
        const float v = pr[i].val;
        const uint  id = pr[i].idx;
        if (is_fin(v) && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const uint  oi = simd_shuffle_down(bi, off);
        if (is_fin(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint  si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bv = -INFINITY; bi = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            if (is_fin(sv[k]) && (sv[k] > bv || (sv[k] == bv && si[k] < bi))) { bv = sv[k]; bi = si[k]; }
        }
        out_argmax[m]  = bi;
        out_max_val[m] = bv;
        out_counts[m]  = p.K;
    }
}

kernel void fast_lmh_s2_compact_argmax(
    const device uint*  out_ids     [[buffer(0)]],
    const device float* out_vals    [[buffer(1)]],
    const device uint*  counters    [[buffer(2)]],
    device uint*        out_argmax  [[buffer(3)]],
    device float*       out_max_val [[buffer(4)]],
    device uint*        out_counts  [[buffer(5)]],
    constant QmmParams& p           [[buffer(6)]], // M=M, N=K_sh
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (m >= p.M) return;
    const uint cnt = (p.extra == 0xFFFFFFFFu) ? p.N : min(counters[2u + m], p.N);
    const device uint*  ir = out_ids  + ulong(m) * p.N;
    const device float* vr = out_vals + ulong(m) * p.N;
    float bv = -INFINITY;
    uint  bi = 0u;
    for (uint i = tid; i < cnt; i += 256u) {
        const float v = vr[i];
        const uint  id = ir[i];
        if (is_fin(v) && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const uint  oi = simd_shuffle_down(bi, off);
        if (is_fin(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint  si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bv = -INFINITY; bi = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            if (is_fin(sv[k]) && (sv[k] > bv || (sv[k] == bv && si[k] < bi))) { bv = sv[k]; bi = si[k]; }
        }
        out_argmax[m]  = bi;
        out_max_val[m] = bv;
        out_counts[m]  = cnt;
    }
}

// ============================================================================
// 7. ZERO-EXTRA-DRAM EmpSigMGF RESIDUAL-TAIL LOG(Z_tail) ESTIMATOR
// ============================================================================

inline float2 lse_push(float2 acc, float x) {
    if (!is_fin(x)) return acc;
    if (acc.y <= 0.0f) return float2(x, 1.0f);
    if (x > acc.x) {
        return float2(x, acc.y * exp(acc.x - x) + 1.0f);
    }
    return float2(acc.x, acc.y + exp(x - acc.x));
}

inline float2 lse_combine(float2 a, float2 b) {
    if (a.y <= 0.0f) return b;
    if (b.y <= 0.0f) return a;
    const float mx = max(a.x, b.x);
    return float2(mx, a.y * exp(a.x - mx) + b.y * exp(b.x - mx));
}

inline float lse_add_scalars(float a, float b) {
    if (!is_fin(a)) return b;
    if (!is_fin(b)) return a;
    const float mx = max(a, b);
    return mx + log(exp(a - mx) + exp(b - mx));
}

inline float3 chan_combine(float3 a, float3 b) {
    // float3(count, mean, M2)
    if (a.x <= 0.0f) return b;
    if (b.x <= 0.0f) return a;
    const float n     = a.x + b.x;
    const float delta = b.y - a.y;
    const float mean  = a.y + delta * (b.x / n);
    const float m2    = a.z + b.z + delta * delta * (a.x * b.x / n);
    return float3(n, mean, m2);
}

// Pass 1: Parallel online log-sum-exp of Stage-1 tail logits (b < cut_b and b == cut_b).
kernel void fast_lmh_tailz_s1_lse(
    const device ushort* Z_h        [[buffer(0)]],
    const device uint*   cut_meta   [[buffer(1)]],
    device float4*       tail_parts [[buffer(2)]],
    constant TopkParams& p          [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    if (m >= p.M) return;
    const uint cut_b = cut_meta[m * 4u + 0u];
    const float inv_T = p.inv_T;

    const uint V4 = p.V >> 2u;
    const uint chunk = (V4 + n_tg.x - 1u) / n_tg.x;
    const uint s4 = tgid.x * chunk;
    const uint e4 = min(V4, s4 + chunk);
    const ulong row_off = ulong(m) * p.V;
    const device ushort* zrow = Z_h + row_off;
    const bool z_al4 = ((row_off & 3ul) == 0ul);

    float2 lo = float2(-INFINITY, 0.0f);
    float2 eq = float2(-INFINITY, 0.0f);

    for (uint i = s4 + tid; i < e4; i += 256u) {
        const ushort4 v = load_u16x4_safe(zrow, z_al4, i);
        const ushort vs[4] = {v.x, v.y, v.z, v.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint b = half_to_sort_key(vs[j]) >> 6u;
            if (b < cut_b) {
                lo = lse_push(lo, float(as_type<half>(vs[j])) * inv_T);
            } else if (b == cut_b) {
                eq = lse_push(eq, float(as_type<half>(vs[j])) * inv_T);
            }
        }
    }
    if (tgid.x == 0u && tid < (p.V & 3u)) {
        const ushort v = Z_h[ulong(m) * p.V + (V4 << 2u) + tid];
        const uint b = half_to_sort_key(v) >> 6u;
        if (b < cut_b) {
            lo = lse_push(lo, float(as_type<half>(v)) * inv_T);
        } else if (b == cut_b) {
            eq = lse_push(eq, float(as_type<half>(v)) * inv_T);
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float2 olo = float2(simd_shuffle_down(lo.x, off), simd_shuffle_down(lo.y, off));
        const float2 oeq = float2(simd_shuffle_down(eq.x, off), simd_shuffle_down(eq.y, off));
        lo = lse_combine(lo, olo);
        eq = lse_combine(eq, oeq);
    }
    threadgroup float2 s_lo[8];
    threadgroup float2 s_eq[8];
    if (lane == 0u) { s_lo[sg] = lo; s_eq[sg] = eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float2 flo = float2(-INFINITY, 0.0f);
        float2 feq = float2(-INFINITY, 0.0f);
        for (uint k = 0u; k < 8u; ++k) {
            flo = lse_combine(flo, s_lo[k]);
            feq = lse_combine(feq, s_eq[k]);
        }
        tail_parts[ulong(m) * p.n_tg_x + tgid.x] = float4(flo.x, flo.y, feq.x, feq.y);
    }
}

// Pass 2: Combines Stage-1 tail LSE with empirical residual variance sigma_emp^2 (and shift c_m)
// measured on bottom-half shortlist ranks (<= mid_b) via Chan's parallel online variance!
kernel void fast_lmh_tailz_finalize(
    const device ushort* Z_h           [[buffer(0)]],
    const device uint*   cut_meta      [[buffer(1)]],
    const device float4* tail_parts    [[buffer(2)]],
    const device uint*   out_ids       [[buffer(3)]],
    const device float*  out_vals      [[buffer(4)]],
    const device uint*   counters      [[buffer(5)]],
    device float*        out_tail_lse  [[buffer(6)]],
    device TailZMeta*    out_tail_meta [[buffer(7)]],
    constant TopkParams& p             [[buffer(8)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (m >= p.M) return;

    const uint quota = cut_meta[m * 4u + 1u];
    const uint mid_b = cut_meta[m * 4u + 2u];
    const uint h_cut = cut_meta[m * 4u + 3u];
    const float inv_T = p.inv_T;
    const bool use_row_inv = (p.flags & 1u) != 0u;
    const uint cnt = use_row_inv ? min(counters[2u + m], p.K) : p.K;

    const device ushort* zh_r = Z_h      + ulong(m) * p.V;
    const device uint*   id_r = out_ids  + ulong(m) * p.K;
    const device float*  vl_r = out_vals + ulong(m) * p.K;

    float2 sh_lse  = float2(-INFINITY, 0.0f);
    float3 bot_var = float3(0.0f, 0.0f, 0.0f); // (n, mean, M2) over bottom-half shortlist
    float3 all_var = float3(0.0f, 0.0f, 0.0f); // fallback if bottom-half has < 16 samples

    for (uint i = tid; i < cnt; i += 256u) {
        const uint  vid = id_r[i];
        const float z   = vl_r[i];
        if (!is_fin(z)) continue;
        sh_lse = lse_push(sh_lse, z * inv_T);
        const ushort zh_u = zh_r[vid];
        const float  zh   = float(as_type<half>(zh_u));
        const float  res  = z - zh;
        all_var = chan_combine(all_var, float3(1.0f, res, 0.0f));
        if ((half_to_sort_key(zh_u) >> 6u) <= mid_b) {
            bot_var = chan_combine(bot_var, float3(1.0f, res, 0.0f));
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        sh_lse  = lse_combine(sh_lse,  float2(simd_shuffle_down(sh_lse.x, off), simd_shuffle_down(sh_lse.y, off)));
        bot_var = chan_combine(bot_var, float3(simd_shuffle_down(bot_var.x, off), simd_shuffle_down(bot_var.y, off), simd_shuffle_down(bot_var.z, off)));
        all_var = chan_combine(all_var, float3(simd_shuffle_down(all_var.x, off), simd_shuffle_down(all_var.y, off), simd_shuffle_down(all_var.z, off)));
    }
    threadgroup float2 s_sh[8];
    threadgroup float3 s_bot[8];
    threadgroup float3 s_all[8];
    if (lane == 0u) { s_sh[sg] = sh_lse; s_bot[sg] = bot_var; s_all[sg] = all_var; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float2 fsh  = float2(-INFINITY, 0.0f);
        float3 fbot = float3(0.0f, 0.0f, 0.0f);
        float3 fall = float3(0.0f, 0.0f, 0.0f);
        for (uint k = 0u; k < 8u; ++k) {
            fsh  = lse_combine(fsh, s_sh[k]);
            fbot = chan_combine(fbot, s_bot[k]);
            fall = chan_combine(fall, s_all[k]);
        }

        // Merge Stage-1 tail LSE partials
        float2 flo = float2(-INFINITY, 0.0f);
        float2 feq = float2(-INFINITY, 0.0f);
        const device float4* tp = tail_parts + ulong(m) * p.n_tg_x;
        for (uint t = 0u; t < p.n_tg_x; ++t) {
            const float4 v = tp[t];
            flo = lse_combine(flo, float2(v.x, v.y));
            feq = lse_combine(feq, float2(v.z, v.w));
        }
        const uint rem_eq = (h_cut > quota) ? (h_cut - quota) : 0u;
        const float frac_eq = (h_cut > 0u) ? (float(rem_eq) / float(h_cut)) : 0.0f;
        feq.y *= frac_eq;
        const float2 ftl = lse_combine(flo, feq);

        const float3 st = (fbot.x >= 16.0f) ? fbot : fall;
        const float c_mean   = (st.x > 0.0f) ? st.y : 0.0f;
        const float var_emp  = (st.x > 1.0f) ? max(st.z / st.x, 0.0f) : 0.0f;
        const float sig_emp  = sqrt(var_emp);
        const float lse_sh   = (fsh.y > 0.0f) ? (fsh.x + log(fsh.y)) : -INFINITY;
        const float lse_tail = (ftl.y > 0.0f)
            ? ((ftl.x + log(ftl.y)) + c_mean * inv_T + 0.5f * var_emp * inv_T * inv_T)
            : -INFINITY;
        const float lse_tot  = lse_add_scalars(lse_sh, lse_tail);
        const float p_tail   = (ftl.y > 0.0f && is_fin(lse_tot))
            ? clamp(exp(lse_tail - lse_tot), 0.0f, 1.0f)
            : 0.0f;

        out_tail_lse[m]  = lse_tail;
        out_tail_meta[m] = TailZMeta{lse_sh, lse_tail, sig_emp, p_tail};
    }
}
