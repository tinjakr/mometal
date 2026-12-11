// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 HyperConnections & PLE projections.
// Retires runtime string generation in src/kgen/kgen_hc.cpp and src/kgen/kgen_ple.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"
#include "../core/mometal_quant.h"

using namespace metal;

#define HC_UNROLL _Pragma("clang loop unroll(full)")

constant bool FC_HP_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant bool FC_HP_COMBINE   [[function_constant(FC_ADD_RESIDUAL)]];
constant uint FC_HP_DIM_D     [[function_constant(FC_DIM_D)]];
constant uint FC_HP_DIM_N     [[function_constant(FC_DIM_N)]];   // R for HC, N for PLE
constant uint FC_HP_DIM_K     [[function_constant(FC_DIM_K)]];   // K for PLE
constant uint FC_HP_HC        [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_HP_QS_RAW    [[function_constant(FC_QUANT_SCHEME)]];
constant bool HAS_FC_HP_QS    = is_function_constant_defined(FC_HP_QS_RAW);
constant uint FC_HP_QS        = HAS_FC_HP_QS ? FC_HP_QS_RAW : 0u;
constant uint FC_HP_QS0       = qscheme_lane(FC_HP_QS, 0u);

struct TfcHpQmmParams { uint M; uint N; uint K; uint add_residual; };

inline uint hc_ld32u(const device uchar* p) { return as_type<uint>(uchar4(*(const device packed_uchar4*)p)); }
inline float hc_bf(const device uchar* p) { return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u); }
inline float4 hc_bf4(const device uchar* p) {
    const uint a = hc_ld32u(p), b = hc_ld32u(p + 4u);
    return float4(as_type<float>(a << 16u), as_type<float>(a & 0xFFFF0000u), as_type<float>(b << 16u), as_type<float>(b & 0xFFFF0000u));
}
inline float4 hc_nib_lo(uint w) { return float4(uint4(w, w >> 4u, w >> 8u, w >> 12u) & 15u); }
inline float4 hc_nib_hi(uint w) { return float4(uint4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & 15u); }
inline void hc_u8h(uint u, thread half4& lo, thread half4& hi) {
    const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    lo = half4(h0.x, h1.x, h2.x, h3.x);
    hi = half4(h0.y, h1.y, h2.y, h3.y);
}
inline float hc_silu(float x) { return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f; }
inline float hc_sigmoid(float x) { if (x <= -80.0f) return 0.0f; if (x >= 80.0f) return 1.0f; return 1.0f / (1.0f + exp(-x)); }

inline uint hc_w4(const device uchar* p, bool al) { return al ? *(const device uint*)p : hc_ld32u(p); }
inline uint2 hc_w8(const device uchar* p, bool al) { return al ? *(const device uint2*)p : uint2(hc_ld32u(p), hc_ld32u(p + 4u)); }
inline uint4 hc_w16(const device uchar* p, bool al) {
    return al ? *(const device uint4*)p : uint4(hc_ld32u(p), hc_ld32u(p + 4u), hc_ld32u(p + 8u), hc_ld32u(p + 12u));
}

// ============================================================================
// 1. PLE Q4_g64 8-Row MMA & 64x64 Tiled Projections (replaces kgen_ple)
// ============================================================================
template <uint TN>
kernel void tfc_ple_gemm_m8_impl(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    constant TfcHpQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HP_DIM_N, K = FC_HP_DIM_K, KW = K >> 3u, G = K >> 6u;
    constexpr uint KS = 8u;
    threadgroup float red[KS][TN][64];
    const uint n0 = tgid.x * (8u * TN), m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    float acc0[TN][2];
    HC_UNROLL for (uint t = 0u; t < TN; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }
    const uint gm0 = m0 + fn, gm1 = m0 + fn + 1u;
    const bool ok0 = gm0 < p.M, ok1 = gm1 < p.M;
    const device half* xr0 = X + ulong(ok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + ulong(ok1 ? gm1 : 0u) * K;

    const ulong rb = qscheme_row_bytes(K, FC_HP_QS0);
    const ulong sb_row = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
    for (uint g = sg; g < G; g += KS) {
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        if (qscheme_is_q4_g64(FC_HP_QS0)) {
            HC_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HP_ALIGNED16);
                sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
                bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g)) - 1024.0f * sc0[t];
            }
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = ok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = ok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = ok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = ok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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

        if (qscheme_is_q4_g64(FC_HP_QS0)) {
            HC_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint2 wq = wq0[t];
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc0[t][0] = fma(sc0[t], C.thread_elements()[0], fma(bi0[t], s0, acc0[t][0]));
                acc0[t][1] = fma(sc0[t], C.thread_elements()[1], fma(bi0[t], s1, acc0[t][1]));
            }
        } else {
            HC_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                tfc_mma64_scheme_m8(
                    W0 + ulong(n) * rb, S0 + ulong(n) * sb_row, B0 + ulong(n) * sb_row,
                    g, b, FC_HP_QS0, FC_HP_ALIGNED16, Bm, s0, s1, acc0[t][0], acc0[t][1]);
            }
        }
    }
    HC_UNROLL for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f;
            HC_UNROLL for (uint k = 0u; k < KS; ++k) v0 += red[k][t][r * 8u + m];
            Y[ulong(gm) * N + gn] = v0;
        }
    }
}

template [[host_name("tfc_ple_gemm_m8_tn2")]] kernel void tfc_ple_gemm_m8_impl<2u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcHpQmmParams&, uint2, uint, uint);
template [[host_name("tfc_ple_gemm_m8_tn4")]] kernel void tfc_ple_gemm_m8_impl<4u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcHpQmmParams&, uint2, uint, uint);

kernel void tfc_ple_tiled_q4_store(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half*  X [[buffer(3)]],
    device float*       Y [[buffer(4)]],
    constant TfcHpQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HP_DIM_N, K = FC_HP_DIM_K;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= N) return;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < p.M;
    const device half* ap = X + ulong(aok ? (m0 + lr) : 0u) * K + lc;
    const ulong wrow = ulong(n0 + lr);
    const device uchar* wp = W + wrow * (K >> 1u) + (lc >> 1u);
    const device uchar* sp = S + wrow * (K >> 6u) * 2u;
    const device uchar* bp = B + wrow * (K >> 6u) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (!qscheme_is_q4_g64(FC_HP_QS0)) {
        const ulong rb = qscheme_row_bytes(K, FC_HP_QS0);
        const ulong sb_row = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
        const device uchar* rw = W + wrow * rb;
        const device uchar* rs = S + wrow * sb_row;
        const device uchar* rbi = B + wrow * sb_row;
        {
            threadgroup uint4* a4 = (threadgroup uint4*)(&sA[0][lr][lc]);
            if (aok) { const device uint4* xp = (const device uint4*)ap; a4[0] = xp[0]; a4[1] = xp[1]; }
            else { a4[0] = uint4(0u); a4[1] = uint4(0u); }
            tfc_dequant16_to_tg(rw, rs, rbi, lc, FC_HP_QS0, FC_HP_ALIGNED16, (threadgroup half4*)(&sB[0][lr][lc]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u, buf = 0u; k0 < K; k0 += 32u, buf ^= 1u) {
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < K;
            if (has_nxt) {
                const uint nb = buf ^ 1u;
                threadgroup uint4* a4 = (threadgroup uint4*)(&sA[nb][lr][lc]);
                if (aok) { const device uint4* xp = (const device uint4*)(ap + k_nxt); a4[0] = xp[0]; a4[1] = xp[1]; }
                else { a4[0] = uint4(0u); a4[1] = uint4(0u); }
                tfc_dequant16_to_tg(rw, rs, rbi, k_nxt + lc, FC_HP_QS0, FC_HP_ALIGNED16, (threadgroup half4*)(&sB[nb][lr][lc]));
            }
            HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], bm[4];
                HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[buf][sg_n + 8u * j][kk], 32u, ulong2(0, 0), true);
                HC_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  &sA[buf][sg_m + 8u * i][kk], 32u);
                HC_UNROLL for (uint i = 0u; i < 4u; ++i)
                    HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
            }
            if (has_nxt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
    uint2 wq = hc_w8(wp, FC_HP_ALIGNED16);
    float sc = hc_bf(sp), bi = hc_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

#define PLE_T64_STORE(ST) do { \
        const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
        threadgroup half4* d = (threadgroup half4*)(&sB[(ST)][lr][lc]); \
        HC_UNROLL for (uint w = 0u; w < 2u; ++w) { \
            const uint u = (w == 0u) ? wq.x : wq.y; \
            const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x); \
            d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y); \
        } \
        threadgroup uint4* a4 = (threadgroup uint4*)(&sA[(ST)][lr][lc]); \
        a4[0] = xa0; a4[1] = xa1; \
    } while (0)
#define PLE_T64_MMA(ST) do { \
        HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[(ST)][sg_n + 8u * j][kk], 32u, ulong2(0, 0), true); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  &sA[(ST)][sg_m + 8u * i][kk], 32u); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) \
                HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } while (0)

    PLE_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        PLE_T64_MMA(0u);
        PLE_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < K;
        if (nxt) {
            wq = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
            sc = hc_bf(sp + (k2 >> 6u) * 2u);
            bi = hc_bf(bp + (k2 >> 6u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        PLE_T64_MMA(1u);
        if (nxt) {
            PLE_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#undef PLE_T64_STORE
#undef PLE_T64_MMA
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * N;
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
                const uint gn0 = n0 + sg_n + 8u * j + fn;
                *(device float2*)(yr + gn0) = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// ============================================================================
// 2. HyperConnections Tile, Inject & Reduce
// ============================================================================
kernel void tfc_hc_tile(
    const device float4* E [[buffer(0)]],
    device float4*       H [[buffer(1)]],
    constant uint&       M [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint D4 = FC_HP_DIM_D >> 2u, HC = FC_HP_HC;
    const uint m = i / (HC * D4);
    if (m >= M) return;
    H[i] = E[m * D4 + i % D4];
}

kernel void tfc_hc_inject(
    device float4*       H   [[buffer(0)]],
    const device float4* Y   [[buffer(1)]],
    const device float*  INJ [[buffer(2)]],
    constant uint&       M   [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint D4 = FC_HP_DIM_D >> 2u, HC = FC_HP_HC;
    const uint ms = i / D4, m = ms / HC;
    if (m >= M) return;
    H[i] = H[i] + Y[m * D4 + i % D4] * INJ[ms];
}

kernel void tfc_hc_reduce(
    const device float* P   [[buffer(0)]],
    device half*        OUT [[buffer(1)]],
    constant uint2&     msk [[buffer(2)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint n = msk.x * R, ol = tid & 31u, o = tg * 32u + ol, p = tid >> 5u;
    float v = 0.0f;
    if (o < n)
        for (uint z = p; z < msk.y; z += 8u) v += P[ulong(z) * n + o];
    threadgroup float red[8][32];
    red[p][ol] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p == 0u && o < n) {
        float t = 0.0f;
        for (uint q = 0u; q < 8u; ++q) t += red[q][ol];
        OUT[o] = half(hc_silu(t / float(HC)));
    }
}

// ============================================================================
// 3. HyperConnections Small-M Path (DOWNV 1..4 & UPV 1..4)
// ============================================================================
template <uint MR, bool COMBINE>
kernel void tfc_hc_downv_impl(
    const device uchar* W    [[buffer(0)]],
    const device uchar* S    [[buffer(1)]],
    const device uchar* B    [[buffer(2)]],
    const device float* H    [[buffer(3)]],
    const device uchar* WN   [[buffer(4)]],
    device float*       A    [[buffer(5)]],
    device float*       RINV [[buffer(6)]],
    device float*       INJ  [[buffer(7)]],
    constant float&     eps  [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint RB = 4u, SPS = 4u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (COMBINE ? HC : 0u);
    const uint K = HC * D, KB = K >> 1u, G = K >> 6u, SPAN = D / SPS;
    const uint s = sg / SPS, part = sg % SPS, j0 = tg * RB;
    float acc[RB][MR], ss[MR];
    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
        ss[m] = 0.0f;
        HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) acc[jj][m] = 0.0f;
    }

    const ulong rb = qscheme_row_bytes(K, FC_HP_QS0);
    const ulong sb_row = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
    if (MR == 1u && (SPAN % 1024u) == 0u) {
        const uint IT = SPAN / 1024u;
        for (uint it = 0u; it < IT; ++it) {
            const uint k = s * D + part * SPAN + it * 1024u + lane * 32u;
            float4 x[8];
            float4 s4 = float4(0.0f);
            float ss_loc = 0.0f;
            const device float4* hp = (const device float4*)(H + k);
            HC_UNROLL for (uint t = 0u; t < 8u; ++t) {
                const float4 h = hp[t];
                ss_loc += dot(h, h);
                const float4 hw = h * hc_bf4(WN + 2u * k + t * 8u);
                x[t] = hw;
                s4 += hw;
            }
            ss[0] += ss_loc;
            const float xs = (s4.x + s4.y) + (s4.z + s4.w);
            HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) {
                const uint row = j0 + jj;
                if (row >= N) break;
                if (qscheme_is_q4_g64(FC_HP_QS0)) {
                    const uint4 q = hc_w16(W + ulong(row) * KB + (k >> 1u), FC_HP_ALIGNED16);
                    const float sc = hc_bf(S + (ulong(row) * G + (k >> 6u)) * 2u);
                    const float bi = hc_bf(B + (ulong(row) * G + (k >> 6u)) * 2u);
                    const uint ws[4] = {q.x, q.y, q.z, q.w};
                    float4 a0 = float4(0.0f), a1 = float4(0.0f);
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        a0 = fma(float4(lo), x[2u * wi], a0);
                        a1 = fma(float4(hi), x[2u * wi + 1u], a1);
                    }
                    const float4 dp = a0 + a1;
                    acc[jj][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs, acc[jj][0]));
                } else {
                    acc[jj][0] += tfc_dot32_scheme_f4(
                        W + ulong(row) * rb, S + ulong(row) * sb_row, B + ulong(row) * sb_row,
                        k, FC_HP_QS0, FC_HP_ALIGNED16, x, xs);
                }
            }
        }
    } else {
        const uint IT = SPAN / 512u;
        for (uint it = 0u; it < IT; ++it) {
            const uint k = s * D + part * SPAN + it * 512u + lane * 16u;
            float4 x[MR][4];
            float xs[MR];
            const float4 w0 = hc_bf4(WN + 2u * k), w1 = hc_bf4(WN + 2u * k + 8u),
                         w2 = hc_bf4(WN + 2u * k + 16u), w3 = hc_bf4(WN + 2u * k + 24u);
            HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                const device float4* hp = (const device float4*)(H + m * K + k);
                const float4 h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
                ss[m] += (dot(h0, h0) + dot(h1, h1)) + (dot(h2, h2) + dot(h3, h3));
                const float4 hw0 = h0 * w0, hw1 = h1 * w1, hw2 = h2 * w2, hw3 = h3 * w3;
                x[m][0] = hw0; x[m][1] = hw1; x[m][2] = hw2; x[m][3] = hw3;
                const float4 sm = (hw0 + hw1) + (hw2 + hw3);
                xs[m] = (sm.x + sm.y) + (sm.z + sm.w);
            }
            HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) {
                const uint row = j0 + jj;
                if (row >= N) break;
                if (qscheme_is_q4_g64(FC_HP_QS0)) {
                    const uint2 q = hc_w8(W + ulong(row) * KB + (k >> 1u), FC_HP_ALIGNED16);
                    const float sc = hc_bf(S + (ulong(row) * G + (k >> 6u)) * 2u);
                    const float bi = hc_bf(B + (ulong(row) * G + (k >> 6u)) * 2u);
                    half4 q0, q1, q2, q3;
                    hc_u8h(q.x, q0, q1); hc_u8h(q.y, q2, q3);
                    const float4 f0 = float4(q0), f1 = float4(q1), f2 = float4(q2), f3 = float4(q3);
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        const float4 a0 = fma(f0, x[m][0], f2 * x[m][2]);
                        const float4 a1 = fma(f1, x[m][1], f3 * x[m][3]);
                        const float4 dp = a0 + a1;
                        acc[jj][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs[m], acc[jj][m]));
                    }
                } else {
                    half4 q0, q1, q2, q3;
                    tfc_unpack16_codes_h4(W + ulong(row) * rb, k, FC_HP_QS0, FC_HP_ALIGNED16, q0, q1, q2, q3);
                    const float4 f0 = float4(q0), f1 = float4(q1), f2 = float4(q2), f3 = float4(q3);
                    float sc = 1.0f, bi = 0.0f;
                    if (!qscheme_is_unquant(FC_HP_QS0)) {
                        const uint gi = qscheme_group_idx(k, FC_HP_QS0);
                        sc = hc_bf(S + ulong(row) * sb_row + ulong(gi) * 2ul);
                        bi = hc_bf(B + ulong(row) * sb_row + ulong(gi) * 2ul);
                    }
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        const float4 a0 = fma(f0, x[m][0], f2 * x[m][2]);
                        const float4 a1 = fma(f1, x[m][1], f3 * x[m][3]);
                        const float4 dp = a0 + a1;
                        const float raw = (dp.x + dp.y) + (dp.z + dp.w);
                        acc[jj][m] = qscheme_is_unquant(FC_HP_QS0) ? (acc[jj][m] + raw) : fma(sc, raw, fma(bi, xs[m], acc[jj][m]));
                    }
                }
            }
        }
    }

    threadgroup float P[32][RB][MR];
    threadgroup float SS[32][MR];
    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
        const float v = simd_sum(ss[m]);
        if (lane == 0u) SS[sg][m] = v;
        HC_UNROLL for (uint jj = 0u; jj < RB; ++jj) {
            const float a = simd_sum(acc[jj][m]);
            if (lane == 0u) P[sg][jj][m] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RB * MR) {
        const uint jj = tid / MR, m = tid % MR, row = j0 + jj;
        if (row < N) {
            float tv = 0.0f;
            for (uint s2 = 0u; s2 < HC; ++s2) {
                float sq = 0.0f, pv = 0.0f;
                for (uint p = 0u; p < SPS; ++p) { sq += SS[s2 * SPS + p][m]; pv += P[s2 * SPS + p][jj][m]; }
                tv += rsqrt(sq / float(D) + eps) * pv;
            }
            if (row < R) A[m * R + row] = hc_silu(tv / float(HC));
            else if (COMBINE) INJ[m * HC + row - R] = 2.0f * hc_sigmoid(tv / float(HC));
        }
    }
    if (tg == 0u && tid < HC * MR) {
        const uint m = tid / HC, s2 = tid % HC;
        float sq = 0.0f;
        for (uint p = 0u; p < SPS; ++p) sq += SS[s2 * SPS + p][m];
        RINV[m * HC + s2] = rsqrt(sq / float(D) + eps);
    }
}

#define INST_HC_DOWNV(MR) \
    template [[host_name("tfc_hc_downv_c" #MR)]] kernel void tfc_hc_downv_impl<MR##u, true> (const device uchar*, const device uchar*, const device uchar*, const device float*, const device uchar*, device float*, device float*, device float*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_downv_f" #MR)]] kernel void tfc_hc_downv_impl<MR##u, false>(const device uchar*, const device uchar*, const device uchar*, const device float*, const device uchar*, device float*, device float*, device float*, constant float&, uint, uint, uint, uint)

INST_HC_DOWNV(1);
INST_HC_DOWNV(2);
INST_HC_DOWNV(3);
INST_HC_DOWNV(4);
#undef INST_HC_DOWNV

// Fast zero-barrier UPV (R <= 512, GPR = R / 32)
template <uint MR, uint HC_CAP>
kernel void tfc_hc_upv_gpr32_impl(
    const device uchar* W    [[buffer(0)]],
    const device uchar* S    [[buffer(1)]],
    const device uchar* B    [[buffer(2)]],
    const device float* A    [[buffer(3)]],
    const device float* H    [[buffer(4)]],
    const device uchar* WN   [[buffer(5)]],
    const device float* RINV [[buffer(6)]],
    device half*        X    [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NSG = 8u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint GPR = R >> 5u, G = R >> 6u, DPS = 32u / GPR, KB = R >> 1u, K = HC * D, R4 = R >> 2u;
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    float asum[MR];
    float u[HC_CAP][MR];
    const ulong rb = qscheme_row_bytes(R, FC_HP_QS0);
    const ulong sb_row = ulong(qscheme_groups(R, FC_HP_QS0)) * 2ul;
    const uint k_elem = q * 32u;
    if (MR == 1u) {
        float4 av[8];
        float4 a4 = float4(0.0f);
        const device float4* ap = (const device float4*)A + q * 8u;
        HC_UNROLL for (uint i = 0u; i < 8u; ++i) { const float4 v = ap[i]; av[i] = v; a4 += v; }
        asum[0] = (a4.x + a4.y) + (a4.z + a4.w);
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                if (qscheme_is_q4_g64(FC_HP_QS0)) {
                    const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                    const float sc = hc_bf(S + (row * G + (q >> 1u)) * 2u), bi = hc_bf(B + (row * G + (q >> 1u)) * 2u);
                    const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                    float4 a0 = float4(0.0f), a1 = float4(0.0f);
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        a0 = fma(float4(lo), av[2u * wi], a0);
                        a1 = fma(float4(hi), av[2u * wi + 1u], a1);
                    }
                    const float4 dp = a0 + a1;
                    u[s][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[0]);
                } else {
                    u[s][0] = tfc_dot32_scheme_f4(
                        W + row * rb, S + row * sb_row, B + row * sb_row,
                        k_elem, FC_HP_QS0, FC_HP_ALIGNED16, av, asum[0]);
                }
            }
        }
    } else if (MR <= 3u) {
        half4 av[MR][8];
        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
            float4 a4 = float4(0.0f);
            HC_UNROLL for (uint i = 0u; i < 8u; ++i) { const float4 v = ap[i]; av[m][i] = half4(v); a4 += v; }
            asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
        }
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                if (qscheme_is_q4_g64(FC_HP_QS0)) {
                    const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                    const float sc = hc_bf(S + (row * G + (q >> 1u)) * 2u), bi = hc_bf(B + (row * G + (q >> 1u)) * 2u);
                    const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                    float4 a0[MR], a1[MR];
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) { a0[m] = float4(0.0f); a1[m] = float4(0.0f); }
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        const float4 fl = float4(lo), fh = float4(hi);
                        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                            a0[m] = fma(fl, float4(av[m][2u * wi]), a0[m]);
                            a1[m] = fma(fh, float4(av[m][2u * wi + 1u]), a1[m]);
                        }
                    }
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        const float4 dp = a0[m] + a1[m];
                        u[s][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[m]);
                    }
                } else {
                    const device uchar* rw = W + row * rb;
                    half4 c0, c1, c2, c3, c4, c5, c6, c7;
                    tfc_unpack16_codes_h4(rw, k_elem,       FC_HP_QS0, FC_HP_ALIGNED16, c0, c1, c2, c3);
                    tfc_unpack16_codes_h4(rw, k_elem + 16u, FC_HP_QS0, FC_HP_ALIGNED16, c4, c5, c6, c7);
                    float sc = 1.0f, bi = 0.0f;
                    if (!qscheme_is_unquant(FC_HP_QS0)) {
                        const uint gi = qscheme_group_idx(k_elem, FC_HP_QS0);
                        sc = hc_bf(S + row * sb_row + ulong(gi) * 2ul);
                        bi = hc_bf(B + row * sb_row + ulong(gi) * 2ul);
                    }
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        const float4 dp = fma(float4(c0), float4(av[m][0]), float4(c1) * float4(av[m][1]))
                                        + fma(float4(c2), float4(av[m][2]), float4(c3) * float4(av[m][3]))
                                        + fma(float4(c4), float4(av[m][4]), float4(c5) * float4(av[m][5]))
                                        + fma(float4(c6), float4(av[m][6]), float4(c7) * float4(av[m][7]));
                        const float raw = (dp.x + dp.y) + (dp.z + dp.w);
                        u[s][m] = qscheme_is_unquant(FC_HP_QS0) ? raw : fma(sc, raw, bi * asum[m]);
                    }
                }
            }
        }
    } else {
        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
            float4 a4 = float4(0.0f);
            HC_UNROLL for (uint i = 0u; i < 8u; ++i) a4 += ap[i];
            asum[m] = (a4.x + a4.y) + (a4.z + a4.w);
        }
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                if (qscheme_is_q4_g64(FC_HP_QS0)) {
                    const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                    const float sc = hc_bf(S + (row * G + (q >> 1u)) * 2u), bi = hc_bf(B + (row * G + (q >> 1u)) * 2u);
                    const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                    float dp[MR];
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) dp[m] = 0.0f;
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        const float4 fl = float4(lo), fh = float4(hi);
                        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
                            dp[m] += dot(fl, ap[2u * wi]) + dot(fh, ap[2u * wi + 1u]);
                        }
                    }
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) u[s][m] = fma(sc, dp[m], bi * asum[m]);
                } else {
                    const device uchar* rw = W + row * rb;
                    half4 c0, c1, c2, c3, c4, c5, c6, c7;
                    tfc_unpack16_codes_h4(rw, k_elem,       FC_HP_QS0, FC_HP_ALIGNED16, c0, c1, c2, c3);
                    tfc_unpack16_codes_h4(rw, k_elem + 16u, FC_HP_QS0, FC_HP_ALIGNED16, c4, c5, c6, c7);
                    float sc = 1.0f, bi = 0.0f;
                    if (!qscheme_is_unquant(FC_HP_QS0)) {
                        const uint gi = qscheme_group_idx(k_elem, FC_HP_QS0);
                        sc = hc_bf(S + row * sb_row + ulong(gi) * 2ul);
                        bi = hc_bf(B + row * sb_row + ulong(gi) * 2ul);
                    }
                    HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                        const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
                        const float4 dp = fma(float4(c0), ap[0], float4(c1) * ap[1]) + fma(float4(c2), ap[2], float4(c3) * ap[3])
                                        + fma(float4(c4), ap[4], float4(c5) * ap[5]) + fma(float4(c6), ap[6], float4(c7) * ap[7]);
                        const float raw = (dp.x + dp.y) + (dp.z + dp.w);
                        u[s][m] = qscheme_is_unquant(FC_HP_QS0) ? raw : fma(sc, raw, bi * asum[m]);
                    }
                }
            }
        }
    }
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s)
        if (s < HC)
            HC_UNROLL for (uint m = 0u; m < MR; ++m)
                for (uint off = 1u; off < GPR; off <<= 1u) u[s][m] += simd_shuffle_xor(u[s][m], off);

    if (MR == 1u) {
        if (q == 0u) {
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
                if (s < HC) {
                    const uint k = s * D + d;
                    acc += hc_sigmoid(u[s][0]) * ((H[k] * RINV[s]) * hc_bf(WN + 2u * k));
                }
            }
            X[d] = half(acc / float(HC));
        }
    } else if (MR <= GPR) {
        if (q < MR) {
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
                if (s < HC) {
                    const uint k = s * D + d;
                    acc += hc_sigmoid(u[s][q]) * ((H[q * K + k] * RINV[q * HC + s]) * hc_bf(WN + 2u * k));
                }
            }
            X[q * D + d] = half(acc / float(HC));
        }
    } else {
        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m % GPR != q) continue;
            float acc = 0.0f;
            HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
                if (s < HC) {
                    const uint k = s * D + d;
                    acc += hc_sigmoid(u[s][m]) * ((H[m * K + k] * RINV[m * HC + s]) * hc_bf(WN + 2u * k));
                }
            }
            X[m * D + d] = half(acc / float(HC));
        }
    }
}

#define INST_HC_UPV(MR) \
    template [[host_name("tfc_hc_upv_m" #MR "_hc4")]] kernel void tfc_hc_upv_gpr32_impl<MR##u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device float*, const device float*, const device uchar*, const device float*, device half*, uint, uint, uint); \
    template [[host_name("tfc_hc_upv_m" #MR "_hc8")]] kernel void tfc_hc_upv_gpr32_impl<MR##u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device float*, const device float*, const device uchar*, const device float*, device half*, uint, uint, uint)

INST_HC_UPV(1);
INST_HC_UPV(2);
INST_HC_UPV(3);
INST_HC_UPV(4);
#undef INST_HC_UPV

// ============================================================================
// 4. HyperConnections Large-M Norms & M=3..8 Norms
// ============================================================================
template <uint NI, bool COMBINE, uint HC_CAP>
kernel void tfc_hc_norm_impl(
    const device float* H    [[buffer(0)]],
    const device uchar* WN   [[buffer(1)]],
    const device uchar* W    [[buffer(2)]],
    const device uchar* S    [[buffer(3)]],
    const device uchar* B    [[buffer(4)]],
    device half*        NO   [[buffer(5)]],
    device float*       RINV [[buffer(6)]],
    device float*       INJ  [[buffer(7)]],
    constant float&     eps  [[buffer(8)]],
    uint m    [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KB = K >> 1u, G = K >> 6u;
    const device float4* h4 = (const device float4*)(H + ulong(m) * K);
    float4 v[NI];
    float ss[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) ss[s] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (K >> 2u)) {
            v[i] = h4[idx];
            ss[(i * 1024u) / D] += dot(v[i], v[i]);
        } else {
            v[i] = float4(0.0f);
        }
    }
    threadgroup float red[HC_CAP][8];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            const float x = simd_sum(ss[s]);
            if (lane == 0u) red[s][sg] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rinv[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            float x = 0.0f;
            for (uint g = 0u; g < 8u; ++g) x += red[s][g];
            rinv[s] = rsqrt(x / float(D) + eps);
            if (t == s) RINV[m * HC + s] = rinv[s];
        } else {
            rinv[s] = 0.0f;
        }
    }
    float ij[HC_CAP];
    HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) ij[j] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint k = i * 1024u + t * 4u;
        if (k < K) {
            const float4 n = (v[i] * rinv[(i * 1024u) / D]) * hc_bf4(WN + 2u * k);
            *(device half4*)(NO + ulong(m) * K + k) = half4(n);
            if (COMBINE) {
                const float nsum = (n.x + n.y) + (n.z + n.w);
                const ulong rb = qscheme_row_bytes(K, FC_HP_QS0);
                const ulong sb_row = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
                HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
                    if (j < HC) {
                        const ulong row = ulong(R + j);
                        if (qscheme_is_q4_g64(FC_HP_QS0)) {
                            const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + (k >> 1u)))));
                            const float sc = hc_bf(S + (row * G + (k >> 6u)) * 2u), bi = hc_bf(B + (row * G + (k >> 6u)) * 2u);
                            ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
                        } else {
                            const float4 qv = tfc_unpack4_codes_f4(W + row * rb, k, FC_HP_QS0);
                            if (qscheme_is_unquant(FC_HP_QS0)) {
                                ij[j] += dot(qv, n);
                            } else {
                                const uint gi = qscheme_group_idx(k, FC_HP_QS0);
                                const float sc = hc_bf(S + row * sb_row + ulong(gi) * 2ul);
                                const float bi = hc_bf(B + row * sb_row + ulong(gi) * 2ul);
                                ij[j] += sc * dot(qv, n) + bi * nsum;
                            }
                        }
                    }
                }
            }
        }
    }
    if (COMBINE) {
        threadgroup float red2[HC_CAP][8];
        HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
            if (j < HC) {
                const float val = simd_sum(ij[j]);
                if (lane == 0u) red2[j][sg] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < HC) {
            float val = 0.0f;
            for (uint g = 0u; g < 8u; ++g) val += red2[t][g];
            INJ[m * HC + t] = 2.0f * hc_sigmoid(val / float(HC));
        }
    }
}

template <uint NI, uint HC_CAP>
kernel void tfc_hc_norm_ci_impl(
    device float*       H    [[buffer(0)]],
    const device uchar* WN   [[buffer(1)]],
    const device uchar* W    [[buffer(2)]],
    const device uchar* S    [[buffer(3)]],
    const device uchar* B    [[buffer(4)]],
    device half*        NO   [[buffer(5)]],
    device float*       RINV [[buffer(6)]],
    device float*       INJ  [[buffer(7)]],
    constant float&     eps  [[buffer(8)]],
    const device float* Y    [[buffer(9)]],
    uint m    [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K = HC * D, KB = K >> 1u, G = K >> 6u;
    device float4* h4 = (device float4*)(H + ulong(m) * K);
    float ip[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) ip[s] = (s < HC) ? INJ[m * HC + s] : 0.0f;
    float4 v[NI];
    float ss[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) ss[s] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint kk = i * 1024u + t * 4u;
        if (kk < K) {
            const uint st = (i * 1024u) / D;
            v[i] = h4[i * 256u + t] + *(const device float4*)(Y + ulong(m) * D + (kk % D)) * ip[st];
            h4[i * 256u + t] = v[i];
            ss[st] += dot(v[i], v[i]);
        } else {
            v[i] = float4(0.0f);
        }
    }
    threadgroup float red[HC_CAP][8];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            const float x = simd_sum(ss[s]);
            if (lane == 0u) red[s][sg] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rinv[HC_CAP];
    HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
        if (s < HC) {
            float x = 0.0f;
            for (uint g = 0u; g < 8u; ++g) x += red[s][g];
            rinv[s] = rsqrt(x / float(D) + eps);
            if (t == s) RINV[m * HC + s] = rinv[s];
        } else {
            rinv[s] = 0.0f;
        }
    }
    float ij[HC_CAP];
    HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) ij[j] = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint k = i * 1024u + t * 4u;
        if (k < K) {
            const float4 n = (v[i] * rinv[(i * 1024u) / D]) * hc_bf4(WN + 2u * k);
            *(device half4*)(NO + ulong(m) * K + k) = half4(n);
            const float nsum = (n.x + n.y) + (n.z + n.w);
            const ulong rb = qscheme_row_bytes(K, FC_HP_QS0);
            const ulong sb_row = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
            HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
                if (j < HC) {
                    const ulong row = ulong(R + j);
                    if (qscheme_is_q4_g64(FC_HP_QS0)) {
                        const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + (k >> 1u)))));
                        const float sc = hc_bf(S + (row * G + (k >> 6u)) * 2u), bi = hc_bf(B + (row * G + (k >> 6u)) * 2u);
                        ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
                    } else {
                        const float4 qv = tfc_unpack4_codes_f4(W + row * rb, k, FC_HP_QS0);
                        if (qscheme_is_unquant(FC_HP_QS0)) {
                            ij[j] += dot(qv, n);
                        } else {
                            const uint gi = qscheme_group_idx(k, FC_HP_QS0);
                            const float sc = hc_bf(S + row * sb_row + ulong(gi) * 2ul);
                            const float bi = hc_bf(B + row * sb_row + ulong(gi) * 2ul);
                            ij[j] += sc * dot(qv, n) + bi * nsum;
                        }
                    }
                }
            }
        }
    }
    threadgroup float red2[HC_CAP][8];
    HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
        if (j < HC) {
            const float val = simd_sum(ij[j]);
            if (lane == 0u) red2[j][sg] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < HC) {
        float val = 0.0f;
        for (uint g = 0u; g < 8u; ++g) val += red2[t][g];
        INJ[m * HC + t] = 2.0f * hc_sigmoid(val / float(HC));
    }
}

#define INST_HC_NORM(NI) \
    template [[host_name("tfc_hc_norm_c_ni" #NI)]]  kernel void tfc_hc_norm_impl<NI##u, true, 8u> (const device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, device float*, device float*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_norm_f_ni" #NI)]]  kernel void tfc_hc_norm_impl<NI##u, false, 8u>(const device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, device float*, device float*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_norm_ci_ni" #NI)]] kernel void tfc_hc_norm_ci_impl<NI##u, 8u>     (device float*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, device float*, device float*, constant float&, const device float*, uint, uint, uint, uint)

INST_HC_NORM(8);
INST_HC_NORM(16);
INST_HC_NORM(32);
#undef INST_HC_NORM

template <uint NI>
kernel void tfc_hc_norm_m8_impl(
    const device float* H   [[buffer(0)]],
    const device uchar* WN  [[buffer(1)]],
    device half*        NO  [[buffer(2)]],
    constant float&     eps [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC;
    const uint m = tg / HC, st = tg % HC;
    const ulong base = (ulong(m) * HC + st) * D;
    const device float4* h4 = (const device float4*)(H + base);
    float4 v[NI];
    float ss = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) { v[i] = h4[idx]; ss += dot(v[i], v[i]); }
        else v[i] = float4(0.0f);
    }
    threadgroup float red[8];
    const float ssg = simd_sum(ss);
    if (lane == 0u) red[sg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float ri = rsqrt(tot / float(D) + eps);
    device half4* n4 = (device half4*)(NO + base);
    const device uchar* wns = WN + ulong(st) * D * 2u;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) n4[idx] = half4((v[i] * ri) * hc_bf4(wns + idx * 8u));
    }
}

template <uint NI>
kernel void tfc_hc_norm_ci8_impl(
    device float*       H   [[buffer(0)]],
    const device uchar* WN  [[buffer(1)]],
    device half*        NO  [[buffer(2)]],
    constant float&     eps [[buffer(3)]],
    const device float* Y   [[buffer(4)]],
    const device float* INJ [[buffer(5)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint t    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC;
    const uint m = tg / HC, st = tg % HC;
    const ulong base = (ulong(m) * HC + st) * D;
    device float4* h4 = (device float4*)(H + base);
    const float ip = INJ[ulong(m) * HC + st];
    const device float4* y4 = (const device float4*)(Y + ulong(m) * D);
    float4 v[NI];
    float ss = 0.0f;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) {
            v[i] = h4[idx] + y4[idx] * ip;
            h4[idx] = v[i];
            ss += dot(v[i], v[i]);
        } else {
            v[i] = float4(0.0f);
        }
    }
    threadgroup float red[8];
    const float ssg = simd_sum(ss);
    if (lane == 0u) red[sg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float ri = rsqrt(tot / float(D) + eps);
    device half4* n4 = (device half4*)(NO + base);
    const device uchar* wns = WN + ulong(st) * D * 2u;
    HC_UNROLL for (uint i = 0u; i < NI; ++i) {
        const uint idx = i * 256u + t;
        if (idx < (D >> 2u)) n4[idx] = half4((v[i] * ri) * hc_bf4(wns + idx * 8u));
    }
}

#define INST_HC_NORM8(NI) \
    template [[host_name("tfc_hc_norm_m8_ni" #NI)]]  kernel void tfc_hc_norm_m8_impl<NI##u> (const device float*, const device uchar*, device half*, constant float&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_norm_ci8_ni" #NI)]] kernel void tfc_hc_norm_ci8_impl<NI##u>(device float*, const device uchar*, device half*, constant float&, const device float*, const device float*, uint, uint, uint, uint)

INST_HC_NORM8(2);
INST_HC_NORM8(4);
INST_HC_NORM8(8);
#undef INST_HC_NORM8

// ============================================================================
// 5. HyperConnections M=3..8 Register-MMA Down & Up
// ============================================================================
kernel void tfc_hc_down_m8(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  NO  [[buffer(3)]],
    device half*        A   [[buffer(4)]],
    device float*       INJ [[buffer(5)]],
    constant uint&      M   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, KW = K >> 3u, KG = K >> 6u;
    constexpr uint KS = 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, n = min(n0 + fm, N - 1u);
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = NO + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = NO + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    const ulong rb = qscheme_row_bytes(K, FC_HP_QS0);
    const ulong sb_row = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
    for (uint g = sg; g < KG; g += KS) {
        uint2 wq = uint2(0u);
        float sc = 0.0f, bi = 0.0f;
        if (qscheme_is_q4_g64(FC_HP_QS0)) {
            wq = hc_w8(W + (ulong(n) * KW + 8u * g + 2u * b) * 4u, FC_HP_ALIGNED16);
            sc = hc_bf(S + (ulong(n) * KG + g) * 2u);
            bi = hc_bf(B + (ulong(n) * KG + g) * 2u) - 1024.0f * sc;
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
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        if (qscheme_is_q4_g64(FC_HP_QS0)) {
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 Am;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                }
            }
            acc0 = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0));
            acc1 = fma(sc, C.thread_elements()[1], fma(bi, s1, acc1));
        } else {
            tfc_mma64_scheme_m8(
                W + ulong(n) * rb, S + ulong(n) * sb_row, B + ulong(n) * sb_row,
                g, b, FC_HP_QS0, FC_HP_ALIGNED16, Bm, s0, s1, acc0, acc1);
        }
    }
    threadgroup float red[KS][65];
    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            HC_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][r * 8u + m];
            if (gn < R) A[ulong(m) * R + gn] = half(hc_silu(v / float(HC)));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(v / float(HC));
        }
    }
}

template <uint KS, uint HC_CAP>
kernel void tfc_hc_up_m8_impl(
    const device uchar* W  [[buffer(0)]],
    const device uchar* S  [[buffer(1)]],
    const device uchar* B  [[buffer(2)]],
    const device half*  A  [[buffer(3)]],
    const device half*  NO [[buffer(4)]],
    device half*        X  [[buffer(5)]],
    constant uint&      M  [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KW = R >> 3u, KG = R >> 6u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    float acc[HC_CAP][2];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) { acc[st][0] = 0.0f; acc[st][1] = 0.0f; }
    const ulong rb = qscheme_row_bytes(R, FC_HP_QS0);
    const ulong sb_row = ulong(qscheme_groups(R, FC_HP_QS0)) * 2ul;
    for (uint g = sg; g < KG; g += KS) {
        uint2 wqs[HC_CAP];
        float scs[HC_CAP], bis[HC_CAP];
        if (qscheme_is_q4_g64(FC_HP_QS0)) {
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    const ulong row = ulong(st) * D + d0 + fm;
                    wqs[st] = hc_w8(W + (row * KW + 8u * g + 2u * b) * 4u, FC_HP_ALIGNED16);
                    scs[st] = hc_bf(S + (row * KG + g) * 2u);
                    bis[st] = hc_bf(B + (row * KG + g) * 2u) - 1024.0f * scs[st];
                }
            }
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
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        if (qscheme_is_q4_g64(FC_HP_QS0)) {
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    const uint2 wq = wqs[st];
                    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                        const uint wv = (i == 0u) ? wq.x : wq.y;
                        HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                            simdgroup_half8x8 Am;
                            const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                            Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                            simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                        }
                    }
                    acc[st][0] = fma(scs[st], C.thread_elements()[0], fma(bis[st], s0, acc[st][0]));
                    acc[st][1] = fma(scs[st], C.thread_elements()[1], fma(bis[st], s1, acc[st][1]));
                }
            }
        } else {
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    const ulong row = ulong(st) * D + d0 + fm;
                    tfc_mma64_scheme_m8(
                        W + row * rb, S + row * sb_row, B + row * sb_row,
                        g, b, FC_HP_QS0, FC_HP_ALIGNED16, Bm, s0, s1, acc[st][0], acc[st][1]);
                }
            }
        }
    }
    threadgroup float red[KS][HC_CAP][65];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
        if (st < HC) {
            red[sg][st][fm * 8u + fn]      = acc[st][0];
            red[sg][st][fm * 8u + fn + 1u] = acc[st][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u; e += 32u * KS) {
        const uint m = e >> 3u, r = e & 7u;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    float u = 0.0f;
                    HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][r * 8u + m];
                    sum += hc_sigmoid(u) * float(NO[ulong(m) * K_H + ulong(st) * D + d]);
                }
            }
            X[ulong(m) * D + d] = half(sum / float(HC));
        }
    }
}

#define INST_HC_UP_M8(KS) \
    template [[host_name("tfc_hc_up_m8_ks" #KS "_hc4")]] kernel void tfc_hc_up_m8_impl<KS##u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint, uint); \
    template [[host_name("tfc_hc_up_m8_ks" #KS "_hc8")]] kernel void tfc_hc_up_m8_impl<KS##u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device half*, device half*, constant uint&, uint, uint, uint, uint)

INST_HC_UP_M8(1);
INST_HC_UP_M8(2);
INST_HC_UP_M8(4);
INST_HC_UP_M8(8);
#undef INST_HC_UP_M8

// Fused Norm + Tile288 Down (M=3..8): eliminates HC_NORM_M8 dispatch & barrier.
// Uses per-token per-group-64 dynamic max scaling before FP16 MMA (zero overflow/underflow for any H magnitude)
// and slab-major Tile288 layout ([ceil(N/32)][K/64][4] * 288 B).
kernel void tfc_hc_down_t288_m8(
    const device uchar* TILES [[buffer(0)]],
    const device float* H     [[buffer(1)]],
    const device uchar* WN    [[buffer(2)]],
    device half*        A     [[buffer(3)]],
    device float*       INJ   [[buffer(4)]],
    device float*       RINV  [[buffer(5)]],
    constant uint&      M     [[buffer(6)]],
    constant float&     eps   [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, KG = K >> 6u, DG = D >> 6u;
    constexpr uint SPS = 4u;
    const uint st = sg / SPS, part = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, slab = tgid >> 2u, tsub = tgid & 3u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    float acc0 = 0.0f, acc1 = 0.0f;
    float ss0 = 0.0f, ss1 = 0.0f;
    if (st < HC) {
        const device float* hr0 = H + ulong(m0ok ? fn : 0u) * K + ulong(st) * D;
        const device float* hr1 = H + ulong(m1ok ? (fn + 1u) : 0u) * K + ulong(st) * D;
        const device uchar* wns = WN + ulong(st) * D * 2u;
        for (uint lg = part; lg < DG; lg += SPS) {
            const uint g = st * DG + lg;
            const device uchar* tp = TILES + ((ulong(slab) * KG + g) * 4ul + tsub) * 288ul;
            const uint2 wq = ((const device uint2*)tp)[lane];
            const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
            const float sc = tfc_bf16f(sb_u.x);
            const float bi = tfc_bf16f(sb_u.y) - 1024.0f * sc;

            const uint kx = 64u * lg + 16u * sb + 4u * se;
            const float4 wn0 = hc_bf4(wns + kx * 2u);
            const float4 wn1 = hc_bf4(wns + (kx + 8u) * 2u);
            const float4 h0a = m0ok ? *(const device float4*)(hr0 + kx)      : float4(0.0f);
            const float4 h0b = m0ok ? *(const device float4*)(hr0 + kx + 8u) : float4(0.0f);
            const float4 h1a = m1ok ? *(const device float4*)(hr1 + kx)      : float4(0.0f);
            const float4 h1b = m1ok ? *(const device float4*)(hr1 + kx + 8u) : float4(0.0f);
            ss0 += dot(h0a, h0a) + dot(h0b, h0b);
            ss1 += dot(h1a, h1a) + dot(h1b, h1b);

            const float4 x0a = h0a * wn0, x0b = h0b * wn1;
            const float4 x1a = h1a * wn0, x1b = h1b * wn1;
            const float4 m0v = max(abs(x0a), abs(x0b));
            const float4 m1v = max(abs(x1a), abs(x1b));
            float mx0 = max(max(m0v.x, m0v.y), max(m0v.z, m0v.w));
            float mx1 = max(max(m1v.x, m1v.y), max(m1v.z, m1v.w));
            mx0 = max(mx0, simd_shuffle_xor(mx0, 2));  mx1 = max(mx1, simd_shuffle_xor(mx1, 2));
            mx0 = max(mx0, simd_shuffle_xor(mx0, 4));  mx1 = max(mx1, simd_shuffle_xor(mx1, 4));
            mx0 = max(mx0, simd_shuffle_xor(mx0, 16)); mx1 = max(mx1, simd_shuffle_xor(mx1, 16));
            const float gs0 = (mx0 > 1e-12f) ? mx0 : 1.0f;
            const float gs1 = (mx1 > 1e-12f) ? mx1 : 1.0f;
            const float igs0 = (mx0 > 1e-12f) ? (1.0f / mx0) : 0.0f;
            const float igs1 = (mx1 > 1e-12f) ? (1.0f / mx1) : 0.0f;
            const half4 a0 = half4(x0a * igs0), a1 = half4(x0b * igs0);
            const half4 c0 = half4(x1a * igs1), c1 = half4(x1b * igs1);
            // Sum the EXACT rounded FP16 inputs entering MMA so the +1024 nibble bias cancels bit-exactly.
            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

            simdgroup_half8x8 Bm[8];
            Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
            Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
            Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
            Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
            Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
            Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
            Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
            Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 Am;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                }
            }
            acc0 = fma(sc * gs0, C.thread_elements()[0], fma(bi * gs0, s0, acc0));
            acc1 = fma(sc * gs1, C.thread_elements()[1], fma(bi * gs1, s1, acc1));
        }
    }
    ss0 += simd_shuffle_xor(ss0, 2);  ss1 += simd_shuffle_xor(ss1, 2);
    ss0 += simd_shuffle_xor(ss0, 4);  ss1 += simd_shuffle_xor(ss1, 4);
    ss0 += simd_shuffle_xor(ss0, 16); ss1 += simd_shuffle_xor(ss1, 16);

    threadgroup float red[16][65];
    threadgroup float s_ss[4][SPS][8];
    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    if (st < HC && fm == 0u) {
        s_ss[st][part][fn]      = ss0;
        s_ss[st][part][fn + 1u] = ss1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint r = tid >> 3u, m = tid & 7u, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            for (uint s = 0u; s < HC; ++s) {
                const float sq = (s_ss[s][0][m] + s_ss[s][1][m]) + (s_ss[s][2][m] + s_ss[s][3][m]);
                const float ri = rsqrt(sq / float(D) + eps);
                const float pv = (red[s * SPS + 0u][r * 8u + m] + red[s * SPS + 1u][r * 8u + m])
                               + (red[s * SPS + 2u][r * 8u + m] + red[s * SPS + 3u][r * 8u + m]);
                v = fma(ri, pv, v);
                if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
            }
            if (gn < R) A[ulong(m) * R + gn] = half(hc_silu(v / float(HC)));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(v / float(HC));
        }
    }
}

template <uint KS, uint HC_CAP>
kernel void tfc_hc_up_t288_m8_impl(
    const device uchar* TILES [[buffer(0)]],
    const device half*  A     [[buffer(1)]],
    const device float* H     [[buffer(2)]],
    const device uchar* WN    [[buffer(3)]],
    const device float* RINV  [[buffer(4)]],
    device half*        X     [[buffer(5)]],
    constant uint&      M     [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KG = R >> 6u, D_SLABS = D >> 5u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u, d_slab = tgid >> 2u, tsub = tgid & 3u;
    const bool m0ok = fn < M, m1ok = (fn + 1u) < M;
    const device half* xr0 = A + ulong(m0ok ? fn : 0u) * R;
    const device half* xr1 = A + ulong(m1ok ? (fn + 1u) : 0u) * R;
    float acc[HC_CAP][2];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) { acc[st][0] = 0.0f; acc[st][1] = 0.0f; }
    for (uint g = sg; g < KG; g += KS) {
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
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong slab = ulong(st) * D_SLABS + d_slab;
                const device uchar* tp = TILES + ((slab * KG + g) * 4ul + tsub) * 288ul;
                const uint2 wq = ((const device uint2*)tp)[lane];
                const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
                const float sc = tfc_bf16f(sb_u.x), bi = tfc_bf16f(sb_u.y) - 1024.0f * sc;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 Am;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                    }
                }
                acc[st][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc[st][0]));
                acc[st][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc[st][1]));
            }
        }
    }
    threadgroup float red[KS][HC_CAP][65];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
        if (st < HC) {
            red[sg][st][fm * 8u + fn]      = acc[st][0];
            red[sg][st][fm * 8u + fn + 1u] = acc[st][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u; e += 32u * KS) {
        const uint m = e >> 3u, r = e & 7u;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    float u = 0.0f;
                    HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][r * 8u + m];
                    const float hn = (H[ulong(m) * K_H + ulong(st) * D + d] * RINV[m * HC + st])
                                   * hc_bf(WN + (ulong(st) * D + d) * 2u);
                    sum += hc_sigmoid(u) * hn;
                }
            }
            X[ulong(m) * D + d] = half(sum / float(HC));
        }
    }
}

template [[host_name("tfc_hc_up_t288_m8_ks4_hc4")]] kernel void tfc_hc_up_t288_m8_impl<4u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint, uint);
template [[host_name("tfc_hc_up_t288_m8_ks4_hc8")]] kernel void tfc_hc_up_t288_m8_impl<4u, 8u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint, uint, uint, uint);

// ============================================================================
// 6. HyperConnections Medium-M (16-row) & Large-M (64x64) Tiled GEMMs
// ============================================================================
kernel void tfc_hc_down_mm_s(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  A   [[buffer(3)]],
    device half*        OUT [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    device float*       P   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, BK = 64u, LDS = BK + 8u, CPR = BK / 8u;
    constexpr uint SGN = 4u, AP = 1u, BP = 2u, FM = 2u, FN = 1u;
    constexpr uint SMEM = (BM + BN) * LDS / 2u;
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N, K = HC * FC_HP_DIM_D, KB = K >> 1u, G = K >> 6u;
    const uint n0 = tgid.x * BN, m0 = tgid.y * BM;
    threadgroup float smem[SMEM];
    threadgroup half*  sA = (threadgroup half*)smem;
    threadgroup half*  sB = sA + BM * LDS;
    threadgroup float* sC = smem;
    const uint sm = (sg / SGN) * (FM * 8u), sn = (sg % SGN) * (FN * 8u);
    const uint kb = tgid.z * (K / n_tg.z), ke = kb + K / n_tg.z;

    simdgroup_float8x8 acc[FM][FN];
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 ra0[AP], ra1[AP];
    uint rq[BP]; float rs[BP], rb[BP];
    half4 rbd0[BP], rbd1[BP];
    const ulong q_rb = qscheme_row_bytes(K, FC_HP_QS0);
    const ulong q_sb = ulong(qscheme_groups(K, FC_HP_QS0)) * 2ul;
#define HC_DMS_LOAD(KX) do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u, gm = m0 + r; \
            if (gm < M) { const device half4* src = (const device half4*)(A + ulong(gm) * K + (KX) + cc); ra0[p] = src[0]; ra1[p] = src[1]; } \
            else { ra0[p] = half4(0.0h); ra1[p] = half4(0.0h); } \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            const ulong row = ulong(n0 + r); \
            if (qscheme_is_q4_g64(FC_HP_QS0)) { \
                rq[p] = hc_w4(W + row * KB + ((KX) >> 1u) + w * 4u, FC_HP_ALIGNED16); \
                rs[p] = hc_bf(S + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
                rb[p] = hc_bf(B + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
            } else { \
                const uint k_el = (KX) + w * 8u; \
                const float4 f0 = tfc_unpack4_codes_f4(W + row * q_rb, k_el,      FC_HP_QS0); \
                const float4 f1 = tfc_unpack4_codes_f4(W + row * q_rb, k_el + 4u, FC_HP_QS0); \
                if (qscheme_is_unquant(FC_HP_QS0)) { \
                    rbd0[p] = half4(f0); rbd1[p] = half4(f1); \
                } else { \
                    const uint gi = qscheme_group_idx(k_el, FC_HP_QS0); \
                    const float sc_ = hc_bf(S + row * q_sb + ulong(gi) * 2ul); \
                    const float bi_ = hc_bf(B + row * q_sb + ulong(gi) * 2ul); \
                    rbd0[p] = half4(fma(f0, float4(sc_), float4(bi_))); \
                    rbd1[p] = half4(fma(f1, float4(sc_), float4(bi_))); \
                } \
            } \
        } \
    } while (0)
#define HC_DMS_STORE() do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u; \
            *(threadgroup half4*)(sA + r * LDS + cc)      = ra0[p]; \
            *(threadgroup half4*)(sA + r * LDS + cc + 4u) = ra1[p]; \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            if (qscheme_is_q4_g64(FC_HP_QS0)) { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p]))); \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p]))); \
            } else { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = rbd0[p]; \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = rbd1[p]; \
            } \
        } \
    } while (0)

    HC_DMS_LOAD(kb);
    HC_DMS_STORE();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = kb; k0 < ke; k0 += BK) {
        const bool nxt = k0 + BK < ke;
        if (nxt) HC_DMS_LOAD(k0 + BK);
        HC_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[FM], b[FN];
            HC_UNROLL for (uint i = 0u; i < FM; ++i) simdgroup_load(a[i], sA + (sm + 8u * i) * LDS + kk, LDS);
            HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_load(b[j], sB + (sn + 8u * j) * LDS + kk, LDS, ulong2(0, 0), true);
            HC_UNROLL for (uint i = 0u; i < FM; ++i)
                HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) HC_DMS_STORE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef HC_DMS_LOAD
#undef HC_DMS_STORE
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_store(acc[i][j], sC + (sm + 8u * i) * BN + sn + 8u * j, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_tg.z == 1u) {
        for (uint c = tid; c < BM * BN; c += 128u) {
            const uint gm = m0 + c / BN;
            if (gm < M) OUT[ulong(gm) * R + n0 + c % BN] = half(hc_silu(sC[c] / float(HC)));
        }
    } else {
        for (uint c = tid; c < BM * BN; c += 128u) {
            const uint gm = m0 + c / BN;
            if (gm < M) P[(ulong(tgid.z) * M + gm) * R + n0 + c % BN] = sC[c];
        }
    }
}

template <uint HC_T>
kernel void tfc_hc_up_mm_s_impl(
    const device uchar* W    [[buffer(0)]],
    const device uchar* S    [[buffer(1)]],
    const device uchar* B    [[buffer(2)]],
    const device half*  A    [[buffer(3)]],
    const device float* H    [[buffer(4)]],
    const device uchar* WN   [[buffer(5)]],
    const device float* RINV [[buffer(6)]],
    device half*        X    [[buffer(7)]],
    constant uint&      M    [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BD = 8u, BN = HC_T * BD, BK = 64u, LDS = BK + 8u, CPR = BK / 8u;
    constexpr uint SGN = 4u, AP = 1u, BP = BN / 16u, FM = 2u, FN = BN / 32u;
    constexpr uint SMEM_AB = (BM + BN) * LDS / 2u, SMEM_C = BM * BN, SMEM = SMEM_AB > SMEM_C ? SMEM_AB : SMEM_C;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N, KH = HC * D, KB = R >> 1u, G = R >> 6u;
    const uint d0 = tgid.x * BD, m0 = tgid.y * BM;
    threadgroup float smem[SMEM];
    threadgroup half*  sA = (threadgroup half*)smem;
    threadgroup half*  sB = sA + BM * LDS;
    threadgroup float* sC = smem;
    const uint sm = (sg / SGN) * (FM * 8u), sn = (sg % SGN) * (FN * 8u);

    simdgroup_float8x8 acc[FM][FN];
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    half4 ra0[AP], ra1[AP];
    uint rq[BP]; float rs[BP], rb[BP];
    half4 rbd0[BP], rbd1[BP];
    const ulong q_rb = qscheme_row_bytes(R, FC_HP_QS0);
    const ulong q_sb = ulong(qscheme_groups(R, FC_HP_QS0)) * 2ul;
#define HC_UMS_LOAD(KX) do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u, gm = m0 + r; \
            if (gm < M) { const device half4* src = (const device half4*)(A + ulong(gm) * R + (KX) + cc); ra0[p] = src[0]; ra1[p] = src[1]; } \
            else { ra0[p] = half4(0.0h); ra1[p] = half4(0.0h); } \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            const uint hc_r = r / BD; \
            if (hc_r < HC) { \
                const ulong row = ulong(hc_r * D + d0 + (r % BD)); \
                if (qscheme_is_q4_g64(FC_HP_QS0)) { \
                    rq[p] = hc_w4(W + row * KB + ((KX) >> 1u) + w * 4u, FC_HP_ALIGNED16); \
                    rs[p] = hc_bf(S + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
                    rb[p] = hc_bf(B + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
                } else { \
                    const uint k_el = (KX) + w * 8u; \
                    const float4 f0 = tfc_unpack4_codes_f4(W + row * q_rb, k_el,      FC_HP_QS0); \
                    const float4 f1 = tfc_unpack4_codes_f4(W + row * q_rb, k_el + 4u, FC_HP_QS0); \
                    if (qscheme_is_unquant(FC_HP_QS0)) { \
                        rbd0[p] = half4(f0); rbd1[p] = half4(f1); \
                    } else { \
                        const uint gi = qscheme_group_idx(k_el, FC_HP_QS0); \
                        const float sc_ = hc_bf(S + row * q_sb + ulong(gi) * 2ul); \
                        const float bi_ = hc_bf(B + row * q_sb + ulong(gi) * 2ul); \
                        rbd0[p] = half4(fma(f0, float4(sc_), float4(bi_))); \
                        rbd1[p] = half4(fma(f1, float4(sc_), float4(bi_))); \
                    } \
                } \
            } else { \
                rq[p] = 0u; rs[p] = 0.0f; rb[p] = 0.0f; \
                rbd0[p] = half4(0.0h); rbd1[p] = half4(0.0h); \
            } \
        } \
    } while (0)
#define HC_UMS_STORE() do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u; \
            *(threadgroup half4*)(sA + r * LDS + cc)      = ra0[p]; \
            *(threadgroup half4*)(sA + r * LDS + cc + 4u) = ra1[p]; \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            if (qscheme_is_q4_g64(FC_HP_QS0)) { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p]))); \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p]))); \
            } else { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = rbd0[p]; \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = rbd1[p]; \
            } \
        } \
    } while (0)

    HC_UMS_LOAD(0u);
    HC_UMS_STORE();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < R; k0 += BK) {
        const bool nxt = k0 + BK < R;
        if (nxt) HC_UMS_LOAD(k0 + BK);
        HC_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a[FM], b[FN];
            HC_UNROLL for (uint i = 0u; i < FM; ++i) simdgroup_load(a[i], sA + (sm + 8u * i) * LDS + kk, LDS);
            HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_load(b[j], sB + (sn + 8u * j) * LDS + kk, LDS, ulong2(0, 0), true);
            HC_UNROLL for (uint i = 0u; i < FM; ++i)
                HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) HC_UMS_STORE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef HC_UMS_LOAD
#undef HC_UMS_STORE
    HC_UNROLL for (uint i = 0u; i < FM; ++i)
        HC_UNROLL for (uint j = 0u; j < FN; ++j) simdgroup_store(acc[i][j], sC + (sm + 8u * i) * BN + sn + 8u * j, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint OPT = (BM * BD + 127u) / 128u;
    float hn[OPT][HC_T];
    HC_UNROLL for (uint i = 0u; i < OPT; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        HC_UNROLL for (uint s = 0u; s < HC_T; ++s) {
            const uint k = s * D + d0 + dd;
            hn[i][s] = (c < BM * BD && gm < M && s < HC) ? ((H[ulong(gm) * KH + k] * RINV[gm * HC + s]) * hc_bf(WN + 2u * k)) : 0.0f;
        }
    }
    HC_UNROLL for (uint i = 0u; i < OPT; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (c >= BM * BD || gm >= M) continue;
        float sum = 0.0f;
        HC_UNROLL for (uint s = 0u; s < HC_T; ++s)
            if (s < HC) sum += hc_sigmoid(sC[r * BN + s * BD + dd]) * hn[i][s];
        X[ulong(gm) * D + d0 + dd] = half(sum / float(HC));
    }
}

template [[host_name("tfc_hc_up_mm_s_hc4")]] kernel void tfc_hc_up_mm_s_impl<4u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint3, uint, uint);
template [[host_name("tfc_hc_up_mm_s_hc8")]] kernel void tfc_hc_up_mm_s_impl<8u>(const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, uint3, uint, uint);

kernel void tfc_hc_down_t(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  A   [[buffer(3)]],
    device half*        OUT [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    device float*       P   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint HC = FC_HP_HC, R = FC_HP_DIM_N, KA = HC * FC_HP_DIM_D;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    const uint kb = tgid.z * (KA / n_tg.z), ke = kb + KA / n_tg.z;
    threadgroup half smem[4u * 64u * 32u];
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < M;
    const device half* ap = A + ulong(aok ? (m0 + lr) : 0u) * KA + kb + lc;
    const ulong wrow = ulong(n0 + lr);
    const device uchar* wp = W + wrow * (KA >> 1u) + ((kb + lc) >> 1u);
    const device uchar* sp = S + wrow * (KA >> 6u) * 2u;
    const device uchar* bp = B + wrow * (KA >> 6u) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#define HC_T64_STORE(ST) do { \
        const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
        threadgroup half4* d = (threadgroup half4*)(sB + ((ST) * 64u + lr) * 32u + lc); \
        HC_UNROLL for (uint w = 0u; w < 2u; ++w) { \
            const uint u = (w == 0u) ? wq.x : wq.y; \
            const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
            d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x); \
            d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y); \
        } \
        threadgroup uint4* a4 = (threadgroup uint4*)(sA + ((ST) * 64u + lr) * 32u + lc); \
        a4[0] = xa0; a4[1] = xa1; \
    } while (0)
#define HC_T64_MMA(ST) do { \
        HC_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], sB + ((ST) * 64u + sg_n + 8u * j) * 32u + kk, 32u, ulong2(0, 0), true); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  sA + ((ST) * 64u + sg_m + 8u * i) * 32u + kk, 32u); \
            HC_UNROLL for (uint i = 0u; i < 4u; ++i) \
                HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } while (0)

    const uint span = ke - kb;
    if (!qscheme_is_q4_g64(FC_HP_QS0)) {
        const ulong rb = qscheme_row_bytes(KA, FC_HP_QS0);
        const ulong sb_row = ulong(qscheme_groups(KA, FC_HP_QS0)) * 2ul;
        const device uchar* rw = W + wrow * rb;
        const device uchar* rs = S + wrow * sb_row;
        const device uchar* rbi = B + wrow * sb_row;
        {
            threadgroup uint4* a4 = (threadgroup uint4*)(sA + lr * 32u + lc);
            if (aok) { const device uint4* xp = (const device uint4*)ap; a4[0] = xp[0]; a4[1] = xp[1]; }
            else { a4[0] = uint4(0u); a4[1] = uint4(0u); }
            tfc_dequant16_to_tg(rw, rs, rbi, kb + lc, FC_HP_QS0, FC_HP_ALIGNED16, (threadgroup half4*)(sB + lr * 32u + lc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u, buf = 0u; k0 < span; k0 += 32u, buf ^= 1u) {
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < span;
            if (has_nxt) {
                const uint nb = buf ^ 1u;
                threadgroup uint4* a4 = (threadgroup uint4*)(sA + (nb * 64u + lr) * 32u + lc);
                if (aok) { const device uint4* xp = (const device uint4*)(ap + k_nxt); a4[0] = xp[0]; a4[1] = xp[1]; }
                else { a4[0] = uint4(0u); a4[1] = uint4(0u); }
                tfc_dequant16_to_tg(rw, rs, rbi, kb + k_nxt + lc, FC_HP_QS0, FC_HP_ALIGNED16, (threadgroup half4*)(sB + (nb * 64u + lr) * 32u + lc));
            }
            HC_T64_MMA(buf);
            if (has_nxt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
    uint2 wq = hc_w8(wp, FC_HP_ALIGNED16);
    float sc = hc_bf(sp + (kb >> 6u) * 2u), bi = hc_bf(bp + (kb >> 6u) * 2u);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

    HC_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < span; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        HC_T64_MMA(0u);
        HC_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < span;
        if (nxt) {
            wq = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
            sc = hc_bf(sp + ((kb + k2) >> 6u) * 2u);
            bi = hc_bf(bp + ((kb + k2) >> 6u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        HC_T64_MMA(1u);
        if (nxt) {
            HC_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = m0 + sg_m + 8u * i + fm;
        if (r >= M) continue;
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = n0 + sg_n + 8u * j + fn;
            const float v0 = acc[i][j].thread_elements()[0], v1 = acc[i][j].thread_elements()[1];
            if (n_tg.z == 1u) *(device half2*)(OUT + ulong(r) * R + col) = half2(half(hc_silu(v0 / float(HC))), half(hc_silu(v1 / float(HC))));
            else *(device float2*)(P + (ulong(tgid.z) * M + r) * R + col) = float2(v0, v1);
        }
    }
}

kernel void tfc_hc_up_t(
    const device uchar* W  [[buffer(0)]],
    const device uchar* S  [[buffer(1)]],
    const device uchar* B  [[buffer(2)]],
    const device half*  A  [[buffer(3)]],
    const device half*  NO [[buffer(4)]],
    device half*        X  [[buffer(5)]],
    constant uint&      M  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N, BD = 64u / HC, KH = HC * D;
    const uint d0 = tgid.x * BD, m0 = tgid.y * 64u;
    threadgroup half smem[4u * 64u * 32u];
    threadgroup half* sA = smem;
    threadgroup half* sB = smem + 2u * 64u * 32u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const bool aok = (m0 + lr) < M;
    const device half* ap = A + ulong(aok ? (m0 + lr) : 0u) * R + lc;
    const ulong wrow = ulong((lr / BD) * D + d0 + (lr % BD));
    const device uchar* wp = W + wrow * (R >> 1u) + (lc >> 1u);
    const device uchar* sp = S + wrow * (R >> 6u) * 2u;
    const device uchar* bp = B + wrow * (R >> 6u) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (!qscheme_is_q4_g64(FC_HP_QS0)) {
        const ulong rb = qscheme_row_bytes(R, FC_HP_QS0);
        const ulong sb_row = ulong(qscheme_groups(R, FC_HP_QS0)) * 2ul;
        const device uchar* rw = W + wrow * rb;
        const device uchar* rs = S + wrow * sb_row;
        const device uchar* rbi = B + wrow * sb_row;
        {
            threadgroup uint4* a4 = (threadgroup uint4*)(sA + lr * 32u + lc);
            if (aok) { const device uint4* xp = (const device uint4*)ap; a4[0] = xp[0]; a4[1] = xp[1]; }
            else { a4[0] = uint4(0u); a4[1] = uint4(0u); }
            tfc_dequant16_to_tg(rw, rs, rbi, lc, FC_HP_QS0, FC_HP_ALIGNED16, (threadgroup half4*)(sB + lr * 32u + lc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u, buf = 0u; k0 < R; k0 += 32u, buf ^= 1u) {
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < R;
            if (has_nxt) {
                const uint nb = buf ^ 1u;
                threadgroup uint4* a4 = (threadgroup uint4*)(sA + (nb * 64u + lr) * 32u + lc);
                if (aok) { const device uint4* xp = (const device uint4*)(ap + k_nxt); a4[0] = xp[0]; a4[1] = xp[1]; }
                else { a4[0] = uint4(0u); a4[1] = uint4(0u); }
                tfc_dequant16_to_tg(rw, rs, rbi, k_nxt + lc, FC_HP_QS0, FC_HP_ALIGNED16, (threadgroup half4*)(sB + (nb * 64u + lr) * 32u + lc));
            }
            HC_T64_MMA(buf);
            if (has_nxt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
    uint2 wq = hc_w8(wp, FC_HP_ALIGNED16);
    float sc = hc_bf(sp), bi = hc_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

    HC_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < R; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        HC_T64_MMA(0u);
        HC_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < R;
        if (nxt) {
            wq = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
            sc = hc_bf(sp + (k2 >> 6u) * 2u);
            bi = hc_bf(bp + (k2 >> 6u) * 2u);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        HC_T64_MMA(1u);
        if (nxt) {
            HC_T64_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    }
#undef HC_T64_STORE
#undef HC_T64_MMA
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sC = (threadgroup float*)smem;
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[i][j], sC + (sg_m + 8u * i) * 64u + sg_n + 8u * j, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_iters = (64u * BD) / 128u;
    for (uint i = 0u; i < n_iters; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (gm >= M) continue;
        float acc_x = 0.0f;
        for (uint s = 0u; s < HC; ++s) {
            const uint k = s * D + d0 + dd;
            acc_x += hc_sigmoid(sC[r * 64u + s * BD + dd]) * float(NO[ulong(gm) * KH + k]);
        }
        X[ulong(gm) * D + d0 + dd] = half(acc_x / float(HC));
    }
}
