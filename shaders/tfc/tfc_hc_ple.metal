// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 HyperConnections & PLE projections.
// Retires runtime string generation in src/kgen/kgen_hc.cpp and src/kgen/kgen_ple.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"

using namespace metal;

#define HC_UNROLL _Pragma("clang loop unroll(full)")

constant bool FC_HP_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant bool FC_HP_COMBINE   [[function_constant(FC_ADD_RESIDUAL)]];
constant uint FC_HP_DIM_D     [[function_constant(FC_DIM_D)]];
constant uint FC_HP_DIM_N     [[function_constant(FC_DIM_N)]];   // R for HC, N for PLE
constant uint FC_HP_DIM_K     [[function_constant(FC_DIM_K)]];   // K for PLE
constant uint FC_HP_HC        [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_HP_QUANT     [[function_constant(FC_QUANT_SCHEME)]];

inline ushort2 hc_unpack_psb(ushort p, uint exp_base) {
    const uint pu  = uint(p);
    const uint s_u = (pu & 0x8000u) | ((exp_base + ((pu >> 12u) & 7u)) << 7u) | ((pu >> 5u) & 0x7Fu);
    const uint c5  = pu & 31u;
    const uint q3  = (c5 * 11u) >> 5u;
    const uint bu  = as_type<uint>(float(6u + q3) * as_type<float>(s_u << 16u));
    const uint b_u = (((bu + 0x7FFFu + ((bu >> 16u) & 1u)) >> 16u) ^ 0x8000u) + c5 - q3 * 3u - 1u;
    return ushort2(ushort(s_u), ushort(b_u));
}

inline void hc_load_tile(const device uchar* tiles, ulong tile_idx, uint lane, uint fm,
                         bool packed, uint exp_base, thread uint2& out_w, thread ushort2& out_sb) {
    const device uchar* tp = tiles + tile_idx * (packed ? 272ul : 288ul);
    out_w = ((const device uint2*)tp)[lane];
    const device ushort* sp = (const device ushort*)(tp + 256ul) + (packed ? fm : (fm << 1u));
    const ushort w0 = sp[0], w1 = sp[packed ? 0u : 1u];
    out_sb = packed ? hc_unpack_psb(w0, exp_base) : ushort2(w0, w1);
}

struct TfcHpQmmParams { uint M; uint N; uint K; uint add_residual; };

inline uint hc_ld32u(const device uchar* p) { return as_type<uint>(uchar4(*(const device packed_uchar4*)p)); }
inline float hc_bf(const device uchar* p) {
    const bool al = is_function_constant_defined(FC_HP_ALIGNED16) && FC_HP_ALIGNED16;
    const ushort u = al
        ? *(const device ushort*)p
        : as_type<ushort>(uchar2(*(const device packed_uchar2*)p));
    return as_type<float>(uint(u) << 16u);
}
inline float4 hc_bf4(const device uchar* p) {
    const bool al = is_function_constant_defined(FC_HP_ALIGNED16) && FC_HP_ALIGNED16;
    const uint2 ab = al
        ? uint2(*(const device packed_uint2*)p)
        : uint2(hc_ld32u(p), hc_ld32u(p + 4u));
    return float4(as_type<float>(ab.x << 16u), as_type<float>(ab.x & 0xFFFF0000u),
                  as_type<float>(ab.y << 16u), as_type<float>(ab.y & 0xFFFF0000u));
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
inline uint2 hc_w8(const device uchar* p, bool al) {
    return al ? uint2(*(const device packed_uint2*)p) : uint2(hc_ld32u(p), hc_ld32u(p + 4u));
}
inline uint4 hc_w16(const device uchar* p, bool al) {
    return al ? uint4(*(const device packed_uint4*)p)
              : uint4(hc_ld32u(p), hc_ld32u(p + 4u), hc_ld32u(p + 8u), hc_ld32u(p + 12u));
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

    for (uint g = sg; g < G; g += KS) {
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        HC_UNROLL for (uint t = 0u; t < TN; ++t) {
            const uint n = n0 + 8u * t + fm;
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HP_ALIGNED16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
            bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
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

        HC_UNROLL for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wq0[t];
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc0[t], C.thread_elements()[0], fma(bi0[t], s0, acc0[t][0]));
            acc0[t][1] = fma(sc0[t], C.thread_elements()[1], fma(bi0[t], s1, acc0[t][1]));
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
                const float sc = hc_bf(S + (ulong(row) * G + (k >> 6u)) * 2u);
                const float bi = hc_bf(B + (ulong(row) * G + (k >> 6u)) * 2u);
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                if (IS_Q8) {
                    const uint4 q0 = hc_w16(W + ulong(row) * K + k, FC_HP_ALIGNED16);
                    const uint4 q1 = hc_w16(W + ulong(row) * K + k + 16u, FC_HP_ALIGNED16);
                    a0 = fma(float4(as_type<uchar4>(q0.x)), x[0], float4(as_type<uchar4>(q0.y)) * x[1]);
                    a1 = fma(float4(as_type<uchar4>(q0.z)), x[2], float4(as_type<uchar4>(q0.w)) * x[3]);
                    a0 = fma(float4(as_type<uchar4>(q1.x)), x[4], a0);
                    a1 = fma(float4(as_type<uchar4>(q1.y)), x[5], a1);
                    a0 = fma(float4(as_type<uchar4>(q1.z)), x[6], a0);
                    a1 = fma(float4(as_type<uchar4>(q1.w)), x[7], a1);
                } else {
                    const uint4 q = hc_w16(W + ulong(row) * KB + (k >> 1u), FC_HP_ALIGNED16);
                    const uint ws[4] = {q.x, q.y, q.z, q.w};
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        a0 = fma(float4(lo), x[2u * wi], a0);
                        a1 = fma(float4(hi), x[2u * wi + 1u], a1);
                    }
                }
                const float4 dp = a0 + a1;
                acc[jj][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs, acc[jj][0]));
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
                const float sc = hc_bf(S + (ulong(row) * G + (k >> 6u)) * 2u);
                const float bi = hc_bf(B + (ulong(row) * G + (k >> 6u)) * 2u);
                float4 f0, f1, f2, f3;
                if (IS_Q8) {
                    const uint4 q = hc_w16(W + ulong(row) * K + k, FC_HP_ALIGNED16);
                    f0 = float4(as_type<uchar4>(q.x)); f1 = float4(as_type<uchar4>(q.y));
                    f2 = float4(as_type<uchar4>(q.z)); f3 = float4(as_type<uchar4>(q.w));
                } else {
                    const uint2 q = hc_w8(W + ulong(row) * KB + (k >> 1u), FC_HP_ALIGNED16);
                    half4 q0, q1, q2, q3;
                    hc_u8h(q.x, q0, q1); hc_u8h(q.y, q2, q3);
                    f0 = float4(q0); f1 = float4(q1); f2 = float4(q2); f3 = float4(q3);
                }
                HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                    const float4 a0 = fma(f0, x[m][0], f2 * x[m][2]);
                    const float4 a1 = fma(f1, x[m][1], f3 * x[m][3]);
                    const float4 dp = a0 + a1;
                    acc[jj][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), fma(bi, xs[m], acc[jj][m]));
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
    constexpr uint NSG = 8u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint GPR = R >> 5u, G = R >> 6u, DPS = 32u / GPR, KB = R >> 1u, K = HC * D, R4 = R >> 2u;
    const uint q = lane % GPR, j = lane / GPR, d = (tg * NSG + sg) * DPS + j;
    float asum[MR];
    float u[HC_CAP][MR];
    if (MR == 1u) {
        float4 av[8];
        float4 a4 = float4(0.0f);
        const device float4* ap = (const device float4*)A + q * 8u;
        HC_UNROLL for (uint i = 0u; i < 8u; ++i) { const float4 v = ap[i]; av[i] = v; a4 += v; }
        asum[0] = (a4.x + a4.y) + (a4.z + a4.w);
        HC_UNROLL for (uint s = 0u; s < HC_CAP; ++s) {
            if (s < HC) {
                const ulong row = ulong(s * D + d);
                const float sc = hc_bf(S + (row * G + (q >> 1u)) * 2u), bi = hc_bf(B + (row * G + (q >> 1u)) * 2u);
                float4 a0 = float4(0.0f), a1 = float4(0.0f);
                if (IS_Q8) {
                    const uint4 wa0 = hc_w16(W + row * R + q * 32u, FC_HP_ALIGNED16);
                    const uint4 wa1 = hc_w16(W + row * R + q * 32u + 16u, FC_HP_ALIGNED16);
                    a0 = fma(float4(as_type<uchar4>(wa0.x)), av[0], float4(as_type<uchar4>(wa0.y)) * av[1]);
                    a1 = fma(float4(as_type<uchar4>(wa0.z)), av[2], float4(as_type<uchar4>(wa0.w)) * av[3]);
                    a0 = fma(float4(as_type<uchar4>(wa1.x)), av[4], a0);
                    a1 = fma(float4(as_type<uchar4>(wa1.y)), av[5], a1);
                    a0 = fma(float4(as_type<uchar4>(wa1.z)), av[6], a0);
                    a1 = fma(float4(as_type<uchar4>(wa1.w)), av[7], a1);
                } else {
                    const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                    const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        a0 = fma(float4(lo), av[2u * wi], a0);
                        a1 = fma(float4(hi), av[2u * wi + 1u], a1);
                    }
                }
                const float4 dp = a0 + a1;
                u[s][0] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[0]);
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
                const float sc = hc_bf(S + (row * G + (q >> 1u)) * 2u), bi = hc_bf(B + (row * G + (q >> 1u)) * 2u);
                float4 a0[MR], a1[MR];
                HC_UNROLL for (uint m = 0u; m < MR; ++m) { a0[m] = float4(0.0f); a1[m] = float4(0.0f); }
                if (IS_Q8) {
                    const uint4 wa0 = hc_w16(W + row * R + q * 32u, FC_HP_ALIGNED16);
                    const uint4 wa1 = hc_w16(W + row * R + q * 32u + 16u, FC_HP_ALIGNED16);
                    const uint ws[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wa1.x, wa1.y, wa1.z, wa1.w};
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        const float4 fl = float4(as_type<uchar4>(ws[2u * wi]));
                        const float4 fh = float4(as_type<uchar4>(ws[2u * wi + 1u]));
                        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                            a0[m] = fma(fl, float4(av[m][2u * wi]), a0[m]);
                            a1[m] = fma(fh, float4(av[m][2u * wi + 1u]), a1[m]);
                        }
                    }
                } else {
                    const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                    const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        const float4 fl = float4(lo), fh = float4(hi);
                        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                            a0[m] = fma(fl, float4(av[m][2u * wi]), a0[m]);
                            a1[m] = fma(fh, float4(av[m][2u * wi + 1u]), a1[m]);
                        }
                    }
                }
                HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                    const float4 dp = a0[m] + a1[m];
                    u[s][m] = fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * asum[m]);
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
                const float sc = hc_bf(S + (row * G + (q >> 1u)) * 2u), bi = hc_bf(B + (row * G + (q >> 1u)) * 2u);
                float dp[MR];
                HC_UNROLL for (uint m = 0u; m < MR; ++m) dp[m] = 0.0f;
                if (IS_Q8) {
                    const uint4 wa0 = hc_w16(W + row * R + q * 32u, FC_HP_ALIGNED16);
                    const uint4 wa1 = hc_w16(W + row * R + q * 32u + 16u, FC_HP_ALIGNED16);
                    const uint ws[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wa1.x, wa1.y, wa1.z, wa1.w};
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        const float4 fl = float4(as_type<uchar4>(ws[2u * wi]));
                        const float4 fh = float4(as_type<uchar4>(ws[2u * wi + 1u]));
                        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
                            dp[m] += dot(fl, ap[2u * wi]) + dot(fh, ap[2u * wi + 1u]);
                        }
                    }
                } else {
                    const uint4 wa = hc_w16(W + row * KB + q * 16u, FC_HP_ALIGNED16);
                    const uint ws[4] = {wa.x, wa.y, wa.z, wa.w};
                    HC_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
                        half4 lo, hi;
                        hc_u8h(ws[wi], lo, hi);
                        const float4 fl = float4(lo), fh = float4(hi);
                        HC_UNROLL for (uint m = 0u; m < MR; ++m) {
                            const device float4* ap = (const device float4*)A + m * R4 + q * 8u;
                            dp[m] += dot(fl, ap[2u * wi]) + dot(fh, ap[2u * wi + 1u]);
                        }
                    }
                }
                HC_UNROLL for (uint m = 0u; m < MR; ++m) u[s][m] = fma(sc, dp[m], bi * asum[m]);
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
            ss[(i * 1024u + t * 4u) / D] += dot(v[i], v[i]);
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
            const float4 n = (v[i] * rinv[(i * 1024u + t * 4u) / D]) * hc_bf4(WN + 2u * k);
            *(device half4*)(NO + ulong(m) * K + k) = half4(n);
            if (COMBINE) {
                const float nsum = (n.x + n.y) + (n.z + n.w);
                HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
                    if (j < HC) {
                        const ulong row = ulong(R + j);
                        const float sc = hc_bf(S + (row * G + (k >> 6u)) * 2u), bi = hc_bf(B + (row * G + (k >> 6u)) * 2u);
                        if (IS_Q8) {
                            const uint w = hc_ld32u(W + row * K + k);
                            ij[j] += sc * dot(float4(as_type<uchar4>(w)), n) + bi * nsum;
                        } else {
                            const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + (k >> 1u)))));
                            ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
            const uint st = (i * 1024u + t * 4u) / D;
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
            const float4 n = (v[i] * rinv[(i * 1024u + t * 4u) / D]) * hc_bf4(WN + 2u * k);
            *(device half4*)(NO + ulong(m) * K + k) = half4(n);
            const float nsum = (n.x + n.y) + (n.z + n.w);
            HC_UNROLL for (uint j = 0u; j < HC_CAP; ++j) {
                if (j < HC) {
                    const ulong row = ulong(R + j);
                    const float sc = hc_bf(S + (row * G + (k >> 6u)) * 2u), bi = hc_bf(B + (row * G + (k >> 6u)) * 2u);
                    if (IS_Q8) {
                        const uint w = hc_ld32u(W + row * K + k);
                        ij[j] += sc * dot(float4(as_type<uchar4>(w)), n) + bi * nsum;
                    } else {
                        const uint w = uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)(W + row * KB + (k >> 1u)))));
                        ij[j] += sc * dot(hc_nib_lo(w), n) + bi * nsum;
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
inline void hc_mma_q8_tile(uint4 q8, thread const simdgroup_half8x8 (&Bm)[8], thread simdgroup_float8x8& C) {
    const half4 h0 = half4(as_type<uchar4>(q8.x));
    const half4 h1 = half4(as_type<uchar4>(q8.y));
    const half4 h2 = half4(as_type<uchar4>(q8.z));
    const half4 h3 = half4(as_type<uchar4>(q8.w));
    simdgroup_half8x8 Am;
    Am.thread_elements()[0] = h0.x; Am.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, Am, Bm[0], C);
    Am.thread_elements()[0] = h0.y; Am.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, Am, Bm[1], C);
    Am.thread_elements()[0] = h0.z; Am.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, Am, Bm[2], C);
    Am.thread_elements()[0] = h0.w; Am.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, Am, Bm[3], C);
    Am.thread_elements()[0] = h2.x; Am.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, Am, Bm[4], C);
    Am.thread_elements()[0] = h2.y; Am.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, Am, Bm[5], C);
    Am.thread_elements()[0] = h2.z; Am.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, Am, Bm[6], C);
    Am.thread_elements()[0] = h2.w; Am.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, Am, Bm[7], C);
}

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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
    for (uint g = sg; g < KG; g += KS) {
        uint2 wq = uint2(0u);
        uint4 wq8 = uint4(0u);
        if (IS_Q8) wq8 = hc_w16(W + ulong(n) * K + 64u * g + 16u * b, FC_HP_ALIGNED16);
        else       wq  = hc_w8(W + (ulong(n) * KW + 8u * g + 2u * b) * 4u, FC_HP_ALIGNED16);
        const float sc = hc_bf(S + (ulong(n) * KG + g) * 2u);
        const float bi = hc_bf(B + (ulong(n) * KG + g) * 2u);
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
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (IS_Q8) {
            hc_mma_q8_tile(wq8, Bm, C);
        } else {
            HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 Am;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                }
            }
        }
        acc0 = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0));
        acc1 = fma(sc, C.thread_elements()[1], fma(bi, s1, acc1));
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
    for (uint g = sg; g < KG; g += KS) {
        uint2 wqs[HC_CAP];
        uint4 wqs8[HC_CAP];
        float scs[HC_CAP], bis[HC_CAP];
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong row = ulong(st) * D + d0 + fm;
                if (IS_Q8) wqs8[st] = hc_w16(W + row * R + 64u * g + 16u * b, FC_HP_ALIGNED16);
                else       wqs[st]  = hc_w8(W + (row * KW + 8u * g + 2u * b) * 4u, FC_HP_ALIGNED16);
                scs[st] = hc_bf(S + (row * KG + g) * 2u);
                bis[st] = hc_bf(B + (row * KG + g) * 2u);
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
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (IS_Q8) {
                    hc_mma_q8_tile(wqs8[st], Bm, C);
                } else {
                    const uint2 wq = wqs[st];
                    HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                        const uint wv = (i == 0u) ? wq.x : wq.y;
                        HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                            simdgroup_half8x8 Am;
                            const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                            Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                            simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                        }
                    }
                }
                acc[st][0] = fma(scs[st], C.thread_elements()[0], fma(bis[st], s0, acc[st][0]));
                acc[st][1] = fma(scs[st], C.thread_elements()[1], fma(bis[st], s1, acc[st][1]));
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

// Fused Norm + Tile288 Down (M=3..8 with NB=1, M=9..16 with NB=2): eliminates HC_NORM dispatch & barrier.
// Uses per-token per-group-64 dynamic max scaling before FP16 MMA (zero overflow/underflow for any H magnitude)
// and slab-major Tile288 layout ([ceil(N/32)][K/64][4] * 288 B), reading weights ONCE across all 8*NB rows.
template <uint NB>
kernel void tfc_hc_down_t288_impl(
    const device uchar* TILES [[buffer(0)]],
    const device float* H     [[buffer(1)]],
    const device uchar* WN    [[buffer(2)]],
    device half*        A     [[buffer(3)]],
    device float*       INJ   [[buffer(4)]],
    device float*       RINV  [[buffer(5)]],
    constant uint&      M     [[buffer(6)]],
    constant float&     eps   [[buffer(7)]],
    constant uint&      exp_base [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint N = R + (FC_HP_COMBINE ? HC : 0u);
    const uint K = HC * D, KG = K >> 6u, DG = D >> 6u;
    constexpr uint SPS = 4u;
    const uint st = sg / SPS, part = sg % SPS;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const uint n0 = tgid * 8u, slab = tgid >> 2u, tsub = tgid & 3u;

    float acc[NB][2];
    float ss[NB][2];
    HC_UNROLL for (uint c = 0u; c < NB; ++c) {
        acc[c][0] = 0.0f; acc[c][1] = 0.0f;
        ss[c][0]  = 0.0f; ss[c][1]  = 0.0f;
    }
    if (st < HC) {
        bool mok[NB][2];
        const device float* hr[NB][2];
        HC_UNROLL for (uint c = 0u; c < NB; ++c) {
            const uint gm0 = 8u * c + fn, gm1 = gm0 + 1u;
            mok[c][0] = gm0 < M; mok[c][1] = gm1 < M;
            hr[c][0] = H + ulong(mok[c][0] ? gm0 : 0u) * K + ulong(st) * D;
            hr[c][1] = H + ulong(mok[c][1] ? gm1 : 0u) * K + ulong(st) * D;
        }
        const device uchar* wns = WN + ulong(st) * D * 2u;
        for (uint lg = part; lg < DG; lg += SPS) {
            const uint g = st * DG + lg;
            uint2 wq;
            ushort2 sb_u;
            hc_load_tile(TILES, (ulong(slab) * KG + g) * 4ul + tsub, lane, fm, PACKED, eb, wq, sb_u);
            const float sc = tfc_bf16f(sb_u.x);
            const float bi = tfc_bf16f(sb_u.y);

            const uint kx = 64u * lg + 16u * sb + 4u * se;
            const float4 wn0 = hc_bf4(wns + kx * 2u);
            const float4 wn1 = hc_bf4(wns + (kx + 8u) * 2u);

            HC_UNROLL for (uint c = 0u; c < NB; ++c) {
                const float4 h0a = mok[c][0] ? *(const device float4*)(hr[c][0] + kx)      : float4(0.0f);
                const float4 h0b = mok[c][0] ? *(const device float4*)(hr[c][0] + kx + 8u) : float4(0.0f);
                const float4 h1a = mok[c][1] ? *(const device float4*)(hr[c][1] + kx)      : float4(0.0f);
                const float4 h1b = mok[c][1] ? *(const device float4*)(hr[c][1] + kx + 8u) : float4(0.0f);
                ss[c][0] += dot(h0a, h0a) + dot(h0b, h0b);
                ss[c][1] += dot(h1a, h1a) + dot(h1b, h1b);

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
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, Am, Bm[4u * i + tt], C);
                    }
                }
                acc[c][0] = fma(sc * gs0, C.thread_elements()[0], fma(bi * gs0, s0, acc[c][0]));
                acc[c][1] = fma(sc * gs1, C.thread_elements()[1], fma(bi * gs1, s1, acc[c][1]));
            }
        }
    }

    threadgroup float red[16][64u * NB + 1u];
    threadgroup float s_ss[4][SPS][8u * NB];
    HC_UNROLL for (uint c = 0u; c < NB; ++c) {
        ss[c][0] += simd_shuffle_xor(ss[c][0], 2);  ss[c][1] += simd_shuffle_xor(ss[c][1], 2);
        ss[c][0] += simd_shuffle_xor(ss[c][0], 4);  ss[c][1] += simd_shuffle_xor(ss[c][1], 4);
        ss[c][0] += simd_shuffle_xor(ss[c][0], 16); ss[c][1] += simd_shuffle_xor(ss[c][1], 16);
        red[sg][c * 64u + fm * 8u + fn]      = acc[c][0];
        red[sg][c * 64u + fm * 8u + fn + 1u] = acc[c][1];
        if (st < HC && fm == 0u) {
            s_ss[st][part][8u * c + fn]      = ss[c][0];
            s_ss[st][part][8u * c + fn + 1u] = ss[c][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u * NB) {
        const uint c = tid >> 6u, r = (tid >> 3u) & 7u, ml = tid & 7u;
        const uint m = 8u * c + ml, gn = n0 + r;
        if (m < M && gn < N) {
            float v = 0.0f;
            for (uint s = 0u; s < HC; ++s) {
                const float sq = (s_ss[s][0][m] + s_ss[s][1][m]) + (s_ss[s][2][m] + s_ss[s][3][m]);
                const float ri = rsqrt(sq / float(D) + eps);
                const uint ridx = c * 64u + r * 8u + ml;
                const float pv = (red[s * SPS + 0u][ridx] + red[s * SPS + 1u][ridx])
                               + (red[s * SPS + 2u][ridx] + red[s * SPS + 3u][ridx]);
                v = fma(ri, pv, v);
                if (tgid == 0u && r == 0u) RINV[m * HC + s] = ri;
            }
            if (gn < R) A[ulong(m) * R + gn] = half(hc_silu(v / float(HC)));
            else if (FC_HP_COMBINE) INJ[ulong(m) * HC + (gn - R)] = 2.0f * hc_sigmoid(v / float(HC));
        }
    }
}

template [[host_name("tfc_hc_down_t288_m8")]]  kernel void tfc_hc_down_t288_impl<1u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, constant uint&, uint, uint, uint, uint);
template [[host_name("tfc_hc_down_t288_m16")]] kernel void tfc_hc_down_t288_impl<2u>(const device uchar*, const device float*, const device uchar*, device half*, device float*, device float*, constant uint&, constant float&, constant uint&, uint, uint, uint, uint);

template <uint NB, uint KS, uint HC_CAP>
kernel void tfc_hc_up_t288_impl(
    const device uchar* TILES [[buffer(0)]],
    const device half*  A     [[buffer(1)]],
    const device float* H     [[buffer(2)]],
    const device uchar* WN    [[buffer(3)]],
    const device float* RINV  [[buffer(4)]],
    device half*        X     [[buffer(5)]],
    constant uint&      M     [[buffer(6)]],
    constant uint&      exp_base [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint D = FC_HP_DIM_D, HC = FC_HP_HC, R = FC_HP_DIM_N;
    const uint K_H = HC * D, KG = R >> 6u, D_SLABS = D >> 5u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const uint d0 = tgid * 8u, d_slab = tgid >> 2u, tsub = tgid & 3u;

    bool mok[NB][2];
    const device half* xr[NB][2];
    HC_UNROLL for (uint c = 0u; c < NB; ++c) {
        const uint gm0 = 8u * c + fn, gm1 = gm0 + 1u;
        mok[c][0] = gm0 < M; mok[c][1] = gm1 < M;
        xr[c][0] = A + ulong(mok[c][0] ? gm0 : 0u) * R;
        xr[c][1] = A + ulong(mok[c][1] ? gm1 : 0u) * R;
    }
    float acc[HC_CAP][NB][2];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st)
        HC_UNROLL for (uint c = 0u; c < NB; ++c) { acc[st][c][0] = 0.0f; acc[st][c][1] = 0.0f; }

    for (uint g = sg; g < KG; g += KS) {
        const uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[NB][8];
        float xs[NB][2];
        HC_UNROLL for (uint c = 0u; c < NB; ++c) {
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
            Bm[c][4].thread_elements()[0] = a1.x; Bm[c][4].thread_elements()[1] = c1.x;
            Bm[c][1].thread_elements()[0] = a0.y; Bm[c][1].thread_elements()[1] = c0.y;
            Bm[c][5].thread_elements()[0] = a1.y; Bm[c][5].thread_elements()[1] = c1.y;
            Bm[c][2].thread_elements()[0] = a0.z; Bm[c][2].thread_elements()[1] = c0.z;
            Bm[c][6].thread_elements()[0] = a1.z; Bm[c][6].thread_elements()[1] = c1.z;
            Bm[c][3].thread_elements()[0] = a0.w; Bm[c][3].thread_elements()[1] = c0.w;
            Bm[c][7].thread_elements()[0] = a1.w; Bm[c][7].thread_elements()[1] = c1.w;
        }
        HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
            if (st < HC) {
                const ulong slab = ulong(st) * D_SLABS + d_slab;
                uint2 wq;
                ushort2 sb_u;
                hc_load_tile(TILES, (slab * KG + g) * 4ul + tsub, lane, fm, PACKED, eb, wq, sb_u);
                const float sc = tfc_bf16f(sb_u.x), bi = tfc_bf16f(sb_u.y);
                simdgroup_float8x8 C[NB];
                HC_UNROLL for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                HC_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    HC_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 Am;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        Am.thread_elements()[0] = hv.x; Am.thread_elements()[1] = hv.y;
                        HC_UNROLL for (uint c = 0u; c < NB; ++c)
                            simdgroup_multiply_accumulate(C[c], Am, Bm[c][4u * i + tt], C[c]);
                    }
                }
                HC_UNROLL for (uint c = 0u; c < NB; ++c) {
                    acc[st][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc[st][c][0]));
                    acc[st][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc[st][c][1]));
                }
            }
        }
    }
    threadgroup float red[KS][HC_CAP][64u * NB + 1u];
    HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
        if (st < HC) {
            HC_UNROLL for (uint c = 0u; c < NB; ++c) {
                red[sg][st][c * 64u + fm * 8u + fn]      = acc[st][c][0];
                red[sg][st][c * 64u + fm * 8u + fn + 1u] = acc[st][c][1];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 64u * NB; e += 32u * KS) {
        const uint c = e >> 6u, ml = (e >> 3u) & 7u, r = e & 7u;
        const uint m = 8u * c + ml;
        if (m < M) {
            const uint d = d0 + r;
            float sum = 0.0f;
            HC_UNROLL for (uint st = 0u; st < HC_CAP; ++st) {
                if (st < HC) {
                    float u = 0.0f;
                    const uint ridx = c * 64u + r * 8u + ml;
                    HC_UNROLL for (uint k = 0u; k < KS; ++k) u += red[k][st][ridx];
                    const float hn = (H[ulong(m) * K_H + ulong(st) * D + d] * RINV[m * HC + st])
                                   * hc_bf(WN + (ulong(st) * D + d) * 2u);
                    sum += hc_sigmoid(u) * hn;
                }
            }
            X[ulong(m) * D + d] = half(sum / float(HC));
        }
    }
}

template [[host_name("tfc_hc_up_t288_m8_ks4_hc4")]]  kernel void tfc_hc_up_t288_impl<1u, 4u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, constant uint&, uint, uint, uint, uint);
template [[host_name("tfc_hc_up_t288_m16_ks4_hc4")]] kernel void tfc_hc_up_t288_impl<2u, 4u, 4u>(const device uchar*, const device half*, const device float*, const device uchar*, const device float*, device half*, constant uint&, constant uint&, uint, uint, uint, uint);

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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
    uint rq[BP]; uint2 rq8[BP]; float rs[BP], rb[BP];
#define HC_DMS_LOAD(KX) do { \
        HC_UNROLL for (uint p = 0u; p < AP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, cc = (c % CPR) * 8u, gm = m0 + r; \
            if (gm < M) { const device half4* src = (const device half4*)(A + ulong(gm) * K + (KX) + cc); ra0[p] = src[0]; ra1[p] = src[1]; } \
            else { ra0[p] = half4(0.0h); ra1[p] = half4(0.0h); } \
        } \
        HC_UNROLL for (uint p = 0u; p < BP; ++p) { \
            const uint c = tid + p * 128u, r = c / CPR, w = c % CPR; \
            const ulong row = ulong(n0 + r); \
            if (IS_Q8) rq8[p] = hc_w8(W + row * K + (KX) + w * 8u, FC_HP_ALIGNED16); \
            else       rq[p]  = hc_w4(W + row * KB + ((KX) >> 1u) + w * 4u, FC_HP_ALIGNED16); \
            rs[p] = hc_bf(S + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
            rb[p] = hc_bf(B + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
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
            if (IS_Q8) { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(float4(as_type<uchar4>(rq8[p].x)), float4(rs[p]), float4(rb[p]))); \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(float4(as_type<uchar4>(rq8[p].y)), float4(rs[p]), float4(rb[p]))); \
            } else { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p]))); \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p]))); \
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
    uint rq[BP]; uint2 rq8[BP]; float rs[BP], rb[BP];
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
                if (IS_Q8) rq8[p] = hc_w8(W + row * R + (KX) + w * 8u, FC_HP_ALIGNED16); \
                else       rq[p]  = hc_w4(W + row * KB + ((KX) >> 1u) + w * 4u, FC_HP_ALIGNED16); \
                rs[p] = hc_bf(S + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
                rb[p] = hc_bf(B + (row * G + (((KX) + w * 8u) >> 6u)) * 2u); \
            } else { \
                rq[p] = 0u; rq8[p] = uint2(0u); rs[p] = 0.0f; rb[p] = 0.0f; \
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
            if (IS_Q8) { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(float4(as_type<uchar4>(rq8[p].x)), float4(rs[p]), float4(rb[p]))); \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(float4(as_type<uchar4>(rq8[p].y)), float4(rs[p]), float4(rb[p]))); \
            } else { \
                *(threadgroup half4*)(sB + r * LDS + w * 8u)      = half4(fma(hc_nib_lo(rq[p]), float4(rs[p]), float4(rb[p]))); \
                *(threadgroup half4*)(sB + r * LDS + w * 8u + 4u) = half4(fma(hc_nib_hi(rq[p]), float4(rs[p]), float4(rb[p]))); \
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
    const device uchar* wp = IS_Q8 ? (W + wrow * KA + kb + lc) : (W + wrow * (KA >> 1u) + ((kb + lc) >> 1u));
    const device uchar* sp = S + wrow * (KA >> 6u) * 2u;
    const device uchar* bp = B + wrow * (KA >> 6u) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq  = IS_Q8 ? uint2(0u) : hc_w8(wp, FC_HP_ALIGNED16);
    uint4 wq8 = IS_Q8 ? hc_w16(wp, FC_HP_ALIGNED16) : uint4(0u);
    float sc = hc_bf(sp + (kb >> 6u) * 2u), bi = hc_bf(bp + (kb >> 6u) * 2u);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

#define HC_T64_STORE(ST) do { \
        threadgroup half4* d = (threadgroup half4*)(sB + ((ST) * 64u + lr) * 32u + lc); \
        if (IS_Q8) { \
            const float4 sc4 = float4(sc), bi4 = float4(bi); \
            d[0] = half4(fma(float4(as_type<uchar4>(wq8.x)), sc4, bi4)); \
            d[1] = half4(fma(float4(as_type<uchar4>(wq8.y)), sc4, bi4)); \
            d[2] = half4(fma(float4(as_type<uchar4>(wq8.z)), sc4, bi4)); \
            d[3] = half4(fma(float4(as_type<uchar4>(wq8.w)), sc4, bi4)); \
        } else { \
            const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
            HC_UNROLL for (uint w = 0u; w < 2u; ++w) { \
                const uint u = (w == 0u) ? wq.x : wq.y; \
                const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
                const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
                const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
                const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
                d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x); \
                d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y); \
            } \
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

    HC_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint span = ke - kb;
    for (uint k0 = 0u; k0 < span; k0 += 64u) {
        const uint k1 = k0 + 32u;
        if (IS_Q8) wq8 = hc_w16(wp + k1, FC_HP_ALIGNED16);
        else       wq  = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        HC_T64_MMA(0u);
        HC_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < span;
        if (nxt) {
            if (IS_Q8) wq8 = hc_w16(wp + k2, FC_HP_ALIGNED16);
            else       wq  = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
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
    const bool IS_Q8 = is_function_constant_defined(FC_HP_QUANT) && (FC_HP_QUANT == 2u);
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
    const device uchar* wp = IS_Q8 ? (W + wrow * R + lc) : (W + wrow * (R >> 1u) + (lc >> 1u));
    const device uchar* sp = S + wrow * (R >> 6u) * 2u;
    const device uchar* bp = B + wrow * (R >> 6u) * 2u;
    simdgroup_float8x8 acc[4][4];
    HC_UNROLL for (uint i = 0u; i < 4u; ++i)
        HC_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 wq  = IS_Q8 ? uint2(0u) : hc_w8(wp, FC_HP_ALIGNED16);
    uint4 wq8 = IS_Q8 ? hc_w16(wp, FC_HP_ALIGNED16) : uint4(0u);
    float sc = hc_bf(sp), bi = hc_bf(bp);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }

    HC_T64_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < R; k0 += 64u) {
        const uint k1 = k0 + 32u;
        if (IS_Q8) wq8 = hc_w16(wp + k1, FC_HP_ALIGNED16);
        else       wq  = hc_w8(wp + (k1 >> 1u), FC_HP_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
        HC_T64_MMA(0u);
        HC_T64_STORE(1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k2 = k0 + 64u;
        const bool nxt = k2 < R;
        if (nxt) {
            if (IS_Q8) wq8 = hc_w16(wp + k2, FC_HP_ALIGNED16);
            else       wq  = hc_w8(wp + (k2 >> 1u), FC_HP_ALIGNED16);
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
