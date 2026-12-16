// Offline Two-Tier Template + Function Constant (TFC) shader library for LM head, BitScreen & GDN a/b projections.
// Retires runtime string generation in src/kgen/kgen_head.cpp and src/kgen/kgen_norm.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../mometal_abi.h"
#include "../core/mometal_load.h"

using namespace metal;

constant bool FC_HEAD_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_HEAD_DIM_D     [[function_constant(FC_DIM_D)]];
constant uint FC_HEAD_DIM_N     [[function_constant(FC_DIM_N)]];
constant uint FC_HEAD_DIM_K     [[function_constant(FC_DIM_K)]];
constant uint FC_HEAD_QUANT     [[function_constant(FC_QUANT_SCHEME)]];

struct TfcHeadQmmParams { uint M; uint N; uint K; uint add_residual; };
struct TfcHeadArgmaxOut { uint idx; float val; };
struct TfcBitScreenParams { uint V; uint B; uint n_extra; uint R; };
struct TfcDFlashLogitCand { float val; uint id; };
struct TfcDFlashBsTopkParams { uint M; uint K; };

inline void head_mma_q8_tile(uint4 q8, thread const simdgroup_half8x8 (&Bm)[8], thread simdgroup_float8x8& C) {
    const half4 h0 = half4(as_type<uchar4>(q8.x));
    const half4 h1 = half4(as_type<uchar4>(q8.y));
    const half4 h2 = half4(as_type<uchar4>(q8.z));
    const half4 h3 = half4(as_type<uchar4>(q8.w));
    simdgroup_half8x8 A;
    A.thread_elements()[0] = h0.x; A.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, A, Bm[0], C);
    A.thread_elements()[0] = h0.y; A.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, A, Bm[1], C);
    A.thread_elements()[0] = h0.z; A.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, A, Bm[2], C);
    A.thread_elements()[0] = h0.w; A.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, A, Bm[3], C);
    A.thread_elements()[0] = h2.x; A.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, A, Bm[4], C);
    A.thread_elements()[0] = h2.y; A.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, A, Bm[5], C);
    A.thread_elements()[0] = h2.z; A.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, A, Bm[6], C);
    A.thread_elements()[0] = h2.w; A.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, A, Bm[7], C);
}

// ============================================================================
// 1. GDN Dual a/b Small Projections (replaces kgen_norm::ab_proj8 & ab_proj16)
// ============================================================================
kernel void tfc_ab_proj8(
    const device uchar* WA0 [[buffer(0)]], const device uchar* SA0 [[buffer(1)]], const device uchar* BA0 [[buffer(2)]],
    const device uchar* WA1 [[buffer(3)]], const device uchar* SA1 [[buffer(4)]], const device uchar* BA1 [[buffer(5)]],
    const device half*  X   [[buffer(6)]],
    device float*       YA0 [[buffer(7)]],
    device float*       YA1 [[buffer(8)]],
    constant TfcHeadQmmParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint Np = (N + 7u) & ~7u, KW = K >> 3u, G = K >> 6u;
    const uint t_before = Np >> 3u;
    uint tx = tgid.x;
    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0;
    device float* Y = YA0;
    if (tgid.x >= t_before) {
        tx = tgid.x - t_before;
        W0 = WA1; S0 = SA1; B0 = BA1; Y = YA1;
    }

    threadgroup float red[4][64];
    const uint n0 = tx * 8u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0 = 0.0f, acc1 = 0.0f;

    const bool IS_Q8 = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT == 2u);
    const bool a16_q8 = ((ulong(W0) & 15ul) == 0ul);
    for (uint g = sg; g < G; g += 4u) {
        const uint n = min(n0 + fm, N - 1u);
        const uint2 wq  = IS_Q8 ? uint2(0u) : tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, false);
        const uint4 wq8 = IS_Q8 ? tfc_ld_u32x4(W0, (ulong(n) * K + 64u * g + 16u * b) >> 2u, a16_q8) : uint4(0u);
        const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
        const float bi = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));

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

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (IS_Q8) {
            head_mma_q8_tile(wq8, Bm, C);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
        }
        acc0 = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0));
        acc1 = fma(sc, C.thread_elements()[1], fma(bi, s1, acc1));
    }

    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < 64u; e += 128u) {
        const uint r = (e >> 3u) & 7u, m = e & 7u, gn = n0 + r;
        const float v0 = red[0][r * 8u + m] + red[1][r * 8u + m] + red[2][r * 8u + m] + red[3][r * 8u + m];
        if (m < p.M && gn < N) Y[m * N + gn] = v0;
    }
}

kernel void tfc_ab_proj16(
    const device uchar* WA0 [[buffer(0)]], const device uchar* SA0 [[buffer(1)]], const device uchar* BA0 [[buffer(2)]],
    const device uchar* WA1 [[buffer(3)]], const device uchar* SA1 [[buffer(4)]], const device uchar* BA1 [[buffer(5)]],
    const device half*  X   [[buffer(6)]],
    device float*       YA0 [[buffer(7)]],
    device float*       YA1 [[buffer(8)]],
    constant TfcHeadQmmParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint Np = (N + 7u) & ~7u, KW = K >> 3u, G = K >> 6u;
    const uint t_before = Np >> 3u;
    uint tx = tgid.x;
    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0;
    device float* Y = YA0;
    if (tgid.x >= t_before) {
        tx = tgid.x - t_before;
        W0 = WA1; S0 = SA1; B0 = BA1; Y = YA1;
    }

    const uint n0 = tx * 8u, m0 = tgid.y * 16u;
    if (m0 >= p.M) return;

    threadgroup float red[4][128];
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    bool mok[2][2];
    const device half* xr[2][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint gm = m0 + 8u * c + fn + r;
            mok[c][r] = gm < p.M;
            xr[c][r] = X + ulong(mok[c][r] ? gm : 0u) * K;
        }
    }

    const bool IS_Q8 = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT == 2u);
    const bool a16_q8 = ((ulong(W0) & 15ul) == 0ul);
    for (uint g = sg; g < G; g += 4u) {
        const uint n = min(n0 + fm, N - 1u);
        const uint2 wq  = IS_Q8 ? uint2(0u) : tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, false);
        const uint4 wq8 = IS_Q8 ? tfc_ld_u32x4(W0, (ulong(n) * K + 64u * g + 16u * b) >> 2u, a16_q8) : uint4(0u);
        const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
        const float bi = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));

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

        simdgroup_float8x8 C[2];
        C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (IS_Q8) {
            head_mma_q8_tile(wq8, Bm[0], C[0]);
            head_mma_q8_tile(wq8, Bm[1], C[1]);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C[0], A, Bm[0][4u * i + tt], C[0]);
                    simdgroup_multiply_accumulate(C[1], A, Bm[1][4u * i + tt], C[1]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            acc[c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc[c][0]));
            acc[c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc[c][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        red[sg][c * 64u + fm * 8u + fn]      = acc[c][0];
        red[sg][c * 64u + fm * 8u + fn + 1u] = acc[c][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < 128u; e += 128u) {
        const uint c_idx = (e >> 6u) & 1u;
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + r;
        if (gm < p.M && gn < N) {
            const uint idx = c_idx * 64u + r * 8u + m;
            Y[ulong(gm) * N + gn] = red[0][idx] + red[1][idx] + red[2][idx] + red[3][idx];
        }
    }
}

// ============================================================================
// 2. LM Head 8-Row Register-MMA + Argmax (replaces kgen_head::head_mma_max)
// ============================================================================
kernel void tfc_head_mma_max(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* S0 [[buffer(1)]],
    const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]],
    device float*       Y  [[buffer(4)]],
    device TfcHeadArgmaxOut* parts [[buffer(5)]],
    constant TfcHeadQmmParams& p   [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint KW = K >> 3u, G = K >> 6u;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }

    const bool IS_Q8 = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT == 2u);
    const bool a16_q8 = ((ulong(W0) & 15ul) == 0ul);
    for (uint g = sg; g < G; g += 8u) {
        uint2 wq0[4]; uint4 wq8[4]; float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            if (IS_Q8) wq8[t] = tfc_ld_u32x4(W0, (ulong(n) * K + 64u * g + 16u * b) >> 2u, a16_q8);
            else       wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_HEAD_ALIGNED16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
            bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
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
            const float sc = sc0[t], bi = bi0[t];
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (IS_Q8) {
                head_mma_q8_tile(wq8[t], Bm, C);
            } else {
                const uint2 wq = wq0[t];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
            }
            acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
            acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
        if (gn < N && p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (gn < N && tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            const uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

struct TfcHeadTile288 {
    uint2   w[32];
    ushort2 sb[8];
};

struct TfcHeadTile272 {
    uint2  w[32];
    ushort psb[8];
};

static_assert(sizeof(TfcHeadTile288) == 288u, "TfcHeadTile288 must be 288 bytes");
static_assert(sizeof(TfcHeadTile272) == 272u, "TfcHeadTile272 must be 272 bytes");

// Pure-integer bit-exact BF16 (scale, bias) decoder matching tfc_unpack_psb() in tfc_linear.metal.
inline ushort2 tfc_head_unpack_psb(ushort p, uint exp_base) {
    const uint pu  = uint(p);
    const uint s_u = (pu & 0x8000u) | ((exp_base + ((pu >> 12u) & 7u)) << 7u) | ((pu >> 5u) & 0x7Fu);
    const uint c5  = pu & 31u;
    const uint q3  = (c5 * 11u) >> 5u;
    const uint bu  = as_type<uint>(float(6u + q3) * as_type<float>(s_u << 16u));
    const uint b_u = (((bu + 0x7FFFu + ((bu >> 16u) & 1u)) >> 16u) ^ 0x8000u) + c5 - q3 * 3u - 1u;
    return ushort2(ushort(s_u), ushort(b_u));
}

inline void tfc_head_load_tile(const device uchar* tiles, ulong tile_idx, uint lane, uint fm,
                               bool packed, uint exp_base, thread uint2& out_w, thread ushort2& out_sb) {
    const device uchar* tp = tiles + tile_idx * (packed ? 272ul : 288ul);
    out_w = ((const device uint2*)tp)[lane];
    const device ushort* sp = (const device ushort*)(tp + 256ul) + (packed ? fm : (fm << 1u));
    const ushort w0 = sp[0], w1 = sp[packed ? 0u : 1u];
    out_sb = packed ? tfc_head_unpack_psb(w0, exp_base) : ushort2(w0, w1);
}

// Slab-major Tile288 / Tile272 LM Head 8-Row Register-MMA + Argmax (M=2..8, KS=8, TN=4 -> 256 threads, N/32 TGs).
// Specialize FC_QUANT_SCHEME=0 (default) for Tile288, FC_QUANT_SCHEME=1 for bit-exact packed-SB Tile272 (exp_base at buffer(5)).
kernel void tfc_head_t288_max(
    const device uchar* TILES [[buffer(0)]],
    const device half*  X     [[buffer(1)]],
    device float*       Y     [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    constant uint& exp_base        [[buffer(5)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }

    for (uint g = sg; g < G; g += 8u) {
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

        const ulong gidx = (ulong(tgid.x) * G + g) * 4ul;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            uint2 wq; ushort2 sb_u;
            tfc_head_load_tile(TILES, gidx + t, lane, fm, PACKED, eb, wq, sb_u);
            const float sc = tfc_bf16f(sb_u.x), bi = tfc_bf16f(sb_u.y);
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
            acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
        if (gn < N && p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
        float best_v = -INFINITY;
        uint best_i = 0u;
        if (gn < N && tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            const uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

// Slab-major Tile288 / Tile272 LM Head 16-Row Register-MMA + Argmax (M=9..16, NB=2, KS=8, TN=4 -> 256 threads, N/32 TGs).
// Specialize FC_QUANT_SCHEME=0 (default) for Tile288, FC_QUANT_SCHEME=1 for bit-exact packed-SB Tile272 (exp_base at buffer(5)).
kernel void tfc_head_t288_max_m16(
    const device uchar* TILES [[buffer(0)]],
    const device half*  X     [[buffer(1)]],
    device float*       Y     [[buffer(2)]],
    device TfcHeadArgmaxOut* parts [[buffer(3)]],
    constant TfcHeadQmmParams& p   [[buffer(4)]],
    constant uint& exp_base        [[buffer(5)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = FC_HEAD_DIM_N, K = FC_HEAD_DIM_K;
    const uint G = K >> 6u;
    constexpr uint NB = 2u, TN = 4u;
    threadgroup float red[8][TN][NB * 64u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c) {
        const uint gm0 = 8u * c + fn, gm1 = gm0 + 1u;
        mok[c][0] = gm0 < p.M; mok[c][1] = gm1 < p.M;
        xr[c][0] = X + ulong(mok[c][0] ? gm0 : 0u) * K;
        xr[c][1] = X + ulong(mok[c][1] ? gm1 : 0u) * K;
    }
    float acc0[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) { acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f; }

    for (uint g = sg; g < G; g += 8u) {
        const ulong gidx = (ulong(tgid.x) * G + g) * 4ul;
        uint2 wq0[TN];
        float sc0[TN], bi0[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            ushort2 sb_u;
            tfc_head_load_tile(TILES, gidx + t, lane, fm, PACKED, eb, wq0[t], sb_u);
            sc0[t] = tfc_bf16f(sb_u.x);
            bi0[t] = tfc_bf16f(sb_u.y);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[NB][8];
        float xs[NB][2];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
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
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wq0[t];
            const float sc = sc0[t], bi = bi0[t];
            simdgroup_float8x8 C[NB];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < NB; ++c) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; ++c) {
                acc0[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc0[t][c][0]));
                acc0[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc0[t][c][1]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            red[sg][t][c * 64u + fm * 8u + fn]      = acc0[t][c][0];
            red[sg][t][c * 64u + fm * 8u + fn + 1u] = acc0[t][c][1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c) {
        const uint m = 8u * c + sg;
        if (m < p.M) {
            const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
            float acc = 0.0f;
            const uint ridx = c * 64u + r * 8u + sg;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t][ridx];
            if (gn < N && p.add_residual == 0u) Y[ulong(m) * N + gn] = acc;
            float best_v = -INFINITY;
            uint best_i = 0u;
            if (gn < N && tfc_is_finite(acc)) { best_v = acc; best_i = gn; }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(best_v, off);
                const uint  oi = simd_shuffle_down(best_i, off);
                if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                const uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

// ============================================================================
// 3. Per-Row Argmax Stage-1 (FP32 Logits) & Stage-2 Reducer
// ============================================================================
kernel void tfc_argmax1_f32(
    const device float*       L     [[buffer(0)]],
    device TfcHeadArgmaxOut*  parts [[buffer(1)]],
    constant uint&            V     [[buffer(2)]],
    uint2 tgid    [[threadgroup_position_in_grid]],
    uint2 n_tg    [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const device float* row = L + ulong(tgid.y) * V;
    const uint stride = n_tg.x * tg_size.x;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint idx = tgid.x * tg_size.x + tid; idx < V; idx += stride) {
        const float v = row[idx];
        if (tfc_is_finite(v) && (v > best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tg_size.x + 31u) >> 5u;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            const uint slot = tgid.y * n_tg.x + tgid.x;
            parts[slot].val = best_v;
            parts[slot].idx = best_i;
        }
    }
}

kernel void tfc_argmax2(
    const device TfcHeadArgmaxOut* parts [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const device TfcHeadArgmaxOut* pr = parts + ulong(tgid.y) * N;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < N; i += tg_size.x) {
        const float v = pr[i].val;
        const uint idx = pr[i].idx;
        if (tfc_is_finite(v) && (v > best_v || (v == best_v && idx < best_i))) { best_v = v; best_i = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint nsg = (tg_size.x + 31u) >> 5u;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (tfc_is_finite(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out[tgid.y] = best_i;
    }
}

// ============================================================================
// 4. BitScreen Suite (replaces kgen_head::bs_build/quant_x/score/select/rescore)
// ============================================================================
kernel void tfc_bs_build(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    device uint*   W_bits [[buffer(3)]],
    device float2* W_meta [[buffer(4)]],
    constant uint& V [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool IS_Q8 = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT == 2u);
    const uint D = FC_HEAD_DIM_D, KW = D >> 5u, NSG = (KW + 31u) >> 5u, QW = D >> 3u, QG = D >> 6u;
    const uint slot = tgid * 4u + sg;
    if (slot >= V) return;
    const uint R = V >> 11u, s = slot / R, r = slot - s * R, row = r * 2048u + s;
    float abs_sum = 0.0f;
    uint pos_cnt = 0u;
    for (uint k = 0u; k < NSG; ++k) {
        const uint kw = k * 32u + lane;
        if ((KW & 31u) == 0u || kw < KW) {
            const uint g = kw >> 1u;
            const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(row) * QG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(row) * QG + g));
            uint mask = 0u;
            if (IS_Q8) {
                const ulong wb = (ulong(row) * D + kw * 32u) >> 2u;
                const uint4 uq0 = tfc_ld_u32x4(W, wb, false);
                const uint4 uq1 = tfc_ld_u32x4(W, wb + 4ul, false);
                const uint ws[8] = {uq0.x, uq0.y, uq0.z, uq0.w, uq1.x, uq1.y, uq1.z, uq1.w};
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    const uint wv = ws[j];
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        const float val = fma(sc, float((wv >> (8u * tt)) & 0xFFu), bi);
                        if (val >= 0.0f) mask |= (1u << (j * 4u + tt));
                        abs_sum += fabs(val);
                    }
                }
            } else {
                const uint4 uq = tfc_ld_u32x4(W, ulong(row) * QW + kw * 4u, false);
                const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const uint wv = ws[j];
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 8u; ++tt) {
                        const float val = fma(sc, float((wv >> (4u * tt)) & 0xFu), bi);
                        if (val >= 0.0f) mask |= (1u << (j * 8u + tt));
                        abs_sum += fabs(val);
                    }
                }
            }
            W_bits[ulong(slot) * KW + kw] = mask;
            pos_cnt += popcount(mask);
        }
    }
    const float mean_abs = simd_sum(abs_sum) * (1.0f / float(D));
    const int sum_sign = 2 * int(simd_sum(pos_cnt)) - int(D);
    if (lane == 0u) W_meta[slot] = float2(mean_abs, -3.5f * float(sum_sign));
}

kernel void tfc_bs_quant_x(
    const device half* X [[buffer(0)]],
    device uint*  X_bp [[buffer(1)]],
    device float* X_pc [[buffer(2)]],
    constant uint& B [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (m >= B) return;
    const uint D = FC_HEAD_DIM_D, KW = D >> 5u, NSG = (KW + 31u) >> 5u;
    const bool ok = ((KW & 31u) == 0u) || (tid < KW);
    half4 xv[8] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
    float sq = 0.0f;
    if (ok) {
        const device half4* xp = (const device half4*)(X + ulong(m) * D + tid * 32u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j];
            xv[j] = v;
            const float4 f = float4(v);
            sq = fma(f.x, f.x, fma(f.y, f.y, fma(f.z, f.z, fma(f.w, f.w, sq))));
        }
    }
    threadgroup float smem[32];
    const float sg_sq = simd_sum(sq);
    if (lane == 0u && sg < NSG) smem[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = 0.0f;
    for (uint s = 0u; s < NSG; ++s) tot_sq += smem[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = sqrt(tot_sq * (1.0f / float(D))) + 1e-6f;
    const float inv_clip = 1.0f / (3.5f * rms);
    uint pc = 0u;
    if (ok) {
        uint bp0 = 0u, bp1 = 0u, bp2 = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float4 f = float4(xv[j]);
            const uint u0 = uint(clamp(rint((f.x * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u1 = uint(clamp(rint((f.y * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u2 = uint(clamp(rint((f.z * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint u3 = uint(clamp(rint((f.w * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            const uint sh = j * 4u;
            bp0 |= ((u0 & 1u) << (sh + 0u)) | ((u1 & 1u) << (sh + 1u)) | ((u2 & 1u) << (sh + 2u)) | ((u3 & 1u) << (sh + 3u));
            bp1 |= (((u0 >> 1u) & 1u) << (sh + 0u)) | (((u1 >> 1u) & 1u) << (sh + 1u)) | (((u2 >> 1u) & 1u) << (sh + 2u)) | (((u3 >> 1u) & 1u) << (sh + 3u));
            bp2 |= (((u0 >> 2u) & 1u) << (sh + 0u)) | (((u1 >> 2u) & 1u) << (sh + 1u)) | (((u2 >> 2u) & 1u) << (sh + 2u)) | (((u3 >> 2u) & 1u) << (sh + 3u));
        }
        const ulong base = ulong(m) * (3u * KW);
        X_bp[base + tid] = bp0;
        X_bp[base + KW + tid] = bp1;
        X_bp[base + 2u * KW + tid] = bp2;
        pc = popcount(bp0) + (popcount(bp1) << 1u) + (popcount(bp2) << 2u);
    }
    const float sg_pc = float(simd_sum(pc));
    if (lane == 0u && sg < NSG) smem[sg] = sg_pc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_pc = 0.0f;
        for (uint s = 0u; s < NSG; ++s) tot_pc += smem[s];
        X_pc[m] = tot_pc;
    }
}

// Tier-1 MSL template on <NB, MAX_NSG> fixes register array bounds at compile time (zero register spills);
// Tier-2 FC_HEAD_DIM_D lets AIR dead-code-eliminate unused NSG slots and fold KW tail checks.
// X_bp (shared across all 4 simdgroups in the TG) and X_pc are staged in threadgroup memory to avoid
// per-thread private register duplication (~105 regs/thread for NB=7, D=5120 -> occupancy cliff).
template <uint NB, uint LOOP_NSG>
inline void tfc_bs_score_body(
    const device uint*   W_bits,
    const device float2* W_meta,
    const device uint*   X_bp,
    const device float*  X_pc,
    device TfcHeadArgmaxOut* top2,
    constant TfcBitScreenParams& p,
    threadgroup uint*    s_xbp,
    threadgroup float*   s_xpc,
    uint tgid,
    uint lane,
    uint sg,
    uint n_sg
) {
    const uint KW = FC_HEAD_DIM_D >> 5u;
    const uint NSG = (KW + 31u) >> 5u;
    const uint tid = sg * 32u + lane;
    const uint n_thr = n_sg * 32u;
    const uint total_x = NB * 3u * KW;
    for (uint i = tid; i < total_x; i += n_thr) {
        s_xbp[i] = X_bp[i];
    }
    if (tid < NB) {
        s_xpc[tid] = X_pc[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s = tgid * 4u + sg;
    if (s >= 2048u) return;

    float v0[NB], v1[NB];
    uint  i0[NB], i1[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) { v0[b] = -INFINITY; v1[b] = -INFINITY; i0[b] = 0u; i1[b] = 0u; }

    const uint slot0 = s * p.R;
    for (uint r = 0u; r < p.R; ++r) {
        const uint slot = slot0 + r;
        const device uint* wp = W_bits + ulong(slot) * KW;
        uint w[LOOP_NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < LOOP_NSG; ++k) {
            if (k < NSG) {
                const uint idx = k * 32u + lane;
                w[k] = (((KW & 31u) == 0u) || (idx < KW)) ? wp[idx] : 0u;
            } else {
                w[k] = 0u;
            }
        }
        const float2 meta = (lane == 0u) ? W_meta[slot] : float2(0.0f);
        const uint orig_row = r * 2048u + s;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            const uint b_base = b * (3u * KW);
            uint c0 = 0u, c1 = 0u, c2 = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < LOOP_NSG; ++k) {
                if (k < NSG) {
                    const uint idx = k * 32u + lane;
                    if (((KW & 31u) == 0u) || (idx < KW)) {
                        c0 += popcount(w[k] & s_xbp[b_base + idx]);
                        c1 += popcount(w[k] & s_xbp[b_base + KW + idx]);
                        c2 += popcount(w[k] & s_xbp[b_base + 2u * KW + idx]);
                    }
                }
            }
            const float tot = float(simd_sum(c0 + (c1 << 1u) + (c2 << 2u)));
            if (lane == 0u) {
                const float sc = (2.0f * tot - s_xpc[b] + meta.y) * meta.x;
                if (sc > v1[b]) {
                    if (sc > v0[b]) {
                        v1[b] = v0[b]; i1[b] = i0[b];
                        v0[b] = sc;    i0[b] = orig_row;
                    } else {
                        v1[b] = sc;    i1[b] = orig_row;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            const ulong dst = ulong(b) * 4096u + ulong(s) * 2u;
            top2[dst + 0u].idx = i0[b]; top2[dst + 0u].val = v0[b];
            top2[dst + 1u].idx = i1[b]; top2[dst + 1u].val = v1[b];
        }
    }
}

template <uint NB, uint MAX_NSG>
kernel void tfc_bs_score_impl(
    const device uint*   W_bits [[buffer(0)]],
    const device float2* W_meta [[buffer(1)]],
    const device uint*   X_bp   [[buffer(2)]],
    const device float*  X_pc   [[buffer(3)]],
    device TfcHeadArgmaxOut* top2 [[buffer(4)]],
    constant TfcBitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float s_xpc[NB];
    if (MAX_NSG == 8u && FC_HEAD_DIM_D <= 5120u) {
        threadgroup uint s_xbp_5[NB * 3u * 160u];
        tfc_bs_score_body<NB, 5u>(W_bits, W_meta, X_bp, X_pc, top2, p, s_xbp_5, s_xpc, tgid, lane, sg, n_sg);
    } else {
        threadgroup uint s_xbp[NB * 3u * MAX_NSG * 32u];
        tfc_bs_score_body<NB, MAX_NSG>(W_bits, W_meta, X_bp, X_pc, top2, p, s_xbp, s_xpc, tgid, lane, sg, n_sg);
    }
}

#define INST_BS_SCORE_NSG(NB, NSG) \
    template [[host_name("tfc_bs_score_p" #NB "_nsg" #NSG)]] \
    kernel void tfc_bs_score_impl<NB##u, NSG##u>( \
        const device uint*, const device float2*, const device uint*, const device float*, \
        device TfcHeadArgmaxOut*, constant TfcBitScreenParams&, uint, uint, uint, uint)

#define INST_BS_SCORE(NB) \
    INST_BS_SCORE_NSG(NB, 2); \
    INST_BS_SCORE_NSG(NB, 4); \
    INST_BS_SCORE_NSG(NB, 8)

INST_BS_SCORE(1);
INST_BS_SCORE(2);
INST_BS_SCORE(3);
INST_BS_SCORE(4);
INST_BS_SCORE(5);
INST_BS_SCORE(6);
INST_BS_SCORE(7);
INST_BS_SCORE(8);

#undef INST_BS_SCORE
#undef INST_BS_SCORE_NSG

kernel void tfc_bs_select(
    const device TfcHeadArgmaxOut* top2 [[buffer(0)]],
    const device uint* extra_ids [[buffer(1)]],
    device uint* cands [[buffer(2)]],
    device uint* cand_cnt [[buffer(3)]],
    constant TfcBitScreenParams& p [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.B) return;
    const device TfcHeadArgmaxOut* tr = top2 + ulong(row) * 4096u;
    device uint* cd_r = cands + ulong(row) * 256u;
    float lv[16];
    uint  li[16];
    float lmax = -INFINITY, lsum = 0.0f;
    uint  lmax_slot = 0u, lcnt = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        const TfcHeadArgmaxOut it = tr[slot_id];
        li[k] = it.idx;
        if (tfc_is_finite(it.val)) {
            lv[k] = it.val;
            if (it.val > lmax || (it.val == lmax && slot_id < lmax_slot)) { lmax = it.val; lmax_slot = slot_id; }
            lsum += it.val;
            lcnt += 1u;
        } else {
            lv[k] = -INFINITY;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(lmax, off);
        const uint  os = simd_shuffle_down(lmax_slot, off);
        if (tfc_is_finite(ov) && (ov > lmax || (ov == lmax && os < lmax_slot))) { lmax = ov; lmax_slot = os; }
    }
    threadgroup float sm_max[8], sm_sum[8];
    threadgroup uint  sm_slot[8], sm_cnt[8];
    const float sg_s = simd_sum(lsum);
    const uint  sg_c = simd_sum(lcnt);
    if (lane == 0u) { sm_max[sg] = lmax; sm_slot[sg] = lmax_slot; sm_sum[sg] = sg_s; sm_cnt[sg] = sg_c; }
    threadgroup atomic_uint hist[64];
    threadgroup atomic_uint out_n;
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&out_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_f[5];  // [0]=lo, [1]=hi, [2]=inv, [3]=cut_strict, [4]=cut_edge
    threadgroup uint  s_u[5];  // [0]=best_slot, [1]=gcnt, [2]=need_refine, [3]=refine_above, [4]=refine_top_bin
    if (tid == 0u) {
        float gm = -INFINITY, gs = 0.0f;
        uint bs = 0u, gc = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            const float mv = sm_max[k];
            const uint  ms = sm_slot[k];
            if (tfc_is_finite(mv) && (mv > gm || (mv == gm && ms < bs))) { gm = mv; bs = ms; }
            gs += sm_sum[k];
            gc += sm_cnt[k];
        }
        s_u[1] = gc;
        s_u[0] = bs;
        s_f[1] = gm;
        s_u[2] = 0u;
        s_u[3] = 0u;
        s_u[4] = 0u;
        if (gc > 0u && tfc_is_finite(gm)) {
            cd_r[0] = tr[bs].idx;
            atomic_store_explicit(&out_n, 1u, memory_order_relaxed);
            float lo = gs / float(gc);
            if (!tfc_is_finite(lo) || lo > gm) lo = gm;
            float span = gm - lo;
            if (!tfc_is_finite(span) || span < 1e-3f) span = 1e-3f;
            s_f[0] = lo;
            s_f[2] = 63.0f / span;
        } else {
            s_f[0] = 0.0f;
            s_f[2] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_u[1] == 0u || !tfc_is_finite(s_f[1])) {
        const uint n_ex = min(p.n_extra, 256u);
        if (tid < n_ex) cd_r[tid] = extra_ids[tid];
        if (tid == 0u) cand_cnt[row] = n_ex;
        return;
    }

    const uint  best_slot = s_u[0];
    const float lo = s_f[0], inv = s_f[2];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (tfc_is_finite(v) && v >= lo) {
            const uint b = uint(clamp(int((v - lo) * inv), 0, 63));
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_bs = 256u - min(p.n_extra, 128u);
    const uint target_bs = min(192u, max_bs);
    const uint max_rem = max_bs - 1u;
    const uint target_rem = (target_bs > 1u) ? (target_bs - 1u) : 0u;
    if (tid == 0u) {
        uint above = 0u;
        int chosen = -1;
        uint h_chosen = 0u;
        for (int b = 63; b >= 0; --b) {
            const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (above + h >= target_rem) { chosen = b; h_chosen = h; break; }
            above += h;
        }
        if (chosen >= 0) {
            const float gm = s_f[1];
            const float b_lo = lo + float(chosen) / inv;
            const float b_hi = (chosen == 63) ? gm : min(gm, lo + float(chosen + 1) / inv);
            if (above + h_chosen > max_rem && (b_hi - b_lo) > 1e-6f) {
                s_u[2] = 1u;
                s_u[3] = (chosen == 63) ? 0u : above;
                s_u[4] = (chosen == 63) ? 1u : 0u;
                s_f[0] = b_lo;
                s_f[1] = b_hi;
                s_f[2] = 63.0f / (b_hi - b_lo);
                s_f[3] = b_hi;
                s_f[4] = b_lo;
            } else {
                s_f[3] = (chosen == 63) ? gm : b_hi;
                s_f[4] = b_lo;
            }
        } else {
            s_f[3] = lo;
            s_f[4] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_u[2] != 0u) {
        if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float lo2 = s_f[0], hi2 = s_f[1], inv2 = s_f[2];
        const bool is_top = (s_u[4] != 0u);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint slot_id = k * 256u + tid;
            if (slot_id == best_slot) continue;
            const float v = lv[k];
            if (tfc_is_finite(v) && v >= lo2 && (is_top || v < hi2)) {
                const uint b = uint(clamp(int((v - lo2) * inv2), 0, 63));
                atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint above2 = s_u[3];
            int chosen2 = 0;
            for (int b = 63; b >= 0; --b) {
                const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above2 + h >= target_rem) { chosen2 = b; break; }
                above2 += h;
            }
            s_f[3] = (chosen2 == 63) ? hi2 : min(hi2, lo2 + float(chosen2 + 1) / inv2);
            s_f[4] = lo2 + float(chosen2) / inv2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cut_hi = s_f[3], cut_lo = s_f[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (tfc_is_finite(v) && v >= cut_hi) {
            const uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        const uint slot_id = k * 256u + tid;
        if (slot_id == best_slot) continue;
        const float v = lv[k];
        if (tfc_is_finite(v) && v >= cut_lo && v < cut_hi) {
            const uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_bs = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_bs);
    const uint n_ex = min(p.n_extra, 256u - n_bs);
    if (tid < n_ex) cd_r[n_bs + tid] = extra_ids[tid];
    if (tid == 0u) cand_cnt[row] = n_bs + n_ex;
}

kernel void tfc_bs_rescore(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half*  X [[buffer(3)]],
    const device uint*  cands    [[buffer(4)]],
    const device uint*  cand_cnt [[buffer(5)]],
    device float*       Y        [[buffer(6)]],
    device TfcHeadArgmaxOut* parts [[buffer(7)]],
    constant TfcHeadQmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool IS_Q8 = is_function_constant_defined(FC_HEAD_QUANT) && (FC_HEAD_QUANT == 2u);
    const uint K = FC_HEAD_DIM_K, KW = K >> 3u, KG = K >> 6u;
    const bool a16 = is_function_constant_defined(FC_HEAD_ALIGNED16) ? FC_HEAD_ALIGNED16 : false;
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint o = tgid.x * 4u + sg;
    const uint cnt = cand_cnt[row];
    const device half* xr = X + ulong(row) * K;
    const device uint* cr = cands + ulong(row) * 256u;
    device float* yr = Y + ulong(row) * 256u;
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    if (o < cnt) {
        const uint ro = cr[o];
        float acc = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint k0 = wi << 3u, g = wi >> 3u;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j];
                xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(ro) * KG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(ro) * KG + g));
            if (IS_Q8) {
                const ulong wb = (ulong(ro) * K + k0) >> 2u;
                const uint4 uq0 = tfc_ld_u32x4(W, wb, a16);
                const uint4 uq1 = tfc_ld_u32x4(W, wb + 4ul, a16);
                acc = fma(sc, tfc_dot32_q8_f16_ptr(uq0, uq1, xv), fma(bi, xs, acc));
            } else {
                const uint4 uq = tfc_ld_u32x4(W, ulong(ro) * KW + wi, a16);
                acc = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc));
            }
        }
        const float v = simd_sum(acc);
        if (lane == 0u) {
            yr[o] = v;
            if (tfc_is_finite(v)) { sg_best_v = v; sg_best_i = ro; }
        }
    } else if (lane == 0u) {
        yr[o] = -INFINITY;
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s]; const uint i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[ulong(row) * 64u + tgid.x].val = bv;
        parts[ulong(row) * 64u + tgid.x].idx = bi;
    }
}

// ============================================================================
// 5. DFlash2 BitScreen Exact Top-K (replaces inline df_bs_topk_kernel)
// ============================================================================
inline bool tfc_df_cand_better(float av, uint aid, float bv, uint bid) {
    const bool a_ok = (aid != 0xFFFFFFFFu), b_ok = (bid != 0xFFFFFFFFu);
    if (a_ok != b_ok) return a_ok;
    if (!a_ok) return false;
    return (av > bv) || (av == bv && aid < bid);
}

inline void tfc_df_bitonic_cas(thread float& v, thread uint& id, uint lane, uint stride, bool want_best_at_low) {
    const float pv = simd_shuffle_xor(v, ushort(stride));
    const uint  pid = simd_shuffle_xor(id, ushort(stride));
    const bool is_low = ((lane & stride) == 0u);
    const bool take = (is_low == want_best_at_low) ? tfc_df_cand_better(pv, pid, v, id) : tfc_df_cand_better(v, id, pv, pid);
    if (take) { v = pv; id = pid; }
}

inline void tfc_df_warp_bitonic_sort32(thread float& v, thread uint& id, uint lane, bool descending) {
    tfc_df_bitonic_cas(v, id, lane, 1u, descending ? ((lane & 2u) == 0u) : ((lane & 2u) != 0u));
    const bool dir4 = descending ? ((lane & 4u) == 0u) : ((lane & 4u) != 0u);
    tfc_df_bitonic_cas(v, id, lane, 2u, dir4); tfc_df_bitonic_cas(v, id, lane, 1u, dir4);
    const bool dir8 = descending ? ((lane & 8u) == 0u) : ((lane & 8u) != 0u);
    tfc_df_bitonic_cas(v, id, lane, 4u, dir8); tfc_df_bitonic_cas(v, id, lane, 2u, dir8); tfc_df_bitonic_cas(v, id, lane, 1u, dir8);
    const bool dir16 = descending ? ((lane & 16u) == 0u) : ((lane & 16u) != 0u);
    tfc_df_bitonic_cas(v, id, lane, 8u, dir16); tfc_df_bitonic_cas(v, id, lane, 4u, dir16);
    tfc_df_bitonic_cas(v, id, lane, 2u, dir16); tfc_df_bitonic_cas(v, id, lane, 1u, dir16);
    tfc_df_bitonic_cas(v, id, lane, 16u, descending); tfc_df_bitonic_cas(v, id, lane, 8u, descending);
    tfc_df_bitonic_cas(v, id, lane, 4u, descending); tfc_df_bitonic_cas(v, id, lane, 2u, descending);
    tfc_df_bitonic_cas(v, id, lane, 1u, descending);
}

inline void tfc_df_warp_bitonic_merge32_desc(thread float& v, thread uint& id, uint lane) {
    tfc_df_bitonic_cas(v, id, lane, 16u, true); tfc_df_bitonic_cas(v, id, lane, 8u, true);
    tfc_df_bitonic_cas(v, id, lane, 4u, true);  tfc_df_bitonic_cas(v, id, lane, 2u, true);
    tfc_df_bitonic_cas(v, id, lane, 1u, true);
}

kernel void tfc_df_bs_topk(
    const device float* Y [[buffer(0)]],
    const device uint*  cands [[buffer(1)]],
    const device uint*  cand_cnt [[buffer(2)]],
    device TfcDFlashLogitCand* out_cands [[buffer(3)]],
    constant TfcDFlashBsTopkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint K = min(p.K, 32u);
    const uint cnt = min(cand_cnt[row], 256u);
    float v = -FLT_MAX;
    uint id = 0xFFFFFFFFu;
    if (tid < cnt) {
        const float raw = Y[ulong(row) * 256u + tid];
        if (tfc_is_finite(raw)) {
            v = raw;
            id = cands[ulong(row) * 256u + tid];
        }
    }
    tfc_df_warp_bitonic_sort32(v, id, lane, true);
    threadgroup float sm_v[8][32];
    threadgroup uint  sm_id[8][32];
    if (lane < K) {
        sm_v[sg][lane] = v;
        sm_id[sg][lane] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float run_v = (lane < K) ? sm_v[0][lane] : -FLT_MAX;
        uint  run_id = (lane < K) ? sm_id[0][lane] : 0xFFFFFFFFu;
        const uint rev = 31u - lane;
        for (uint s = 1u; s < 8u; ++s) {
            const float new_v = (rev < K) ? sm_v[s][rev] : -FLT_MAX;
            const uint  new_id = (rev < K) ? sm_id[s][rev] : 0xFFFFFFFFu;
            if (tfc_df_cand_better(new_v, new_id, run_v, run_id)) {
                run_v = new_v;
                run_id = new_id;
            }
            tfc_df_warp_bitonic_merge32_desc(run_v, run_id, lane);
        }
        if (lane < K) {
            out_cands[ulong(row) * K + lane] = TfcDFlashLogitCand{(run_id != 0xFFFFFFFFu) ? run_v : -INFINITY, run_id};
        }
    }
}
