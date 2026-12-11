// Offline Two-Tier Template + Function Constant (TFC) shader library for Q4 linear projections,
// fused gate/up + SwiGLU, split-K reducers, fused residual + RMSNorm, and utility kernels.
// Retires the final runtime string generator (src/kgen/kgen.{hpp,cpp}) and all inline model shaders.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"
#include "../core/mometal_quant.h"

using namespace metal;

constant uint FC_LIN_N   [[function_constant(FC_DIM_N)]];
constant uint FC_LIN_K   [[function_constant(FC_DIM_K)]];
constant uint FC_LIN_SK  [[function_constant(FC_SPLIT_K)]];
constant bool FC_LIN_A16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_LIN_QS_RAW [[function_constant(FC_QUANT_SCHEME)]];
constant bool HAS_FC_LIN_QS = is_function_constant_defined(FC_LIN_QS_RAW);
constant uint FC_LIN_QS     = HAS_FC_LIN_QS ? FC_LIN_QS_RAW : 0u;
constant uint FC_LIN_QS0    = qscheme_lane(FC_LIN_QS, 0u);
constant uint FC_LIN_QS1    = qscheme_lane(FC_LIN_QS, 1u);

struct TfcLinArgmaxOut   { uint idx; float val; };
struct TfcLinQmmParams   { uint M; uint N; uint K; uint add_residual; };
struct TfcLinNormRt      { uint N; float eps; };
struct TfcLinQmmSkParams { uint M; uint N; uint K; uint add_residual; uint sk; };
struct TfcProjEditParams { uint M; uint D; uint R; uint HC; uint slot_off; uint also_h; float scale; uint _pad; };

inline void tfc_lin_unpack8_h4(uint u, thread half4& qlo, thread half4& qhi) {
    const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    qlo = half4(h0.x, h1.x, h2.x, h3.x);
    qhi = half4(h0.y, h1.y, h2.y, h3.y);
}

// ============================================================================
// 1. 1-Row Q4 GEMV (store, residual, split-K partial, argmax, SwiGLU)
// ============================================================================
inline void tfc_lin_gemv1_accum(
    const device uchar* W0, const device uchar* S0, const device uchar* B0,
    const device half* X, uint KW, uint KG, uint o0, uint wi, thread float (&acc0)[2]
) {
    const uint k0 = wi << 3u, g = wi >> 3u;
    half4 xv[8];
    float xs = 0.0f;
    const device half4* xp = (const device half4*)(X + k0);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        const half4 v = xp[j];
        xv[j] = v;
        xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
    }
    if (qscheme_is_q4_g64(FC_LIN_QS0)) {
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            const ulong w_row = ulong(o) * KW;
            const uint4 uq = tfc_ld_u32x4(W0, w_row + wi, false);
            const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
            acc0[rr] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc0[rr]));
        }
    } else {
        const ulong rb = qscheme_row_bytes(FC_LIN_K, FC_LIN_QS0);
        const ulong sb_row = ulong(qscheme_groups(FC_LIN_K, FC_LIN_QS0)) * 2ul;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            acc0[rr] += tfc_dot32_scheme_h4(
                W0 + ulong(o) * rb, S0 + ulong(o) * sb_row, B0 + ulong(o) * sb_row,
                k0, FC_LIN_QS0, false, xv, xs);
        }
    }
}

template <bool ADD_RES>
kernel void tfc_lin_gemv1_nosk_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        tfc_lin_gemv1_accum(W0, S0, B0, X, KW, KG, o0, wi, acc0);
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) Y[o0 + rr] = ADD_RES ? (Y[o0 + rr] + v) : v;
    }
}

template [[host_name("tfc_lin_gemv1_store")]] kernel void tfc_lin_gemv1_nosk_impl<false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);
template [[host_name("tfc_lin_gemv1_res")]] kernel void tfc_lin_gemv1_nosk_impl<true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);

kernel void tfc_lin_gemv1_part(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u, SK = FC_LIN_SK;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    for (uint wi = tgid.z * 128u + lane * 4u; wi < KW; wi += SK * 128u) {
        tfc_lin_gemv1_accum(W0, S0, B0, X, KW, KG, o0, wi, acc0);
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) Y[ulong(tgid.z) * N + o0 + rr] = v;
    }
}

kernel void tfc_lin_gemv1_argmax(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    device TfcLinArgmaxOut* parts [[buffer(5)]],
    constant TfcLinQmmParams& p   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        tfc_lin_gemv1_accum(W0, S0, B0, X, KW, KG, o0, wi, acc0);
    }
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        if (lane == 0u) {
            const uint o = o0 + rr;
            if (p.add_residual == 0u) Y[o] = v;
            if (tfc_is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) {
                sg_best_v = v;
                sg_best_i = o;
            }
        }
    }
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[s];
            const uint  i = si[s];
            if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[tgid.x].val = bv;
        parts[tgid.x].idx = bi;
    }
}

kernel void tfc_sw_gemv1(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device half*  X  [[buffer(6)]], device half*        Y  [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    float acc1[2] = {0.0f, 0.0f};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            if (qscheme_is_q4_g64(FC_LIN_QS0)) {
                const ulong w_row = ulong(o) * KW;
                const uint4 uq = tfc_ld_u32x4(W0, w_row + wi, false);
                const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
                const float bi = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
                acc0[rr] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc0[rr]));
            } else {
                const ulong rb0 = qscheme_row_bytes(K, FC_LIN_QS0);
                const ulong sb0 = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
                acc0[rr] += tfc_dot32_scheme_h4(
                    W0 + ulong(o) * rb0, S0 + ulong(o) * sb0, B0 + ulong(o) * sb0,
                    k0, FC_LIN_QS0, false, xv, xs);
            }
            if (qscheme_is_q4_g64(FC_LIN_QS1)) {
                const ulong w_row = ulong(o) * KW;
                const uint4 uq = tfc_ld_u32x4(W1, w_row + wi, false);
                const float sc = tfc_bf16f(tfc_ld_u16(S1, ulong(o) * KG + g));
                const float bi = tfc_bf16f(tfc_ld_u16(B1, ulong(o) * KG + g));
                acc1[rr] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc1[rr]));
            } else {
                const ulong rb1 = qscheme_row_bytes(K, FC_LIN_QS1);
                const ulong sb1 = ulong(qscheme_groups(K, FC_LIN_QS1)) * 2ul;
                acc1[rr] += tfc_dot32_scheme_h4(
                    W1 + ulong(o) * rb1, S1 + ulong(o) * sb1, B1 + ulong(o) * sb1,
                    k0, FC_LIN_QS1, false, xv, xs);
            }
        }
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float gv = simd_sum(acc0[rr]), uv = simd_sum(acc1[rr]);
        if (lane == 0u) Y[o0 + rr] = tfc_clamp_h(tfc_silu(gv) * uv);
    }
}

// ============================================================================
// 2. Multi-Row Q4 GEMV (2..3 rows linear, 2..4 rows SwiGLU)
// ============================================================================
template <uint MR>
inline void tfc_lin_gemv_mr_step(
    const device uchar* W0, const device uchar* S0, const device uchar* B0,
    const device half* X, uint K, uint KW, uint KG, uint o0, uint wi,
    thread float (&acc0)[4][MR]
) {
    const uint k0 = wi << 3u, g = wi >> 3u;
    if (!qscheme_is_q4_g64(FC_LIN_QS0)) {
        const ulong rb = qscheme_row_bytes(K, FC_LIN_QS0);
        const ulong sb_row = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
        float xs[MR];
        float d0[4][MR];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            xs[m] = 0.0f;
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 4u; ++rr) d0[rr][m] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint h16 = 0u; h16 < 2u; ++h16) {
            const uint kk = k0 + h16 * 16u;
            half4 q0[4], q1[4], q2[4], q3[4];
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 4u; ++rr) {
                tfc_unpack16_codes_h4(W0 + ulong(o0 + rr) * rb, kk, FC_LIN_QS0, false, q0[rr], q1[rr], q2[rr], q3[rr]);
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MR; ++m) {
                const device half4* xp = (const device half4*)(X + ulong(m) * K + kk);
                const float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
                const float4 s4 = (fx0 + fx1) + (fx2 + fx3);
                xs[m] += (s4.x + s4.y) + (s4.z + s4.w);
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 4u; ++rr) {
                    const float4 p0 = fma(float4(q0[rr]), fx0, float4(q1[rr]) * fx1);
                    const float4 p1 = fma(float4(q2[rr]), fx2, float4(q3[rr]) * fx3);
                    const float4 p = p0 + p1;
                    d0[rr][m] += (p.x + p.y) + (p.z + p.w);
                }
            }
        }
        const uint gi = qscheme_group_idx(k0, FC_LIN_QS0);
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            if (qscheme_is_unquant(FC_LIN_QS0)) {
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) acc0[rr][m] += d0[rr][m];
            } else {
                const uint o = o0 + rr;
                const float sc = tfc_bf16f(tfc_ld_u16_b(S0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                const float bi = tfc_bf16f(tfc_ld_u16_b(B0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) acc0[rr][m] = fma(sc, d0[rr][m], fma(bi, xs[m], acc0[rr][m]));
            }
        }
        return;
    }
    uint4 uq0[4]; float sc0[4], bi0[4];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint o = o0 + rr;
        uq0[rr] = tfc_ld_u32x4(W0, ulong(o) * KW + wi, false);
        sc0[rr] = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
        bi0[rr] = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
    }
    float xs[MR];
    float d0[4][MR];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; ++m) {
        xs[m] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) d0[rr][m] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        half4 ql0[4], qh0[4];
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint u0 = (t == 0u) ? uq0[rr].x : ((t == 1u) ? uq0[rr].y : ((t == 2u) ? uq0[rr].z : uq0[rr].w));
            tfc_lin_unpack8_h4(u0, ql0[rr], qh0[rr]);
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            const uint4 xu = *(const device uint4*)(X + ulong(m) * K + k0 + t * 8u);
            const half4 xl = as_type<half4>(xu.xy), xh = as_type<half4>(xu.zw);
            xs[m] += ((float(xl.x) + float(xl.y)) + (float(xl.z) + float(xl.w))) +
                     ((float(xh.x) + float(xh.y)) + (float(xh.z) + float(xh.w)));
            const float4 fxl = float4(xl), fxh = float4(xh);
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 4u; ++rr) {
                const float4 p0 = fma(float4(ql0[rr]), fxl, float4(qh0[rr]) * fxh);
                d0[rr][m] += (p0.x + p0.y) + (p0.z + p0.w);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            acc0[rr][m] = fma(sc0[rr], d0[rr][m], fma(bi0[rr], xs[m], acc0[rr][m]));
        }
    }
}

template <uint MR, bool ADD_RES>
kernel void tfc_lin_gemv_mr_nosk_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 4u;
    float acc0[4][MR];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr)
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) acc0[rr][m] = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        tfc_lin_gemv_mr_step<MR>(W0, S0, B0, X, K, KW, KG, o0, wi, acc0);
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint o = o0 + rr;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            const float v = simd_sum(acc0[rr][m]);
            const ulong idx = ulong(m) * N + o;
            if (lane == 0u) Y[idx] = ADD_RES ? (Y[idx] + v) : v;
        }
    }
}

template [[host_name("tfc_lin_gemv2_store")]] kernel void tfc_lin_gemv_mr_nosk_impl<2u, false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);
template [[host_name("tfc_lin_gemv2_res")]] kernel void tfc_lin_gemv_mr_nosk_impl<2u, true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);
template [[host_name("tfc_lin_gemv3_store")]] kernel void tfc_lin_gemv_mr_nosk_impl<3u, false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);
template [[host_name("tfc_lin_gemv3_res")]] kernel void tfc_lin_gemv_mr_nosk_impl<3u, true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);

template <uint MR>
kernel void tfc_lin_gemv_mr_part_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u, SK = FC_LIN_SK;
    const uint o0 = (tgid.x * 4u + sg) * 4u;
    float acc0[4][MR];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr)
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) acc0[rr][m] = 0.0f;
    const uint k_chunks = (KW + 127u) >> 7u;
    const uint c_per = (k_chunks + SK - 1u) / SK;
    const uint c_lo = min(k_chunks, tgid.z * c_per), c_hi = min(k_chunks, c_lo + c_per);
    for (uint ci = c_lo; ci < c_hi; ++ci) {
        const uint wi = ci * 128u + lane * 4u;
        if (wi >= KW) break;
        tfc_lin_gemv_mr_step<MR>(W0, S0, B0, X, K, KW, KG, o0, wi, acc0);
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint o = o0 + rr;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            const float v = simd_sum(acc0[rr][m]);
            if (lane == 0u) Y[ulong(tgid.z) * (MR * N) + ulong(m) * N + o] = v;
        }
    }
}

template [[host_name("tfc_lin_gemv2_part")]] kernel void tfc_lin_gemv_mr_part_impl<2u>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);
template [[host_name("tfc_lin_gemv3_part")]] kernel void tfc_lin_gemv_mr_part_impl<3u>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, uint3, uint, uint);

template <uint MR>
kernel void tfc_sw_gemv_mr_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device half*  X  [[buffer(6)]], device half*        Y  [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o = tgid.x * 4u + sg;
    float acc0[MR], acc1[MR];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        if (!qscheme_is_q4_g64(FC_LIN_QS0) || !qscheme_is_q4_g64(FC_LIN_QS1)) {
            const ulong rb0 = qscheme_row_bytes(K, FC_LIN_QS0), sb0 = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
            const ulong rb1 = qscheme_row_bytes(K, FC_LIN_QS1), sb1 = ulong(qscheme_groups(K, FC_LIN_QS1)) * 2ul;
            float xs[MR], d0[MR], d1[MR];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MR; ++m) { xs[m] = 0.0f; d0[m] = 0.0f; d1[m] = 0.0f; }
            #pragma clang loop unroll(full)
            for (uint h16 = 0u; h16 < 2u; ++h16) {
                const uint kk = k0 + h16 * 16u;
                half4 a0, a1, a2, a3, b0, b1, b2, b3;
                tfc_unpack16_codes_h4(W0 + ulong(o) * rb0, kk, FC_LIN_QS0, false, a0, a1, a2, a3);
                tfc_unpack16_codes_h4(W1 + ulong(o) * rb1, kk, FC_LIN_QS1, false, b0, b1, b2, b3);
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) {
                    const device half4* xp = (const device half4*)(X + ulong(m) * K + kk);
                    const float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
                    const float4 s4 = (fx0 + fx1) + (fx2 + fx3);
                    xs[m] += (s4.x + s4.y) + (s4.z + s4.w);
                    const float4 p0 = fma(float4(a0), fx0, float4(a1) * fx1) + fma(float4(a2), fx2, float4(a3) * fx3);
                    const float4 p1 = fma(float4(b0), fx0, float4(b1) * fx1) + fma(float4(b2), fx2, float4(b3) * fx3);
                    d0[m] += (p0.x + p0.y) + (p0.z + p0.w);
                    d1[m] += (p1.x + p1.y) + (p1.z + p1.w);
                }
            }
            if (qscheme_is_unquant(FC_LIN_QS0)) {
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) acc0[m] += d0[m];
            } else {
                const uint gi0 = qscheme_group_idx(k0, FC_LIN_QS0);
                const float sc0 = tfc_bf16f(tfc_ld_u16_b(S0 + ulong(o) * sb0 + ulong(gi0) * 2ul));
                const float bi0 = tfc_bf16f(tfc_ld_u16_b(B0 + ulong(o) * sb0 + ulong(gi0) * 2ul));
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) acc0[m] = fma(sc0, d0[m], fma(bi0, xs[m], acc0[m]));
            }
            if (qscheme_is_unquant(FC_LIN_QS1)) {
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) acc1[m] += d1[m];
            } else {
                const uint gi1 = qscheme_group_idx(k0, FC_LIN_QS1);
                const float sc1 = tfc_bf16f(tfc_ld_u16_b(S1 + ulong(o) * sb1 + ulong(gi1) * 2ul));
                const float bi1 = tfc_bf16f(tfc_ld_u16_b(B1 + ulong(o) * sb1 + ulong(gi1) * 2ul));
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < MR; ++m) acc1[m] = fma(sc1, d1[m], fma(bi1, xs[m], acc1[m]));
            }
            continue;
        }
        const uint4 uq0 = tfc_ld_u32x4(W0, ulong(o) * KW + wi, false);
        const float sc0 = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
        const float bi0 = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
        const uint4 uq1 = tfc_ld_u32x4(W1, ulong(o) * KW + wi, false);
        const float sc1 = tfc_bf16f(tfc_ld_u16(S1, ulong(o) * KG + g));
        const float bi1 = tfc_bf16f(tfc_ld_u16(B1, ulong(o) * KG + g));
        float xs[MR], d0[MR], d1[MR];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) { xs[m] = 0.0f; d0[m] = 0.0f; d1[m] = 0.0f; }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            half4 ql0, qh0, ql1, qh1;
            const uint u0 = (t == 0u) ? uq0.x : ((t == 1u) ? uq0.y : ((t == 2u) ? uq0.z : uq0.w));
            const uint u1 = (t == 0u) ? uq1.x : ((t == 1u) ? uq1.y : ((t == 2u) ? uq1.z : uq1.w));
            tfc_lin_unpack8_h4(u0, ql0, qh0);
            tfc_lin_unpack8_h4(u1, ql1, qh1);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MR; ++m) {
                const uint4 xu = *(const device uint4*)(X + ulong(m) * K + k0 + t * 8u);
                const half4 xl = as_type<half4>(xu.xy), xh = as_type<half4>(xu.zw);
                xs[m] += ((float(xl.x) + float(xl.y)) + (float(xl.z) + float(xl.w))) +
                         ((float(xh.x) + float(xh.y)) + (float(xh.z) + float(xh.w)));
                const float4 fxl = float4(xl), fxh = float4(xh);
                const float4 p0 = fma(float4(ql0), fxl, float4(qh0) * fxh);
                d0[m] += (p0.x + p0.y) + (p0.z + p0.w);
                const float4 p1 = fma(float4(ql1), fxl, float4(qh1) * fxh);
                d1[m] += (p1.x + p1.y) + (p1.z + p1.w);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            acc0[m] = fma(sc0, d0[m], fma(bi0, xs[m], acc0[m]));
            acc1[m] = fma(sc1, d1[m], fma(bi1, xs[m], acc1[m]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; ++m) {
        const float gv = simd_sum(acc0[m]), uv = simd_sum(acc1[m]);
        if (lane == 0u) Y[ulong(m) * N + o] = tfc_clamp_h(tfc_silu(gv) * uv);
    }
}

template [[host_name("tfc_sw_gemv2")]] kernel void tfc_sw_gemv_mr_impl<2u>(
    const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    const device half*, device half*, uint3, uint, uint);
template [[host_name("tfc_sw_gemv3")]] kernel void tfc_sw_gemv_mr_impl<3u>(
    const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    const device half*, device half*, uint3, uint, uint);

kernel void tfc_sw_gemv4(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device half*  X  [[buffer(6)]], device half*        Y  [[buffer(7)]],
    constant TfcLinQmmParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2][4], acc1[2][4];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 2u; ++rr)
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 4u; ++m) { acc0[rr][m] = 0.0f; acc1[rr][m] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        if (!qscheme_is_q4_g64(FC_LIN_QS0) || !qscheme_is_q4_g64(FC_LIN_QS1)) {
            const ulong rb0 = qscheme_row_bytes(K, FC_LIN_QS0), sb0 = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
            const ulong rb1 = qscheme_row_bytes(K, FC_LIN_QS1), sb1 = ulong(qscheme_groups(K, FC_LIN_QS1)) * 2ul;
            float xs[4], d0[2][4], d1[2][4];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 4u; ++m) {
                xs[m] = 0.0f;
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 2u; ++rr) { d0[rr][m] = 0.0f; d1[rr][m] = 0.0f; }
            }
            #pragma clang loop unroll(full)
            for (uint h16 = 0u; h16 < 2u; ++h16) {
                const uint kk = k0 + h16 * 16u;
                half4 a0[2], a1[2], a2[2], a3[2], b0[2], b1[2], b2[2], b3[2];
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 2u; ++rr) {
                    const uint o = o0 + rr;
                    tfc_unpack16_codes_h4(W0 + ulong(o) * rb0, kk, FC_LIN_QS0, false, a0[rr], a1[rr], a2[rr], a3[rr]);
                    tfc_unpack16_codes_h4(W1 + ulong(o) * rb1, kk, FC_LIN_QS1, false, b0[rr], b1[rr], b2[rr], b3[rr]);
                }
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < p.M) {
                        const device half4* xp = (const device half4*)(X + ulong(m) * K + kk);
                        const float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
                        const float4 s4 = (fx0 + fx1) + (fx2 + fx3);
                        xs[m] += (s4.x + s4.y) + (s4.z + s4.w);
                        #pragma clang loop unroll(full)
                        for (uint rr = 0u; rr < 2u; ++rr) {
                            const float4 p0 = fma(float4(a0[rr]), fx0, float4(a1[rr]) * fx1) + fma(float4(a2[rr]), fx2, float4(a3[rr]) * fx3);
                            const float4 p1 = fma(float4(b0[rr]), fx0, float4(b1[rr]) * fx1) + fma(float4(b2[rr]), fx2, float4(b3[rr]) * fx3);
                            d0[rr][m] += (p0.x + p0.y) + (p0.z + p0.w);
                            d1[rr][m] += (p1.x + p1.y) + (p1.z + p1.w);
                        }
                    }
                }
            }
            const uint gi0 = qscheme_group_idx(k0, FC_LIN_QS0);
            const uint gi1 = qscheme_group_idx(k0, FC_LIN_QS1);
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint o = o0 + rr;
                if (qscheme_is_unquant(FC_LIN_QS0)) {
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 4u; ++m) acc0[rr][m] += d0[rr][m];
                } else {
                    const float sc0 = tfc_bf16f(tfc_ld_u16_b(S0 + ulong(o) * sb0 + ulong(gi0) * 2ul));
                    const float bi0 = tfc_bf16f(tfc_ld_u16_b(B0 + ulong(o) * sb0 + ulong(gi0) * 2ul));
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 4u; ++m) acc0[rr][m] = fma(sc0, d0[rr][m], fma(bi0, xs[m], acc0[rr][m]));
                }
                if (qscheme_is_unquant(FC_LIN_QS1)) {
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 4u; ++m) acc1[rr][m] += d1[rr][m];
                } else {
                    const float sc1 = tfc_bf16f(tfc_ld_u16_b(S1 + ulong(o) * sb1 + ulong(gi1) * 2ul));
                    const float bi1 = tfc_bf16f(tfc_ld_u16_b(B1 + ulong(o) * sb1 + ulong(gi1) * 2ul));
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 4u; ++m) acc1[rr][m] = fma(sc1, d1[rr][m], fma(bi1, xs[m], acc1[rr][m]));
                }
            }
            continue;
        }
        uint4 uq0[2], uq1[2];
        float sc0[2], bi0[2], sc1[2], bi1[2];
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = o0 + rr;
            uq0[rr] = tfc_ld_u32x4(W0, ulong(o) * KW + wi, false);
            sc0[rr] = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
            bi0[rr] = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
            uq1[rr] = tfc_ld_u32x4(W1, ulong(o) * KW + wi, false);
            sc1[rr] = tfc_bf16f(tfc_ld_u16(S1, ulong(o) * KG + g));
            bi1[rr] = tfc_bf16f(tfc_ld_u16(B1, ulong(o) * KG + g));
        }
        float xs[4], d0[2][4], d1[2][4];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 4u; ++m) {
            xs[m] = 0.0f;
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; ++rr) { d0[rr][m] = 0.0f; d1[rr][m] = 0.0f; }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            half4 ql0[2], qh0[2], ql1[2], qh1[2];
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint u0 = (t == 0u) ? uq0[rr].x : ((t == 1u) ? uq0[rr].y : ((t == 2u) ? uq0[rr].z : uq0[rr].w));
                const uint u1 = (t == 0u) ? uq1[rr].x : ((t == 1u) ? uq1[rr].y : ((t == 2u) ? uq1[rr].z : uq1[rr].w));
                tfc_lin_unpack8_h4(u0, ql0[rr], qh0[rr]);
                tfc_lin_unpack8_h4(u1, ql1[rr], qh1[rr]);
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 4u; ++m) {
                if (m < p.M) {
                    const uint4 xu = *(const device uint4*)(X + ulong(m) * K + k0 + t * 8u);
                    const half4 xl = as_type<half4>(xu.xy), xh = as_type<half4>(xu.zw);
                    xs[m] += ((float(xl.x) + float(xl.y)) + (float(xl.z) + float(xl.w))) +
                             ((float(xh.x) + float(xh.y)) + (float(xh.z) + float(xh.w)));
                    #pragma clang loop unroll(full)
                    for (uint rr = 0u; rr < 2u; ++rr) {
                        const half4 p0 = fma(ql0[rr], xl, qh0[rr] * xh);
                        d0[rr][m] += (float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w));
                        const half4 p1 = fma(ql1[rr], xl, qh1[rr] * xh);
                        d1[rr][m] += (float(p1.x) + float(p1.y)) + (float(p1.z) + float(p1.w));
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 4u; ++m) {
                acc0[rr][m] = fma(sc0[rr], d0[rr][m], fma(bi0[rr], xs[m], acc0[rr][m]));
                acc1[rr][m] = fma(sc1[rr], d1[rr][m], fma(bi1[rr], xs[m], acc1[rr][m]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint o = o0 + rr;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 4u; ++m) {
            const float gv = simd_sum(acc0[rr][m]), uv = simd_sum(acc1[rr][m]);
            if (lane == 0u && m < p.M) Y[ulong(m) * N + o] = tfc_clamp_h(tfc_silu(gv) * uv);
        }
    }
}

// ============================================================================
// 3. Register-MMA 8/16/24-Row Blocks (Linear store/res/part + SwiGLU)
// ============================================================================
template <uint NB, uint TN, bool ADD_RES>
kernel void tfc_lin_nb_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    constant TfcLinQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, G = K >> 6u;
    constexpr uint KS = 8u, BM = 8u * NB;
    threadgroup float red[KS][TN][NB * 64u];
    const uint n0 = tgid.x * (8u * TN), m0 = tgid.y * BM;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) { acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f; }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c)
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint gm = m0 + 8u * c + fn + r;
            mok[c][r] = gm < p.M;
            xr[c][r] = X + ulong(mok[c][r] ? gm : 0u) * K;
        }

    for (uint g = sg; g < G; g += KS) {
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        if (qscheme_is_q4_g64(FC_LIN_QS0)) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
                sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
                bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
            }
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
        if (qscheme_is_q4_g64(FC_LIN_QS0)) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint2 wq = wq0[t];
                const float sc = sc0[t], bi = bi0[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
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
        } else {
            const ulong rb = qscheme_row_bytes(K, FC_LIN_QS0);
            const ulong sb_row = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                tfc_mma64_scheme_nb<NB>(
                    W0 + ulong(n) * rb, S0 + ulong(n) * sb_row, B0 + ulong(n) * sb_row,
                    g, b, FC_LIN_QS0, FC_LIN_A16, Bm, xs, acc0[t]);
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

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6u;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB);
        const uint t     = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v0 += red[k][t][c_idx * 64u + r * 8u + m];
            const ulong idx = ulong(gm) * N + gn;
            Y[idx] = ADD_RES ? (Y[idx] + v0) : v0;
        }
    }
}

template [[host_name("tfc_lin_nb1_store")]] kernel void tfc_lin_nb_impl<1u, 4u, false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_nb1_res")]] kernel void tfc_lin_nb_impl<1u, 4u, true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_nb2_store")]] kernel void tfc_lin_nb_impl<2u, 4u, false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_nb2_res")]] kernel void tfc_lin_nb_impl<2u, 4u, true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_nb3_store")]] kernel void tfc_lin_nb_impl<3u, 2u, false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_nb3_res")]] kernel void tfc_lin_nb_impl<3u, 2u, true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);

kernel void tfc_lin_nb1_part(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half*  X  [[buffer(3)]], device float*       Y  [[buffer(4)]],
    constant TfcLinQmmSkParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, G = K >> 6u, SK = FC_LIN_SK;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN][64u];
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }

    const uint gm0 = m0 + fn, gm1 = gm0 + 1u;
    const bool mok0 = gm0 < p.M, mok1 = gm1 < p.M;
    const device half* xr0 = X + ulong(mok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + ulong(mok1 ? gm1 : 0u) * K;

    for (uint g = tgid.z * KS + sg; g < G; g += SK * KS) {
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        if (qscheme_is_q4_g64(FC_LIN_QS0)) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
                sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
                bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
            }
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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

        if (qscheme_is_q4_g64(FC_LIN_QS0)) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint2 wq = wq0[t];
                const float sc = sc0[t], bi = bi0[t] - 1024.0f * sc;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
                acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
            }
        } else {
            const ulong rb = qscheme_row_bytes(K, FC_LIN_QS0);
            const ulong sb_row = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                tfc_mma64_scheme_m8(
                    W0 + ulong(n) * rb, S0 + ulong(n) * sb_row, B0 + ulong(n) * sb_row,
                    g, b, FC_LIN_QS0, FC_LIN_A16, Bm, s0, s1, acc0[t][0], acc0[t][1]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v0 += red[k][t][r * 8u + m];
            Y[ulong(tgid.z) * (ulong(p.M) * N) + ulong(gm) * N + gn] = v0;
        }
    }
}

template <uint NB, uint TN>
kernel void tfc_sw_nb_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device half*  X  [[buffer(6)]], device half*        Y  [[buffer(7)]],
    constant TfcLinQmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, G = K >> 6u;
    constexpr uint KS = 8u, BM = 8u * NB;
    threadgroup float red[2][KS][TN][NB * 64u];
    const uint n0 = tgid.x * (8u * TN), m0 = tgid.y * BM;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][NB][2], acc1[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f;
            acc1[t][c][0] = 0.0f; acc1[t][c][1] = 0.0f;
        }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c)
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint gm = m0 + 8u * c + fn + r;
            mok[c][r] = gm < p.M;
            xr[c][r] = X + ulong(mok[c][r] ? gm : 0u) * K;
        }

    for (uint g = sg; g < G; g += KS) {
        uint2 wq0[TN], wq1[TN];
        float sc0[TN], bi0[TN], sc1[TN], bi1[TN];
        if (qscheme_is_q4_g64(FC_LIN_QS0)) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
                sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
                bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
            }
        }
        if (qscheme_is_q4_g64(FC_LIN_QS1)) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq1[t] = tfc_ld_u32x2(W1, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
                sc1[t] = tfc_bf16f(tfc_ld_u16(S1, ulong(n) * G + g));
                bi1[t] = tfc_bf16f(tfc_ld_u16(B1, ulong(n) * G + g));
            }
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
            if (qscheme_is_q4_g64(FC_LIN_QS0)) {
                const uint2 wq = wq0[t];
                const float sc = sc0[t], bi = bi0[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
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
            } else {
                const uint n = n0 + 8u * t + fm;
                const ulong rb0 = qscheme_row_bytes(K, FC_LIN_QS0), sb0 = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
                tfc_mma64_scheme_nb<NB>(
                    W0 + ulong(n) * rb0, S0 + ulong(n) * sb0, B0 + ulong(n) * sb0,
                    g, b, FC_LIN_QS0, FC_LIN_A16, Bm, xs, acc0[t]);
            }
            if (qscheme_is_q4_g64(FC_LIN_QS1)) {
                const uint2 wq = wq1[t];
                const float sc = sc1[t], bi = bi1[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < NB; ++c) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) {
                    acc1[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc1[t][c][0]));
                    acc1[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc1[t][c][1]));
                }
            } else {
                const uint n = n0 + 8u * t + fm;
                const ulong rb1 = qscheme_row_bytes(K, FC_LIN_QS1), sb1 = ulong(qscheme_groups(K, FC_LIN_QS1)) * 2ul;
                tfc_mma64_scheme_nb<NB>(
                    W1 + ulong(n) * rb1, S1 + ulong(n) * sb1, B1 + ulong(n) * sb1,
                    g, b, FC_LIN_QS1, FC_LIN_A16, Bm, xs, acc1[t]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            red[0][sg][t][c * 64u + fm * 8u + fn]      = acc0[t][c][0];
            red[0][sg][t][c * 64u + fm * 8u + fn + 1u] = acc0[t][c][1];
            red[1][sg][t][c * 64u + fm * 8u + fn]      = acc1[t][c][0];
            red[1][sg][t][c * 64u + fm * 8u + fn + 1u] = acc1[t][c][1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6u;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB);
        const uint t     = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f, v1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                v0 += red[0][k][t][c_idx * 64u + r * 8u + m];
                v1 += red[1][k][t][c_idx * 64u + r * 8u + m];
            }
            Y[ulong(gm) * N + gn] = tfc_clamp_h(tfc_silu(v0) * v1);
        }
    }
}

template [[host_name("tfc_sw_nb1")]] kernel void tfc_sw_nb_impl<1u, 2u>(
    const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    const device half*, device half*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_sw_nb2")]] kernel void tfc_sw_nb_impl<2u, 1u>(
    const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    const device half*, device half*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_sw_nb3")]] kernel void tfc_sw_nb_impl<3u, 1u>(
    const device uchar*, const device uchar*, const device uchar*,
    const device uchar*, const device uchar*, const device uchar*,
    const device half*, device half*, constant TfcLinQmmParams&, uint2, uint, uint);

// ============================================================================
// 4. 64-Row Double-Buffered Tiled GEMM (Linear store/res + SwiGLU)
// ============================================================================
inline void tfc_tiled_dequant_store(uint2 uq, half2 sc_h, half2 bi_h, threadgroup half4* dst) {
    const uint ws[2] = {uq.x, uq.y};
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 2u; ++w) {
        const uint u = ws[w];
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
        dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

template <bool ADD_RES>
kernel void tfc_lin_tiled_impl(
    const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half*  X [[buffer(3)]], device float*       Y [[buffer(4)]],
    constant TfcLinQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 64u;
    if (m0 >= p.M) return;

    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im)
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar, gn_ld = n0 + br;
    const bool gm_ok = gm_ld < p.M;
    const ulong w_row = ulong(gn_ld) * KW, s_row = ulong(gn_ld) * KG;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    if (!qscheme_is_q4_g64(FC_LIN_QS0)) {
        const ulong rb = qscheme_row_bytes(K, FC_LIN_QS0);
        const ulong sb_row = ulong(qscheme_groups(K, FC_LIN_QS0)) * 2ul;
        const device uchar* rw = W + ulong(gn_ld) * rb;
        const device uchar* rs = S + ulong(gn_ld) * sb_row;
        const device uchar* rbi = B + ulong(gn_ld) * sb_row;
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + ac);
                sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
            } else {
                sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
            }
            tfc_dequant16_to_tg(rw, rs, rbi, bc, FC_LIN_QS0, FC_LIN_A16, (threadgroup half4*)(&sB[0][br][bc]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u, buf = 0u; k0 < K; k0 += 32u, buf ^= 1u) {
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < K;
            if (has_nxt) {
                const uint nb = buf ^ 1u;
                threadgroup half4* sa_dst = (threadgroup half4*)(&sA[nb][ar][ac]);
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                    sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
                } else {
                    sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
                }
                tfc_dequant16_to_tg(rw, rs, rbi, k_nxt + bc, FC_LIN_QS0, FC_LIN_A16, (threadgroup half4*)(&sB[nb][br][bc]));
            }
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[buf][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[buf][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[buf][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[buf][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im)
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
            if (has_nxt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
    half2 sc_h, bi_h;
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        sc_h = half2(half(tfc_bf16f(tfc_ld_u16(S, s_row))));
        bi_h = half2(half(tfc_bf16f(tfc_ld_u16(B, s_row))));
        const uint2 uq = tfc_ld_u32x2(W, w_row + bh * 2u, FC_LIN_A16);
        tfc_tiled_dequant_store(uq, sc_h, bi_h, sb_dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        const uint k_a1 = k0 + 32u + ac;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k_a1);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint2 puq = tfc_ld_u32x2(W, w_row + (k0 >> 3u) + 4u + bh * 2u, FC_LIN_A16);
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
                for (uint im = 0u; im < 4u; ++im)
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[1][br][bc]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            tfc_tiled_dequant_store(puq, sc_h, bi_h, sb_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            ns_raw = tfc_ld_u16(S, s_row + (k_nxt >> 6u));
            nb_raw = tfc_ld_u16(B, s_row + (k_nxt >> 6u));
            nuq = tfc_ld_u32x2(W, w_row + (k_nxt >> 3u) + bh * 2u, FC_LIN_A16);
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
                for (uint im = 0u; im < 4u; ++im)
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][br][bc]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            sc_h = half2(half(tfc_bf16f(ns_raw)));
            bi_h = half2(half(tfc_bf16f(nb_raw)));
            tfc_tiled_dequant_store(nuq, sc_h, bi_h, sb_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    }

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                device float2* yp = (device float2*)(yr + gn0);
                *yp = ADD_RES ? (*yp + vv) : vv;
            }
        }
    }
}

template [[host_name("tfc_lin_tiled_store")]] kernel void tfc_lin_tiled_impl<false>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*,
    constant TfcLinQmmParams&, uint2, uint2, uint, uint, uint);
template [[host_name("tfc_lin_tiled_res")]] kernel void tfc_lin_tiled_impl<true>(
    const device uchar*, const device uchar*, const device uchar*, const device half*, device float*,
    constant TfcLinQmmParams&, uint2, uint2, uint, uint, uint);

kernel void tfc_sw_tiled(
    const device uchar* Wg [[buffer(0)]], const device uchar* Sg [[buffer(1)]], const device uchar* Bg [[buffer(2)]],
    const device uchar* Wu [[buffer(3)]], const device uchar* Su [[buffer(4)]], const device uchar* Bu [[buffer(5)]],
    const device half*  X  [[buffer(6)]], device half*        Y  [[buffer(7)]],
    constant TfcLinQmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 32u;
    if (m0 >= p.M) return;

    threadgroup half sA[2][64][32];
    threadgroup half sBg[2][32][32], sBu[2][32][32];
    simdgroup_float8x8 ag[4][2], au[4][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im)
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 2u; ++in_) {
            ag[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 16u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const bool is_u = (tid >= 64u);
    const uint btid = tid & 63u, br = btid >> 1u, bh = btid & 1u, bc = bh * 16u;
    const uint gn_ld = n0 + br;
    const device uchar* Wp = is_u ? Wu : Wg;
    const device uchar* Sp = is_u ? Su : Sg;
    const device uchar* Bp = is_u ? Bu : Bg;
    const ulong w_row = ulong(gn_ld) * KW, s_row = ulong(gn_ld) * KG;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    if (!qscheme_is_q4_g64(FC_LIN_QS0) || !qscheme_is_q4_g64(FC_LIN_QS1)) {
        const uint code_p = is_u ? FC_LIN_QS1 : FC_LIN_QS0;
        const ulong rb = qscheme_row_bytes(K, code_p);
        const ulong sb_row = ulong(qscheme_groups(K, code_p)) * 2ul;
        const device uchar* rw = Wp + ulong(gn_ld) * rb;
        const device uchar* rs = Sp + ulong(gn_ld) * sb_row;
        const device uchar* rbi = Bp + ulong(gn_ld) * sb_row;
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + ac);
                sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
            } else {
                sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
            }
            tfc_dequant16_to_tg(rw, rs, rbi, bc, code_p, FC_LIN_A16, sb_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u, buf = 0u; k0 < K; k0 += 32u, buf ^= 1u) {
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < K;
            if (has_nxt) {
                const uint nb = buf ^ 1u;
                threadgroup half4* sa_dst = (threadgroup half4*)(&sA[nb][ar][ac]);
                threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[nb][br][bc] : &sBg[nb][br][bc]);
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                    sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
                } else {
                    sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
                }
                tfc_dequant16_to_tg(rw, rs, rbi, k_nxt + bc, code_p, FC_LIN_A16, sb_dst);
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], bg[2], bu[2];
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[buf][sg_m + 8u * im][kk], 32);
                simdgroup_load(bg[0], &sBg[buf][sg_n][kk],      32, ulong2(0, 0), true);
                simdgroup_load(bg[1], &sBg[buf][sg_n + 8u][kk], 32, ulong2(0, 0), true);
                simdgroup_load(bu[0], &sBu[buf][sg_n][kk],      32, ulong2(0, 0), true);
                simdgroup_load(bu[1], &sBu[buf][sg_n + 8u][kk], 32, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im) {
                    simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                    simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                    simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                    simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
                }
            }
            if (has_nxt) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
    half2 sc_h, bi_h;
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, s_row))));
        bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, s_row))));
        const uint2 uq = tfc_ld_u32x2(Wp, w_row + bh * 2u, FC_LIN_A16);
        tfc_tiled_dequant_store(uq, sc_h, bi_h, sb_dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        const uint k_a1 = k0 + 32u + ac;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k_a1);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint2 puq = tfc_ld_u32x2(Wp, w_row + (k0 >> 3u) + 4u + bh * 2u, FC_LIN_A16);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][kk], 32);
            simdgroup_load(bg[0], &sBg[0][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bg[1], &sBg[0][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_load(bu[0], &sBu[0][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bu[1], &sBu[0][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
            }
        }
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[1][br][bc] : &sBg[1][br][bc]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            tfc_tiled_dequant_store(puq, sc_h, bi_h, sb_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < K;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            ns_raw = tfc_ld_u16(Sp, s_row + (k_nxt >> 6u));
            nb_raw = tfc_ld_u16(Bp, s_row + (k_nxt >> 6u));
            nuq = tfc_ld_u32x2(Wp, w_row + (k_nxt >> 3u) + bh * 2u, FC_LIN_A16);
        }
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][kk], 32);
            simdgroup_load(bg[0], &sBg[1][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bg[1], &sBg[1][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_load(bu[0], &sBu[1][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bu[1], &sBu[1][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
            }
        }
        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            sc_h = half2(half(tfc_bf16f(ns_raw)));
            bi_h = half2(half(tfc_bf16f(nb_raw)));
            tfc_tiled_dequant_store(nuq, sc_h, bi_h, sb_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    }

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Y + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float g0 = ag[im][in_].thread_elements()[0], g1 = ag[im][in_].thread_elements()[1];
                const float u0 = au[im][in_].thread_elements()[0], u1 = au[im][in_].thread_elements()[1];
                *(device half2*)(yr + gn0) = tfc_clamp_h2(float2(tfc_silu(g0) * u0, tfc_silu(g1) * u1));
            }
        }
    }
}

// ============================================================================
// 5. Split-K Reducers, Fused Residual + RMSNorm, and Utility Kernels
// ============================================================================
kernel void tfc_lin_sk_reduce(
    const device float* partY [[buffer(0)]],
    device float*       Y     [[buffer(1)]],
    constant TfcLinQmmSkParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint N = FC_LIN_N, SK = FC_LIN_SK;
    const uint total = p.M * N;
    if (gid >= total) return;
    float s = p.add_residual ? Y[gid] : 0.0f;
    if (SK == 2u) {
        s += partY[gid] + partY[ulong(total) + gid];
    } else {
        for (uint k = 0u; k < SK; ++k) s += partY[ulong(k) * total + gid];
    }
    Y[gid] = s;
}

// Multi-row fused split-K residual add + sum-of-squares pass 1 (TG = 128, handles any M via n_tg.y).
kernel void tfc_lin_reduce_add_sumsq(
    const device float4* part    [[buffer(0)]],
    device float4*       h       [[buffer(1)]],
    device float*        part_sq [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint N4 = FC_LIN_N >> 2u, TILES = FC_LIN_N >> 9u, SK = FC_LIN_SK;
    constexpr uint NSG = 4u;
    const uint TOTAL4 = n_tg.y * N4;
    const uint row = tgid.y, i4 = row * N4 + tgid.x * 128u + tid;
    float4 acc = h[i4];
    if (SK == 2u) {
        acc += part[i4] + part[TOTAL4 + i4];
    } else {
        for (uint s = 0u; s < SK; ++s) acc += part[s * TOTAL4 + i4];
    }
    h[i4] = acc;
    float sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, acc.w * acc.w)));
    threadgroup float smem[32];
    const uint sg = tid >> 5u, lane = tid & 31u;
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < NSG) ? smem[lane] : 0.0f);
        if (lane == 0u) part_sq[row * TILES + tgid.x] = tot;
    }
}

// Fused 1-pass split-K residual add + RMSNorm for 1..M rows (grid=(M,1,1), TG=1024, N <= 8192).
kernel void tfc_lin_reduce1_norm(
    const device float4* part [[buffer(0)]],
    device float4*       h    [[buffer(1)]],
    const device ushort* nw   [[buffer(2)]],
    device half4*        x    [[buffer(3)]],
    constant TfcLinNormRt& nr [[buffer(4)]],
    uint row    [[threadgroup_position_in_grid]],
    uint n_rows [[threadgroups_per_grid]],
    uint tid    [[thread_position_in_threadgroup]]
) {
    const uint N4 = FC_LIN_N >> 2u, SK = FC_LIN_SK;
    const uint TOTAL4 = n_rows * N4;
    const uint base = row * N4;
    constexpr uint TG = 1024u, NSG = 32u;
    threadgroup float smem[32];
    const uint sg = tid >> 5u, lane = tid & 31u;
    float4 v0 = float4(0.0f), v1 = float4(0.0f);
    float sq = 0.0f;
    const uint tid1 = tid + TG;
    if (tid < N4) {
        const uint i = base + tid;
        float4 acc = h[i];
        if (SK == 2u) acc += part[i] + part[TOTAL4 + i];
        else for (uint s = 0u; s < SK; ++s) acc += part[s * TOTAL4 + i];
        h[i] = acc;
        v0 = acc;
        sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
    }
    if (tid1 < N4) {
        const uint i = base + tid1;
        float4 acc = h[i];
        if (SK == 2u) acc += part[i] + part[TOTAL4 + i];
        else for (uint s = 0u; s < SK; ++s) acc += part[s * TOTAL4 + i];
        h[i] = acc;
        v1 = acc;
        sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < NSG) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrt(tot / float(nr.N) + nr.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];
    if (tid < N4) {
        const packed_ushort4 wb = *(const device packed_ushort4*)(nw + tid * 4u);
        x[base + tid] = tfc_clamp_h4(v0 * (inv_rms * float4(tfc_bf16f(wb.x), tfc_bf16f(wb.y), tfc_bf16f(wb.z), tfc_bf16f(wb.w))));
    }
    if (tid1 < N4) {
        const packed_ushort4 wb = *(const device packed_ushort4*)(nw + tid1 * 4u);
        x[base + tid1] = tfc_clamp_h4(v1 * (inv_rms * float4(tfc_bf16f(wb.x), tfc_bf16f(wb.y), tfc_bf16f(wb.z), tfc_bf16f(wb.w))));
    }
}

// Pass 2 of multi-row RMSNorm: x = clamp_h(h * rsqrt(mean(h^2) + eps) * w).
kernel void tfc_lin_rms_apply(
    const device float*  h       [[buffer(0)]],
    const device ushort* nw      [[buffer(1)]],
    const device float*  part_sq [[buffer(2)]],
    device half*         x       [[buffer(3)]],
    constant TfcLinNormRt& nr    [[buffer(4)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint2 n_tg      [[threadgroups_per_grid]],
    uint  tid       [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    const uint tg_size = tg_size_v.x, row = tgid.y, tile = tgid.x;
    const device float* sq_row = part_sq + ulong(row) * n_tg.x;
    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup float s_inv_rms[1];
    if (sg == 0u) {
        float tot = 0.0f;
        for (uint i = lane; i < n_tg.x; i += 32u) tot += sq_row[i];
        tot = simd_sum(tot);
        if (lane == 0u) s_inv_rms[0] = rsqrt(tot / float(nr.N) + nr.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_inv_rms[0];
    const ulong row_off = ulong(row) * nr.N;
    const uint idx4 = tile * tg_size + tid;
    const float4 v = ((const device float4*)(h + row_off))[idx4];
    const packed_ushort4 wb = *(const device packed_ushort4*)(nw + idx4 * 4u);
    const float4 out = v * (inv_rms * float4(tfc_bf16f(wb.x), tfc_bf16f(wb.y), tfc_bf16f(wb.z), tfc_bf16f(wb.w)));
    ((device half4*)(x + row_off))[idx4] = tfc_clamp_h4(out);
}

// Utility: FP32 elementwise copy.
kernel void tfc_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) dst[i] = src[i];
}

// Utility: Exact FP32 rank-R orthogonal/ablation projection on branch or MoE output Y [M, D].
kernel void tfc_proj_edit(
    device float*       Y     [[buffer(0)]],
    const device float* B_all [[buffer(1)]],
    device float*       H     [[buffer(2)]],
    const device float* INJ   [[buffer(3)]],
    constant TfcProjEditParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= p.M) return;
    const uint D = p.D, R = p.R, HC = p.HC;
    device float* yrow = Y + ulong(m) * D;
    const device float* B = B_all + ulong(p.slot_off);

    threadgroup float s_part[32 * 8];
    threadgroup float s_c[32];

    for (uint r = 0u; r < R; ++r) {
        const device float* br = B + ulong(r) * D;
        float acc = 0.0f;
        for (uint d = tid * 4u; d < D; d += 1024u) {
            const float4 yv = *(const device float4*)(yrow + d);
            const float4 bv = *(const device float4*)(br + d);
            acc += dot(yv, bv);
        }
        const float sg_sum = simd_sum(acc);
        if (lane == 0u) s_part[r * 8u + sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < R) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot += s_part[lane * 8u + g];
        s_c[lane] = -p.scale * tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inj_v[8];
    if (p.also_h != 0u) {
        for (uint st = 0u; st < HC; ++st) inj_v[st] = INJ[m * HC + st];
    }
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 delta = float4(0.0f);
        for (uint r = 0u; r < R; ++r) {
            const float4 bv = *(const device float4*)(B + ulong(r) * D + d);
            delta = fma(float4(s_c[r]), bv, delta);
        }
        *(device float4*)(yrow + d) += delta;
        if (p.also_h != 0u) {
            for (uint st = 0u; st < HC; ++st) {
                device float* hrow = H + (ulong(m) * HC + st) * D + d;
                *(device float4*)hrow += delta * inj_v[st];
            }
        }
    }
}

// ============================================================================
// 6. Canonical Lane-Order Q4_g64 Tile288 / Tile576 Kernels (100% bit-exact MLX 4-bit)
// Layout on disk (MAP_SHARED, zero extra bytes, 16B-aligned per tile):
//   [N / 32][K / 64][4] where each tile holds 8 rows x 64 cols in exact MMA lane order:
//   for lane in 0..31: qid=lane>>2, fm=(qid&4)+((lane>>1)&3), fn=(qid&2)*2+(lane&1)*2, b=fn>>1;
//   w[lane] = 2 uint32 words (16 nibbles) at row (n0 + 8*t + fm), group g, sub-block b.
//   sb[fm]  = ushort2(scale_bf16, bias_bf16) for row (n0 + 8*t + fm), group g.
// ============================================================================
struct TfcTile288 {
    uint2   w[32];
    ushort2 sb[8];
};

struct TfcTile576 {
    uint2   w0[32];
    uint2   w1[32];
    ushort2 sb0[8];
    ushort2 sb1[8];
};

inline float tfc_dot16_q4_f16_regs(uint2 wq, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 ql0, qh0, ql1, qh1;
    tfc_lin_unpack8_h4(wq.x, ql0, qh0);
    tfc_lin_unpack8_h4(wq.y, ql1, qh1);
    float4 acc = fma(float4(ql0), float4(x0), float4(qh0) * float4(x1));
    acc        = fma(float4(ql1), float4(x2), fma(float4(qh1), float4(x3), acc));
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// 6A. M=1 GEMV (Tile288 linear store/res, split-K part; Tile576 SwiGLU)
kernel void tfc_lin_t288_gemv1(
    const device TfcTile288* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant TfcLinQmmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint K = FC_LIN_K, G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device TfcTile288* tg_base = TILES + ulong(tgid.x) * G * TN;
    for (uint g = sg; g < G; g += KS) {
        const device TfcTile288* gp = tg_base + ulong(g) * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 q = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            a[t] = fma(tfc_bf16f(u.x), tfc_dot16_q4_f16_regs(q, x0, x1, x2, x3), fma(tfc_bf16f(u.y), xs, a[t]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        float v = a[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 8);
        if (b == 0u) red[sg][t * 8u + fm] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    if (tid < 32u) {
        float v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) v += red[k][tid];
        const uint o = n0 + tid;
        Y[o] = (p.add_residual != 0u) ? (Y[o] + v) : v;
    }
}

kernel void tfc_lin_t288_gemv1_part(
    const device TfcTile288* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u, SK = FC_LIN_SK;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device TfcTile288* tg_base = TILES + ulong(tgid.x) * G * TN;
    const uint g_slice = (G + SK - 1u) / SK;
    const uint g_lo = min(G, tgid.z * g_slice);
    const uint g_hi = min(G, g_lo + g_slice);
    for (uint g = g_lo + sg; g < g_hi; g += KS) {
        const device TfcTile288* gp = tg_base + ulong(g) * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 q = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            a[t] = fma(tfc_bf16f(u.x), tfc_dot16_q4_f16_regs(q, x0, x1, x2, x3), fma(tfc_bf16f(u.y), xs, a[t]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        float v = a[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 8);
        if (b == 0u) red[sg][t * 8u + fm] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    if (tid < 32u) {
        float v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) v += red[k][tid];
        Y[ulong(tgid.z) * N + n0 + tid] = v;
    }
}

kernel void tfc_sw_t576_gemv1(
    const device TfcTile576* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device half*             Y     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint K = FC_LIN_K, G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[2][KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a0[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device TfcTile576* tg_base = TILES + ulong(tgid.x) * G * TN;
    for (uint g = sg; g < G; g += KS) {
        const device TfcTile576* gp = tg_base + ulong(g) * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 q0 = gp[t].w0[lane], q1 = gp[t].w1[lane];
            const ushort2 u0 = gp[t].sb0[fm], u1 = gp[t].sb1[fm];
            a0[t] = fma(tfc_bf16f(u0.x), tfc_dot16_q4_f16_regs(q0, x0, x1, x2, x3), fma(tfc_bf16f(u0.y), xs, a0[t]));
            a1[t] = fma(tfc_bf16f(u1.x), tfc_dot16_q4_f16_regs(q1, x0, x1, x2, x3), fma(tfc_bf16f(u1.y), xs, a1[t]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        float v0 = a0[t]; v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 8);
        float v1 = a1[t]; v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 8);
        if (b == 0u) {
            red[0][sg][t * 8u + fm] = v0;
            red[1][sg][t * 8u + fm] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32u + lane;
    if (tid < 32u) {
        float gv = 0.0f, uv = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) { gv += red[0][k][tid]; uv += red[1][k][tid]; }
        Y[n0 + tid] = tfc_clamp_h(tfc_silu(gv) * uv);
    }
}

// 6B. Register-MMA 8/16/24-Row Blocks (Tile288 linear + split-K part, Tile576 SwiGLU)
template <uint NB, uint TN>
kernel void tfc_lin_t288_nb_impl(
    const device TfcTile288* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant TfcLinQmmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    constexpr uint KS = 8u, BM = 8u * NB;
    threadgroup float red[KS][TN][NB * 64u];
    const uint n0 = tgid.x * (8u * TN), m0 = tgid.y * BM;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) { acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f; }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c)
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint gm = m0 + 8u * c + fn + r;
            mok[c][r] = gm < p.M;
            xr[c][r] = X + ulong(mok[c][r] ? gm : 0u) * K;
        }

    const uint slab_x = (TN == 4u) ? tgid.x : (tgid.x >> 1u);
    const uint t_off  = (TN == 4u) ? 0u : ((tgid.x & 1u) * 2u);
    const device TfcTile288* tg_base = TILES + ulong(slab_x) * G * 4u;

    for (uint g = sg; g < G; g += KS) {
        const device TfcTile288* gp = tg_base + ulong(g) * 4u + t_off;
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            wq0[t] = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            sc0[t] = tfc_bf16f(u.x);
            bi0[t] = tfc_bf16f(u.y);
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
            const float sc = sc0[t], bi = bi0[t] - 1024.0f * sc;
            simdgroup_float8x8 C[NB];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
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

    const bool add_res = (p.add_residual != 0u);
    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6u;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB);
        const uint t     = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v0 += red[k][t][c_idx * 64u + r * 8u + m];
            const ulong idx = ulong(gm) * N + gn;
            Y[idx] = add_res ? (Y[idx] + v0) : v0;
        }
    }
}

template [[host_name("tfc_lin_t288_nb1")]] kernel void tfc_lin_t288_nb_impl<1u, 4u>(
    const device TfcTile288*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_t288_nb2")]] kernel void tfc_lin_t288_nb_impl<2u, 4u>(
    const device TfcTile288*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_lin_t288_nb3")]] kernel void tfc_lin_t288_nb_impl<3u, 2u>(
    const device TfcTile288*, const device half*, device float*, constant TfcLinQmmParams&, uint2, uint, uint);

kernel void tfc_lin_t288_nb1_part(
    const device TfcTile288*    TILES [[buffer(0)]],
    const device half*          X     [[buffer(1)]],
    device float*               Y     [[buffer(2)]],
    constant TfcLinQmmSkParams& p     [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u, SK = FC_LIN_SK;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN][64u];
    const uint n0 = tgid.x * 32u, m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; }

    const uint gm0 = m0 + fn, gm1 = gm0 + 1u;
    const bool mok0 = gm0 < p.M, mok1 = gm1 < p.M;
    const device half* xr0 = X + ulong(mok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + ulong(mok1 ? gm1 : 0u) * K;

    const device TfcTile288* tg_base = TILES + ulong(tgid.x) * G * TN;
    const uint g_slice = (G + SK - 1u) / SK;
    const uint g_lo = min(G, tgid.z * g_slice);
    const uint g_hi = min(G, g_lo + g_slice);
    for (uint g = g_lo + sg; g < g_hi; g += KS) {
        const device TfcTile288* gp = tg_base + ulong(g) * TN;
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            wq0[t] = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            sc0[t] = tfc_bf16f(u.x);
            bi0[t] = tfc_bf16f(u.y);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wq0[t];
            const float sc = sc0[t], bi = bi0[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
            acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v0 += red[k][t][r * 8u + m];
            Y[ulong(tgid.z) * (ulong(p.M) * N) + ulong(gm) * N + gn] = v0;
        }
    }
}

template <uint NB, uint TN>
kernel void tfc_sw_t576_nb_impl(
    const device TfcTile576* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device half*             Y     [[buffer(2)]],
    constant TfcLinQmmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    constexpr uint KS = 8u, BM = 8u * NB;
    threadgroup float red[2][KS][TN][NB * 64u];
    const uint n0 = tgid.x * (8u * TN), m0 = tgid.y * BM;
    if (m0 >= p.M) return;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][NB][2], acc1[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            acc0[t][c][0] = 0.0f; acc0[t][c][1] = 0.0f;
            acc1[t][c][0] = 0.0f; acc1[t][c][1] = 0.0f;
        }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c)
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint gm = m0 + 8u * c + fn + r;
            mok[c][r] = gm < p.M;
            xr[c][r] = X + ulong(mok[c][r] ? gm : 0u) * K;
        }

    const uint slab_x = (TN == 4u) ? tgid.x : ((TN == 2u) ? (tgid.x >> 1u) : (tgid.x >> 2u));
    const uint t_off  = (TN == 4u) ? 0u     : ((TN == 2u) ? ((tgid.x & 1u) * 2u) : (tgid.x & 3u));
    const device TfcTile576* tg_base = TILES + ulong(slab_x) * G * 4u;

    for (uint g = sg; g < G; g += KS) {
        const device TfcTile576* gp = tg_base + ulong(g) * 4u + t_off;
        uint2 wq0[TN], wq1[TN];
        float sc0[TN], bi0[TN], sc1[TN], bi1[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            wq0[t] = gp[t].w0[lane];
            wq1[t] = gp[t].w1[lane];
            const ushort2 u0 = gp[t].sb0[fm], u1 = gp[t].sb1[fm];
            sc0[t] = tfc_bf16f(u0.x); bi0[t] = tfc_bf16f(u0.y);
            sc1[t] = tfc_bf16f(u1.x); bi1[t] = tfc_bf16f(u1.y);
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
            {
                const uint2 wq = wq0[t];
                const float sc = sc0[t], bi = bi0[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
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
            {
                const uint2 wq = wq1[t];
                const float sc = sc1[t], bi = bi1[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < NB; ++c) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) {
                    acc1[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc1[t][c][0]));
                    acc1[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc1[t][c][1]));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            red[0][sg][t][c * 64u + fm * 8u + fn]      = acc0[t][c][0];
            red[0][sg][t][c * 64u + fm * 8u + fn + 1u] = acc0[t][c][1];
            red[1][sg][t][c * 64u + fm * 8u + fn]      = acc1[t][c][0];
            red[1][sg][t][c * 64u + fm * 8u + fn + 1u] = acc1[t][c][1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6u;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB);
        const uint t     = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v0 = 0.0f, v1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                v0 += red[0][k][t][c_idx * 64u + r * 8u + m];
                v1 += red[1][k][t][c_idx * 64u + r * 8u + m];
            }
            Y[ulong(gm) * N + gn] = tfc_clamp_h(tfc_silu(v0) * v1);
        }
    }
}

template [[host_name("tfc_sw_t576_nb1")]] kernel void tfc_sw_t576_nb_impl<1u, 4u>(
    const device TfcTile576*, const device half*, device half*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_sw_t576_nb2")]] kernel void tfc_sw_t576_nb_impl<2u, 2u>(
    const device TfcTile576*, const device half*, device half*, constant TfcLinQmmParams&, uint2, uint, uint);
template [[host_name("tfc_sw_t576_nb3")]] kernel void tfc_sw_t576_nb_impl<3u, 1u>(
    const device TfcTile576*, const device half*, device half*, constant TfcLinQmmParams&, uint2, uint, uint);

// 6C. 64-Row Prefill Tiled GEMM (Tile288 linear 64x64 + Tile576 SwiGLU 64x32, 16KB TG mem)
kernel void tfc_lin_t288_tiled(
    const device TfcTile288* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant TfcLinQmmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 64u;
    if (m0 >= p.M) return;

    threadgroup half sA[64][64];
    threadgroup half sB[64][64];
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im)
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 32u;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    const device TfcTile288* slab0 = TILES + ulong(2u * n_tile) * G * 4u;
    const device TfcTile288* slab1 = slab0 + ulong(G) * 4u;

    // Prime g = 0
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = xp[j];
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = half4(0.0h);
        }
        const uint2 q0 = slab0[sg].w[lane]; const ushort2 u0 = slab0[sg].sb[fm];
        const uint2 q1 = slab1[sg].w[lane]; const ushort2 u1 = slab1[sg].sb[fm];
        tfc_tiled_dequant_store(q0, half2(half(tfc_bf16f(u0.x))), half2(half(tfc_bf16f(u0.y))),
                                (threadgroup half4*)(&sB[sg * 8u + fm][b * 16u]));
        tfc_tiled_dequant_store(q1, half2(half(tfc_bf16f(u1.x))), half2(half(tfc_bf16f(u1.y))),
                                (threadgroup half4*)(&sB[32u + sg * 8u + fm][b * 16u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < G; ++g) {
        const bool has_nxt = (g + 1u) < G;
        half4 nx[8];
        uint2 nq0 = uint2(0u), nq1 = uint2(0u);
        ushort2 nu0 = ushort2(0u), nu1 = ushort2(0u);
        if (has_nxt) {
            const uint g_nxt = g + 1u;
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + g_nxt * 64u + ac);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) nx[j] = xp[j];
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) nx[j] = half4(0.0h);
            }
            nq0 = slab0[ulong(g_nxt) * 4u + sg].w[lane]; nu0 = slab0[ulong(g_nxt) * 4u + sg].sb[fm];
            nq1 = slab1[ulong(g_nxt) * 4u + sg].w[lane]; nu1 = slab1[ulong(g_nxt) * 4u + sg].sb[fm];
        }
        {
            simdgroup_half8x8 a[4], bm[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[sg_m + 8u * im][0], 64);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bm[in_], &sB[sg_n + 8u * in_][0], 64, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 56u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[sg_m + 8u * im][kk + 8u], 64);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[sg_n + 8u * in_][kk + 8u], 64, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im)
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], bm[in_], acc[im][in_]);
                if (kk < 56u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) { a[i] = an[i]; bm[i] = bn[i]; }
                }
            }
        }
        if (has_nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = nx[j];
            tfc_tiled_dequant_store(nq0, half2(half(tfc_bf16f(nu0.x))), half2(half(tfc_bf16f(nu0.y))),
                                    (threadgroup half4*)(&sB[sg * 8u + fm][b * 16u]));
            tfc_tiled_dequant_store(nq1, half2(half(tfc_bf16f(nu1.x))), half2(half(tfc_bf16f(nu1.y))),
                                    (threadgroup half4*)(&sB[32u + sg * 8u + fm][b * 16u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool add_res = (p.add_residual != 0u);
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                device float2* yp = (device float2*)(yr + gn0);
                *yp = add_res ? (*yp + vv) : vv;
            }
        }
    }
}

kernel void tfc_sw_t576_tiled(
    const device TfcTile576* TILES [[buffer(0)]],
    const device half*       X     [[buffer(1)]],
    device half*             Y     [[buffer(2)]],
    constant TfcLinQmmParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 32u;
    if (m0 >= p.M) return;

    threadgroup half sA[64][64];
    threadgroup half sBg[32][64];
    threadgroup half sBu[32][64];
    simdgroup_float8x8 ag[4][2], au[4][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im)
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 2u; ++in_) {
            ag[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 16u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 32u;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    const device TfcTile576* slab = TILES + ulong(n_tile) * G * 4u;

    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = xp[j];
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = half4(0.0h);
        }
        const uint2 q0 = slab[sg].w0[lane]; const ushort2 u0 = slab[sg].sb0[fm];
        const uint2 q1 = slab[sg].w1[lane]; const ushort2 u1 = slab[sg].sb1[fm];
        tfc_tiled_dequant_store(q0, half2(half(tfc_bf16f(u0.x))), half2(half(tfc_bf16f(u0.y))),
                                (threadgroup half4*)(&sBg[sg * 8u + fm][b * 16u]));
        tfc_tiled_dequant_store(q1, half2(half(tfc_bf16f(u1.x))), half2(half(tfc_bf16f(u1.y))),
                                (threadgroup half4*)(&sBu[sg * 8u + fm][b * 16u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < G; ++g) {
        const bool has_nxt = (g + 1u) < G;
        half4 nx[8];
        uint2 nq0 = uint2(0u), nq1 = uint2(0u);
        ushort2 nu0 = ushort2(0u), nu1 = ushort2(0u);
        if (has_nxt) {
            const uint g_nxt = g + 1u;
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + g_nxt * 64u + ac);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) nx[j] = xp[j];
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) nx[j] = half4(0.0h);
            }
            nq0 = slab[ulong(g_nxt) * 4u + sg].w0[lane]; nu0 = slab[ulong(g_nxt) * 4u + sg].sb0[fm];
            nq1 = slab[ulong(g_nxt) * 4u + sg].w1[lane]; nu1 = slab[ulong(g_nxt) * 4u + sg].sb1[fm];
        }
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[sg_m + 8u * im][kk], 64);
            simdgroup_load(bg[0], &sBg[sg_n][kk],      64, ulong2(0, 0), true);
            simdgroup_load(bg[1], &sBg[sg_n + 8u][kk], 64, ulong2(0, 0), true);
            simdgroup_load(bu[0], &sBu[sg_n][kk],      64, ulong2(0, 0), true);
            simdgroup_load(bu[1], &sBu[sg_n + 8u][kk], 64, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) {
                simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
            }
        }
        if (has_nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = nx[j];
            tfc_tiled_dequant_store(nq0, half2(half(tfc_bf16f(nu0.x))), half2(half(tfc_bf16f(nu0.y))),
                                    (threadgroup half4*)(&sBg[sg * 8u + fm][b * 16u]));
            tfc_tiled_dequant_store(nq1, half2(half(tfc_bf16f(nu1.x))), half2(half(tfc_bf16f(nu1.y))),
                                    (threadgroup half4*)(&sBu[sg * 8u + fm][b * 16u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Y + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float g0 = ag[im][in_].thread_elements()[0], g1 = ag[im][in_].thread_elements()[1];
                const float u0 = au[im][in_].thread_elements()[0], u1 = au[im][in_].thread_elements()[1];
                *(device half2*)(yr + gn0) = tfc_clamp_h2(float2(tfc_silu(g0) * u0, tfc_silu(g1) * u1));
            }
        }
    }
}
