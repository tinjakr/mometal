// Offline Two-Tier Template + Function Constant (TFC) shader library for Q4 linear projections,
// fused gate/up + SwiGLU, split-K reducers, fused residual + RMSNorm, and utility kernels.
// Retires the final runtime string generator (src/kgen/kgen.{hpp,cpp}) and all inline model shaders.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"

using namespace metal;

constant uint FC_LIN_N       [[function_constant(FC_DIM_N)]];
constant uint FC_LIN_K       [[function_constant(FC_DIM_K)]];
constant uint FC_LIN_SK      [[function_constant(FC_SPLIT_K)]];
constant bool FC_LIN_A16     [[function_constant(FC_ALIGNED16)]];
constant bool FC_LIN_HAS_OVF [[function_constant(FC_HAS_SCALE_OVF)]];
constant uint FC_LIN_QUANT   [[function_constant(FC_QUANT_SCHEME)]];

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
    const device half* X, uint N, uint KW, uint KG, uint o0, uint wi, thread float (&acc0)[2]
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
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint o = o0 + rr;
        if (o < N) {
            const ulong w_row = ulong(o) * KW;
            const uint4 uq = tfc_ld_u32x4(W0, w_row + wi, false);
            const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
            const float bi = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
            acc0[rr] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc0[rr]));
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
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    if (o0 >= N) return;
    float acc0[2] = {0.0f, 0.0f};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        tfc_lin_gemv1_accum(W0, S0, B0, X, N, KW, KG, o0, wi, acc0);
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        const uint o = o0 + rr;
        if (lane == 0u && o < N) Y[o] = ADD_RES ? (Y[o] + v) : v;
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
    if (o0 >= N) return;
    float acc0[2] = {0.0f, 0.0f};
    for (uint wi = tgid.z * 128u + lane * 4u; wi < KW; wi += SK * 128u) {
        tfc_lin_gemv1_accum(W0, S0, B0, X, N, KW, KG, o0, wi, acc0);
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        const uint o = o0 + rr;
        if (lane == 0u && o < N) Y[ulong(tgid.z) * N + o] = v;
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
    const uint N = (is_function_constant_defined(FC_LIN_N) && FC_LIN_N > 0u) ? FC_LIN_N : p.N;
    const uint K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc0[2] = {0.0f, 0.0f};
    if (o0 < N) {
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            tfc_lin_gemv1_accum(W0, S0, B0, X, N, KW, KG, o0, wi, acc0);
        }
    }
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float v = simd_sum(acc0[rr]);
        const uint o = o0 + rr;
        if (lane == 0u && o < N) {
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
    const uint N = FC_LIN_N, K = FC_LIN_K, KW = K >> 3u, KG = K >> 6u;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    if (o0 >= N) return;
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
            if (o < N) {
                const ulong w_row = ulong(o) * KW;
                {
                    const uint4 uq = tfc_ld_u32x4(W0, w_row + wi, false);
                    const float sc = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
                    const float bi = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
                    acc0[rr] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc0[rr]));
                }
                {
                    const uint4 uq = tfc_ld_u32x4(W1, w_row + wi, false);
                    const float sc = tfc_bf16f(tfc_ld_u16(S1, ulong(o) * KG + g));
                    const float bi = tfc_bf16f(tfc_ld_u16(B1, ulong(o) * KG + g));
                    acc1[rr] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc1[rr]));
                }
            }
        }
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        const float gv = simd_sum(acc0[rr]), uv = simd_sum(acc1[rr]);
        const uint o = o0 + rr;
        if (lane == 0u && o < N) Y[o] = tfc_clamp_h(tfc_silu(gv) * uv);
    }
}

// ============================================================================
// 2. Multi-Row Q4 GEMV (2..3 rows linear, 2..4 rows SwiGLU)
// ============================================================================
template <uint MR>
inline void tfc_lin_gemv_mr_step(
    const device uchar* W0, const device uchar* S0, const device uchar* B0,
    const device half* X, uint N, uint K, uint KW, uint KG, uint o0, uint wi,
    thread float (&acc0)[4][MR]
) {
    const uint k0 = wi << 3u, g = wi >> 3u;
    uint4 uq0[4]; float sc0[4], bi0[4];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint o = min(o0 + rr, N - 1u);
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
    if (o0 >= N) return;
    float acc0[4][MR];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr)
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) acc0[rr][m] = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        tfc_lin_gemv_mr_step<MR>(W0, S0, B0, X, N, K, KW, KG, o0, wi, acc0);
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint o = o0 + rr;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            const float v = simd_sum(acc0[rr][m]);
            const ulong idx = ulong(m) * N + o;
            if (lane == 0u && o < N) Y[idx] = ADD_RES ? (Y[idx] + v) : v;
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
    if (o0 >= N) return;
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
        tfc_lin_gemv_mr_step<MR>(W0, S0, B0, X, N, K, KW, KG, o0, wi, acc0);
    }
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint o = o0 + rr;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            const float v = simd_sum(acc0[rr][m]);
            if (lane == 0u && o < N) Y[ulong(tgid.z) * (MR * N) + ulong(m) * N + o] = v;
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
    if (o >= N) return;
    float acc0[MR], acc1[MR];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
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
    if (o0 >= N) return;
    float acc0[2][4], acc1[2][4];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 2u; ++rr)
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 4u; ++m) { acc0[rr][m] = 0.0f; acc1[rr][m] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        uint4 uq0[2], uq1[2];
        float sc0[2], bi0[2], sc1[2], bi1[2];
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint o = min(o0 + rr, N - 1u);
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
                    const float4 fxl = float4(xl), fxh = float4(xh);
                    #pragma clang loop unroll(full)
                    for (uint rr = 0u; rr < 2u; ++rr) {
                        const float4 p0 = fma(float4(ql0[rr]), fxl, float4(qh0[rr]) * fxh);
                        d0[rr][m] += (p0.x + p0.y) + (p0.z + p0.w);
                        const float4 p1 = fma(float4(ql1[rr]), fxl, float4(qh1[rr]) * fxh);
                        d1[rr][m] += (p1.x + p1.y) + (p1.z + p1.w);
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
            if (lane == 0u && m < p.M && o < N) Y[ulong(m) * N + o] = tfc_clamp_h(tfc_silu(gv) * uv);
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
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
            bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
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

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6u;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB);
        const uint t     = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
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
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
            bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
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
            const float sc = sc0[t], bi = bi0[t];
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
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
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
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = tfc_ld_u32x2(W0, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
            sc0[t] = tfc_bf16f(tfc_ld_u16(S0, ulong(n) * G + g));
            bi0[t] = tfc_bf16f(tfc_ld_u16(B0, ulong(n) * G + g));
            wq1[t] = tfc_ld_u32x2(W1, ulong(n) * KW + 8u * g + 2u * b, FC_LIN_A16);
            sc1[t] = tfc_bf16f(tfc_ld_u16(S1, ulong(n) * G + g));
            bi1[t] = tfc_bf16f(tfc_ld_u16(B1, ulong(n) * G + g));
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
            {
                const uint2 wq = wq1[t];
                const float sc = sc1[t], bi = bi1[t];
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
        if (gm < p.M && gn < N) {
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
inline float tfc_tiled_row_scale(float sc_f, float bi_f) {
    const float r_bi = fabs(bi_f) * (1.0f / 32768.0f);
    const float r_sc = fabs(sc_f) * (16.0f / 32768.0f);
    const float rs = max(r_bi, r_sc);
    return (rs > 1.0f && tfc_is_finite(rs)) ? rs : 1.0f;
}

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

inline void tfc_tiled_dequant_store_f32(uint2 uq, float sc_f, float bi_f, threadgroup half4* dst, bool has_ovf) {
    if (!has_ovf) {
        // Exact BF16->FP16 conversion (7-bit BF16 mantissa fits losslessly in 10-bit FP16)
        // when |sc|<2048 and |bi|<32768 (guaranteed by FC_LIN_HAS_OVF==false).
        tfc_tiled_dequant_store(uq, half2(half(sc_f)), half2(half(bi_f)), dst);
        return;
    }
    const float rs = tfc_tiled_row_scale(sc_f, bi_f);
    const float inv_rs = (rs > 1.0f) ? (1.0f / rs) : 1.0f;
    tfc_tiled_dequant_store(uq, half2(half(sc_f * inv_rs)), half2(half(bi_f * inv_rs)), dst);
}

inline void tfc_tiled_zero_b4(threadgroup half4* dst) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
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
    const bool HAS_OVF = is_function_constant_defined(FC_LIN_HAS_OVF) ? FC_LIN_HAS_OVF : false;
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

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar, gn_ld = n0 + br;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < N;
    const ulong w_row = ulong(gn_ok ? gn_ld : 0u) * KW, s_row = ulong(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;
    const uint gn_sg = n0 + sg_n + lane;
    const bool gn_sg_ok = gn_sg < N;

    float sc_f = 0.0f, bi_f = 0.0f;
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            tfc_tiled_zero_b4(sa_dst);
        }
        if (gn_ok) {
            sc_f = tfc_bf16f(tfc_ld_u16(S, s_row));
            bi_f = tfc_bf16f(tfc_ld_u16(B, s_row));
            const uint2 uq = tfc_ld_u32x2(W, w_row + bh * 2u, FC_LIN_A16);
            tfc_tiled_dequant_store_f32(uq, sc_f, bi_f, sb_dst, HAS_OVF);
        } else {
            tfc_tiled_zero_b4(sb_dst);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        float rs_lane = 1.0f;
        bool any_ovf = false;
        if (HAS_OVF) {
            const uint g_cur = k0 >> 6u;
            rs_lane = gn_sg_ok
                ? tfc_tiled_row_scale(tfc_bf16f(tfc_ld_u16(S, ulong(gn_sg) * KG + g_cur)),
                                      tfc_bf16f(tfc_ld_u16(B, ulong(gn_sg) * KG + g_cur)))
                : 1.0f;
            any_ovf = simd_any(rs_lane > 1.0f);
        }
        const uint k_a1 = k0 + 32u + ac;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k_a1);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint2 puq = gn_ok ? tfc_ld_u32x2(W, w_row + (k0 >> 3u) + 4u + bh * 2u, FC_LIN_A16) : uint2(0u);
        if (!HAS_OVF || !any_ovf) {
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
        } else {
            for (uint im = 0u; im < 4u; ++im) {
                for (uint in_ = 0u; in_ < 4u; ++in_) {
                    const float rs0 = simd_shuffle(rs_lane, ushort(8u * in_ + fn));
                    const float rs1 = simd_shuffle(rs_lane, ushort(8u * in_ + fn + 1u));
                    simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 am, bm;
                        simdgroup_load(am, &sA[0][sg_m + 8u * im][kk], 32);
                        simdgroup_load(bm, &sB[0][sg_n + 8u * in_][kk], 32, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(tmp, am, bm, tmp);
                    }
                    acc[im][in_].thread_elements()[0] = fma(tmp.thread_elements()[0], rs0, acc[im][in_].thread_elements()[0]);
                    acc[im][in_].thread_elements()[1] = fma(tmp.thread_elements()[1], rs1, acc[im][in_].thread_elements()[1]);
                }
            }
        }
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[1][br][bc]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok) tfc_tiled_dequant_store_f32(puq, sc_f, bi_f, sb_dst, HAS_OVF);
            else tfc_tiled_zero_b4(sb_dst);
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
            if (gn_ok) {
                ns_raw = tfc_ld_u16(S, s_row + (k_nxt >> 6u));
                nb_raw = tfc_ld_u16(B, s_row + (k_nxt >> 6u));
                nuq = tfc_ld_u32x2(W, w_row + (k_nxt >> 3u) + bh * 2u, FC_LIN_A16);
            }
        }
        if (!HAS_OVF || !any_ovf) {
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
        } else {
            for (uint im = 0u; im < 4u; ++im) {
                for (uint in_ = 0u; in_ < 4u; ++in_) {
                    const float rs0 = simd_shuffle(rs_lane, ushort(8u * in_ + fn));
                    const float rs1 = simd_shuffle(rs_lane, ushort(8u * in_ + fn + 1u));
                    simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 am, bm;
                        simdgroup_load(am, &sA[1][sg_m + 8u * im][kk], 32);
                        simdgroup_load(bm, &sB[1][sg_n + 8u * in_][kk], 32, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(tmp, am, bm, tmp);
                    }
                    acc[im][in_].thread_elements()[0] = fma(tmp.thread_elements()[0], rs0, acc[im][in_].thread_elements()[0]);
                    acc[im][in_].thread_elements()[1] = fma(tmp.thread_elements()[1], rs1, acc[im][in_].thread_elements()[1]);
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][br][bc]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_f = tfc_bf16f(ns_raw);
                bi_f = tfc_bf16f(nb_raw);
                tfc_tiled_dequant_store_f32(nuq, sc_f, bi_f, sb_dst, HAS_OVF);
            } else {
                tfc_tiled_zero_b4(sb_dst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < N && ((N & 1u) == 0u)) {
                    device float2* yp = (device float2*)(yr + gn0);
                    *yp = ADD_RES ? (*yp + vv) : vv;
                } else {
                    if (gn0 < N)      yr[gn0]      = ADD_RES ? (yr[gn0] + vv.x)      : vv.x;
                    if (gn0 + 1u < N) yr[gn0 + 1u] = ADD_RES ? (yr[gn0 + 1u] + vv.y) : vv.y;
                }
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
    const bool HAS_OVF = is_function_constant_defined(FC_LIN_HAS_OVF) ? FC_LIN_HAS_OVF : false;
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

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 16u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u;
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const bool is_u = (tid >= 64u);
    const uint btid = tid & 63u, br = btid >> 1u, bh = btid & 1u, bc = bh * 16u;
    const uint gn_ld = n0 + br;
    const bool gn_ok = gn_ld < N;
    const device uchar* Wp = is_u ? Wu : Wg;
    const device uchar* Sp = is_u ? Su : Sg;
    const device uchar* Bp = is_u ? Bu : Bg;
    const ulong w_row = ulong(gn_ok ? gn_ld : 0u) * KW, s_row = ulong(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;
    const uint gn_sg = n0 + sg_n + (lane & 15u);
    const bool gn_sg_ok = gn_sg < N;
    const device uchar* S_sg = (lane < 16u) ? Sg : Su;
    const device uchar* B_sg = (lane < 16u) ? Bg : Bu;

    float sc_f = 0.0f, bi_f = 0.0f;
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            tfc_tiled_zero_b4(sa_dst);
        }
        if (gn_ok) {
            sc_f = tfc_bf16f(tfc_ld_u16(Sp, s_row));
            bi_f = tfc_bf16f(tfc_ld_u16(Bp, s_row));
            const uint2 uq = tfc_ld_u32x2(Wp, w_row + bh * 2u, FC_LIN_A16);
            tfc_tiled_dequant_store_f32(uq, sc_f, bi_f, sb_dst, HAS_OVF);
        } else {
            tfc_tiled_zero_b4(sb_dst);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        float rs_lane = 1.0f;
        bool any_ovf = false;
        if (HAS_OVF) {
            const uint g_cur = k0 >> 6u;
            rs_lane = gn_sg_ok
                ? tfc_tiled_row_scale(tfc_bf16f(tfc_ld_u16(S_sg, ulong(gn_sg) * KG + g_cur)),
                                      tfc_bf16f(tfc_ld_u16(B_sg, ulong(gn_sg) * KG + g_cur)))
                : 1.0f;
            any_ovf = simd_any(rs_lane > 1.0f);
        }
        const uint k_a1 = k0 + 32u + ac;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k_a1);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        const uint2 puq = gn_ok ? tfc_ld_u32x2(Wp, w_row + (k0 >> 3u) + 4u + bh * 2u, FC_LIN_A16) : uint2(0u);
        if (!HAS_OVF || !any_ovf) {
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
        } else {
            for (uint im = 0u; im < 4u; ++im) {
                for (uint in_ = 0u; in_ < 2u; ++in_) {
                    const float rg0 = simd_shuffle(rs_lane, ushort(8u * in_ + fn));
                    const float rg1 = simd_shuffle(rs_lane, ushort(8u * in_ + fn + 1u));
                    const float ru0 = simd_shuffle(rs_lane, ushort(16u + 8u * in_ + fn));
                    const float ru1 = simd_shuffle(rs_lane, ushort(16u + 8u * in_ + fn + 1u));
                    simdgroup_float8x8 tg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 tu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 am, bgm, bum;
                        simdgroup_load(am,  &sA[0][sg_m + 8u * im][kk], 32);
                        simdgroup_load(bgm, &sBg[0][sg_n + 8u * in_][kk], 32, ulong2(0, 0), true);
                        simdgroup_load(bum, &sBu[0][sg_n + 8u * in_][kk], 32, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(tg, am, bgm, tg);
                        simdgroup_multiply_accumulate(tu, am, bum, tu);
                    }
                    ag[im][in_].thread_elements()[0] = fma(tg.thread_elements()[0], rg0, ag[im][in_].thread_elements()[0]);
                    ag[im][in_].thread_elements()[1] = fma(tg.thread_elements()[1], rg1, ag[im][in_].thread_elements()[1]);
                    au[im][in_].thread_elements()[0] = fma(tu.thread_elements()[0], ru0, au[im][in_].thread_elements()[0]);
                    au[im][in_].thread_elements()[1] = fma(tu.thread_elements()[1], ru1, au[im][in_].thread_elements()[1]);
                }
            }
        }
        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[1][br][bc] : &sBg[1][br][bc]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok) tfc_tiled_dequant_store_f32(puq, sc_f, bi_f, sb_dst, HAS_OVF);
            else tfc_tiled_zero_b4(sb_dst);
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
            if (gn_ok) {
                ns_raw = tfc_ld_u16(Sp, s_row + (k_nxt >> 6u));
                nb_raw = tfc_ld_u16(Bp, s_row + (k_nxt >> 6u));
                nuq = tfc_ld_u32x2(Wp, w_row + (k_nxt >> 3u) + bh * 2u, FC_LIN_A16);
            }
        }
        if (!HAS_OVF || !any_ovf) {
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
        } else {
            for (uint im = 0u; im < 4u; ++im) {
                for (uint in_ = 0u; in_ < 2u; ++in_) {
                    const float rg0 = simd_shuffle(rs_lane, ushort(8u * in_ + fn));
                    const float rg1 = simd_shuffle(rs_lane, ushort(8u * in_ + fn + 1u));
                    const float ru0 = simd_shuffle(rs_lane, ushort(16u + 8u * in_ + fn));
                    const float ru1 = simd_shuffle(rs_lane, ushort(16u + 8u * in_ + fn + 1u));
                    simdgroup_float8x8 tg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 tu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 am, bgm, bum;
                        simdgroup_load(am,  &sA[1][sg_m + 8u * im][kk], 32);
                        simdgroup_load(bgm, &sBg[1][sg_n + 8u * in_][kk], 32, ulong2(0, 0), true);
                        simdgroup_load(bum, &sBu[1][sg_n + 8u * in_][kk], 32, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(tg, am, bgm, tg);
                        simdgroup_multiply_accumulate(tu, am, bum, tu);
                    }
                    ag[im][in_].thread_elements()[0] = fma(tg.thread_elements()[0], rg0, ag[im][in_].thread_elements()[0]);
                    ag[im][in_].thread_elements()[1] = fma(tg.thread_elements()[1], rg1, ag[im][in_].thread_elements()[1]);
                    au[im][in_].thread_elements()[0] = fma(tu.thread_elements()[0], ru0, au[im][in_].thread_elements()[0]);
                    au[im][in_].thread_elements()[1] = fma(tu.thread_elements()[1], ru1, au[im][in_].thread_elements()[1]);
                }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_f = tfc_bf16f(ns_raw);
                bi_f = tfc_bf16f(nb_raw);
                tfc_tiled_dequant_store_f32(nuq, sc_f, bi_f, sb_dst, HAS_OVF);
            } else {
                tfc_tiled_zero_b4(sb_dst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint N_run = (p.N > 0u && p.N < N) ? p.N : N;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Y + ulong(gm) * N_run;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float g0 = ag[im][in_].thread_elements()[0], g1 = ag[im][in_].thread_elements()[1];
                const float u0 = au[im][in_].thread_elements()[0], u1 = au[im][in_].thread_elements()[1];
                const half2 hv = tfc_clamp_h2(float2(tfc_silu(g0) * u0, tfc_silu(g1) * u1));
                if (gn0 + 1u < N_run && ((N_run & 1u) == 0u)) {
                    *(device half2*)(yr + gn0) = hv;
                } else {
                    if (gn0 < N_run)      yr[gn0]      = hv.x;
                    if (gn0 + 1u < N_run) yr[gn0 + 1u] = hv.y;
                }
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

struct TfcTile272 {
    uint2  w[32];
    ushort psb[8];
};

struct TfcTile544 {
    uint2  w0[32];
    uint2  w1[32];
    ushort psb0[8];
    ushort psb1[8];
};

static_assert(sizeof(TfcTile288) == 288u, "TfcTile288 must be 288 bytes");
static_assert(sizeof(TfcTile576) == 576u, "TfcTile576 must be 576 bytes");
static_assert(sizeof(TfcTile272) == 272u, "TfcTile272 must be 272 bytes");
static_assert(sizeof(TfcTile544) == 544u, "TfcTile544 must be 544 bytes");

// Bit-exact BF16 (scale, bias) decoder:
//   p = (sign << 15) | ((exp - exp_base) << 12) | (mant7 << 5) | c5
//   c5 = (k - 6) * 3 + (ulp_delta + 1) in [0..31] -> k in [6..15] x {-1,0,+1}, k=16 x {-1,0}.
// Since S has 8 significand bits and k in [6..16] has <=5 bits (8+5=13 <= 24), float(k)*S is exact in FP32
// for every valid s_exp in [1..249], so RNE-to-BF16 + r3 - 1 reproduces the exact BF16 bits.
// 32-entry constant tables for fast bit-exact packed-(scale, bias) unpacking (384 B total).
constant float kPsbNegK[32] = {
    -6.f,-6.f,-6.f, -7.f,-7.f,-7.f, -8.f,-8.f,-8.f, -9.f,-9.f,-9.f,
   -10.f,-10.f,-10.f,-11.f,-11.f,-11.f,-12.f,-12.f,-12.f,-13.f,-13.f,-13.f,
   -14.f,-14.f,-14.f,-15.f,-15.f,-15.f,-16.f,-16.f
};
constant float kPsbNegKSub[32] = {
    -6.f*5.9604644775390625e-8f,-6.f*5.9604644775390625e-8f,-6.f*5.9604644775390625e-8f,
    -7.f*5.9604644775390625e-8f,-7.f*5.9604644775390625e-8f,-7.f*5.9604644775390625e-8f,
    -8.f*5.9604644775390625e-8f,-8.f*5.9604644775390625e-8f,-8.f*5.9604644775390625e-8f,
    -9.f*5.9604644775390625e-8f,-9.f*5.9604644775390625e-8f,-9.f*5.9604644775390625e-8f,
   -10.f*5.9604644775390625e-8f,-10.f*5.9604644775390625e-8f,-10.f*5.9604644775390625e-8f,
   -11.f*5.9604644775390625e-8f,-11.f*5.9604644775390625e-8f,-11.f*5.9604644775390625e-8f,
   -12.f*5.9604644775390625e-8f,-12.f*5.9604644775390625e-8f,-12.f*5.9604644775390625e-8f,
   -13.f*5.9604644775390625e-8f,-13.f*5.9604644775390625e-8f,-13.f*5.9604644775390625e-8f,
   -14.f*5.9604644775390625e-8f,-14.f*5.9604644775390625e-8f,-14.f*5.9604644775390625e-8f,
   -15.f*5.9604644775390625e-8f,-15.f*5.9604644775390625e-8f,-15.f*5.9604644775390625e-8f,
   -16.f*5.9604644775390625e-8f,-16.f*5.9604644775390625e-8f
};
constant uint kPsbRoundAdd[32] = {
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu
};

inline ushort2 tfc_unpack_psb(ushort p, uint exp_base) {
    const uint pu = uint(p);
    const uint s_bits = ((pu << 16u) & 0x80000000u) | (((pu << 11u) & 0x03FF0000u) + (exp_base << 23u));
    const float sc = as_type<float>(s_bits);
    const uint c5 = pu & 31u;
    const uint bu = as_type<uint>(kPsbNegK[c5] * sc);
    const uint b_bits = (bu + kPsbRoundAdd[c5] + ((bu >> 16u) & 1u)) & 0xFFFF0000u;
    return ushort2(ushort(s_bits >> 16u), ushort(b_bits >> 16u));
}

// Direct float2(sc, bi) unpack (zero ushort2 round-trip, bit-exact for all exp_base in [1..249]).
inline float2 tfc_unpack_psb_f2(ushort p, uint eb_sh23) {
    const uint pu = uint(p);
    const uint s_bits = ((pu << 16u) & 0x80000000u) | (((pu << 11u) & 0x03FF0000u) + eb_sh23);
    const float sc = as_type<float>(s_bits);
    const uint c5 = pu & 31u;
    const uint bu = as_type<uint>(kPsbNegK[c5] * sc);
    const uint b_bits = (bu + kPsbRoundAdd[c5] + ((bu >> 16u) & 1u)) & 0xFFFF0000u;
    return float2(sc, as_type<float>(b_bits));
}

// Direct float2(sc * 2^24, bi) unpack for Apple9 FP16 subnormal MMA (A = q * 2^-24, bit-exact for exp_base <= 223).
inline float2 tfc_unpack_psb_f2_sub24(ushort p, uint eb_plus24_sh23) {
    const uint pu = uint(p);
    const uint s_bits = ((pu << 16u) & 0x80000000u) | (((pu << 11u) & 0x03FF0000u) + eb_plus24_sh23);
    const float sc24 = as_type<float>(s_bits);
    const uint c5 = pu & 31u;
    const uint bu = as_type<uint>(kPsbNegKSub[c5] * sc24);
    const uint b_bits = (bu + kPsbRoundAdd[c5] + ((bu >> 16u) & 1u)) & 0xFFFF0000u;
    return float2(sc24, as_type<float>(b_bits));
}

inline void tfc_lin_load_tile(const device uchar* tiles, ulong tile_idx, uint lane, uint fm,
                              bool packed, uint exp_base, thread uint2& wq, thread ushort2& sb) {
    const device uchar* tp = tiles + tile_idx * (packed ? 272ul : 288ul);
    wq = ((const device uint2*)tp)[lane];
    const device ushort* sp = (const device ushort*)(tp + 256ul) + (packed ? fm : (fm << 1u));
    const ushort w0 = sp[0], w1 = sp[packed ? 0u : 1u];
    sb = packed ? tfc_unpack_psb(w0, exp_base) : ushort2(w0, w1);
}

inline ushort2 tfc_lin_load_sb(const device uchar* tiles, ulong tile_idx, uint row,
                               bool packed, uint exp_base) {
    const device ushort* sp = (const device ushort*)(tiles + tile_idx * (packed ? 272ul : 288ul) + 256ul)
                            + (packed ? row : (row << 1u));
    const ushort w0 = sp[0], w1 = sp[packed ? 0u : 1u];
    return packed ? tfc_unpack_psb(w0, exp_base) : ushort2(w0, w1);
}

inline void tfc_sw_load_tile(const device uchar* tiles, ulong tile_idx, uint lane, uint fm,
                             bool packed, uint eb0, uint eb1,
                             thread uint2& wq0, thread ushort2& sb0,
                             thread uint2& wq1, thread ushort2& sb1) {
    const device uchar* tp = tiles + tile_idx * (packed ? 544ul : 576ul);
    wq0 = ((const device uint2*)tp)[lane];
    wq1 = ((const device uint2*)(tp + 256ul))[lane];
    const uint off = packed ? fm : (fm << 1u);
    const device ushort* p0 = (const device ushort*)(tp + 512ul) + off;
    const device ushort* p1 = (const device ushort*)(tp + (packed ? 528ul : 544ul)) + off;
    const ushort a0 = p0[0], a1 = p0[packed ? 0u : 1u];
    const ushort b0 = p1[0], b1 = p1[packed ? 0u : 1u];
    sb0 = packed ? tfc_unpack_psb(a0, eb0) : ushort2(a0, a1);
    sb1 = packed ? tfc_unpack_psb(b0, eb1) : ushort2(b0, b1);
}

inline ushort2 tfc_sw_load_sb_half(const device uchar* tiles, ulong tile_idx, uint row,
                                   bool is_up, bool packed, uint eb0, uint eb1) {
    const device uchar* tp = tiles + tile_idx * (packed ? 544ul : 576ul) + 512ul;
    const ulong half_off = is_up ? (packed ? 16ul : 32ul) : 0ul;
    const device ushort* sp = (const device ushort*)(tp + half_off) + (packed ? row : (row << 1u));
    const ushort w0 = sp[0], w1 = sp[packed ? 0u : 1u];
    return packed ? tfc_unpack_psb(w0, is_up ? eb1 : eb0) : ushort2(w0, w1);
}

inline float tfc_dot16_q4_f16_regs(uint2 wq, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 ql0, qh0, ql1, qh1;
    tfc_lin_unpack8_h4(wq.x, ql0, qh0);
    tfc_lin_unpack8_h4(wq.y, ql1, qh1);
    float4 acc = fma(float4(ql0), float4(x0), float4(qh0) * float4(x1));
    acc        = fma(float4(ql1), float4(x2), fma(float4(qh1), float4(x3), acc));
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// 6A. M=1 GEMV (Tile288/Tile272 linear store/res, split-K part; Tile576/Tile544 SwiGLU)
// Specialize FC_QUANT_SCHEME=0 (default) for Tile288/Tile576, FC_QUANT_SCHEME=1 for bit-exact packed-SB Tile272/Tile544.
kernel void tfc_lin_t288_gemv1(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device float*            Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_base [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = (is_function_constant_defined(FC_LIN_N) && FC_LIN_N > 0u) ? FC_LIN_N : p.N;
    const uint K = FC_LIN_K, G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong tg_base = ulong(tgid.x) * G * TN;
    for (uint g = sg; g < G; g += KS) {
        const ulong gidx = tg_base + ulong(g) * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint2 q; ushort2 u;
            tfc_lin_load_tile(TILES, gidx + t, lane, fm, PACKED, eb, q, u);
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
        if (o < N) Y[o] = (p.add_residual != 0u) ? (Y[o] + v) : v;
    }
}

kernel void tfc_lin_t288_gemv1_part(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device float*            Y        [[buffer(2)]],
    constant uint&           exp_base [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u, SK = FC_LIN_SK;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong tg_base = ulong(tgid.x) * G * TN;
    const uint g_slice = (G + SK - 1u) / SK;
    const uint g_lo = min(G, tgid.z * g_slice);
    const uint g_hi = min(G, g_lo + g_slice);
    for (uint g = g_lo + sg; g < g_hi; g += KS) {
        const ulong gidx = tg_base + ulong(g) * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint2 q; ushort2 u;
            tfc_lin_load_tile(TILES, gidx + t, lane, fm, PACKED, eb, q, u);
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
        if (n0 + tid < N) Y[ulong(tgid.z) * N + n0 + tid] = v;
    }
}

kernel void tfc_sw_t576_gemv1(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device half*             Y        [[buffer(2)]],
    constant uint&           exp_pack [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint ep = PACKED ? exp_pack : 0u;
    const uint eb0 = ep & 0xFFu, eb1 = (ep >> 8u) & 0xFFu;
    const uint K = FC_LIN_K, G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[2][KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a0[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong tg_base = ulong(tgid.x) * G * TN;
    for (uint g = sg; g < G; g += KS) {
        const ulong gidx = tg_base + ulong(g) * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint2 q0, q1; ushort2 u0, u1;
            tfc_sw_load_tile(TILES, gidx + t, lane, fm, PACKED, eb0, eb1, q0, u0, q1, u1);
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
        const bool has_n = is_function_constant_defined(FC_LIN_N) && FC_LIN_N > 0u;
        if (!has_n || n0 + tid < FC_LIN_N) Y[n0 + tid] = tfc_clamp_h(tfc_silu(gv) * uv);
    }
}

// 6B. Register-MMA 8/16/24-Row Blocks (Tile288/Tile272 linear + split-K via FC_SPLIT_K, Tile576/Tile544 SwiGLU)
template <uint NB, uint TN>
kernel void tfc_lin_t288_nb_impl(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device float*            Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_base [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const bool SPLIT_K = is_function_constant_defined(FC_LIN_SK) && (FC_LIN_SK > 1u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    const uint SK = SPLIT_K ? FC_LIN_SK : 1u;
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
    const ulong tg_base = ulong(slab_x) * G * 4u;
    const uint g_slice = SPLIT_K ? ((G + SK - 1u) / SK) : G;
    const uint g_lo = SPLIT_K ? min(G, tgid.z * g_slice) : 0u;
    const uint g_hi = SPLIT_K ? min(G, g_lo + g_slice) : G;

    const uint eb24 = (eb + 24u) << 23u;
    const uint own_t = (lane >> 3u) & (TN - 1u), own_r = lane & 7u;
    uint sb_slot = 0u;
    for (uint g = g_lo + sg; g < g_hi; g += KS) {
        const ulong gidx = tg_base + ulong(g) * 4u + t_off;
        uint2 wq0[TN]; float sc0[TN], bi0[TN];
        ushort p_own = 0u;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const device uchar* tp = TILES + (gidx + t) * (PACKED ? 272ul : 288ul);
            wq0[t] = ((const device uint2*)tp)[lane];
            if (!PACKED) {
                const ushort2 u = ((const device ushort2*)(tp + 256ul))[fm];
                sc0[t] = tfc_bf16f(u.x) * 16777216.0f;
                bi0[t] = tfc_bf16f(u.y);
            }
        }
        if (PACKED) {
            const device uchar* tp_own = TILES + (gidx + own_t) * 272ul;
            p_own = ((const device ushort*)(tp_own + 256ul))[own_r];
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
        if (PACKED) {
            const float2 sb_own = tfc_unpack_psb_f2_sub24(p_own, eb24);
            if (TN == 4u || lane < TN * 8u) {
                red[sg][own_t][sb_slot + own_r]      = sb_own.x;
                red[sg][own_t][sb_slot + 8u + own_r] = sb_own.y;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wq0[t];
            simdgroup_float8x8 C[NB];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>((wv >> (4u * tt)) & 0x000F000Fu);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < NB; ++c) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                }
            }
            const float sc = PACKED ? red[sg][t][sb_slot + fm]      : sc0[t];
            const float bi = PACKED ? red[sg][t][sb_slot + 8u + fm] : bi0[t];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; ++c) {
                acc0[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc0[t][c][0]));
                acc0[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc0[t][c][1]));
            }
        }
        if (PACKED) sb_slot ^= 16u;
    }
    if (PACKED) simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            red[sg][t][c * 64u + fm * 8u + fn]      = acc0[t][c][0];
            red[sg][t][c * 64u + fm * 8u + fn + 1u] = acc0[t][c][1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool add_res = (!SPLIT_K) && (p.add_residual != 0u);
    const ulong sk_off = SPLIT_K ? (ulong(tgid.z) * ulong(p.M) * N) : 0ul;
    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        const uint tile64 = e >> 6u;
        const uint c_idx = (NB == 1u) ? 0u : (tile64 % NB);
        const uint t     = (NB == 1u) ? tile64 : (tile64 / NB);
        const uint r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + 8u * c_idx + m, gn = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
            float v0 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v0 += red[k][t][c_idx * 64u + r * 8u + m];
            const ulong idx = sk_off + ulong(gm) * N + gn;
            Y[idx] = add_res ? (Y[idx] + v0) : v0;
        }
    }
}

template [[host_name("tfc_lin_t288_nb1")]] kernel void tfc_lin_t288_nb_impl<1u, 4u>(
    const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, constant uint&, uint3, uint, uint);
template [[host_name("tfc_lin_t288_nb2")]] kernel void tfc_lin_t288_nb_impl<2u, 4u>(
    const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, constant uint&, uint3, uint, uint);
template [[host_name("tfc_lin_t288_nb3")]] kernel void tfc_lin_t288_nb_impl<3u, 2u>(
    const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, constant uint&, uint3, uint, uint);

// Hybrid 8-row MMA + NT-row (NT=1..2) FP32-accumulated tail for M=9..10 (supports split-K via FC_SPLIT_K > 1).
template <uint NT>
kernel void tfc_lin_t288_hyb_impl(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device float*            Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_base [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const bool SPLIT_K = is_function_constant_defined(FC_LIN_SK) && (FC_LIN_SK > 1u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    const uint SK = SPLIT_K ? FC_LIN_SK : 1u;
    constexpr uint TN = 4u, KS = 8u, MR = 8u + NT;
    threadgroup float red[KS][TN][8u * MR];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][2];
    float acct[TN][NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        acc0[t][0] = 0.0f; acc0[t][1] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NT; ++r) acct[t][r] = 0.0f;
    }

    const bool mok0 = fn < p.M, mok1 = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(mok0 ? fn : 0u) * K;
    const device half* xr1 = X + ulong(mok1 ? (fn + 1u) : 0u) * K;

    const ulong tg_base = ulong(tgid.x) * G * TN;
    const uint g_slice = SPLIT_K ? ((G + SK - 1u) / SK) : G;
    const uint g_lo = SPLIT_K ? min(G, tgid.z * g_slice) : 0u;
    const uint g_hi = SPLIT_K ? min(G, g_lo + g_slice) : G;

    const uint eb_sh23 = eb << 23u;
    const uint own_t = lane >> 3u, own_r = lane & 7u;
    uint sb_slot = 0u;
    for (uint g = g_lo + sg; g < g_hi; g += KS) {
        const ulong gidx = tg_base + ulong(g) * TN;
        ushort p_own = 0u;
        if (PACKED) {
            const device uchar* tp_own = TILES + (gidx + own_t) * 272ul;
            p_own = ((const device ushort*)(tp_own + 256ul))[own_r];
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

        if (PACKED) {
            const float2 sb_own = tfc_unpack_psb_f2(p_own, eb_sh23);
            red[sg][own_t][sb_slot + own_r]      = sb_own.x;
            red[sg][own_t][sb_slot + 8u + own_r] = sb_own.y;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint kxt = 64u * g + 16u * b;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const device uchar* tp = TILES + (gidx + t) * (PACKED ? 272ul : 288ul);
            const uint2 wq = ((const device uint2*)tp)[lane];
            float sc, bi_t;
            if (PACKED) {
                sc   = red[sg][t][sb_slot + fm];
                bi_t = red[sg][t][sb_slot + 8u + fm];
            } else {
                const ushort2 u = ((const device ushort2*)(tp + 256ul))[fm];
                sc = tfc_bf16f(u.x); bi_t = tfc_bf16f(u.y);
            }
            const float sc_mma = sc * 16777216.0f;
            const float bi_mma = bi_t;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>((wv >> (4u * tt)) & 0x000F000Fu);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc_mma, C.thread_elements()[0], fma(bi_mma, s0, acc0[t][0]));
            acc0[t][1] = fma(sc_mma, C.thread_elements()[1], fma(bi_mma, s1, acc0[t][1]));
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < NT; ++r) {
                const uint gm = 8u + r;
                if (gm < p.M) {
                    const device half4* xp = (const device half4*)(X + ulong(gm) * K + kxt);
                    const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                                   + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                                   + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                                   + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
                    acct[t][r] = fma(sc, tfc_dot16_q4_f16_regs(wq, x0, x1, x2, x3), fma(bi_t, xs, acct[t][r]));
                }
            }
        }
        if (PACKED) sb_slot ^= 16u;
    }
    if (PACKED) simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * MR + fn]      = acc0[t][0];
        red[sg][t][fm * MR + fn + 1u] = acc0[t][1];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NT; ++r) {
            float v = acct[t][r];
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 8);
            if (b == 0u) red[sg][t][fm * MR + 8u + r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool add_res = (!SPLIT_K) && (p.add_residual != 0u);
    const ulong sk_off = SPLIT_K ? (ulong(tgid.z) * ulong(p.M) * N) : 0ul;
    const uint tot_e = TN * 8u * MR;
    for (uint e = lane + 32u * sg; e < tot_e; e += 32u * KS) {
        const uint m = e % MR, rn = e / MR, t = rn >> 3u, r = rn & 7u;
        const uint gn = n0 + 8u * t + r;
        if (m < p.M && gn < N) {
            float v0 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) v0 += red[k][t][r * MR + m];
            const ulong idx = sk_off + ulong(m) * N + gn;
            Y[idx] = add_res ? (Y[idx] + v0) : v0;
        }
    }
}

template [[host_name("tfc_lin_t288_m9")]]  kernel void tfc_lin_t288_hyb_impl<1u>(
    const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, constant uint&, uint3, uint, uint);
template [[host_name("tfc_lin_t288_m10")]] kernel void tfc_lin_t288_hyb_impl<2u>(
    const device uchar*, const device half*, device float*, constant TfcLinQmmParams&, constant uint&, uint3, uint, uint);

template <uint NB, uint TN>
kernel void tfc_sw_t576_nb_impl(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device half*             Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_pack [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint ep = PACKED ? exp_pack : 0u;
    const uint eb0 = ep & 0xFFu, eb1 = (ep >> 8u) & 0xFFu;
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
    const ulong tg_base = ulong(slab_x) * G * 4u;

    const uint eb0_24 = (eb0 + 24u) << 23u, eb1_24 = (eb1 + 24u) << 23u;
    const uint own_t = (lane >> 3u) & (TN - 1u), own_r = lane & 7u;
    uint sb_slot = 0u;
    for (uint g = sg; g < G; g += KS) {
        const ulong gidx = tg_base + ulong(g) * 4u + t_off;
        ushort p0_own = 0u, p1_own = 0u;
        if (PACKED) {
            const device uchar* tp_own = TILES + (gidx + own_t) * 544ul;
            p0_own = ((const device ushort*)(tp_own + 512ul))[own_r];
            p1_own = ((const device ushort*)(tp_own + 528ul))[own_r];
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
        if (PACKED) {
            const float2 s0_own = tfc_unpack_psb_f2_sub24(p0_own, eb0_24);
            const float2 s1_own = tfc_unpack_psb_f2_sub24(p1_own, eb1_24);
            if (TN == 4u || lane < TN * 8u) {
                red[0][sg][own_t][sb_slot + own_r]      = s0_own.x;
                red[0][sg][own_t][sb_slot + 8u + own_r] = s0_own.y;
                red[1][sg][own_t][sb_slot + own_r]      = s1_own.x;
                red[1][sg][own_t][sb_slot + 8u + own_r] = s1_own.y;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const device uchar* tp = TILES + (gidx + t) * (PACKED ? 544ul : 576ul);
            const uint2 wq0_t = ((const device uint2*)tp)[lane];
            const uint2 wq1_t = ((const device uint2*)(tp + 256ul))[lane];
            {
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq0_t.x : wq0_t.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>((wv >> (4u * tt)) & 0x000F000Fu);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < NB; ++c) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                float sc, bi;
                if (PACKED) {
                    sc = red[0][sg][t][sb_slot + fm];
                    bi = red[0][sg][t][sb_slot + 8u + fm];
                } else {
                    const ushort2 u = ((const device ushort2*)(tp + 512ul))[fm];
                    sc = tfc_bf16f(u.x) * 16777216.0f;
                    bi = tfc_bf16f(u.y);
                }
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) {
                    acc0[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc0[t][c][0]));
                    acc0[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc0[t][c][1]));
                }
            }
            {
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq1_t.x : wq1_t.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>((wv >> (4u * tt)) & 0x000F000Fu);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0u; c < NB; ++c) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                float sc, bi;
                if (PACKED) {
                    sc = red[1][sg][t][sb_slot + fm];
                    bi = red[1][sg][t][sb_slot + 8u + fm];
                } else {
                    const ushort2 u = ((const device ushort2*)(tp + 544ul))[fm];
                    sc = tfc_bf16f(u.x) * 16777216.0f;
                    bi = tfc_bf16f(u.y);
                }
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < NB; ++c) {
                    acc1[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc1[t][c][0]));
                    acc1[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc1[t][c][1]));
                }
            }
        }
        if (PACKED) sb_slot ^= 16u;
    }
    if (PACKED) simdgroup_barrier(mem_flags::mem_threadgroup);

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
        if (gm < p.M && gn < N) {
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
    const device uchar*, const device half*, device half*, constant TfcLinQmmParams&, constant uint&, uint2, uint, uint);
template [[host_name("tfc_sw_t576_nb2")]] kernel void tfc_sw_t576_nb_impl<2u, 2u>(
    const device uchar*, const device half*, device half*, constant TfcLinQmmParams&, constant uint&, uint2, uint, uint);
template [[host_name("tfc_sw_t576_nb3")]] kernel void tfc_sw_t576_nb_impl<3u, 1u>(
    const device uchar*, const device half*, device half*, constant TfcLinQmmParams&, constant uint&, uint2, uint, uint);

// Hybrid 8-row MMA + NT-row (NT=1..2) FP32-accumulated tail for Tile576/Tile544 SwiGLU (M=9..10).
template <uint NT>
kernel void tfc_sw_t576_hyb_impl(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device half*             Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_pack [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint ep = PACKED ? exp_pack : 0u;
    const uint eb0 = ep & 0xFFu, eb1 = (ep >> 8u) & 0xFFu;
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    constexpr uint TN = 2u, KS = 8u, MR = 8u + NT;
    threadgroup float red[2][KS][TN][8u * MR];
    const uint n0 = tgid.x * 16u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;

    float acc0[TN][2], acc1[TN][2];
    float acct0[TN][NT], acct1[TN][NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        acc0[t][0] = 0.0f; acc0[t][1] = 0.0f;
        acc1[t][0] = 0.0f; acc1[t][1] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NT; ++r) { acct0[t][r] = 0.0f; acct1[t][r] = 0.0f; }
    }

    const bool mok0 = fn < p.M, mok1 = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(mok0 ? fn : 0u) * K;
    const device half* xr1 = X + ulong(mok1 ? (fn + 1u) : 0u) * K;

    const uint slab_x = tgid.x >> 1u;
    const uint t_off  = (tgid.x & 1u) * 2u;
    const ulong tg_base = ulong(slab_x) * G * 4u;

    const uint eb0_sh23 = eb0 << 23u, eb1_sh23 = eb1 << 23u;
    const uint own_h = lane >> 4u, own_t = (lane >> 3u) & 1u, own_r = lane & 7u;
    const uint own_eb = (own_h == 0u) ? eb0_sh23 : eb1_sh23;
    uint sb_slot = 0u;
    for (uint g = sg; g < G; g += KS) {
        const ulong gidx = tg_base + ulong(g) * 4u + t_off;
        ushort p_own = 0u;
        if (PACKED) {
            const device uchar* tp_own = TILES + (gidx + own_t) * 544ul;
            p_own = ((const device ushort*)(tp_own + 512ul + (own_h << 4u)))[own_r];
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

        if (PACKED) {
            const float2 sb_own = tfc_unpack_psb_f2(p_own, own_eb);
            red[own_h][sg][own_t][sb_slot + own_r]      = sb_own.x;
            red[own_h][sg][own_t][sb_slot + 8u + own_r] = sb_own.y;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint kxt = 64u * g + 16u * b;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const device uchar* tp = TILES + (gidx + t) * (PACKED ? 544ul : 576ul);
            const uint2 wq_g = ((const device uint2*)tp)[lane];
            const uint2 wq_u = ((const device uint2*)(tp + 256ul))[lane];
            {
                const uint2 wq = wq_g;
                float sc, bi_t;
                if (PACKED) {
                    sc   = red[0][sg][t][sb_slot + fm];
                    bi_t = red[0][sg][t][sb_slot + 8u + fm];
                } else {
                    const ushort2 u = ((const device ushort2*)(tp + 512ul))[fm];
                    sc = tfc_bf16f(u.x); bi_t = tfc_bf16f(u.y);
                }
                const float sc_mma = sc * 16777216.0f;
                const float bi_mma = bi_t;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>((wv >> (4u * tt)) & 0x000F000Fu);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc0[t][0] = fma(sc_mma, C.thread_elements()[0], fma(bi_mma, s0, acc0[t][0]));
                acc0[t][1] = fma(sc_mma, C.thread_elements()[1], fma(bi_mma, s1, acc0[t][1]));
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NT; ++r) {
                    const uint gm = 8u + r;
                    if (gm < p.M) {
                        const device half4* xp = (const device half4*)(X + ulong(gm) * K + kxt);
                        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
                        acct0[t][r] = fma(sc, tfc_dot16_q4_f16_regs(wq, x0, x1, x2, x3), fma(bi_t, xs, acct0[t][r]));
                    }
                }
            }
            {
                const uint2 wq = wq_u;
                float sc, bi_t;
                if (PACKED) {
                    sc   = red[1][sg][t][sb_slot + fm];
                    bi_t = red[1][sg][t][sb_slot + 8u + fm];
                } else {
                    const ushort2 u = ((const device ushort2*)(tp + 544ul))[fm];
                    sc = tfc_bf16f(u.x); bi_t = tfc_bf16f(u.y);
                }
                const float sc_mma = sc * 16777216.0f;
                const float bi_mma = bi_t;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>((wv >> (4u * tt)) & 0x000F000Fu);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc1[t][0] = fma(sc_mma, C.thread_elements()[0], fma(bi_mma, s0, acc1[t][0]));
                acc1[t][1] = fma(sc_mma, C.thread_elements()[1], fma(bi_mma, s1, acc1[t][1]));
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NT; ++r) {
                    const uint gm = 8u + r;
                    if (gm < p.M) {
                        const device half4* xp = (const device half4*)(X + ulong(gm) * K + kxt);
                        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
                        acct1[t][r] = fma(sc, tfc_dot16_q4_f16_regs(wq, x0, x1, x2, x3), fma(bi_t, xs, acct1[t][r]));
                    }
                }
            }
        }
        if (PACKED) sb_slot ^= 16u;
    }
    if (PACKED) simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[0][sg][t][fm * MR + fn]      = acc0[t][0];
        red[0][sg][t][fm * MR + fn + 1u] = acc0[t][1];
        red[1][sg][t][fm * MR + fn]      = acc1[t][0];
        red[1][sg][t][fm * MR + fn + 1u] = acc1[t][1];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NT; ++r) {
            float v0 = acct0[t][r]; v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 8);
            float v1 = acct1[t][r]; v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 8);
            if (b == 0u) {
                red[0][sg][t][fm * MR + 8u + r] = v0;
                red[1][sg][t][fm * MR + 8u + r] = v1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot_e = TN * 8u * MR;
    for (uint e = lane + 32u * sg; e < tot_e; e += 32u * KS) {
        const uint m = e % MR, rn = e / MR, t = rn >> 3u, r = rn & 7u;
        const uint gn = n0 + 8u * t + r;
        if (m < p.M && gn < N) {
            float v0 = 0.0f, v1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                v0 += red[0][k][t][r * MR + m];
                v1 += red[1][k][t][r * MR + m];
            }
            Y[ulong(m) * N + gn] = tfc_clamp_h(tfc_silu(v0) * v1);
        }
    }
}

template [[host_name("tfc_sw_t576_m9")]]  kernel void tfc_sw_t576_hyb_impl<1u>(
    const device uchar*, const device half*, device half*, constant TfcLinQmmParams&, constant uint&, uint2, uint, uint);
template [[host_name("tfc_sw_t576_m10")]] kernel void tfc_sw_t576_hyb_impl<2u>(
    const device uchar*, const device half*, device half*, constant TfcLinQmmParams&, constant uint&, uint2, uint, uint);

// 6C. 64-Row Prefill Tiled GEMM (Tile288/Tile272 linear 64x64 + Tile576/Tile544 SwiGLU 64x32, 16KB TG mem)
kernel void tfc_lin_t288_tiled(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device float*            Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_base [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint eb = PACKED ? (exp_base & 0xFFu) : 0u;
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    const bool HAS_OVF = is_function_constant_defined(FC_LIN_HAS_OVF) ? FC_LIN_HAS_OVF : false;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 64u;
    const uint N_run = (p.N > 0u && p.N < N) ? p.N : N;
    if (m0 >= p.M || n0 >= N_run) return;
    const uint K_run = (p.K > 0u && p.K < K) ? p.K : K;
    const uint G_run = K_run >> 6u;
    if (G_run == 0u) return;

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
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K_run;

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    const uint n_slabs = (N + 31u) >> 5u;
    const bool has_s1 = (2u * n_tile + 1u) < n_slabs;
    const ulong slab0 = ulong(2u * n_tile) * G * 4u;
    const ulong slab1 = has_s1 ? (slab0 + ulong(G) * 4u) : slab0;
    const ulong sg_slab = (sg_n == 0u) ? slab0 : slab1;
    const bool sg_slab_ok = (sg_n == 0u) || has_s1;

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
        uint2 q0; ushort2 u0;
        tfc_lin_load_tile(TILES, slab0 + sg, lane, fm, PACKED, eb, q0, u0);
        tfc_tiled_dequant_store_f32(q0, tfc_bf16f(u0.x), tfc_bf16f(u0.y),
                                    (threadgroup half4*)(&sB[sg * 8u + fm][b * 16u]), HAS_OVF);
        if (has_s1) {
            uint2 q1; ushort2 u1;
            tfc_lin_load_tile(TILES, slab1 + sg, lane, fm, PACKED, eb, q1, u1);
            tfc_tiled_dequant_store_f32(q1, tfc_bf16f(u1.x), tfc_bf16f(u1.y),
                                        (threadgroup half4*)(&sB[32u + sg * 8u + fm][b * 16u]), HAS_OVF);
        } else {
            tfc_tiled_zero_b4((threadgroup half4*)(&sB[32u + sg * 8u + fm][b * 16u]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < G_run; ++g) {
        float rs_lane = 1.0f;
        bool any_ovf = false;
        if (HAS_OVF) {
            const ushort2 u_sg = sg_slab_ok ? tfc_lin_load_sb(TILES, sg_slab + ulong(g) * 4u + (lane >> 3u), lane & 7u, PACKED, eb) : ushort2(0u);
            rs_lane = sg_slab_ok ? tfc_tiled_row_scale(tfc_bf16f(u_sg.x), tfc_bf16f(u_sg.y)) : 1.0f;
            any_ovf = simd_any(rs_lane > 1.0f);
        }
        const bool has_nxt = (g + 1u) < G_run;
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
            tfc_lin_load_tile(TILES, slab0 + ulong(g_nxt) * 4u + sg, lane, fm, PACKED, eb, nq0, nu0);
            if (has_s1) {
                tfc_lin_load_tile(TILES, slab1 + ulong(g_nxt) * 4u + sg, lane, fm, PACKED, eb, nq1, nu1);
            }
        }
        if (!HAS_OVF || !any_ovf) {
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
        } else {
            for (uint im = 0u; im < 4u; ++im) {
                for (uint in_ = 0u; in_ < 4u; ++in_) {
                    const float rs0 = simd_shuffle(rs_lane, ushort(8u * in_ + fn));
                    const float rs1 = simd_shuffle(rs_lane, ushort(8u * in_ + fn + 1u));
                    simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 64u; kk += 8u) {
                        simdgroup_half8x8 am, bm;
                        simdgroup_load(am, &sA[sg_m + 8u * im][kk], 64);
                        simdgroup_load(bm, &sB[sg_n + 8u * in_][kk], 64, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(tmp, am, bm, tmp);
                    }
                    acc[im][in_].thread_elements()[0] = fma(tmp.thread_elements()[0], rs0, acc[im][in_].thread_elements()[0]);
                    acc[im][in_].thread_elements()[1] = fma(tmp.thread_elements()[1], rs1, acc[im][in_].thread_elements()[1]);
                }
            }
        }
        if (has_nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = nx[j];
            tfc_tiled_dequant_store_f32(nq0, tfc_bf16f(nu0.x), tfc_bf16f(nu0.y),
                                        (threadgroup half4*)(&sB[sg * 8u + fm][b * 16u]), HAS_OVF);
            if (has_s1) {
                tfc_tiled_dequant_store_f32(nq1, tfc_bf16f(nu1.x), tfc_bf16f(nu1.y),
                                            (threadgroup half4*)(&sB[32u + sg * 8u + fm][b * 16u]), HAS_OVF);
            } else {
                tfc_tiled_zero_b4((threadgroup half4*)(&sB[32u + sg * 8u + fm][b * 16u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool add_res = (p.add_residual != 0u);
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + ulong(gm) * N_run;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < N_run && ((N_run & 1u) == 0u)) {
                    device float2* yp = (device float2*)(yr + gn0);
                    *yp = add_res ? (*yp + vv) : vv;
                } else {
                    if (gn0 < N_run)      yr[gn0]      = add_res ? (yr[gn0] + vv.x)      : vv.x;
                    if (gn0 + 1u < N_run) yr[gn0 + 1u] = add_res ? (yr[gn0 + 1u] + vv.y) : vv.y;
                }
            }
        }
    }
}

kernel void tfc_sw_t576_tiled(
    const device uchar*      TILES    [[buffer(0)]],
    const device half*       X        [[buffer(1)]],
    device half*             Y        [[buffer(2)]],
    constant TfcLinQmmParams& p       [[buffer(3)]],
    constant uint&           exp_pack [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const bool PACKED = is_function_constant_defined(FC_LIN_QUANT) && (FC_LIN_QUANT != 0u);
    const uint ep = PACKED ? exp_pack : 0u;
    const uint eb0 = ep & 0xFFu, eb1 = (ep >> 8u) & 0xFFu;
    const uint N = FC_LIN_N, K = FC_LIN_K, G = K >> 6u;
    const bool HAS_OVF = is_function_constant_defined(FC_LIN_HAS_OVF) ? FC_LIN_HAS_OVF : false;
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
    const ulong slab = ulong(n_tile) * G * 4u;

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
        uint2 q0, q1; ushort2 u0, u1;
        tfc_sw_load_tile(TILES, slab + sg, lane, fm, PACKED, eb0, eb1, q0, u0, q1, u1);
        tfc_tiled_dequant_store_f32(q0, tfc_bf16f(u0.x), tfc_bf16f(u0.y),
                                    (threadgroup half4*)(&sBg[sg * 8u + fm][b * 16u]), HAS_OVF);
        tfc_tiled_dequant_store_f32(q1, tfc_bf16f(u1.x), tfc_bf16f(u1.y),
                                    (threadgroup half4*)(&sBu[sg * 8u + fm][b * 16u]), HAS_OVF);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < G; ++g) {
        float rs_lane = 1.0f;
        bool any_ovf = false;
        if (HAS_OVF) {
            const uint sg_col = sg_n + (lane & 15u);
            const ushort2 u_sg = tfc_sw_load_sb_half(TILES, slab + ulong(g) * 4u + (sg_col >> 3u),
                                                     sg_col & 7u, lane >= 16u, PACKED, eb0, eb1);
            rs_lane = tfc_tiled_row_scale(tfc_bf16f(u_sg.x), tfc_bf16f(u_sg.y));
            any_ovf = simd_any(rs_lane > 1.0f);
        }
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
            tfc_sw_load_tile(TILES, slab + ulong(g_nxt) * 4u + sg, lane, fm, PACKED, eb0, eb1, nq0, nu0, nq1, nu1);
        }
        if (!HAS_OVF || !any_ovf) {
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
        } else {
            for (uint im = 0u; im < 4u; ++im) {
                for (uint in_ = 0u; in_ < 2u; ++in_) {
                    const float rg0 = simd_shuffle(rs_lane, ushort(8u * in_ + fn));
                    const float rg1 = simd_shuffle(rs_lane, ushort(8u * in_ + fn + 1u));
                    const float ru0 = simd_shuffle(rs_lane, ushort(16u + 8u * in_ + fn));
                    const float ru1 = simd_shuffle(rs_lane, ushort(16u + 8u * in_ + fn + 1u));
                    simdgroup_float8x8 tg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_float8x8 tu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint kk = 0u; kk < 64u; kk += 8u) {
                        simdgroup_half8x8 am, bgm, bum;
                        simdgroup_load(am,  &sA[sg_m + 8u * im][kk], 64);
                        simdgroup_load(bgm, &sBg[sg_n + 8u * in_][kk], 64, ulong2(0, 0), true);
                        simdgroup_load(bum, &sBu[sg_n + 8u * in_][kk], 64, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(tg, am, bgm, tg);
                        simdgroup_multiply_accumulate(tu, am, bum, tu);
                    }
                    ag[im][in_].thread_elements()[0] = fma(tg.thread_elements()[0], rg0, ag[im][in_].thread_elements()[0]);
                    ag[im][in_].thread_elements()[1] = fma(tg.thread_elements()[1], rg1, ag[im][in_].thread_elements()[1]);
                    au[im][in_].thread_elements()[0] = fma(tu.thread_elements()[0], ru0, au[im][in_].thread_elements()[0]);
                    au[im][in_].thread_elements()[1] = fma(tu.thread_elements()[1], ru1, au[im][in_].thread_elements()[1]);
                }
            }
        }
        if (has_nxt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) sa_dst[j] = nx[j];
            tfc_tiled_dequant_store_f32(nq0, tfc_bf16f(nu0.x), tfc_bf16f(nu0.y),
                                        (threadgroup half4*)(&sBg[sg * 8u + fm][b * 16u]), HAS_OVF);
            tfc_tiled_dequant_store_f32(nq1, tfc_bf16f(nu1.x), tfc_bf16f(nu1.y),
                                        (threadgroup half4*)(&sBu[sg * 8u + fm][b * 16u]), HAS_OVF);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint N_run = (p.N > 0u && p.N < N) ? p.N : N;
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Y + ulong(gm) * N_run;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float g0 = ag[im][in_].thread_elements()[0], g1 = ag[im][in_].thread_elements()[1];
                const float u0 = au[im][in_].thread_elements()[0], u1 = au[im][in_].thread_elements()[1];
                const half2 hv = tfc_clamp_h2(float2(tfc_silu(g0) * u0, tfc_silu(g1) * u1));
                if (gn0 + 1u < N_run && ((N_run & 1u) == 0u)) {
                    *(device half2*)(yr + gn0) = hv;
                } else {
                    if (gn0 < N_run)      yr[gn0]      = hv.x;
                    if (gn0 + 1u < N_run) yr[gn0 + 1u] = hv.y;
                }
            }
        }
    }
}
