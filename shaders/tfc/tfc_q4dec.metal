// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 decode kernels (M = 1..8).
// Retires src/kgen/kgen_q4dec.{hpp,cpp}.
// Uses canonical 32-slab RadixKvPool tables from shaders/core/kv_codec.h and global FC IDs from shaders/mometal_fc.h.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"
#include "../core/mometal_quant.h"
#include "../core/kv_codec.h"

using namespace metal;

#define Q4D_UNROLL _Pragma("clang loop unroll(full)")

// Global function constants (non-overlapping slots from shaders/mometal_fc.h)
constant uint kQ4dN           [[function_constant(FC_DIM_N)]];
constant uint kQ4dK           [[function_constant(FC_DIM_K)]];
constant uint kQ4dHc          [[function_constant(FC_HC_BRANCHES)]];
constant uint kQ4dSeg0        [[function_constant(FC_SEG_N0)]];
constant uint kQ4dSeg1        [[function_constant(FC_SEG_N1)]];
constant uint kQ4dSeg2        [[function_constant(FC_SEG_N2)]];
constant uint kQ4dSeg3        [[function_constant(FC_SEG_N3)]];
constant uint kQ4dHq          [[function_constant(FC_NUM_Q_HEADS)]];
constant uint kQ4dHkv         [[function_constant(FC_NUM_KV_HEADS)]];
constant uint kQ4dKvBits      [[function_constant(FC_KV_BITS)]];
constant uint kQ4dQsaIh       [[function_constant(FC_IDX_HEADS)]];
constant uint kQ4dQsaCr       [[function_constant(FC_IDX_COMPRESS)]];
constant bool kQ4dBkeysF16    [[function_constant(FC_BKEYS_F16)]];
constant uint kQ4dGdnHk       [[function_constant(FC_GDN_HK)]];
constant uint kQ4dGdnHv       [[function_constant(FC_GDN_HV)]];
constant bool kQ4dGateSigmoid [[function_constant(FC_GATE_SIGMOID)]];
constant bool kQ4dAligned16   [[function_constant(FC_ALIGNED16)]];
constant bool kQ4dMrope       [[function_constant(FC_M_ROPE)]];
constant uint kQ4dQsRaw       [[function_constant(FC_QUANT_SCHEME)]];
constant bool HAS_Q4D_QS      = is_function_constant_defined(kQ4dQsRaw);
constant uint kQ4dQs          = HAS_Q4D_QS ? kQ4dQsRaw : 0u;
constant uint kQ4dQs0         = qscheme_lane(kQ4dQs, 0u);

struct TfcQ4dQmmParams { uint M; uint N; uint K; uint add_residual; };

struct TfcQ4dUnifiedAttnParams {
    uint Q_batch; uint kv_len; uint q_start_pos; uint num_splits;
    float scale_log2; uint window_size; uint sink_tokens; uint ring_capacity;
    uint mask_mode; uint mask_base_pos; uint min_q_pos; uint max_q_pos;
    uint use_page_table; uint num_active_pages; uint page_table_stride;
    uint num_q_heads; uint num_kv_heads; uint head_dim; uint flags; uint pad0;
};

struct TfcQ4dGdnCoreRt {
    float eps_qk; float eps_norm; uint Dk; uint Dv; uint M; uint flush_keep; uint flags; uint _pad;
};

struct TfcQ4dAttnPrepRt {
    uint M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q;
    int  rope_offset;
    float rope_theta, eps;
    int  partial_pos3d[3];
    uint has_partial_pos3d;
};

struct TfcQ4dKvCopyPageParams { uint src_entry; uint dst_entry; uint num_tokens; uint copy_bkeys; };
struct TfcQ4dKvPagedTransferParams { uint start_tok; uint num_tokens; uint dir; uint has_bkeys; };

// ============================================================================
// Shared RoPE & Unaligned Load Helpers
// ============================================================================

inline uint4 q4d_ld_u32x4(const device uchar* base, ulong word_idx) {
    return tfc_ld_u32x4(base, word_idx, false);
}

inline ushort q4d_ld_u16(const device uchar* base, ulong idx) {
    return tfc_ld_u16(base, idx);
}

inline void q4d_rope_regs(thread float (&v)[8], uint rotary_dim, float rope_theta, int pos_val, int3 pos3d_val,
                          bool use_mrope, uint lane) {
    const uint rot = min(rotary_dim, 256u) & ~1u;
    const uint half_rot = rot >> 1u;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5u, 4u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        const uint axis = j % 3u;
        const float pos_f = use_mrope ? float(axis == 0u ? pos3d_val.x : (axis == 1u ? pos3d_val.y : pos3d_val.z))
                                      : float(pos_val);
        float c;
        const float s = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * s);
        v[b + hr_blocks] = fma(x1, c,  x0 * s);
    }
}

inline void q4d_qsa_rope(thread float (&v)[4], uint rotary_dim, float rope_theta, int pos_val, int3 pos3d_val,
                         bool use_mrope, uint lane) {
    const uint rot = min(rotary_dim, 128u) & ~1u;
    const uint half_rot = rot >> 1u;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5u, 2u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        const uint axis = j % 3u;
        const float pos_f = use_mrope ? float(axis == 0u ? pos3d_val.x : (axis == 1u ? pos3d_val.y : pos3d_val.z))
                                      : float(pos_val);
        float c;
        const float sn = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * sn);
        v[b + hr_blocks] = fma(x1, c,  x0 * sn);
    }
}

inline void q4d_store_bk_elem(device half* dst, uint idx, float v)  { dst[idx] = tfc_clamp_h(v); }
inline void q4d_store_bk_elem(device float* dst, uint idx, float v) { dst[idx] = v; }

// ============================================================================
// 1. Decode Q4 GEMV (1-row, optional HC inject) & Multi-Row Inject + MMA-M8 Inject
// ============================================================================

kernel void tfc_q4d_gemv(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint K = kQ4dK, KW = K >> 3u, KG = K >> 6u;
    const uint o = tgid.x * 4u + sg;
    float acc0 = 0.0f;
    const ulong rb = qscheme_row_bytes(K, kQ4dQs0);
    const ulong sb_row = ulong(qscheme_groups(K, kQ4dQs0)) * 2ul;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        Q4D_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j]; xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        if (qscheme_is_q4_g64(kQ4dQs0)) {
            const uint4 uq = q4d_ld_u32x4(W0, (ulong)o * KW + wi);
            const float sc = tfc_bf16f(q4d_ld_u16(S0, (ulong)o * KG + g));
            const float bi = tfc_bf16f(q4d_ld_u16(B0, (ulong)o * KG + g));
            acc0 = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc0));
        } else {
            acc0 += tfc_dot32_scheme_h4(
                W0 + ulong(o) * rb, S0 + ulong(o) * sb_row, B0 + ulong(o) * sb_row,
                k0, kQ4dQs0, false, xv, xs);
        }
    }
    const float v = simd_sum(acc0);
    if (lane == 0u) Y[o] = v;
}

kernel void tfc_q4d_gemv_inj(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]],
    device float* H [[buffer(5)]], const device float* INJ [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N = kQ4dN, K = kQ4dK, KW = K >> 3u, KG = K >> 6u, HC = kQ4dHc;
    const uint o = tgid.x * 4u + sg;
    float acc0 = 0.0f;
    const ulong rb = qscheme_row_bytes(K, kQ4dQs0);
    const ulong sb_row = ulong(qscheme_groups(K, kQ4dQs0)) * 2ul;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        Q4D_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j]; xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        if (qscheme_is_q4_g64(kQ4dQs0)) {
            const uint4 uq = q4d_ld_u32x4(W0, (ulong)o * KW + wi);
            const float sc = tfc_bf16f(q4d_ld_u16(S0, (ulong)o * KG + g));
            const float bi = tfc_bf16f(q4d_ld_u16(B0, (ulong)o * KG + g));
            acc0 = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc0));
        } else {
            acc0 += tfc_dot32_scheme_h4(
                W0 + ulong(o) * rb, S0 + ulong(o) * sb_row, B0 + ulong(o) * sb_row,
                k0, kQ4dQs0, false, xv, xs);
        }
    }
    const float v = simd_sum(acc0);
    if (lane == 0u) {
        Y[o] = v;
        for (uint s = 0u; s < HC; ++s) H[s * N + o] = H[s * N + o] + v * INJ[s];
    }
}

kernel void tfc_q4d_gemv_rows_inj_m2(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device float* H [[buffer(5)]],
    const device float* INJ [[buffer(6)]], constant TfcQ4dQmmParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N = kQ4dN, K = kQ4dK, KW = K >> 3u, KG = K >> 6u, HC = kQ4dHc;
    const uint M = p.M;
    const uint o = tgid.x * 4u + sg;
    float acc0 = 0.0f, acc1 = 0.0f;
    const ulong rb = qscheme_row_bytes(K, kQ4dQs0);
    const ulong sb_row = ulong(qscheme_groups(K, kQ4dQs0)) * 2ul;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        half4 xv0[8], xv1[8];
        float xs0 = 0.0f, xs1 = 0.0f;
        const device half4* xp0 = (const device half4*)(X + k0);
        const device half4* xp1 = (const device half4*)(X + (ulong)K + k0);
        Q4D_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 v0 = xp0[j]; xv0[j] = v0; xs0 += (float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w));
            const half4 v1 = xp1[j]; xv1[j] = v1; xs1 += (float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w));
        }
        if (qscheme_is_q4_g64(kQ4dQs0)) {
            const uint4 uq = q4d_ld_u32x4(W0, (ulong)o * KW + wi);
            const float sc = tfc_bf16f(q4d_ld_u16(S0, (ulong)o * KG + g));
            const float bi = tfc_bf16f(q4d_ld_u16(B0, (ulong)o * KG + g));
            float d0, d1;
            tfc_dot32_q4_f16_m2(uq, xv0, xv1, d0, d1);
            acc0 = fma(sc, d0, fma(bi, xs0, acc0));
            acc1 = fma(sc, d1, fma(bi, xs1, acc1));
        } else {
            const device uchar* rw = W0 + ulong(o) * rb;
            half4 a0, a1, a2, a3, b0, b1, b2, b3;
            tfc_unpack16_codes_h4(rw, k0,       kQ4dQs0, false, a0, a1, a2, a3);
            tfc_unpack16_codes_h4(rw, k0 + 16u, kQ4dQs0, false, b0, b1, b2, b3);
            const float4 dp0 = fma(float4(a0), float4(xv0[0]), float4(a1) * float4(xv0[1]))
                             + fma(float4(a2), float4(xv0[2]), float4(a3) * float4(xv0[3]))
                             + fma(float4(b0), float4(xv0[4]), float4(b1) * float4(xv0[5]))
                             + fma(float4(b2), float4(xv0[6]), float4(b3) * float4(xv0[7]));
            const float4 dp1 = fma(float4(a0), float4(xv1[0]), float4(a1) * float4(xv1[1]))
                             + fma(float4(a2), float4(xv1[2]), float4(a3) * float4(xv1[3]))
                             + fma(float4(b0), float4(xv1[4]), float4(b1) * float4(xv1[5]))
                             + fma(float4(b2), float4(xv1[6]), float4(b3) * float4(xv1[7]));
            const float raw0 = (dp0.x + dp0.y) + (dp0.z + dp0.w);
            const float raw1 = (dp1.x + dp1.y) + (dp1.z + dp1.w);
            if (qscheme_is_unquant(kQ4dQs0)) {
                acc0 += raw0; acc1 += raw1;
            } else {
                const uint gi = qscheme_group_idx(k0, kQ4dQs0);
                const float sc = tfc_bf16f(tfc_ld_u16_b(S0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                const float bi = tfc_bf16f(tfc_ld_u16_b(B0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                acc0 = fma(sc, raw0, fma(bi, xs0, acc0));
                acc1 = fma(sc, raw1, fma(bi, xs1, acc1));
            }
        }
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[o] = v0;
        for (uint s = 0u; s < HC; ++s) {
            const ulong h0 = (ulong)s * N + o;
            H[h0] = H[h0] + v0 * INJ[s];
        }
        if (M > 1u) {
            Y[(ulong)N + o] = v1;
            for (uint s = 0u; s < HC; ++s) {
                const ulong h1 = (ulong)(HC + s) * N + o;
                H[h1] = H[h1] + v1 * INJ[HC + s];
            }
        }
    }
}

template <uint MR>
kernel void tfc_q4d_gemv_rows_inj_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device float* H [[buffer(5)]],
    const device float* INJ [[buffer(6)]], constant TfcQ4dQmmParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N = kQ4dN, K = kQ4dK, KW = K >> 3u, KG = K >> 6u, HC = kQ4dHc;
    const uint M = p.M;
    const uint o = tgid.x * 4u + sg;
    float acc[MR];
    Q4D_UNROLL for (uint m = 0u; m < MR; ++m) acc[m] = 0.0f;
    const ulong rb = qscheme_row_bytes(K, kQ4dQs0);
    const ulong sb_row = ulong(qscheme_groups(K, kQ4dQs0)) * 2ul;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        if (qscheme_is_q4_g64(kQ4dQs0)) {
            const uint4 uq = q4d_ld_u32x4(W0, (ulong)o * KW + wi);
            const float sc = tfc_bf16f(q4d_ld_u16(S0, (ulong)o * KG + g));
            const float bi = tfc_bf16f(q4d_ld_u16(B0, (ulong)o * KG + g));
            Q4D_UNROLL for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const device half4* xp = (const device half4*)(X + (ulong)m * K + k0);
                    Q4D_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 v = xp[j]; xv[j] = v;
                        xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
                    }
                    acc[m] = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc[m]));
                }
            }
        } else {
            const device uchar* rw = W0 + ulong(o) * rb;
            half4 a0, a1, a2, a3, b0, b1, b2, b3;
            tfc_unpack16_codes_h4(rw, k0,       kQ4dQs0, false, a0, a1, a2, a3);
            tfc_unpack16_codes_h4(rw, k0 + 16u, kQ4dQs0, false, b0, b1, b2, b3);
            float sc = 1.0f, bi = 0.0f;
            if (!qscheme_is_unquant(kQ4dQs0)) {
                const uint gi = qscheme_group_idx(k0, kQ4dQs0);
                sc = tfc_bf16f(tfc_ld_u16_b(S0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                bi = tfc_bf16f(tfc_ld_u16_b(B0 + ulong(o) * sb_row + ulong(gi) * 2ul));
            }
            Q4D_UNROLL for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * K + k0);
                    const float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
                    const float4 fx4 = float4(xp[4]), fx5 = float4(xp[5]), fx6 = float4(xp[6]), fx7 = float4(xp[7]);
                    const float4 s4 = (fx0 + fx1) + (fx2 + fx3) + (fx4 + fx5) + (fx6 + fx7);
                    const float xs = (s4.x + s4.y) + (s4.z + s4.w);
                    const float4 dp = fma(float4(a0), fx0, float4(a1) * fx1) + fma(float4(a2), fx2, float4(a3) * fx3)
                                    + fma(float4(b0), fx4, float4(b1) * fx5) + fma(float4(b2), fx6, float4(b3) * fx7);
                    const float raw = (dp.x + dp.y) + (dp.z + dp.w);
                    acc[m] = qscheme_is_unquant(kQ4dQs0) ? (acc[m] + raw) : fma(sc, raw, fma(bi, xs, acc[m]));
                }
            }
        }
    }
    Q4D_UNROLL for (uint m = 0u; m < MR; ++m) {
        if (m < M) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) {
                Y[(ulong)m * N + o] = v;
                for (uint s = 0u; s < HC; ++s) {
                    const ulong hi = ((ulong)m * HC + s) * N + o;
                    H[hi] = H[hi] + v * INJ[m * HC + s];
                }
            }
        }
    }
}

template [[host_name("tfc_q4d_gemv_rows_inj_m3")]] kernel void tfc_q4d_gemv_rows_inj_impl<3u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device float*, const device float*, constant TfcQ4dQmmParams&, uint3, uint, uint);
template [[host_name("tfc_q4d_gemv_rows_inj_m8")]] kernel void tfc_q4d_gemv_rows_inj_impl<8u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device float*, const device float*, constant TfcQ4dQmmParams&, uint3, uint, uint);

template <uint TN>
kernel void tfc_q4d_mma_out_inj_m8_impl(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], device float* H [[buffer(5)]],
    const device float* INJ [[buffer(6)]], constant TfcQ4dQmmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N = kQ4dN, K = kQ4dK, KW = K >> 3u, G = K >> 6u, HC = kQ4dHc;
    constexpr uint KS = 8u;
    threadgroup float red[KS][TN][64];
    const uint n0 = tgid.x * (8u * TN);
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    float acc[TN][2];
    Q4D_UNROLL for (uint t = 0u; t < TN; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
    const bool mok0 = fn < p.M, mok1 = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(mok1 ? (fn + 1u) : 0u) * K;
    const bool seg_a16 = is_function_constant_defined(kQ4dAligned16) ? kQ4dAligned16 : false;
    const ulong rb = qscheme_row_bytes(K, kQ4dQs0);
    const ulong sb_row = ulong(qscheme_groups(K, kQ4dQs0)) * 2ul;
    for (uint g = sg; g < G; g += KS) {
        uint2 wq[TN];
        float sc[TN], bi[TN];
        if (qscheme_is_q4_g64(kQ4dQs0)) {
            Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq[t] = tfc_ld_u32x2(W0, (ulong)n * KW + 8u * g + 2u * b, seg_a16);
                sc[t] = tfc_bf16f(q4d_ld_u16(S0, (ulong)n * G + g));
                bi[t] = tfc_bf16f(q4d_ld_u16(B0, (ulong)n * G + g));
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
        if (qscheme_is_q4_g64(kQ4dQs0)) {
            Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint2 q = wq[t];
                const float sv = sc[t], bv = bi[t] - 1024.0f * sv;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                Q4D_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? q.x : q.y;
                    Q4D_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc[t][0] = fma(sv, C.thread_elements()[0], fma(bv, s0, acc[t][0]));
                acc[t][1] = fma(sv, C.thread_elements()[1], fma(bv, s1, acc[t][1]));
            }
        } else {
            Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                tfc_mma64_scheme_m8(
                    W0 + ulong(n) * rb, S0 + ulong(n) * sb_row, B0 + ulong(n) * sb_row,
                    g, b, kQ4dQs0, seg_a16, Bm, s0, s1, acc[t][0], acc[t][1]);
            }
        }
    }
    Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gn = n0 + 8u * t + r;
        if (m < p.M) {
            float v = 0.0f;
            Q4D_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][t][r * 8u + m];
            Y[(ulong)m * N + gn] = v;
            for (uint s = 0u; s < HC; ++s) {
                const ulong ho = ((ulong)m * HC + s) * N + gn;
                H[ho] = H[ho] + v * INJ[(ulong)m * HC + s];
            }
        }
    }
}

template [[host_name("tfc_q4d_mma_out_inj_m8_tn2")]] kernel void tfc_q4d_mma_out_inj_m8_impl<2u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device float*, const device float*, constant TfcQ4dQmmParams&, uint2, uint, uint);

// Slab-major Tile288 Output Projection + Fused HC Inject (M=3..8, KS=4, TN=1 -> 128 threads, N/8 TGs).
kernel void tfc_q4d_out_inj_t288_m8_tn1(
    const device uchar* TILES [[buffer(0)]], const device half* X [[buffer(1)]],
    device float* Y [[buffer(2)]], device float* H [[buffer(3)]],
    const device float* INJ [[buffer(4)]], constant TfcQ4dQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N = kQ4dN, K = kQ4dK, G = K >> 6u, HC = kQ4dHc;
    constexpr uint KS = 4u;
    threadgroup float red[KS][64];
    const uint nb = tgid.x, slab = nb >> 2u, tsub = nb & 3u, n0 = nb * 8u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    float acc0 = 0.0f, acc1 = 0.0f;
    const bool mok0 = fn < p.M, mok1 = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(mok1 ? (fn + 1u) : 0u) * K;
    for (uint g = sg; g < G; g += KS) {
        const device uchar* tp = TILES + (((ulong)slab * G + g) * 4ul + tsub) * 288ul;
        const uint2 wq = ((const device uint2*)tp)[lane];
        const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
        const float sv = tfc_bf16f(sb_u.x), bv = tfc_bf16f(sb_u.y) - 1024.0f * sv;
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
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Q4D_UNROLL for (uint i = 0u; i < 2u; ++i) {
            const uint wv = (i == 0u) ? wq.x : wq.y;
            Q4D_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                simdgroup_half8x8 A;
                const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
            }
        }
        acc0 = fma(sv, C.thread_elements()[0], fma(bv, s0, acc0));
        acc1 = fma(sv, C.thread_elements()[1], fma(bv, s1, acc1));
    }
    red[sg][fm * 8u + fn]      = acc0;
    red[sg][fm * 8u + fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = lane + 32u * sg;
    if (e < 64u) {
        const uint r = e >> 3u, m = e & 7u, gn = n0 + r;
        if (m < p.M) {
            const float v = (red[0][r * 8u + m] + red[1][r * 8u + m]) + (red[2][r * 8u + m] + red[3][r * 8u + m]);
            Y[(ulong)m * N + gn] = v;
            for (uint s = 0u; s < HC; ++s) {
                const ulong ho = ((ulong)m * HC + s) * N + gn;
                H[ho] = H[ho] + v * INJ[(ulong)m * HC + s];
            }
        }
    }
}

// ============================================================================
// 2. Fused 3/4-Segment Input Projections (M=1 GEMV4, M=2 GEMV4_M2, M=3..8 MMA)
// ============================================================================

kernel void tfc_q4d_gemv4(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device uchar* W2 [[buffer(6)]], const device uchar* S2 [[buffer(7)]], const device uchar* B2 [[buffer(8)]],
    const device uchar* W3 [[buffer(9)]], const device uchar* S3 [[buffer(10)]], const device uchar* B3 [[buffer(11)]],
    const device half* X [[buffer(12)]],
    device float* Y0 [[buffer(13)]], device float* Y1 [[buffer(14)]], device float* Y2 [[buffer(15)]], device float* Y3 [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N0 = kQ4dSeg0, N1 = kQ4dSeg1, N2 = kQ4dSeg2, K = kQ4dK, KW = K >> 3u, KG = K >> 6u;
    const uint row = tgid * 4u + sg;
    const device uchar *W, *S, *B;
    device float* Y;
    uint o0, seg_code;
    if (row < N0) { W = W0; S = S0; B = B0; Y = Y0; o0 = row; seg_code = qscheme_lane(kQ4dQs, 0u); }
    else if (row < N0 + N1) { W = W1; S = S1; B = B1; Y = Y1; o0 = row - N0; seg_code = qscheme_lane(kQ4dQs, 1u); }
    else if (row < N0 + N1 + N2) { W = W2; S = S2; B = B2; Y = Y2; o0 = row - (N0 + N1); seg_code = qscheme_lane(kQ4dQs, 2u); }
    else { W = W3; S = S3; B = B3; Y = Y3; o0 = row - (N0 + N1 + N2); seg_code = qscheme_lane(kQ4dQs, 3u); }
    const ulong rb = qscheme_row_bytes(K, seg_code);
    const ulong sb_row = ulong(qscheme_groups(K, seg_code)) * 2ul;
    float acc = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        Q4D_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j]; xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        if (kQ4dQs == 0u || qscheme_is_q4_g64(seg_code)) {
            const uint4 uq = q4d_ld_u32x4(W, (ulong)o0 * KW + wi);
            const float sc = tfc_bf16f(q4d_ld_u16(S, (ulong)o0 * KG + g));
            const float bi = tfc_bf16f(q4d_ld_u16(B, (ulong)o0 * KG + g));
            acc = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc));
        } else {
            acc += tfc_dot32_scheme_h4(
                W + ulong(o0) * rb, S + ulong(o0) * sb_row, B + ulong(o0) * sb_row,
                k0, seg_code, false, xv, xs);
        }
    }
    const float v = simd_sum(acc);
    if (lane == 0u) Y[o0] = v;
}

kernel void tfc_q4d_gemv4_m2(
    const device uchar* W0 [[buffer(0)]], const device uchar* S0 [[buffer(1)]], const device uchar* B0 [[buffer(2)]],
    const device uchar* W1 [[buffer(3)]], const device uchar* S1 [[buffer(4)]], const device uchar* B1 [[buffer(5)]],
    const device uchar* W2 [[buffer(6)]], const device uchar* S2 [[buffer(7)]], const device uchar* B2 [[buffer(8)]],
    const device uchar* W3 [[buffer(9)]], const device uchar* S3 [[buffer(10)]], const device uchar* B3 [[buffer(11)]],
    const device half* X [[buffer(12)]],
    device float* Y0 [[buffer(13)]], device float* Y1 [[buffer(14)]], device float* Y2 [[buffer(15)]], device float* Y3 [[buffer(16)]],
    constant uint& M [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint N0 = kQ4dSeg0, N1 = kQ4dSeg1, N2 = kQ4dSeg2, N3 = kQ4dSeg3, K = kQ4dK, KW = K >> 3u, KG = K >> 6u;
    const uint row = tgid * 4u + sg;
    const device uchar *W, *S, *B;
    device float* Y;
    uint Nseg, o0, seg_code;
    if (row < N0) { W = W0; S = S0; B = B0; Y = Y0; Nseg = N0; o0 = row; seg_code = qscheme_lane(kQ4dQs, 0u); }
    else if (row < N0 + N1) { W = W1; S = S1; B = B1; Y = Y1; Nseg = N1; o0 = row - N0; seg_code = qscheme_lane(kQ4dQs, 1u); }
    else if (row < N0 + N1 + N2) { W = W2; S = S2; B = B2; Y = Y2; Nseg = N2; o0 = row - (N0 + N1); seg_code = qscheme_lane(kQ4dQs, 2u); }
    else { W = W3; S = S3; B = B3; Y = Y3; Nseg = N3; o0 = row - (N0 + N1 + N2); seg_code = qscheme_lane(kQ4dQs, 3u); }
    const ulong rb = qscheme_row_bytes(K, seg_code);
    const ulong sb_row = ulong(qscheme_groups(K, seg_code)) * 2ul;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u, g = wi >> 3u;
        half4 xv0[8], xv1[8];
        float xs0 = 0.0f, xs1 = 0.0f;
        const device half4* xp0 = (const device half4*)(X + k0);
        const device half4* xp1 = (const device half4*)(X + (ulong)K + k0);
        Q4D_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 v0 = xp0[j]; xv0[j] = v0; xs0 += (float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w));
            const half4 v1 = xp1[j]; xv1[j] = v1; xs1 += (float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w));
        }
        if (kQ4dQs == 0u || qscheme_is_q4_g64(seg_code)) {
            const uint4 uq = q4d_ld_u32x4(W, (ulong)o0 * KW + wi);
            const float sc = tfc_bf16f(q4d_ld_u16(S, (ulong)o0 * KG + g));
            const float bi = tfc_bf16f(q4d_ld_u16(B, (ulong)o0 * KG + g));
            float d0, d1;
            tfc_dot32_q4_f16_m2(uq, xv0, xv1, d0, d1);
            acc0 = fma(sc, d0, fma(bi, xs0, acc0));
            acc1 = fma(sc, d1, fma(bi, xs1, acc1));
        } else {
            const device uchar* rw = W + ulong(o0) * rb;
            half4 a0, a1, a2, a3, b0, b1, b2, b3;
            tfc_unpack16_codes_h4(rw, k0,       seg_code, false, a0, a1, a2, a3);
            tfc_unpack16_codes_h4(rw, k0 + 16u, seg_code, false, b0, b1, b2, b3);
            const float4 dp0 = fma(float4(a0), float4(xv0[0]), float4(a1) * float4(xv0[1]))
                             + fma(float4(a2), float4(xv0[2]), float4(a3) * float4(xv0[3]))
                             + fma(float4(b0), float4(xv0[4]), float4(b1) * float4(xv0[5]))
                             + fma(float4(b2), float4(xv0[6]), float4(b3) * float4(xv0[7]));
            const float4 dp1 = fma(float4(a0), float4(xv1[0]), float4(a1) * float4(xv1[1]))
                             + fma(float4(a2), float4(xv1[2]), float4(a3) * float4(xv1[3]))
                             + fma(float4(b0), float4(xv1[4]), float4(b1) * float4(xv1[5]))
                             + fma(float4(b2), float4(xv1[6]), float4(b3) * float4(xv1[7]));
            const float raw0 = (dp0.x + dp0.y) + (dp0.z + dp0.w);
            const float raw1 = (dp1.x + dp1.y) + (dp1.z + dp1.w);
            if (qscheme_is_unquant(seg_code)) {
                acc0 += raw0; acc1 += raw1;
            } else {
                const uint gi = qscheme_group_idx(k0, seg_code);
                const float sc = tfc_bf16f(tfc_ld_u16_b(S + ulong(o0) * sb_row + ulong(gi) * 2ul));
                const float bi = tfc_bf16f(tfc_ld_u16_b(B + ulong(o0) * sb_row + ulong(gi) * 2ul));
                acc0 = fma(sc, raw0, fma(bi, xs0, acc0));
                acc1 = fma(sc, raw1, fma(bi, xs1, acc1));
            }
        }
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[o0] = v0;
        if (M > 1u) Y[(ulong)Nseg + o0] = v1;
    }
}

template <uint TN>
kernel void tfc_q4d_seg4_m8_impl(
    const device uchar* WA0 [[buffer(0)]], const device uchar* SA0 [[buffer(1)]], const device uchar* BA0 [[buffer(2)]],
    const device uchar* WA1 [[buffer(3)]], const device uchar* SA1 [[buffer(4)]], const device uchar* BA1 [[buffer(5)]],
    const device uchar* WA2 [[buffer(6)]], const device uchar* SA2 [[buffer(7)]], const device uchar* BA2 [[buffer(8)]],
    const device uchar* WA3 [[buffer(9)]], const device uchar* SA3 [[buffer(10)]], const device uchar* BA3 [[buffer(11)]],
    const device half* X [[buffer(12)]],
    device float* YA0 [[buffer(13)]], device float* YA1 [[buffer(14)]], device float* YA2 [[buffer(15)]], device float* YA3 [[buffer(16)]],
    constant TfcQ4dQmmParams& p [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint KS = 8u, BN = 8u * TN;
    const uint K = kQ4dK, KW = K >> 3u, G = K >> 6u;
    const uint N0 = kQ4dSeg0, N1 = kQ4dSeg1, N2 = kQ4dSeg2, N3 = kQ4dSeg3;
    const uint t1 = N0 / BN, t2 = (N0 + N1) / BN, t3 = (N0 + N1 + N2) / BN;
    uint tx = tgid.x;
    const device uchar *W0 = WA0, *S0 = SA0, *B0 = BA0;
    device float* Y = YA0;
    uint N = N0, seg_code = qscheme_lane(kQ4dQs, 0u);
    if (tgid.x >= t3 && N3 > 0u)      { tx = tgid.x - t3; W0 = WA3; S0 = SA3; B0 = BA3; Y = YA3; N = N3; seg_code = qscheme_lane(kQ4dQs, 3u); }
    else if (tgid.x >= t2 && N2 > 0u) { tx = tgid.x - t2; W0 = WA2; S0 = SA2; B0 = BA2; Y = YA2; N = N2; seg_code = qscheme_lane(kQ4dQs, 2u); }
    else if (tgid.x >= t1 && N1 > 0u) { tx = tgid.x - t1; W0 = WA1; S0 = SA1; B0 = BA1; Y = YA1; N = N1; seg_code = qscheme_lane(kQ4dQs, 1u); }

    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    threadgroup float red[KS][TN][64];
    const uint n0 = tx * BN;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    float acc[TN][2];
    Q4D_UNROLL for (uint t = 0u; t < TN; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
    const uint gm0 = m0 + fn, gm1 = gm0 + 1u;
    const bool mok0 = gm0 < p.M, mok1 = gm1 < p.M;
    const device half* xr0 = X + (ulong)(mok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(mok1 ? gm1 : 0u) * K;

    const bool seg_a16 = is_function_constant_defined(kQ4dAligned16) ? kQ4dAligned16 : false;
    const ulong rb = qscheme_row_bytes(K, seg_code);
    const ulong sb_row = ulong(qscheme_groups(K, seg_code)) * 2ul;
    for (uint g = sg; g < G; g += KS) {
        uint2 wq[TN];
        float sc[TN], bi[TN];
        if (kQ4dQs == 0u || qscheme_is_q4_g64(seg_code)) {
            Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                wq[t] = tfc_ld_u32x2(W0, (ulong)n * KW + 8u * g + 2u * b, seg_a16);
                sc[t] = tfc_bf16f(q4d_ld_u16(S0, (ulong)n * G + g));
                bi[t] = tfc_bf16f(q4d_ld_u16(B0, (ulong)n * G + g));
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
        if (kQ4dQs == 0u || qscheme_is_q4_g64(seg_code)) {
            Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint2 q = wq[t];
                const float sv = sc[t], bv = bi[t] - 1024.0f * sv;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                Q4D_UNROLL for (uint i = 0u; i < 2u; ++i) {
                    const uint wv = (i == 0u) ? q.x : q.y;
                    Q4D_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                acc[t][0] = fma(sv, C.thread_elements()[0], fma(bv, s0, acc[t][0]));
                acc[t][1] = fma(sv, C.thread_elements()[1], fma(bv, s1, acc[t][1]));
            }
        } else {
            Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
                const uint n = n0 + 8u * t + fm;
                tfc_mma64_scheme_m8(
                    W0 + ulong(n) * rb, S0 + ulong(n) * sb_row, B0 + ulong(n) * sb_row,
                    g, b, seg_code, seg_a16, Bm, s0, s1, acc[t][0], acc[t][1]);
            }
        }
    }
    Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v = 0.0f;
            Q4D_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][t][r * 8u + m];
            Y[(ulong)gm * N + gn] = v;
        }
    }
}

template [[host_name("tfc_q4d_seg4_m8_tn1")]] kernel void tfc_q4d_seg4_m8_impl<1u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device float*, device float*, device float*, constant TfcQ4dQmmParams&, uint2, uint, uint);
template [[host_name("tfc_q4d_seg4_m8_tn2")]] kernel void tfc_q4d_seg4_m8_impl<2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device float*, device float*, device float*, constant TfcQ4dQmmParams&, uint2, uint, uint);
template [[host_name("tfc_q4d_seg4_m8_tn4")]] kernel void tfc_q4d_seg4_m8_impl<4u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device float*, device float*, device float*, constant TfcQ4dQmmParams&, uint2, uint, uint);

// Slab-major Tile288 Fused 4-Segment Input Projection (M=3..8, KS=8, TN=4 -> 256 threads, total_N/32 TGs).
kernel void tfc_q4d_seg4_t288_m8_tn4(
    const device uchar* T0 [[buffer(0)]], const device uchar* T1 [[buffer(1)]],
    const device uchar* T2 [[buffer(2)]], const device uchar* T3 [[buffer(3)]],
    const device half* X [[buffer(4)]],
    device float* YA0 [[buffer(5)]], device float* YA1 [[buffer(6)]],
    device float* YA2 [[buffer(7)]], device float* YA3 [[buffer(8)]],
    constant TfcQ4dQmmParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint KS = 8u, TN = 4u, BN = 32u;
    const uint K = kQ4dK, G = K >> 6u;
    const uint N0 = kQ4dSeg0, N1 = kQ4dSeg1, N2 = kQ4dSeg2, N3 = kQ4dSeg3;
    const uint t1 = N0 / BN, t2 = (N0 + N1) / BN, t3 = (N0 + N1 + N2) / BN;
    uint tx = tgid.x;
    const device uchar* TILES = T0;
    device float* Y = YA0;
    uint N = N0;
    if (tgid.x >= t3 && N3 > 0u)      { tx = tgid.x - t3; TILES = T3; Y = YA3; N = N3; }
    else if (tgid.x >= t2 && N2 > 0u) { tx = tgid.x - t2; TILES = T2; Y = YA2; N = N2; }
    else if (tgid.x >= t1 && N1 > 0u) { tx = tgid.x - t1; TILES = T1; Y = YA1; N = N1; }

    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;
    threadgroup float red[KS][TN][64];
    const uint n0 = tx * BN;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1u, se = fm & 1u;
    float acc[TN][2];
    Q4D_UNROLL for (uint t = 0u; t < TN; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
    const uint gm0 = m0 + fn, gm1 = gm0 + 1u;
    const bool mok0 = gm0 < p.M, mok1 = gm1 < p.M;
    const device half* xr0 = X + (ulong)(mok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(mok1 ? gm1 : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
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
        const device uchar* gbase = TILES + ((ulong)tx * G + g) * (4ul * 288ul);
        Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
            const device uchar* tp = gbase + (ulong)t * 288ul;
            const uint2 wq = ((const device uint2*)tp)[lane];
            const ushort2 sb_u = ((const device ushort2*)(tp + 256u))[fm];
            const float sv = tfc_bf16f(sb_u.x), bv = tfc_bf16f(sb_u.y) - 1024.0f * sv;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Q4D_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                Q4D_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc[t][0] = fma(sv, C.thread_elements()[0], fma(bv, s0, acc[t][0]));
            acc[t][1] = fma(sv, C.thread_elements()[1], fma(bv, s1, acc[t][1]));
        }
    }
    Q4D_UNROLL for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane + 32u * sg; e < TN * 64u; e += 32u * KS) {
        const uint t = e >> 6u, r = (e >> 3u) & 7u, m = e & 7u;
        const uint gm = m0 + m, gn = n0 + 8u * t + r;
        if (gm < p.M) {
            float v = 0.0f;
            Q4D_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k][t][r * 8u + m];
            Y[(ulong)gm * N + gn] = v;
        }
    }
}

// ============================================================================
// 3. Decode GQA FlashDecoding (M=1..8 and exact M=2), Flat or 32-Slab Paged
// ============================================================================

inline void q4d_load_kv_tile_flat(
    const device half* K_cache, const device half* V_cache,
    threadgroup half (&sK)[8][256], threadgroup half (&sV)[8][256],
    uint t0, uint n_valid, uint kv_h, uint HKV, uint GQA, uint tid)
{
    for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
        const uint b = idx >> 5u, l = idx & 31u;
        if (b < n_valid) {
            const ulong kv_off = ((ulong)(t0 + b) * HKV + kv_h) * 256ul + l * 8u;
            *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(K_cache + kv_off);
            *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(V_cache + kv_off);
        }
    }
}

inline void q4d_load_kv_tile_paged(
    constant TfcQ4KvSlabTableRO& slabs, const device uint* phys_pt,
    threadgroup half (&sK)[8][256], threadgroup half (&sV)[8][256],
    uint t0, uint n_valid, uint kv_h, uint HKV, uint GQA, uint kv_bits, uint tid)
{
    const uint entry = phys_pt[t0 >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx = kv_slab_idx(entry);
    const uint pg_s = kv_slot_idx(entry);
    const uint toff = t0 & MOMETAL_KV_PAGE_MASK;
    const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
    const device uchar* kslab = slabs.k_slab[sidx];
    const device uchar* vslab = slabs.v_slab[sidx];

    if (kv_bits == 16u) {
        for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5u, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(kslab + row * 512ul + l * 16u);
                *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(vslab + row * 512ul + l * 16u);
            }
        }
    } else if (kv_bits == 8u) {
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5u, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3u;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 256ul + l * 8u);
                const uint2 qv = *(const device uint2*)(vslab + row * 256ul + l * 8u);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4(as_type<uchar4>(qk.x)), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qk.y)), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4(as_type<uchar4>(qv.x)), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qv.y)), hsv, hbv);
            }
        }
    } else {
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5u, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3u, shift = l & 4u, boff = grp * 32u + (l & 3u) * 8u;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 128ul + boff);
                const uint2 qv = *(const device uint2*)(vslab + row * 128ul + boff);
                const uchar4 m = uchar4(0x0Fu);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4((as_type<uchar4>(qk.x) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qk.y) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4((as_type<uchar4>(qv.x) >> shift) & m), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qv.y) >> shift) & m), hsv, hbv);
            }
        }
    }
}

inline void q4d_attn_dec_body(
    const device float* Q, const device float* Z_gate, device half* Out_or_PartO, device float* Part_LSE,
    constant TfcQ4dUnifiedAttnParams& p,
    const device half* K_cache, const device half* V_cache,
    constant TfcQ4KvSlabTableRO* slabs, const device uint* phys_pt, bool paged,
    threadgroup half (&sK)[8][256], threadgroup half (&sV)[8][256],
    uint3 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint D = 256u, BK = 8u;
    const uint HQ = kQ4dHq, HKV = kQ4dHkv, GQA = HQ / HKV;
    const uint kv_h = tgid.x, sp = tgid.y, qt = tgid.z;
    const uint qh = kv_h * GQA + sg;
    const uint kv_end = p.q_start_pos + qt + 1u;
    const uint S = p.num_splits;
    const uint chunk = ((p.kv_len + S - 1u) / S + 7u) & ~7u;
    const uint t_start = min(kv_end, sp * chunk);
    const uint t_end = min(kv_end, t_start + chunk);
    const uint d0 = lane * 8u;
    const ulong q_off = ((ulong)qt * HQ + qh) * D;
    const float4 q0 = *(const device float4*)(Q + q_off + d0) * p.scale_log2;
    const float4 q1 = *(const device float4*)(Q + q_off + d0 + 4u) * p.scale_log2;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float row_max = -INFINITY, row_sum = 0.0f;

    for (uint t0 = t_start; t0 < t_end; t0 += BK) {
        const uint n_valid = min(BK, t_end - t0);
        if (paged) q4d_load_kv_tile_paged(*slabs, phys_pt, sK, sV, t0, n_valid, kv_h, HKV, GQA, kQ4dKvBits, tid);
        else       q4d_load_kv_tile_flat(K_cache, V_cache, sK, sV, t0, n_valid, kv_h, HKV, GQA, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[BK];
        float tmax = -INFINITY;
        Q4D_UNROLL for (uint b = 0u; b < BK; ++b) {
            if (b < n_valid) {
                const half4 k0 = *(const threadgroup half4*)(&sK[b][d0]);
                const half4 k1 = *(const threadgroup half4*)(&sK[b][d0 + 4u]);
                const float s = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1)));
                sc[b] = s;
                tmax = max(tmax, s);
            } else {
                sc[b] = -INFINITY;
            }
        }
        if (tmax > -INFINITY) {
            if (tmax > row_max) {
                const float alpha = (row_max > -INFINITY) ? exp2(row_max - tmax) : 0.0f;
                o0 *= alpha; o1 *= alpha; row_sum *= alpha; row_max = tmax;
            }
            Q4D_UNROLL for (uint b = 0u; b < BK; ++b) {
                if (b < n_valid) {
                    const float pw = exp2(sc[b] - row_max);
                    row_sum += pw;
                    const half4 v0 = *(const threadgroup half4*)(&sV[b][d0]);
                    const half4 v1 = *(const threadgroup half4*)(&sV[b][d0 + 4u]);
                    o0 = fma(float4(pw), float4(v0), o0);
                    o1 = fma(float4(pw), float4(v1), o1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool valid = (row_sum > 0.0f && isfinite(row_max));
    const float inv_l = valid ? (1.0f / row_sum) : 0.0f;
    o0 *= inv_l; o1 *= inv_l;
    if (S == 1u) {
        const float4 z0 = *(const device float4*)(Z_gate + q_off + d0);
        const float4 z1 = *(const device float4*)(Z_gate + q_off + d0 + 4u);
        o0 *= float4(tfc_sigmoid(z0.x), tfc_sigmoid(z0.y), tfc_sigmoid(z0.z), tfc_sigmoid(z0.w));
        o1 *= float4(tfc_sigmoid(z1.x), tfc_sigmoid(z1.y), tfc_sigmoid(z1.z), tfc_sigmoid(z1.w));
        *(device half2*)(Out_or_PartO + q_off + d0)      = tfc_clamp_h2(o0.xy);
        *(device half2*)(Out_or_PartO + q_off + d0 + 2u) = tfc_clamp_h2(o0.zw);
        *(device half2*)(Out_or_PartO + q_off + d0 + 4u) = tfc_clamp_h2(o1.xy);
        *(device half2*)(Out_or_PartO + q_off + d0 + 6u) = tfc_clamp_h2(o1.zw);
    } else {
        const ulong slot = ((ulong)qt * HQ + qh) * S + sp;
        if (lane == 0u) Part_LSE[slot] = valid ? (row_max + log2(row_sum)) : -INFINITY;
        const ulong po = slot * D + d0;
        *(device half2*)(Out_or_PartO + po)      = tfc_clamp_h2(o0.xy);
        *(device half2*)(Out_or_PartO + po + 2u) = tfc_clamp_h2(o0.zw);
        *(device half2*)(Out_or_PartO + po + 4u) = tfc_clamp_h2(o1.xy);
        *(device half2*)(Out_or_PartO + po + 6u) = tfc_clamp_h2(o1.zw);
    }
}

kernel void tfc_q4d_attn_dec_flat(
    const device float* Q [[buffer(0)]], const device half* K_cache [[buffer(1)]], const device half* V_cache [[buffer(2)]],
    const device float* Z_gate [[buffer(3)]], device half* Out_or_PartO [[buffer(4)]], device float* Part_LSE [[buffer(5)]],
    constant TfcQ4dUnifiedAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sK[8][256];
    threadgroup half sV[8][256];
    q4d_attn_dec_body(Q, Z_gate, Out_or_PartO, Part_LSE, p, K_cache, V_cache, nullptr, nullptr, false, sK, sV, tgid, tid, lane, sg);
}

kernel void tfc_q4d_attn_dec_paged(
    const device float* Q [[buffer(0)]], constant TfcQ4KvSlabTableRO& slabs [[buffer(1)]], const device uint* phys_pt [[buffer(2)]],
    const device float* Z_gate [[buffer(3)]], device half* Out_or_PartO [[buffer(4)]], device float* Part_LSE [[buffer(5)]],
    constant TfcQ4dUnifiedAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sK[8][256];
    threadgroup half sV[8][256];
    q4d_attn_dec_body(Q, Z_gate, Out_or_PartO, Part_LSE, p, nullptr, nullptr, &slabs, phys_pt, true, sK, sV, tgid, tid, lane, sg);
}

inline void q4d_attn_dec_m2_body(
    const device float* Q, const device float* Z_gate, device half* Out_or_PartO, device float* Part_LSE,
    constant TfcQ4dUnifiedAttnParams& p,
    const device half* K_cache, const device half* V_cache,
    constant TfcQ4KvSlabTableRO* slabs, const device uint* phys_pt, bool paged,
    threadgroup half (&sK)[8][256], threadgroup half (&sV)[8][256],
    uint3 tgid, uint tid, uint lane, uint sg)
{
    constexpr uint D = 256u, BK = 8u;
    const uint HQ = kQ4dHq, HKV = kQ4dHkv, GQA = HQ / HKV;
    const uint kv_h = tgid.x, sp = tgid.y;
    const uint qh = kv_h * GQA + sg;
    const uint kv_end0 = p.q_start_pos + 1u;
    const uint kv_end1 = p.q_start_pos + 2u;
    const uint S = p.num_splits;
    const uint chunk = ((p.kv_len + S - 1u) / S + 7u) & ~7u;
    const uint t_start = min(kv_end1, sp * chunk);
    const uint t_end = min(kv_end1, t_start + chunk);
    const uint d0 = lane * 8u;
    const ulong q_off0 = (ulong)qh * D;
    const ulong q_off1 = ((ulong)HQ + qh) * D;
    const float4 q00 = *(const device float4*)(Q + q_off0 + d0) * p.scale_log2;
    const float4 q01 = *(const device float4*)(Q + q_off0 + d0 + 4u) * p.scale_log2;
    const float4 q10 = *(const device float4*)(Q + q_off1 + d0) * p.scale_log2;
    const float4 q11 = *(const device float4*)(Q + q_off1 + d0 + 4u) * p.scale_log2;
    float4 o00 = float4(0.0f), o01 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f);
    float rmax0 = -INFINITY, rsum0 = 0.0f;
    float rmax1 = -INFINITY, rsum1 = 0.0f;

    for (uint t0 = t_start; t0 < t_end; t0 += BK) {
        const uint n_valid = min(BK, t_end - t0);
        const uint n_valid0 = (t0 < kv_end0) ? min(BK, kv_end0 - t0) : 0u;
        if (paged) q4d_load_kv_tile_paged(*slabs, phys_pt, sK, sV, t0, n_valid, kv_h, HKV, GQA, kQ4dKvBits, tid);
        else       q4d_load_kv_tile_flat(K_cache, V_cache, sK, sV, t0, n_valid, kv_h, HKV, GQA, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc0[BK], sc1[BK];
        float tmax0 = -INFINITY, tmax1 = -INFINITY;
        Q4D_UNROLL for (uint b = 0u; b < BK; ++b) {
            if (b < n_valid) {
                const float4 fk0 = float4(*(const threadgroup half4*)(&sK[b][d0]));
                const float4 fk1 = float4(*(const threadgroup half4*)(&sK[b][d0 + 4u]));
                const float s1 = simd_sum(dot(q10, fk0) + dot(q11, fk1));
                sc1[b] = s1; tmax1 = max(tmax1, s1);
                if (b < n_valid0) {
                    const float s0 = simd_sum(dot(q00, fk0) + dot(q01, fk1));
                    sc0[b] = s0; tmax0 = max(tmax0, s0);
                } else {
                    sc0[b] = -INFINITY;
                }
            } else {
                sc0[b] = -INFINITY; sc1[b] = -INFINITY;
            }
        }
        if (tmax0 > rmax0 && tmax0 > -INFINITY) {
            const float a0 = (rmax0 > -INFINITY) ? exp2(rmax0 - tmax0) : 0.0f;
            o00 *= a0; o01 *= a0; rsum0 *= a0; rmax0 = tmax0;
        }
        if (tmax1 > rmax1 && tmax1 > -INFINITY) {
            const float a1 = (rmax1 > -INFINITY) ? exp2(rmax1 - tmax1) : 0.0f;
            o10 *= a1; o11 *= a1; rsum1 *= a1; rmax1 = tmax1;
        }
        if (tmax1 > -INFINITY) {
            Q4D_UNROLL for (uint b = 0u; b < BK; ++b) {
                if (b < n_valid) {
                    const float4 fv0 = float4(*(const threadgroup half4*)(&sV[b][d0]));
                    const float4 fv1 = float4(*(const threadgroup half4*)(&sV[b][d0 + 4u]));
                    const float pw1 = exp2(sc1[b] - rmax1);
                    rsum1 += pw1;
                    o10 = fma(float4(pw1), fv0, o10); o11 = fma(float4(pw1), fv1, o11);
                    if (b < n_valid0) {
                        const float pw0 = exp2(sc0[b] - rmax0);
                        rsum0 += pw0;
                        o00 = fma(float4(pw0), fv0, o00); o01 = fma(float4(pw0), fv1, o01);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool valid0 = (rsum0 > 0.0f && isfinite(rmax0));
    const bool valid1 = (rsum1 > 0.0f && isfinite(rmax1));
    const float inv_l0 = valid0 ? (1.0f / rsum0) : 0.0f;
    const float inv_l1 = valid1 ? (1.0f / rsum1) : 0.0f;
    o00 *= inv_l0; o01 *= inv_l0;
    o10 *= inv_l1; o11 *= inv_l1;
    if (S == 1u) {
        const float4 z00 = *(const device float4*)(Z_gate + q_off0 + d0);
        const float4 z01 = *(const device float4*)(Z_gate + q_off0 + d0 + 4u);
        o00 *= float4(tfc_sigmoid(z00.x), tfc_sigmoid(z00.y), tfc_sigmoid(z00.z), tfc_sigmoid(z00.w));
        o01 *= float4(tfc_sigmoid(z01.x), tfc_sigmoid(z01.y), tfc_sigmoid(z01.z), tfc_sigmoid(z01.w));
        *(device half2*)(Out_or_PartO + q_off0 + d0)      = tfc_clamp_h2(o00.xy);
        *(device half2*)(Out_or_PartO + q_off0 + d0 + 2u) = tfc_clamp_h2(o00.zw);
        *(device half2*)(Out_or_PartO + q_off0 + d0 + 4u) = tfc_clamp_h2(o01.xy);
        *(device half2*)(Out_or_PartO + q_off0 + d0 + 6u) = tfc_clamp_h2(o01.zw);
        const float4 z10 = *(const device float4*)(Z_gate + q_off1 + d0);
        const float4 z11 = *(const device float4*)(Z_gate + q_off1 + d0 + 4u);
        o10 *= float4(tfc_sigmoid(z10.x), tfc_sigmoid(z10.y), tfc_sigmoid(z10.z), tfc_sigmoid(z10.w));
        o11 *= float4(tfc_sigmoid(z11.x), tfc_sigmoid(z11.y), tfc_sigmoid(z11.z), tfc_sigmoid(z11.w));
        *(device half2*)(Out_or_PartO + q_off1 + d0)      = tfc_clamp_h2(o10.xy);
        *(device half2*)(Out_or_PartO + q_off1 + d0 + 2u) = tfc_clamp_h2(o10.zw);
        *(device half2*)(Out_or_PartO + q_off1 + d0 + 4u) = tfc_clamp_h2(o11.xy);
        *(device half2*)(Out_or_PartO + q_off1 + d0 + 6u) = tfc_clamp_h2(o11.zw);
    } else {
        const ulong slot0 = (ulong)qh * S + sp;
        const ulong slot1 = ((ulong)HQ + qh) * S + sp;
        if (lane == 0u) {
            Part_LSE[slot0] = valid0 ? (rmax0 + log2(rsum0)) : -INFINITY;
            Part_LSE[slot1] = valid1 ? (rmax1 + log2(rsum1)) : -INFINITY;
        }
        const ulong po0 = slot0 * D + d0, po1 = slot1 * D + d0;
        *(device half2*)(Out_or_PartO + po0)      = tfc_clamp_h2(o00.xy);
        *(device half2*)(Out_or_PartO + po0 + 2u) = tfc_clamp_h2(o00.zw);
        *(device half2*)(Out_or_PartO + po0 + 4u) = tfc_clamp_h2(o01.xy);
        *(device half2*)(Out_or_PartO + po0 + 6u) = tfc_clamp_h2(o01.zw);
        *(device half2*)(Out_or_PartO + po1)      = tfc_clamp_h2(o10.xy);
        *(device half2*)(Out_or_PartO + po1 + 2u) = tfc_clamp_h2(o10.zw);
        *(device half2*)(Out_or_PartO + po1 + 4u) = tfc_clamp_h2(o11.xy);
        *(device half2*)(Out_or_PartO + po1 + 6u) = tfc_clamp_h2(o11.zw);
    }
}

kernel void tfc_q4d_attn_dec_m2_flat(
    const device float* Q [[buffer(0)]], const device half* K_cache [[buffer(1)]], const device half* V_cache [[buffer(2)]],
    const device float* Z_gate [[buffer(3)]], device half* Out_or_PartO [[buffer(4)]], device float* Part_LSE [[buffer(5)]],
    constant TfcQ4dUnifiedAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sK[8][256];
    threadgroup half sV[8][256];
    q4d_attn_dec_m2_body(Q, Z_gate, Out_or_PartO, Part_LSE, p, K_cache, V_cache, nullptr, nullptr, false, sK, sV, tgid, tid, lane, sg);
}

kernel void tfc_q4d_attn_dec_m2_paged(
    const device float* Q [[buffer(0)]], constant TfcQ4KvSlabTableRO& slabs [[buffer(1)]], const device uint* phys_pt [[buffer(2)]],
    const device float* Z_gate [[buffer(3)]], device half* Out_or_PartO [[buffer(4)]], device float* Part_LSE [[buffer(5)]],
    constant TfcQ4dUnifiedAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sK[8][256];
    threadgroup half sV[8][256];
    q4d_attn_dec_m2_body(Q, Z_gate, Out_or_PartO, Part_LSE, p, nullptr, nullptr, &slabs, phys_pt, true, sK, sV, tgid, tid, lane, sg);
}

// ============================================================================
// 4. Fused Attention Prep + Optional QSA Indexer Prep + Paged KV COW / Transfer
// ============================================================================

inline void q4d_quant_store_g64_q8(float qa_in, float qb_in, device half2* sb_dst, device uchar* dst, uint g, uint lane) {
    const float qa = clamp(qa_in, -65504.0f, 65504.0f), qb = clamp(qb_in, -65504.0f, 65504.0f);
    const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
    const half mn_h = tfc_clamp_h(mn);
    const float mn_q = float(mn_h);
    const float rng = max(0.0f, mx - mn_q);
    const half fs_h = tfc_clamp_h((rng > 1e-12f) ? (rng / 255.0f) : 0.0f);
    const float fs_q = float(fs_h);
    const float inv = (fs_q > 0.0f && tfc_is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
    if (lane == 0u) sb_dst[g] = half2(fs_h, mn_h);
    dst[(2u * g) * 32u + lane]      = uchar(uint(clamp(rint((qa - mn_q) * inv), 0.0f, 255.0f)));
    dst[(2u * g + 1u) * 32u + lane] = uchar(uint(clamp(rint((qb - mn_q) * inv), 0.0f, 255.0f)));
}

inline void q4d_quant_store_g64_q4(float qa_in, float qb_in, device half2* sb_dst, device uchar* dst, uint g, uint lane) {
    const float qa = clamp(qa_in, -65504.0f, 65504.0f), qb = clamp(qb_in, -65504.0f, 65504.0f);
    const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
    const half mn_h = tfc_clamp_h(mn);
    const float mn_q = float(mn_h);
    const float rng = max(0.0f, mx - mn_q);
    const half fs_h = tfc_clamp_h((rng > 1e-12f) ? (rng / 15.0f) : 0.0f);
    const float fs_q = float(fs_h);
    const float inv = (fs_q > 0.0f && tfc_is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
    if (lane == 0u) sb_dst[g] = half2(fs_h, mn_h);
    const uint q0 = uint(clamp(rint((qa - mn_q) * inv), 0.0f, 15.0f));
    const uint q1 = uint(clamp(rint((qb - mn_q) * inv), 0.0f, 15.0f));
    dst[g * 32u + lane] = uchar(q0 | (q1 << 4u));
}

template <typename BkT, bool PAGED>
inline void q4d_attn_prep_body(
    const device float* q_proj, const device float* k_proj, const device float* v_proj,
    const device ushort* q_norm, const device ushort* k_norm,
    device float* q_out, device float* gate_out,
    device half* k_cache, device half* v_cache,
    constant TfcQ4KvSlabTableRW* slabs, const device uint* phys_pt,
    const device float* qsa_proj, const device ushort* qsa_q_ln, const device ushort* qsa_k_ln,
    device BkT* qsa_q_out, device float* qsa_ring, device BkT* qsa_bkeys,
    const device int* pos3d,
    constant TfcQ4dAttnPrepRt& p, uint2 tgid, uint lane)
{
    constexpr uint D = 256u, ID = 128u;
    const uint HQ = kQ4dHq, HKV = kQ4dHkv, IH = kQ4dQsaIh, CR = kQ4dQsaCr;
    const uint g = tgid.x, t = tgid.y;
    if (t >= p.M) return;
    const uint tok = p.pos + t;
    const int tok_rope = int(tok) + p.rope_offset;
    int3 t_pos3d = int3(0);
    if (kQ4dMrope) {
        const device int* pr = pos3d + ulong(t) * 3ul;
        t_pos3d = int3(pr[0], pr[1], pr[2]);
    }

    if (g < HQ) {
        const device float* src = q_proj + ((ulong)t * HQ + g) * (2u * D);
        device float* gdst = gate_out + ((ulong)t * HQ + g) * D;
        float v[8];
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = i * 32u + lane;
            const float x = src[idx];
            v[i] = x;
            sq = fma(x, x, sq);
            gdst[idx] = src[D + idx];
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint i = 0u; i < 8u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(q_norm[i * 32u + lane]);
        q4d_rope_regs(v, p.rotary_dim, p.rope_theta, tok_rope, t_pos3d, kQ4dMrope, lane);
        device float* qdst = q_out + ((ulong)t * HQ + g) * D;
        for (uint i = 0u; i < 8u; ++i) qdst[i * 32u + lane] = v[i];
        return;
    }

    if (g < HQ + HKV) {
        const uint h = g - HQ;
        const device float* ksrc = k_proj + ((ulong)t * HKV + h) * D;
        const device float* vsrc = v_proj + ((ulong)t * HKV + h) * D;
        float kv[8], vv[8];
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = i * 32u + lane;
            kv[i] = ksrc[idx];
            vv[i] = vsrc[idx];
            sq = fma(kv[i], kv[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint i = 0u; i < 8u; ++i) kv[i] = kv[i] * inv_rms * tfc_bf16f(k_norm[i * 32u + lane]);
        q4d_rope_regs(kv, p.rotary_dim, p.rope_theta, tok_rope, t_pos3d, kQ4dMrope, lane);

        if (!PAGED) {
            const ulong row = (ulong)tok * HKV + h;
            device half* kh = k_cache + row * D;
            device half* vh = v_cache + row * D;
            for (uint i = 0u; i < 8u; ++i) {
                const uint idx = i * 32u + lane;
                kh[idx] = tfc_clamp_h(kv[i]);
                vh[idx] = tfc_clamp_h(vv[i]);
            }
        } else {
            const uint kv_bits = kQ4dKvBits;
            const ulong row_bytes = (kv_bits == 16u) ? 512ul : ((kv_bits == 8u) ? 256ul : 128ul);
            const uint entry = phys_pt[tok >> MOMETAL_KV_PAGE_SHIFT];
            const uint sidx = kv_slab_idx(entry);
            const uint pg_s = kv_slot_idx(entry);
            const uint tok_pg = tok & MOMETAL_KV_PAGE_MASK;
            const ulong row = ((ulong)pg_s * HKV + h) * 32ul + tok_pg;
            device uchar* kdst = slabs->k_slab[sidx] + row * row_bytes;
            device uchar* vdst = slabs->v_slab[sidx] + row * row_bytes;
            if (kv_bits == 16u) {
                device half* kh = (device half*)kdst;
                device half* vh = (device half*)vdst;
                for (uint i = 0u; i < 8u; ++i) {
                    const uint idx = i * 32u + lane;
                    kh[idx] = tfc_clamp_h(kv[i]);
                    vh[idx] = tfc_clamp_h(vv[i]);
                }
            } else if (kv_bits == 8u) {
                device half2* ksbd = slabs->ks_slab[sidx] + row * 4ul;
                device half2* vsbd = slabs->vs_slab[sidx] + row * 4ul;
                for (uint grp = 0u; grp < 4u; ++grp) {
                    q4d_quant_store_g64_q8(kv[2u * grp], kv[2u * grp + 1u], ksbd, kdst, grp, lane);
                    q4d_quant_store_g64_q8(vv[2u * grp], vv[2u * grp + 1u], vsbd, vdst, grp, lane);
                }
            } else {
                device half2* ksbd = slabs->ks_slab[sidx] + row * 4ul;
                device half2* vsbd = slabs->vs_slab[sidx] + row * 4ul;
                for (uint grp = 0u; grp < 4u; ++grp) {
                    q4d_quant_store_g64_q4(kv[2u * grp], kv[2u * grp + 1u], ksbd, kdst, grp, lane);
                    q4d_quant_store_g64_q4(vv[2u * grp], vv[2u * grp + 1u], vsbd, vdst, grp, lane);
                }
            }
        }
        return;
    }

    if (IH == 0u || CR == 0u) return;
    const uint qh = g - (HQ + HKV);
    float v[4];
    float sq = 0.0f;
    if (qh < IH) {
        if (p.do_q == 0u) return;
        const device float* src = qsa_proj + (ulong)t * p.proj_stride + qh * ID;
        for (uint i = 0u; i < 4u; ++i) { v[i] = src[i * 32u + lane]; sq = fma(v[i], v[i], sq); }
        const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
        for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(qsa_q_ln[i * 32u + lane]);
        q4d_qsa_rope(v, p.rotary_dim, p.rope_theta, tok_rope, t_pos3d, kQ4dMrope, lane);
        device BkT* dst = qsa_q_out + ((ulong)t * IH + qh) * ID;
        for (uint i = 0u; i < 4u; ++i) q4d_store_bk_elem(dst, i * 32u + lane, v[i]);
        return;
    }

    const device float* ksrc = qsa_proj + (ulong)t * p.proj_stride + p.k_off;
    device float* rdst = qsa_ring + (ulong)(tok & p.ring_mask) * ID;
    for (uint i = 0u; i < 4u; ++i) rdst[i * 32u + lane] = ksrc[i * 32u + lane];
    if ((tok % CR) != CR - 1u) return;
    const uint first = tok + 1u - CR;
    for (uint i = 0u; i < 4u; ++i) {
        float acc = 0.0f;
        for (uint r = 0u; r < CR; ++r) {
            const uint row = first + r;
            const float x = (row >= p.pos) ? qsa_proj[(ulong)(row - p.pos) * p.proj_stride + p.k_off + i * 32u + lane]
                                           : qsa_ring[(ulong)(row & p.ring_mask) * ID + i * 32u + lane];
            acc = (r == 0u) ? x : (acc + x);
        }
        v[i] = acc / float(CR);
        sq = fma(v[i], v[i], sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
    for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(qsa_k_ln[i * 32u + lane]);
    int3 k_pos3d = int3(0);
    bool k_use_mrope = kQ4dMrope;
    if (kQ4dMrope) {
        if (first >= p.pos) {
            const device int* pr = pos3d + ulong(first - p.pos) * 3ul;
            k_pos3d = int3(pr[0], pr[1], pr[2]);
        } else {
            k_pos3d = int3(p.partial_pos3d[0], p.partial_pos3d[1], p.partial_pos3d[2]);
        }
    } else if (first < p.pos && p.has_partial_pos3d != 0u) {
        k_pos3d = int3(p.partial_pos3d[0], p.partial_pos3d[1], p.partial_pos3d[2]);
        k_use_mrope = true;
    }
    q4d_qsa_rope(v, p.rotary_dim, p.rope_theta, int(first) + p.rope_offset, k_pos3d, k_use_mrope, lane);

    device BkT* bdst;
    if (PAGED) {
        const uint bk_entry = phys_pt[tok >> MOMETAL_KV_PAGE_SHIFT];
        const uint bk_sidx = kv_slab_idx(bk_entry);
        const uint bk_pg = kv_slot_idx(bk_entry);
        const uint bk_in_pg = (tok & MOMETAL_KV_PAGE_MASK) >> 2u;
        bdst = (device BkT*)(slabs->bk_slab[bk_sidx]) + ((ulong)bk_pg * 8ul + bk_in_pg) * ID;
    } else {
        bdst = qsa_bkeys + (ulong)(tok / CR) * ID;
    }
    for (uint i = 0u; i < 4u; ++i) q4d_store_bk_elem(bdst, i * 32u + lane, v[i]);
}

template <typename BkT>
kernel void tfc_q4d_attn_prep_flat_impl(
    const device float* q_proj [[buffer(0)]], const device float* k_proj [[buffer(1)]], const device float* v_proj [[buffer(2)]],
    const device ushort* q_norm [[buffer(3)]], const device ushort* k_norm [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* gate_out [[buffer(6)]],
    device half* k_cache [[buffer(7)]], device half* v_cache [[buffer(8)]],
    const device float* qsa_proj [[buffer(9)]], const device ushort* qsa_q_ln [[buffer(10)]], const device ushort* qsa_k_ln [[buffer(11)]],
    device BkT* qsa_q_out [[buffer(12)]], device float* qsa_ring [[buffer(13)]], device BkT* qsa_bkeys [[buffer(14)]],
    constant TfcQ4dAttnPrepRt& p [[buffer(15)]],
    const device int* pos3d [[buffer(16), function_constant(kQ4dMrope)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    q4d_attn_prep_body<BkT, false>(q_proj, k_proj, v_proj, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
                                   nullptr, nullptr, qsa_proj, qsa_q_ln, qsa_k_ln, qsa_q_out, qsa_ring, qsa_bkeys,
                                   kQ4dMrope ? pos3d : nullptr, p, tgid, lane);
}

template <typename BkT>
kernel void tfc_q4d_attn_prep_paged_impl(
    const device float* q_proj [[buffer(0)]], const device float* k_proj [[buffer(1)]], const device float* v_proj [[buffer(2)]],
    const device ushort* q_norm [[buffer(3)]], const device ushort* k_norm [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* gate_out [[buffer(6)]],
    constant TfcQ4KvSlabTableRW& slabs [[buffer(7)]], const device uint* phys_pt [[buffer(8)]],
    const device float* qsa_proj [[buffer(9)]], const device ushort* qsa_q_ln [[buffer(10)]], const device ushort* qsa_k_ln [[buffer(11)]],
    device BkT* qsa_q_out [[buffer(12)]], device float* qsa_ring [[buffer(13)]], device BkT* qsa_bkeys [[buffer(14)]],
    constant TfcQ4dAttnPrepRt& p [[buffer(15)]],
    const device int* pos3d [[buffer(16), function_constant(kQ4dMrope)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    q4d_attn_prep_body<BkT, true>(q_proj, k_proj, v_proj, q_norm, k_norm, q_out, gate_out, nullptr, nullptr,
                                  &slabs, phys_pt, qsa_proj, qsa_q_ln, qsa_k_ln, qsa_q_out, qsa_ring, qsa_bkeys,
                                  kQ4dMrope ? pos3d : nullptr, p, tgid, lane);
}

template [[host_name("tfc_q4d_attn_prep_flat_f32")]]  kernel void tfc_q4d_attn_prep_flat_impl<float>(const device float*, const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*, device half*, device half*, const device float*, const device ushort*, const device ushort*, device float*, device float*, device float*, constant TfcQ4dAttnPrepRt&, const device int*, uint2, uint);
template [[host_name("tfc_q4d_attn_prep_flat_f16")]]  kernel void tfc_q4d_attn_prep_flat_impl<half>(const device float*, const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*, device half*, device half*, const device float*, const device ushort*, const device ushort*, device half*, device float*, device half*, constant TfcQ4dAttnPrepRt&, const device int*, uint2, uint);
template [[host_name("tfc_q4d_attn_prep_paged_f32")]] kernel void tfc_q4d_attn_prep_paged_impl<float>(const device float*, const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*, constant TfcQ4KvSlabTableRW&, const device uint*, const device float*, const device ushort*, const device ushort*, device float*, device float*, device float*, constant TfcQ4dAttnPrepRt&, const device int*, uint2, uint);
template [[host_name("tfc_q4d_attn_prep_paged_f16")]] kernel void tfc_q4d_attn_prep_paged_impl<half>(const device float*, const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*, constant TfcQ4KvSlabTableRW&, const device uint*, const device float*, const device ushort*, const device ushort*, device half*, device float*, device half*, constant TfcQ4dAttnPrepRt&, const device int*, uint2, uint);

kernel void tfc_q4d_kv_copy_page(
    constant TfcQ4KvSlabTableRW& slabs [[buffer(0)]], constant TfcQ4dKvCopyPageParams& p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const uint HKV = kQ4dHkv, kv_bits = kQ4dKvBits;
    const uint RB = (kv_bits == 16u) ? 512u : ((kv_bits == 8u) ? 256u : 128u);
    const uint NU4 = RB >> 4u;
    const uint BKB = kQ4dBkeysF16 ? 256u : 512u;
    const uint BKU4 = BKB >> 4u;
    const uint hkv = tgid.x, tok = tgid.y;
    if (hkv >= HKV || tok >= p.num_tokens || tok >= 32u || p.src_entry == p.dst_entry) return;
    const uint src_sidx = kv_slab_idx(p.src_entry), src_pg = kv_slot_idx(p.src_entry);
    const uint dst_sidx = kv_slab_idx(p.dst_entry), dst_pg = kv_slot_idx(p.dst_entry);
    const ulong src_row = ((ulong)src_pg * HKV + hkv) * 32ul + tok;
    const ulong dst_row = ((ulong)dst_pg * HKV + hkv) * 32ul + tok;
    const device uint4* sk = (const device uint4*)(slabs.k_slab[src_sidx] + src_row * RB);
    const device uint4* sv = (const device uint4*)(slabs.v_slab[src_sidx] + src_row * RB);
    device uint4* dk = (device uint4*)(slabs.k_slab[dst_sidx] + dst_row * RB);
    device uint4* dv = (device uint4*)(slabs.v_slab[dst_sidx] + dst_row * RB);
    for (uint i = tid; i < NU4; i += 32u) { dk[i] = sk[i]; dv[i] = sv[i]; }
    if (kv_bits < 16u && tid < 4u) {
        slabs.ks_slab[dst_sidx][dst_row * 4ul + tid] = slabs.ks_slab[src_sidx][src_row * 4ul + tid];
        slabs.vs_slab[dst_sidx][dst_row * 4ul + tid] = slabs.vs_slab[src_sidx][src_row * 4ul + tid];
    }
    if (hkv == 0u && p.copy_bkeys != 0u && tok < (p.num_tokens >> 2u)) {
        const device uint4* sbk = (const device uint4*)(slabs.bk_slab[src_sidx] + ((ulong)src_pg * 8ul + tok) * BKB);
        device uint4* dbk = (device uint4*)(slabs.bk_slab[dst_sidx] + ((ulong)dst_pg * 8ul + tok) * BKB);
        for (uint i = tid; i < BKU4; i += 32u) dbk[i] = sbk[i];
    }
}

kernel void tfc_q4d_kv_paged_transfer(
    constant TfcQ4KvSlabTableRW& slabs [[buffer(0)]], const device uint* phys_pt [[buffer(1)]],
    device uchar* flat_k [[buffer(2)]], device uchar* flat_v [[buffer(3)]],
    device half2* flat_ksb [[buffer(4)]], device half2* flat_vsb [[buffer(5)]],
    device uchar* flat_bk [[buffer(6)]], constant TfcQ4dKvPagedTransferParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const uint HKV = kQ4dHkv, kv_bits = kQ4dKvBits;
    const uint RB = (kv_bits == 16u) ? 512u : ((kv_bits == 8u) ? 256u : 128u);
    const uint NU4 = RB >> 4u;
    const uint BKB = kQ4dBkeysF16 ? 256u : 512u;
    const uint BKU4 = BKB >> 4u;
    const uint hkv = tgid.x, t = tgid.y;
    if (hkv >= HKV || t >= p.num_tokens) return;
    const uint log_tok = p.start_tok + t;
    const uint entry = phys_pt[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx = kv_slab_idx(entry), pg_s = kv_slot_idx(entry), tok_pg = log_tok & MOMETAL_KV_PAGE_MASK;
    const ulong p_row = ((ulong)pg_s * HKV + hkv) * 32ul + tok_pg;
    const ulong f_row = (ulong)t * HKV + hkv;
    device uint4* pk = (device uint4*)(slabs.k_slab[sidx] + p_row * RB);
    device uint4* pv = (device uint4*)(slabs.v_slab[sidx] + p_row * RB);
    device uint4* fk = (device uint4*)(flat_k + f_row * RB);
    device uint4* fv = (device uint4*)(flat_v + f_row * RB);
    if (p.dir == 0u) {
        for (uint i = tid; i < NU4; i += 32u) { fk[i] = pk[i]; fv[i] = pv[i]; }
        if (kv_bits < 16u && tid < 4u) {
            flat_ksb[f_row * 4ul + tid] = slabs.ks_slab[sidx][p_row * 4ul + tid];
            flat_vsb[f_row * 4ul + tid] = slabs.vs_slab[sidx][p_row * 4ul + tid];
        }
        if (hkv == 0u && p.has_bkeys != 0u && (t & 3u) == 3u) {
            const uint blk = t >> 2u, bk_in_pg = (log_tok & MOMETAL_KV_PAGE_MASK) >> 2u;
            const device uint4* sbk = (const device uint4*)(slabs.bk_slab[sidx] + ((ulong)pg_s * 8ul + bk_in_pg) * BKB);
            device uint4* dbk = (device uint4*)(flat_bk + (ulong)blk * BKB);
            for (uint i = tid; i < BKU4; i += 32u) dbk[i] = sbk[i];
        }
    } else {
        for (uint i = tid; i < NU4; i += 32u) { pk[i] = fk[i]; pv[i] = fv[i]; }
        if (kv_bits < 16u && tid < 4u) {
            slabs.ks_slab[sidx][p_row * 4ul + tid] = flat_ksb[f_row * 4ul + tid];
            slabs.vs_slab[sidx][p_row * 4ul + tid] = flat_vsb[f_row * 4ul + tid];
        }
        if (hkv == 0u && p.has_bkeys != 0u && (t & 3u) == 3u) {
            const uint blk = t >> 2u, bk_in_pg = (log_tok & MOMETAL_KV_PAGE_MASK) >> 2u;
            const device uint4* sbk = (const device uint4*)(flat_bk + (ulong)blk * BKB);
            device uint4* dbk = (device uint4*)(slabs.bk_slab[sidx] + ((ulong)pg_s * 8ul + bk_in_pg) * BKB);
            for (uint i = tid; i < BKU4; i += 32u) dbk[i] = sbk[i];
        }
    }
}

// ============================================================================
// 5. Fused GDN Decode Core (CHUNK=1 <2.1 KiB SRAM for M=1, CHUNK=8 for M=2..8, plus 512-thread fallbacks)
// ============================================================================

template <uint CHUNK>
kernel void tfc_q4d_gdn_core_impl(
    const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]],
    const device float* a_in [[buffer(4)]], const device float* b_in [[buffer(5)]],
    const device ushort* A_log [[buffer(6)]], const device ushort* dt_bias [[buffer(7)]],
    const device float* state [[buffer(8)]], const device float* z_in [[buffer(9)]], const device ushort* weight [[buffer(10)]],
    device half* out [[buffer(11)]], constant TfcQ4dGdnCoreRt& p [[buffer(12)]], device float* state_out [[buffer(13)]],
    const device float* qkv_prev [[buffer(14)]], const device float* tape_prev [[buffer(15)]], device float* tape_out [[buffer(16)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint DK = 128u, DV = 128u, NV = 4u;
    const uint HK = kQ4dGdnHk, HV = kQ4dGdnHv, KEY = HK * DK, C = 2u * KEY + HV * DV, GQ = HV / HK;
    const uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    const bool write_tape = (p.flags & 1u) != 0u;
    const bool write_final = (p.flags & 2u) != 0u;
    threadgroup float s_q[CHUNK][DK], s_k[CHUNK][DK], s_v[CHUNK][DV], s_y[CHUNK][DV];
    threadgroup float s_sq[CHUNK][8];
    threadgroup float s_gb[CHUNK][2];
    const uint hk = hv / GQ;

    // Issue this simdgroup's 4 rows of s.ssm DRAM reads FIRST so the state load overlaps Phase 1 conv/norm.
    const uint base_k = lane * 4u, dv0 = sg * 4u;
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
    float4 s0 = *((const device float4*)(state + st_base));
    float4 s1 = *((const device float4*)(state + st_base + DK));
    float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
    float4 s3 = *((const device float4*)(state + st_base + 3u * DK));

    const uint part = tid >> 7u, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;

    if (p.flush_keep > 0u) {
        if (tid < 3u * 128u) {
            const int fk = int(p.flush_keep);
            const int i0 = fk - 3, i1 = fk - 2, i2 = fk - 1;
            t0 = (i0 < 0) ? conv_state_in[(uint)(i0 + 3) * C + c] : qkv_prev[(ulong)i0 * C + c];
            t1 = (i1 < 0) ? conv_state_in[(uint)(i1 + 3) * C + c] : qkv_prev[(ulong)i1 * C + c];
            t2 = (i2 < 0) ? conv_state_in[(uint)(i2 + 3) * C + c] : qkv_prev[(ulong)i2 * C + c];
            if (!write_final && (part == 2u || hv % GQ == 0u)) {
                conv_state_out[c] = t0; conv_state_out[C + c] = t1; conv_state_out[2u * C + c] = t2;
            }
        }
        if (p.M == 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            if (!write_final) {
                *((device float4*)(state_out + st_base))           = s0;
                *((device float4*)(state_out + st_base + DK))      = s1;
                *((device float4*)(state_out + st_base + 2u * DK)) = s2;
                *((device float4*)(state_out + st_base + 3u * DK)) = s3;
            }
            return;
        }
        if (tid < 3u * 128u) {
            const ushort4 cw = ushort4(*(const device packed_ushort4*)(conv_w + c * 4u));
            w0 = tfc_bf16f(cw.x); w1 = tfc_bf16f(cw.y); w2 = tfc_bf16f(cw.z); w3 = tfc_bf16f(cw.w);
        }
    } else {
        if (p.M == 0u) return;
        if (tid < 3u * 128u) {
            const ushort4 cw = ushort4(*(const device packed_ushort4*)(conv_w + c * 4u));
            w0 = tfc_bf16f(cw.x); w1 = tfc_bf16f(cw.y); w2 = tfc_bf16f(cw.z); w3 = tfc_bf16f(cw.w);
            t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
        }
    }

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 3u * 128u) { neg_ea = -exp(tfc_bf16f(A_log[hv])); dtb = tfc_bf16f(dt_bias[hv]); }
    const float inv_scale = rsqrt(float(p.Dk));
    const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);

    for (uint t0_blk = 0u; t0_blk < p.M; t0_blk += CHUNK) {
        const uint mb = min(CHUNK, p.M - t0_blk);
        if (tid < 3u * 128u) {
            for (uint lt = 0u; lt < mb; ++lt) {
                const uint t = t0_blk + lt;
                const float x = qkv_in[(ulong)t * C + c];
                const float sv = tfc_silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
                t0 = t1; t1 = t2; t2 = x;
                if (part == 0u) {
                    s_q[lt][i] = sv;
                    const float sq = simd_sum(sv * sv);
                    if (lane == 0u) s_sq[lt][sg] = sq;
                } else if (part == 1u) {
                    s_k[lt][i] = sv;
                    const float sq = simd_sum(sv * sv);
                    if (lane == 0u) s_sq[lt][sg] = sq;
                } else {
                    s_v[lt][i] = sv;
                    if (write_tape) tape_out[(ulong)t * TAPE_ROW + KEY + hv * DV + i] = sv;
                }
            }
        } else if (tid == 3u * 128u) {
            for (uint lt = 0u; lt < mb; ++lt) {
                const uint t = t0_blk + lt;
                const float gv = exp(neg_ea * tfc_softplus(a_in[t * HV + hv] + dtb));
                const float bv = tfc_sigmoid(b_in[t * HV + hv]);
                s_gb[lt][0] = gv; s_gb[lt][1] = bv;
                if (write_tape) {
                    tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + hv] = gv;
                    tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + HV + hv] = bv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 2u * 128u) {
            const uint b = part * 4u;
            for (uint lt = 0u; lt < mb; ++lt) {
                const float tot = (s_sq[lt][b] + s_sq[lt][b + 1u]) + (s_sq[lt][b + 2u] + s_sq[lt][b + 3u]);
                const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
                if (part == 0u) {
                    s_q[lt][i] = s_q[lt][i] * mul;
                } else {
                    const float qkv_n = s_k[lt][i] * mul;
                    s_k[lt][i] = qkv_n;
                    if (write_tape && (hv % GQ == 0u)) tape_out[(ulong)(t0_blk + lt) * TAPE_ROW + hk * DK + i] = qkv_n;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0_blk == 0u && p.flush_keep > 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            if (!write_final) {
                *((device float4*)(state_out + st_base))           = s0;
                *((device float4*)(state_out + st_base + DK))      = s1;
                *((device float4*)(state_out + st_base + 2u * DK)) = s2;
                *((device float4*)(state_out + st_base + 3u * DK)) = s3;
            }
        }
        for (uint lt = 0u; lt < mb; ++lt) {
            const float g = s_gb[lt][0], beta = s_gb[lt][1];
            const float4 kv = *((const threadgroup float4*)(s_k[lt] + base_k));
            const float4 qv = *((const threadgroup float4*)(s_q[lt] + base_k));
            const float4 vv = *((const threadgroup float4*)(s_v[lt] + dv0));
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            if (p.eps_norm >= 0.0f) {
                const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
                if (lane == 0u) { s_y[lt][dv0] = o0; s_y[lt][dv0 + 1u] = o1; s_y[lt][dv0 + 2u] = o2; s_y[lt][dv0 + 3u] = o3; }
            }
        }
        if (p.eps_norm >= 0.0f) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < mb) {
                const uint t = t0_blk + sg;
                const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
                float yv[NV];
                float sq = 0.0f;
                Q4D_UNROLL for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[sg][j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
                const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
                Q4D_UNROLL for (uint j = 0u; j < NV; ++j) {
                    const uint idx = j * 32u + lane;
                    const float gv = kQ4dGateSigmoid ? tfc_sigmoid(z_in[off + idx]) : tfc_silu(z_in[off + idx]);
                    out[off + idx] = tfc_clamp_h(yv[j] * inv_rms * tfc_bf16f(weight[idx]) * gv);
                }
            }
        }
        if (t0_blk + mb < p.M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (write_final) {
        *((device float4*)(state_out + st_base))           = s0;
        *((device float4*)(state_out + st_base + DK))      = s1;
        *((device float4*)(state_out + st_base + 2u * DK)) = s2;
        *((device float4*)(state_out + st_base + 3u * DK)) = s3;
        if (tid < 3u * 128u && (part == 2u || hv % GQ == 0u)) {
            conv_state_out[c] = t0; conv_state_out[C + c] = t1; conv_state_out[2u * C + c] = t2;
        }
    }
}

template [[host_name("tfc_q4d_gdn_core_m1")]] kernel void tfc_q4d_gdn_core_impl<1u>(const device float*, const device ushort*, const device float*, device float*, const device float*, const device float*, const device ushort*, const device ushort*, const device float*, const device float*, const device ushort*, device half*, constant TfcQ4dGdnCoreRt&, device float*, const device float*, const device float*, device float*, uint, uint, uint, uint);
template [[host_name("tfc_q4d_gdn_core_m8")]] kernel void tfc_q4d_gdn_core_impl<8u>(const device float*, const device ushort*, const device float*, device float*, const device float*, const device float*, const device ushort*, const device ushort*, const device float*, const device float*, const device ushort*, device half*, constant TfcQ4dGdnCoreRt&, device float*, const device float*, const device float*, device float*, uint, uint, uint, uint);

kernel void tfc_q4d_gdn_core_512(
    const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]],
    const device float* a_in [[buffer(4)]], const device float* b_in [[buffer(5)]],
    const device ushort* A_log [[buffer(6)]], const device ushort* dt_bias [[buffer(7)]],
    const device float* state [[buffer(8)]], const device float* z_in [[buffer(9)]], const device ushort* weight [[buffer(10)]],
    device half* out [[buffer(11)]], constant TfcQ4dGdnCoreRt& p [[buffer(12)]], device float* state_out [[buffer(13)]],
    const device float* qkv_prev [[buffer(14)]], const device float* tape_prev [[buffer(15)]], device float* tape_out [[buffer(16)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint DK = 128u, DV = 128u, NV = 4u, MAX_M = 8u;
    const uint HK = kQ4dGdnHk, HV = kQ4dGdnHv, KEY = HK * DK, C = 2u * KEY + HV * DV, GQ = HV / HK;
    const uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    if (p.M > MAX_M) return;
    const bool write_tape = (p.flags & 1u) != 0u;
    const bool write_final = (p.flags & 2u) != 0u;
    threadgroup float s_q[MAX_M][DK], s_k[MAX_M][DK], s_v[MAX_M][DV], s_y[MAX_M][DV];
    threadgroup float s_sq[8];
    threadgroup float s_gb[MAX_M][2];
    const uint hk = hv / GQ;
    const uint part = tid >> 7u, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);

    {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        if (p.flush_keep > 0u) {
            if (tid < 3u * 128u) {
                const int fk = int(p.flush_keep);
                const int i0 = fk - 3, i1 = fk - 2, i2 = fk - 1;
                t0 = (i0 < 0) ? conv_state_in[(uint)(i0 + 3) * C + c] : qkv_prev[(ulong)i0 * C + c];
                t1 = (i1 < 0) ? conv_state_in[(uint)(i1 + 3) * C + c] : qkv_prev[(ulong)i1 * C + c];
                t2 = (i2 < 0) ? conv_state_in[(uint)(i2 + 3) * C + c] : qkv_prev[(ulong)i2 * C + c];
                if (!write_final && (part == 2u || hv % GQ == 0u)) {
                    conv_state_out[c] = t0; conv_state_out[C + c] = t1; conv_state_out[2u * C + c] = t2;
                }
                if (p.M > 0u) {
                    w0 = tfc_bf16f(conv_w[c * 4u + 0u]); w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
                    w2 = tfc_bf16f(conv_w[c * 4u + 2u]); w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
                }
            }
        } else {
            if (p.M == 0u) return;
            if (tid < 3u * 128u) {
                w0 = tfc_bf16f(conv_w[c * 4u + 0u]); w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
                w2 = tfc_bf16f(conv_w[c * 4u + 2u]); w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
                t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
            }
        }
        if (p.M > 0u) {
            float neg_ea = 0.0f, dtb = 0.0f;
            if (tid == 3u * 128u) { neg_ea = -exp(tfc_bf16f(A_log[hv])); dtb = tfc_bf16f(dt_bias[hv]); }
            for (uint t = 0u; t < p.M; ++t) {
                float sv = 0.0f;
                if (tid < 3u * 128u) {
                    const float x = qkv_in[(ulong)t * C + c];
                    sv = tfc_silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
                    t0 = t1; t1 = t2; t2 = x;
                    if (part < 2u) {
                        const float sq = simd_sum(sv * sv);
                        if (lane == 0u) s_sq[sg] = sq;
                    } else {
                        s_v[t][i] = sv;
                        if (write_tape) tape_out[(ulong)t * TAPE_ROW + KEY + hv * DV + i] = sv;
                    }
                } else if (tid == 3u * 128u) {
                    const float gv = exp(neg_ea * tfc_softplus(a_in[t * HV + hv] + dtb));
                    const float bv = tfc_sigmoid(b_in[t * HV + hv]);
                    s_gb[t][0] = gv; s_gb[t][1] = bv;
                    if (write_tape) {
                        tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + hv] = gv;
                        tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + HV + hv] = bv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 2u * 128u) {
                    const uint b = part * 4u;
                    const float inv_scale = rsqrt(float(p.Dk));
                    const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);
                    const float tot = (s_sq[b] + s_sq[b + 1u]) + (s_sq[b + 2u] + s_sq[b + 3u]);
                    const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
                    const float qkv_n = sv * mul;
                    if (part == 0u) {
                        s_q[t][i] = qkv_n;
                    } else {
                        s_k[t][i] = qkv_n;
                        if (write_tape && (hv % GQ == 0u)) tape_out[(ulong)t * TAPE_ROW + hk * DK + i] = qkv_n;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (write_final && tid < 3u * 128u && (part == 2u || hv % GQ == 0u)) {
                conv_state_out[c] = t0; conv_state_out[C + c] = t1; conv_state_out[2u * C + c] = t2;
            }
        }
    }

    const uint base_k = lane * 4u;
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint dv0 = (pass * 16u + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(state + st_base));
        float4 s1 = *((const device float4*)(state + st_base + DK));
        float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(state + st_base + 3u * DK));
        if (p.flush_keep > 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            if (!write_final) {
                *((device float4*)(state_out + st_base))           = s0;
                *((device float4*)(state_out + st_base + DK))      = s1;
                *((device float4*)(state_out + st_base + 2u * DK)) = s2;
                *((device float4*)(state_out + st_base + 3u * DK)) = s3;
            }
        }
        for (uint t = 0u; t < p.M; ++t) {
            const float g = s_gb[t][0], beta = s_gb[t][1];
            const float4 kv = float4(s_k[t][base_k], s_k[t][base_k + 1u], s_k[t][base_k + 2u], s_k[t][base_k + 3u]);
            const float4 qv = float4(s_q[t][base_k], s_q[t][base_k + 1u], s_q[t][base_k + 2u], s_q[t][base_k + 3u]);
            const float4 vv = float4(s_v[t][dv0], s_v[t][dv0 + 1u], s_v[t][dv0 + 2u], s_v[t][dv0 + 3u]);
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            if (p.eps_norm >= 0.0f) {
                const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
                if (lane == 0u) { s_y[t][dv0] = o0; s_y[t][dv0 + 1u] = o1; s_y[t][dv0 + 2u] = o2; s_y[t][dv0 + 3u] = o3; }
            }
        }
        if (write_final && p.M > 0u) {
            *((device float4*)(state_out + st_base))           = s0;
            *((device float4*)(state_out + st_base + DK))      = s1;
            *((device float4*)(state_out + st_base + 2u * DK)) = s2;
            *((device float4*)(state_out + st_base + 3u * DK)) = s3;
        }
    }

    if (p.M > 0u && p.eps_norm >= 0.0f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < p.M) {
            const uint t = sg;
            const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
            float yv[NV];
            float sq = 0.0f;
            Q4D_UNROLL for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[t][j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
            const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
            Q4D_UNROLL for (uint j = 0u; j < NV; ++j) {
                const uint idx = j * 32u + lane;
                const float gv = kQ4dGateSigmoid ? tfc_sigmoid(z_in[off + idx]) : tfc_silu(z_in[off + idx]);
                out[off + idx] = tfc_clamp_h(yv[j] * inv_rms * tfc_bf16f(weight[idx]) * gv);
            }
        }
    }
}

kernel void tfc_q4d_gdn_core_512_p1(
    const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]],
    const device float* a_in [[buffer(4)]], const device float* b_in [[buffer(5)]],
    const device ushort* A_log [[buffer(6)]], const device ushort* dt_bias [[buffer(7)]],
    constant TfcQ4dGdnCoreRt& p [[buffer(8)]], const device float* qkv_prev [[buffer(9)]],
    device float* tape_out [[buffer(10)]], device float* q_out [[buffer(11)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint DK = 128u, DV = 128u;
    const uint HK = kQ4dGdnHk, HV = kQ4dGdnHv, KEY = HK * DK, C = 2u * KEY + HV * DV, GQ = HV / HK;
    const uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    threadgroup float s_sq[8];
    const uint hk = hv / GQ;
    const uint part = tid >> 7u, i = tid & 127u;
    const uint c = (part == 0u) ? hk * DK + i : ((part == 1u) ? KEY + hk * DK + i : 2u * KEY + hv * DV + i);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
    if (p.flush_keep > 0u) {
        if (tid < 3u * 128u) {
            const int fk = int(p.flush_keep);
            const int i0 = fk - 3, i1 = fk - 2, i2 = fk - 1;
            t0 = (i0 < 0) ? conv_state_in[(uint)(i0 + 3) * C + c] : qkv_prev[(ulong)i0 * C + c];
            t1 = (i1 < 0) ? conv_state_in[(uint)(i1 + 3) * C + c] : qkv_prev[(ulong)i1 * C + c];
            t2 = (i2 < 0) ? conv_state_in[(uint)(i2 + 3) * C + c] : qkv_prev[(ulong)i2 * C + c];
            if (part == 2u || hv % GQ == 0u) {
                conv_state_out[c] = t0; conv_state_out[C + c] = t1; conv_state_out[2u * C + c] = t2;
            }
            if (p.M > 0u) {
                w0 = tfc_bf16f(conv_w[c * 4u + 0u]); w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
                w2 = tfc_bf16f(conv_w[c * 4u + 2u]); w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
            }
        }
    } else {
        if (p.M == 0u) return;
        if (tid < 3u * 128u) {
            w0 = tfc_bf16f(conv_w[c * 4u + 0u]); w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
            w2 = tfc_bf16f(conv_w[c * 4u + 2u]); w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
            t0 = conv_state_in[c]; t1 = conv_state_in[C + c]; t2 = conv_state_in[2u * C + c];
        }
    }
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 3u * 128u) { neg_ea = -exp(tfc_bf16f(A_log[hv])); dtb = tfc_bf16f(dt_bias[hv]); }
    for (uint t = 0u; t < p.M; ++t) {
        float sv = 0.0f;
        if (tid < 3u * 128u) {
            const float x = qkv_in[(ulong)t * C + c];
            sv = tfc_silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
            t0 = t1; t1 = t2; t2 = x;
            if (part < 2u) {
                const float sq = simd_sum(sv * sv);
                if (lane == 0u) s_sq[sg] = sq;
            } else {
                tape_out[(ulong)t * TAPE_ROW + KEY + hv * DV + i] = sv;
            }
        } else if (tid == 3u * 128u) {
            const float gv = exp(neg_ea * tfc_softplus(a_in[t * HV + hv] + dtb));
            const float bv = tfc_sigmoid(b_in[t * HV + hv]);
            tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + hv] = gv;
            tape_out[(ulong)t * TAPE_ROW + KEY + HV * DV + HV + hv] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u * 128u && (hv % GQ == 0u)) {
            const uint b = part * 4u;
            const float inv_scale = rsqrt(float(p.Dk));
            const float qk_scale = (part == 1u) ? inv_scale : (inv_scale * inv_scale);
            const float tot = (s_sq[b] + s_sq[b + 1u]) + (s_sq[b + 2u] + s_sq[b + 3u]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
            const float qkv_n = sv * mul;
            if (part == 0u) q_out[(ulong)t * KEY + hk * DK + i] = qkv_n;
            else            tape_out[(ulong)t * TAPE_ROW + hk * DK + i] = qkv_n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tfc_q4d_gdn_core_512_p2(
    const device float* state [[buffer(0)]], const device float* z_in [[buffer(1)]],
    const device ushort* weight [[buffer(2)]], device half* out [[buffer(3)]], constant TfcQ4dGdnCoreRt& p [[buffer(4)]],
    device float* state_out [[buffer(5)]], const device float* tape_prev [[buffer(6)]],
    const device float* tape_cur [[buffer(7)]], const device float* q_in [[buffer(8)]],
    uint hv [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint DK = 128u, DV = 128u, NV = 4u, MAX_M = 32u;
    const uint HK = kQ4dGdnHk, HV = kQ4dGdnHv, KEY = HK * DK, GQ = HV / HK;
    const uint TAPE_ROW = KEY + HV * DV + 2u * HV;
    if (p.M > MAX_M) return;
    threadgroup float s_y[MAX_M][DV];
    const uint hk = hv / GQ;
    const uint base_k = lane * 4u;
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint dv0 = (pass * 16u + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(state + st_base));
        float4 s1 = *((const device float4*)(state + st_base + DK));
        float4 s2 = *((const device float4*)(state + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(state + st_base + 3u * DK));
        if (p.flush_keep > 0u) {
            for (uint fr = 0u; fr < p.flush_keep; ++fr) {
                const ulong tb = (ulong)fr * TAPE_ROW;
                const float4 kv = *((const device float4*)(tape_prev + tb + hk * DK + base_k));
                const float4 vv = *((const device float4*)(tape_prev + tb + KEY + hv * DV + dv0));
                const float g = tape_prev[tb + KEY + HV * DV + hv];
                const float beta = tape_prev[tb + KEY + HV * DV + HV + hv];
                s0 *= g; s1 *= g; s2 *= g; s3 *= g;
                const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
                const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
                s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            }
            *((device float4*)(state_out + st_base))           = s0;
            *((device float4*)(state_out + st_base + DK))      = s1;
            *((device float4*)(state_out + st_base + 2u * DK)) = s2;
            *((device float4*)(state_out + st_base + 3u * DK)) = s3;
        }
        for (uint t = 0u; t < p.M; ++t) {
            const ulong tb = (ulong)t * TAPE_ROW;
            const float4 kv = *((const device float4*)(tape_cur + tb + hk * DK + base_k));
            const float4 qv = *((const device float4*)(q_in + (ulong)t * KEY + hk * DK + base_k));
            const float4 vv = *((const device float4*)(tape_cur + tb + KEY + hv * DV + dv0));
            const float g = tape_cur[tb + KEY + HV * DV + hv];
            const float beta = tape_cur[tb + KEY + HV * DV + HV + hv];
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta, del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
            s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1); s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
            if (p.eps_norm >= 0.0f) {
                const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
                if (lane == 0u) { s_y[t][dv0] = o0; s_y[t][dv0 + 1u] = o1; s_y[t][dv0 + 2u] = o2; s_y[t][dv0 + 3u] = o3; }
            }
        }
    }
    if (p.M > 0u && p.eps_norm >= 0.0f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = sg; t < p.M; t += 16u) {
            const ulong off = (ulong)t * HV * DV + (ulong)hv * DV;
            float yv[NV];
            float sq = 0.0f;
            Q4D_UNROLL for (uint j = 0u; j < NV; ++j) { yv[j] = s_y[t][j * 32u + lane]; sq = fma(yv[j], yv[j], sq); }
            const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
            Q4D_UNROLL for (uint j = 0u; j < NV; ++j) {
                const uint idx = j * 32u + lane;
                const float gv = kQ4dGateSigmoid ? tfc_sigmoid(z_in[off + idx]) : tfc_silu(z_in[off + idx]);
                out[off + idx] = tfc_clamp_h(yv[j] * inv_rms * tfc_bf16f(weight[idx]) * gv);
            }
        }
    }
}
