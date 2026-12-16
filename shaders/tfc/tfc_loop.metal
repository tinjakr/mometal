// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 recurrent-depth loop adapters.
// Precompiled as both tfc_loop_m30.metallib (Metal 3.0 half MMA) and tfc_loop_m31.metallib (Metal 3.1 Apple9+ bfloat MMA).
// Retires runtime string generation in src/kgen/kgen_loop.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"

using namespace metal;

constant uint FC_LOOP_DIM_D [[function_constant(FC_DIM_D)]];
constant uint FC_LOOP_HC    [[function_constant(FC_HC_BRANCHES)]];

struct TfcLoopPrepParams { uint M; float eps; uint mode; uint pad; };
struct TfcLoopGemmParams { uint M; uint K; uint N; uint split_k; uint out_bf16; uint pad; };
struct TfcLoopProjARedParams { uint M; uint R; uint split_k; uint pad; };
struct TfcLoopEntryMixRedParams { uint M; uint R; uint sk_ns; uint sk_na; uint n_mix; uint z_mix_stride; uint m0_dst; uint pad; };
struct TfcLoopApplyParams { uint M; float eps; uint delta_rms_match; uint pad; };
struct TfcLoopCdParams { uint M; float omega; float eps; uint flags; };

inline float tfc_loop_bf16f(ushort b) { return as_type<float>(uint(b) << 16u); }
inline ushort tfc_loop_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return ushort((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

#if __METAL_VERSION__ >= 310
typedef bfloat loop_m_t;
typedef simdgroup_bfloat8x8 loop_sg8x8_t;
inline loop_m_t loop_u16_to_m(ushort b) { return as_type<bfloat>(b); }
#else
typedef half loop_m_t;
typedef simdgroup_half8x8 loop_sg8x8_t;
inline loop_m_t loop_u16_to_m(ushort b) { return half(clamp(tfc_loop_bf16f(b), -65504.0f, 65504.0f)); }
#endif

// ============================================================================
// 1. Entry Prep & Mixer Prep (Tier-1 E4 template + Tier-2 FC_DIM_D, FC_HC_BRANCHES)
// ============================================================================
template <uint E4>
kernel void tfc_loop_entry_prep_impl(
    const device float* anchor [[buffer(0)]],
    const device float* s_prev [[buffer(1)]],
    const device float* w_ns   [[buffer(2)]],
    const device float* w_na   [[buffer(3)]],
    device ushort* ns_bf16     [[buffer(4)]],
    device ushort* na_bf16     [[buffer(5)]],
    device float4* stats       [[buffer(6)]],
    constant TfcLoopPrepParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_LOOP_DIM_D, D4 = D >> 2u, HC = FC_LOOP_HC;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base4 = (ulong(m) * HC + st) * D4;
    const ulong wbase4 = ulong(st) * D4;
    const device float4* a4 = (const device float4*)anchor + base4;
    const device float4* s4 = (const device float4*)s_prev + base4;
    float4 af[E4], sf[E4];
    float sa2 = 0.0f, ss2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 a = a4[col4], sv = s4[col4];
            af[j] = a; sf[j] = sv;
            sa2 = fma(a.x, a.x, fma(a.y, a.y, fma(a.z, a.z, fma(a.w, a.w, sa2))));
            ss2 = fma(sv.x, sv.x, fma(sv.y, sv.y, fma(sv.z, sv.z, fma(sv.w, sv.w, ss2))));
        } else {
            af[j] = float4(0.0f); sf[j] = float4(0.0f);
        }
    }
    threadgroup float sm_a[8], sm_s[8];
    const float w_a = simd_sum(sa2), w_s = simd_sum(ss2);
    if (lane == 0u) { sm_a[sg] = w_a; sm_s[sg] = w_s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_a = (sm_a[0] + sm_a[1]) + (sm_a[2] + sm_a[3]) + (sm_a[4] + sm_a[5]) + (sm_a[6] + sm_a[7]);
    const float tot_s = (sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3]) + (sm_s[4] + sm_s[5]) + (sm_s[6] + sm_s[7]);
    const float rms_a = sqrt(tot_a * (1.0f / float(D)) + p.eps);
    const float rms_s = sqrt(tot_s * (1.0f / float(D)) + p.eps);
    const float inv_a = 1.0f / rms_a, inv_s = 1.0f / rms_s;
    const device float4* wns4 = (const device float4*)w_ns + wbase4;
    const device float4* wna4 = (const device float4*)w_na + wbase4;
    device ushort4* out_ns4 = (device ushort4*)ns_bf16 + base4;
    device ushort4* out_na4 = (device ushort4*)na_bf16 + base4;
    float sns2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 ns = sf[j] * inv_s * (float4(1.0f) + wns4[col4]);
            const float4 na = af[j] * inv_a * (float4(1.0f) + wna4[col4]);
            sns2 = fma(ns.x, ns.x, fma(ns.y, ns.y, fma(ns.z, ns.z, fma(ns.w, ns.w, sns2))));
            out_ns4[col4] = ushort4(tfc_loop_f32_to_bf16(ns.x), tfc_loop_f32_to_bf16(ns.y),
                                    tfc_loop_f32_to_bf16(ns.z), tfc_loop_f32_to_bf16(ns.w));
            out_na4[col4] = ushort4(tfc_loop_f32_to_bf16(na.x), tfc_loop_f32_to_bf16(na.y),
                                    tfc_loop_f32_to_bf16(na.z), tfc_loop_f32_to_bf16(na.w));
        }
    }
    const float w_ns2 = simd_sum(sns2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sm_s[sg] = w_ns2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot_ns = (sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3]) + (sm_s[4] + sm_s[5]) + (sm_s[6] + sm_s[7]);
        const float rms_ns = sqrt(tot_ns * (1.0f / float(D)) + p.eps);
        const float s_hat_scale = (p.mode != 0u) ? rms_a : (rms_a / rms_ns);
        stats[ulong(m) * HC + st] = float4(rms_s, rms_a, s_hat_scale, 0.0f);
    }
}

template <uint E4>
kernel void tfc_loop_mixer_prep_impl(
    const device float* m_src  [[buffer(0)]],
    const device float* w_norm [[buffer(1)]],
    device ushort* u_bf16      [[buffer(2)]],
    constant TfcLoopPrepParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_LOOP_DIM_D, D4 = D >> 2u, HC = FC_LOOP_HC;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base4 = (ulong(m) * HC + st) * D4;
    const ulong wbase4 = ulong(st) * D4;
    const device float4* m4 = (const device float4*)m_src + base4;
    float4 mf[E4];
    float sm2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 v = m4[col4];
            mf[j] = v;
            sm2 = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sm2))));
        } else {
            mf[j] = float4(0.0f);
        }
    }
    threadgroup float sm[8];
    const float wm = simd_sum(sm2);
    if (lane == 0u) sm[sg] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    const float inv_rms = rsqrt(tot * (1.0f / float(D)) + p.eps);
    const device float4* wn4 = (const device float4*)w_norm + wbase4;
    device ushort4* out4 = (device ushort4*)u_bf16 + base4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 u = mf[j] * inv_rms * (float4(1.0f) + wn4[col4]);
            out4[col4] = ushort4(tfc_loop_f32_to_bf16(u.x), tfc_loop_f32_to_bf16(u.y),
                                 tfc_loop_f32_to_bf16(u.z), tfc_loop_f32_to_bf16(u.w));
        }
    }
}

// ============================================================================
// 2. BF16/FP16 MMA GEMMs & Split-K Reducers (shape-independent)
// ============================================================================
kernel void tfc_loop_gemm_m8(
    const device ushort* X [[buffer(0)]],
    const device ushort* W [[buffer(1)]],
    device uchar* Y_raw    [[buffer(2)]],
    device float* part     [[buffer(3)]],
    constant TfcLoopGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint sk = tgid.z;
    if (n0 >= p.N || sk >= p.split_k || p.M == 0u) return;

    const uint k_per = (((p.K + p.split_k - 1u) / p.split_k) + 31u) & ~31u;
    const uint k0 = sk * k_per;
    const uint k1 = min(p.K, k0 + k_per);

    threadgroup loop_m_t sA[8][36];
    threadgroup loop_m_t sB[32][36];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_row = tid >> 4u;
    const uint a_col = (tid & 15u) * 2u;
    const uint b_row = tid >> 2u;
    const uint b_col = (tid & 3u) * 8u;
    const uint sg_n = sg * 8u;

    for (uint k = k0; k < k1; k += 32u) {
        if (a_row < p.M && k + a_col + 1u < k1) {
            const packed_ushort2 v = *(const device packed_ushort2*)(X + ulong(a_row) * p.K + k + a_col);
            sA[a_row][a_col + 0u] = loop_u16_to_m(v.x);
            sA[a_row][a_col + 1u] = loop_u16_to_m(v.y);
        } else {
            sA[a_row][a_col + 0u] = (a_row < p.M && k + a_col + 0u < k1) ? loop_u16_to_m(X[ulong(a_row) * p.K + k + a_col + 0u]) : loop_m_t(0.0f);
            sA[a_row][a_col + 1u] = (a_row < p.M && k + a_col + 1u < k1) ? loop_u16_to_m(X[ulong(a_row) * p.K + k + a_col + 1u]) : loop_m_t(0.0f);
        }

        const uint gk = k + b_row, gn = n0 + b_col;
        if (gk < k1 && gn + 7u < p.N) {
            const device ushort* wp = W + ulong(gk) * p.N + gn;
            const packed_ushort4 v0 = *(const device packed_ushort4*)(wp);
            const packed_ushort4 v1 = *(const device packed_ushort4*)(wp + 4u);
            sB[b_row][b_col + 0u] = loop_u16_to_m(v0.x); sB[b_row][b_col + 1u] = loop_u16_to_m(v0.y);
            sB[b_row][b_col + 2u] = loop_u16_to_m(v0.z); sB[b_row][b_col + 3u] = loop_u16_to_m(v0.w);
            sB[b_row][b_col + 4u] = loop_u16_to_m(v1.x); sB[b_row][b_col + 5u] = loop_u16_to_m(v1.y);
            sB[b_row][b_col + 6u] = loop_u16_to_m(v1.z); sB[b_row][b_col + 7u] = loop_u16_to_m(v1.w);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j)
                sB[b_row][b_col + j] = (gk < k1 && gn + j < p.N) ? loop_u16_to_m(W[ulong(gk) * p.N + gn + j]) : loop_m_t(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            loop_sg8x8_t a, b;
            simdgroup_load(a, &sA[0][kk], 36);
            simdgroup_load(b, &sB[kk][sg_n], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint gn0 = n0 + sg_n + fn;
    if (fm >= p.M || gn0 >= p.N) return;

    const float v0 = acc.thread_elements()[0];
    const float v1 = acc.thread_elements()[1];
    if (p.split_k > 1u) {
        const ulong base = (ulong(fm) * p.split_k + sk) * p.N + gn0;
        if (gn0 + 1u < p.N && ((p.N & 1u) == 0u)) {
            *(device float2*)(part + base) = float2(v0, v1);
        } else {
            part[base] = v0;
            if (gn0 + 1u < p.N) part[base + 1u] = v1;
        }
    } else if (p.out_bf16 != 0u) {
        device ushort* out = (device ushort*)Y_raw + ulong(fm) * p.N + gn0;
        if (gn0 + 1u < p.N) {
            *(device packed_ushort2*)out = packed_ushort2(tfc_loop_f32_to_bf16(v0), tfc_loop_f32_to_bf16(v1));
        } else {
            out[0] = tfc_loop_f32_to_bf16(v0);
        }
    } else {
        device float* out = (device float*)Y_raw + ulong(fm) * p.N + gn0;
        if (gn0 + 1u < p.N && ((p.N & 1u) == 0u)) {
            *(device float2*)out = float2(v0, v1);
        } else {
            out[0] = v0;
            if (gn0 + 1u < p.N) out[1] = v1;
        }
    }
}

kernel void tfc_loop_gemm_t64(
    const device ushort* X [[buffer(0)]],
    const device ushort* W [[buffer(1)]],
    device uchar* Y_raw    [[buffer(2)]],
    device float* part     [[buffer(3)]],
    constant TfcLoopGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    const uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    const uint k_per = (((p.K + p.split_k - 1u) / p.split_k) + 31u) & ~31u;
    const uint k0 = sk * k_per;
    const uint k1 = min(p.K, k0 + k_per);

    threadgroup loop_m_t sA[64][36];
    threadgroup loop_m_t sB[32][68];

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im)
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_)
            acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1u) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint a_row0 = tid >> 2u;
    const uint a_col  = (tid & 3u) * 8u;
    const uint b_row0 = tid >> 3u;
    const uint b_col  = (tid & 7u) * 8u;

    for (uint k = k0; k < k1; k += 32u) {
        const bool k_full = (k + a_col + 7u < k1);
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 2u; ++ri) {
            const uint r = a_row0 + ri * 32u;
            const uint gm = m0 + r;
            if (gm < p.M && k_full) {
                const device ushort* xp = X + ulong(gm) * p.K + k + a_col;
                const packed_ushort4 v0 = *(const device packed_ushort4*)(xp);
                const packed_ushort4 v1 = *(const device packed_ushort4*)(xp + 4u);
                sA[r][a_col + 0u] = loop_u16_to_m(v0.x); sA[r][a_col + 1u] = loop_u16_to_m(v0.y);
                sA[r][a_col + 2u] = loop_u16_to_m(v0.z); sA[r][a_col + 3u] = loop_u16_to_m(v0.w);
                sA[r][a_col + 4u] = loop_u16_to_m(v1.x); sA[r][a_col + 5u] = loop_u16_to_m(v1.y);
                sA[r][a_col + 6u] = loop_u16_to_m(v1.z); sA[r][a_col + 7u] = loop_u16_to_m(v1.w);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j)
                    sA[r][a_col + j] = (gm < p.M && k + a_col + j < k1) ? loop_u16_to_m(X[ulong(gm) * p.K + k + a_col + j]) : loop_m_t(0.0f);
            }
        }

        const uint gn = n0 + b_col;
        const bool n_full = (gn + 7u < p.N);
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 2u; ++ri) {
            const uint r = b_row0 + ri * 16u;
            const uint gk = k + r;
            if (gk < k1 && n_full) {
                const device ushort* wp = W + ulong(gk) * p.N + gn;
                const packed_ushort4 v0 = *(const device packed_ushort4*)(wp);
                const packed_ushort4 v1 = *(const device packed_ushort4*)(wp + 4u);
                sB[r][b_col + 0u] = loop_u16_to_m(v0.x); sB[r][b_col + 1u] = loop_u16_to_m(v0.y);
                sB[r][b_col + 2u] = loop_u16_to_m(v0.z); sB[r][b_col + 3u] = loop_u16_to_m(v0.w);
                sB[r][b_col + 4u] = loop_u16_to_m(v1.x); sB[r][b_col + 5u] = loop_u16_to_m(v1.y);
                sB[r][b_col + 6u] = loop_u16_to_m(v1.z); sB[r][b_col + 7u] = loop_u16_to_m(v1.w);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j)
                    sB[r][b_col + j] = (gk < k1 && gn + j < p.N) ? loop_u16_to_m(W[ulong(gk) * p.N + gn + j]) : loop_m_t(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            loop_sg8x8_t a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[sg_m + 8u * im][kk], 36);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[kk][sg_n + 8u * in_], 68);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; ++in_)
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const bool n_even = ((p.N & 1u) == 0u);

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm >= p.M) continue;
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) {
            const uint gn0 = n0 + sg_n + 8u * in_ + fn;
            if (gn0 >= p.N) continue;
            const float v0 = acc[im][in_].thread_elements()[0];
            const float v1 = acc[im][in_].thread_elements()[1];
            if (p.split_k > 1u) {
                const ulong base = (ulong(gm) * p.split_k + sk) * p.N + gn0;
                if (n_even && gn0 + 1u < p.N) *(device float2*)(part + base) = float2(v0, v1);
                else { part[base] = v0; if (gn0 + 1u < p.N) part[base + 1u] = v1; }
            } else if (p.out_bf16 != 0u) {
                device ushort* out = (device ushort*)Y_raw + ulong(gm) * p.N + gn0;
                if (gn0 + 1u < p.N) *(device packed_ushort2*)out = packed_ushort2(tfc_loop_f32_to_bf16(v0), tfc_loop_f32_to_bf16(v1));
                else out[0] = tfc_loop_f32_to_bf16(v0);
            } else {
                device float* out = (device float*)Y_raw + ulong(gm) * p.N + gn0;
                if (n_even && gn0 + 1u < p.N) *(device float2*)out = float2(v0, v1);
                else { out[0] = v0; if (gn0 + 1u < p.N) out[1] = v1; }
            }
        }
    }
}

kernel void tfc_loop_proj_a_reduce(
    const device float* part [[buffer(0)]],
    device ushort* out_z     [[buffer(1)]],
    constant TfcLoopProjARedParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint r = tgid.x * 128u + tid, m = tgid.y;
    if (r >= p.R || m >= p.M) return;
    float sum = 0.0f;
    const ulong mbase = ulong(m) * p.split_k * p.R + r;
    for (uint s = 0u; s < p.split_k; ++s) sum += part[mbase + ulong(s) * p.R];
    out_z[ulong(m) * p.R + r] = tfc_loop_f32_to_bf16(sum);
}

kernel void tfc_loop_entry_mix_reduce(
    const device float* part_ns [[buffer(0)]],
    const device float* part_na [[buffer(1)]],
    device ushort* out_z_entry  [[buffer(2)]],
    device ushort* out_z_mix    [[buffer(3)]],
    constant TfcLoopEntryMixRedParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint r = tgid.x * 128u + tid;
    const uint m = tgid.y;
    const uint blk = tgid.z;
    if (r >= p.R || m >= p.M || blk > p.n_mix) return;
    const uint N_all = (1u + p.n_mix) * p.R;
    const ulong base_ns = ulong(m) * p.sk_ns * N_all + ulong(blk) * p.R + r;
    float sum = 0.0f;
    for (uint s = 0u; s < p.sk_ns; ++s) sum += part_ns[base_ns + ulong(s) * N_all];
    if (blk == 0u) {
        const ulong base_na = ulong(m) * p.sk_na * p.R + r;
        for (uint s = 0u; s < p.sk_na; ++s) sum += part_na[base_na + ulong(s) * p.R];
        out_z_entry[ulong(m) * p.R + r] = tfc_loop_f32_to_bf16(sum);
    } else {
        const uint j = blk - 1u;
        const ulong dst = (ulong(j) * p.z_mix_stride + (p.m0_dst + m)) * p.R + r;
        out_z_mix[dst] = tfc_loop_f32_to_bf16(sum);
    }
}

// ============================================================================
// 3. Entry Apply, Mixer Apply & LoopCD Extrapolation (Tier-1 E4 template)
// ============================================================================
template <uint E4>
kernel void tfc_loop_entry_apply_impl(
    const device float*  delta   [[buffer(0)]],
    const device float*  anchor  [[buffer(1)]],
    const device float*  s_prev  [[buffer(2)]],
    const device float*  w_ns    [[buffer(3)]],
    const device float*  gs_tanh [[buffer(4)]],
    const device float*  gm_eff  [[buffer(5)]],
    const device float4* stats   [[buffer(6)]],
    device float*        h_out   [[buffer(7)]],
    constant TfcLoopApplyParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_LOOP_DIM_D, D4 = D >> 2u, HC = FC_LOOP_HC;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base4 = (ulong(m) * HC + st) * D4;
    const ulong wbase4 = ulong(st) * D4;
    const device float4* d4 = (const device float4*)delta + base4;
    float4 dv[E4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 d = d4[col4];
            dv[j] = d;
            if (p.delta_rms_match != 0u) sq = fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, fma(d.w, d.w, sq))));
        } else {
            dv[j] = float4(0.0f);
        }
    }
    const float4 stv = stats[ulong(m) * HC + st];
    const float inv_rms_s = 1.0f / stv.x;
    const float rms_a = stv.y;
    const float s_hat_scale = stv.z;
    const float s_mul = inv_rms_s * s_hat_scale;
    float d_scale = 1.0f;
    if (p.delta_rms_match != 0u) {
        threadgroup float sm[8];
        const float wq = simd_sum(sq);
        if (lane == 0u) sm[sg] = wq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        d_scale = rms_a * rsqrt(tot * (1.0f / float(D)) + p.eps);
    }
    const device float4* a4 = (const device float4*)anchor + base4;
    const device float4* s4 = (const device float4*)s_prev + base4;
    const device float4* wns4 = (const device float4*)w_ns + wbase4;
    const device float4* gs4 = (const device float4*)gs_tanh + wbase4;
    const device float4* gm4 = (const device float4*)gm_eff + wbase4;
    device float4* ho4 = (device float4*)h_out + base4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 af = a4[col4];
            const float4 s_hat = (s4[col4] * s_mul) * (float4(1.0f) + wns4[col4]);
            ho4[col4] = fma(gs4[col4], s_hat - af, fma(gm4[col4], dv[j] * d_scale, af));
        }
    }
}

template <uint E4>
kernel void tfc_loop_mixer_apply_impl(
    const device float* delta           [[buffer(0)]],
    const device float* one_plus_dk_eff [[buffer(1)]],
    const device float* gamma_eff       [[buffer(2)]],
    device float*       h_cur           [[buffer(3)]],
    constant TfcLoopApplyParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_LOOP_DIM_D, D4 = D >> 2u, HC = FC_LOOP_HC;
    const uint st = tgid.x, m = tgid.y;
    if (st >= HC || m >= p.M) return;
    const ulong base4 = (ulong(m) * HC + st) * D4;
    const ulong wbase4 = ulong(st) * D4;
    const device float4* d4 = (const device float4*)delta + base4;
    device float4* h4 = (device float4*)h_cur + base4;
    float4 dv[E4], xv[E4];
    float sq_d = 0.0f, sq_x = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            const float4 d = d4[col4], x = h4[col4];
            dv[j] = d; xv[j] = x;
            if (p.delta_rms_match != 0u) {
                sq_d = fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, fma(d.w, d.w, sq_d))));
                sq_x = fma(x.x, x.x, fma(x.y, x.y, fma(x.z, x.z, fma(x.w, x.w, sq_x))));
            }
        } else {
            dv[j] = float4(0.0f); xv[j] = float4(0.0f);
        }
    }
    float d_scale = 1.0f;
    if (p.delta_rms_match != 0u) {
        threadgroup float sm_d[8], sm_x[8];
        const float wd = simd_sum(sq_d), wx = simd_sum(sq_x);
        if (lane == 0u) { sm_d[sg] = wd; sm_x[sg] = wx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_d = (sm_d[0] + sm_d[1]) + (sm_d[2] + sm_d[3]) + (sm_d[4] + sm_d[5]) + (sm_d[6] + sm_d[7]);
        const float tot_x = (sm_x[0] + sm_x[1]) + (sm_x[2] + sm_x[3]) + (sm_x[4] + sm_x[5]) + (sm_x[6] + sm_x[7]);
        d_scale = sqrt(tot_x * (1.0f / float(D)) + p.eps) * rsqrt(tot_d * (1.0f / float(D)) + p.eps);
    }
    const device float4* dk4 = (const device float4*)one_plus_dk_eff + wbase4;
    const device float4* gm4 = (const device float4*)gamma_eff + wbase4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < E4; ++j) {
        const uint col4 = j * 256u + tid;
        if (col4 < D4) {
            h4[col4] = fma(dk4[col4], xv[j], gm4[col4] * (dv[j] * d_scale));
        }
    }
}

template <uint E4>
kernel void tfc_loop_cd_impl(
    const device float* s_final [[buffer(0)]],
    const device float* s_ref   [[buffer(1)]],
    device float*       h_out   [[buffer(2)]],
    constant TfcLoopCdParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_LOOP_DIM_D, D4 = D >> 2u, HC = FC_LOOP_HC;
    const uint S = HC * D, S4 = S >> 2u;
    const uint m = tgid.y;
    if (m >= p.M) return;
    const bool rms_match = (p.flags & 1u) != 0u;
    const bool global_mode = (p.flags & 2u) != 0u;
    if (!global_mode) {
        const uint st = tgid.x;
        if (st >= HC) return;
        const ulong base4 = (ulong(m) * HC + st) * D4;
        const device float4* sf4 = (const device float4*)s_final + base4;
        const device float4* sr4 = (const device float4*)s_ref + base4;
        device float4* ho4 = (device float4*)h_out + base4;
        float4 ev[E4];
        float sq_e = 0.0f, sq_f = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < E4; ++j) {
            const uint col4 = j * 256u + tid;
            if (col4 < D4) {
                const float4 sf = sf4[col4], sr = sr4[col4];
                const float4 ex = fma(p.omega, sf - sr, sf);
                ev[j] = ex;
                if (rms_match) {
                    sq_e = fma(ex.x, ex.x, fma(ex.y, ex.y, fma(ex.z, ex.z, fma(ex.w, ex.w, sq_e))));
                    sq_f = fma(sf.x, sf.x, fma(sf.y, sf.y, fma(sf.z, sf.z, fma(sf.w, sf.w, sq_f))));
                }
            } else {
                ev[j] = float4(0.0f);
            }
        }
        float scale = 1.0f;
        if (rms_match) {
            threadgroup float sm_e[8], sm_f[8];
            const float we = simd_sum(sq_e), wf = simd_sum(sq_f);
            if (lane == 0u) { sm_e[sg] = we; sm_f[sg] = wf; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_e = (sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]) + (sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]);
            const float tot_f = (sm_f[0] + sm_f[1]) + (sm_f[2] + sm_f[3]) + (sm_f[4] + sm_f[5]) + (sm_f[6] + sm_f[7]);
            scale = sqrt(tot_f * (1.0f / float(D)) + p.eps) * rsqrt(tot_e * (1.0f / float(D)) + p.eps);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < E4; ++j) {
            const uint col4 = j * 256u + tid;
            if (col4 < D4) ho4[col4] = ev[j] * scale;
        }
    } else {
        const ulong base4 = ulong(m) * S4;
        const device float4* sf4 = (const device float4*)s_final + base4;
        const device float4* sr4 = (const device float4*)s_ref + base4;
        device float4* ho4 = (device float4*)h_out + base4;
        float sq_e = 0.0f, sq_f = 0.0f;
        for (uint col4 = tid; col4 < S4; col4 += 256u) {
            const float4 sf = sf4[col4], sr = sr4[col4];
            const float4 ex = fma(p.omega, sf - sr, sf);
            if (rms_match) {
                sq_e = fma(ex.x, ex.x, fma(ex.y, ex.y, fma(ex.z, ex.z, fma(ex.w, ex.w, sq_e))));
                sq_f = fma(sf.x, sf.x, fma(sf.y, sf.y, fma(sf.z, sf.z, fma(sf.w, sf.w, sq_f))));
            } else {
                ho4[col4] = ex;
            }
        }
        if (rms_match) {
            threadgroup float sm_e[8], sm_f[8];
            const float we = simd_sum(sq_e), wf = simd_sum(sq_f);
            if (lane == 0u) { sm_e[sg] = we; sm_f[sg] = wf; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_e = (sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]) + (sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]);
            const float tot_f = (sm_f[0] + sm_f[1]) + (sm_f[2] + sm_f[3]) + (sm_f[4] + sm_f[5]) + (sm_f[6] + sm_f[7]);
            const float scale = sqrt(tot_f * (1.0f / float(S)) + p.eps) * rsqrt(tot_e * (1.0f / float(S)) + p.eps);
            for (uint col4 = tid; col4 < S4; col4 += 256u) {
                const float4 sf = sf4[col4], sr = sr4[col4];
                ho4[col4] = fma(p.omega, sf - sr, sf) * scale;
            }
        }
    }
}

#define INST_LOOP_E4(E4) \
    template [[host_name("tfc_loop_entry_prep_e" #E4)]]  kernel void tfc_loop_entry_prep_impl<E4##u>(const device float*, const device float*, const device float*, const device float*, device ushort*, device ushort*, device float4*, constant TfcLoopPrepParams&, uint2, uint, uint, uint); \
    template [[host_name("tfc_loop_mixer_prep_e" #E4)]]  kernel void tfc_loop_mixer_prep_impl<E4##u>(const device float*, const device float*, device ushort*, constant TfcLoopPrepParams&, uint2, uint, uint, uint); \
    template [[host_name("tfc_loop_entry_apply_e" #E4)]] kernel void tfc_loop_entry_apply_impl<E4##u>(const device float*, const device float*, const device float*, const device float*, const device float*, const device float*, const device float4*, device float*, constant TfcLoopApplyParams&, uint2, uint, uint, uint); \
    template [[host_name("tfc_loop_mixer_apply_e" #E4)]] kernel void tfc_loop_mixer_apply_impl<E4##u>(const device float*, const device float*, const device float*, device float*, constant TfcLoopApplyParams&, uint2, uint, uint, uint); \
    template [[host_name("tfc_loop_cd_e" #E4)]]          kernel void tfc_loop_cd_impl<E4##u>(const device float*, const device float*, device float*, constant TfcLoopCdParams&, uint2, uint, uint, uint)

INST_LOOP_E4(2);
INST_LOOP_E4(4);
INST_LOOP_E4(8);

#undef INST_LOOP_E4
