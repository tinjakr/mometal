#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_math.h"
using namespace metal;

constant uint FC_VIS_ACT     [[function_constant(0)]]; // 0=none(FP32 out), 1=gelu_tanh(BF16 out), 2=gelu_exact(BF16 out)
constant bool FC_VIS_ADD_POS [[function_constant(1)]]; // true: fused 2D bilinear pos_embed add + LayerNorm

inline ushort vis_load_u16(const device uchar* base, ulong idx) {
    const device uchar* p = base + (idx << 1);
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)p));
}

inline float vis_load_bf16_f32(const device uchar* base, ulong idx) {
    return bf16_to_f32(vis_load_u16(base, idx));
}

inline ushort f32_to_bf16_rne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return ushort((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint r = u + 0x7FFFu + ((u >> 16) & 1u);
    return ushort(r >> 16);
}

inline half vis_f32_to_f16_clamped(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

#if __METAL_VERSION__ >= 310
#define VIS_HAS_NATIVE_BF16 1
typedef bfloat  vis_bf16_t;
typedef bfloat2 vis_bf16_2;
inline float      vis_bf16_to_f32(vis_bf16_t v)             { return float(v); }
inline vis_bf16_t vis_f32_to_bf16(float v)                  { return bfloat(v); }
inline vis_bf16_2 vis_f32x2_to_bf16x2(float a, float b)     { return bfloat2(bfloat(a), bfloat(b)); }
#else
#define VIS_HAS_NATIVE_BF16 0
typedef ushort  vis_bf16_t;
typedef ushort2 vis_bf16_2;
inline float      vis_bf16_to_f32(vis_bf16_t v)             { return bf16_to_f32(v); }
inline vis_bf16_t vis_f32_to_bf16(float v)                  { return f32_to_bf16_rne(v); }
inline vis_bf16_2 vis_f32x2_to_bf16x2(float a, float b)     { return ushort2(f32_to_bf16_rne(a), f32_to_bf16_rne(b)); }
#endif

inline float gelu_tanh_f32(float v) {
    // Clamp inner to [-15, 15]: under fast-math, tanh of a large argument can overflow exp(2 * x) and give NaN.
    float inner = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    return 0.5f * v * (1.0f + tanh(inner));
}

inline float erff_approx(float x) {
    // Abramowitz and Stegun 7.1.26, maximum absolute error 1.5e-7.
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * exp(-ax * ax);
    return (x >= 0.0f) ? r : -r;
}

inline float gelu_exact_f32(float v) {
    return 0.5f * v * (1.0f + erff_approx(v * 0.7071067811865475f));
}

// ============================================================================
// BF16 GEMM. Metal 3.1 builds (Apple9 and later) use simdgroup_bfloat8x8,
//    so weights and activations load as bfloat4 without conversion.
//    BM=64, BN=64, BK=32, 128 threads, sA[64][36] + sB[64][36] = 9,216 bytes.
//    - ACT=0: FP32 output, with optional bias and residual add
//    - ACT=1: bias and gelu_pytorch_tanh, BF16 output
//    - ACT=2: bias and erf GELU, BF16 output (the patch merger's fc1)
// ============================================================================

struct VisGemmParams {
    uint M;
    uint N;
    uint K;
    uint add_residual;
    uint has_bias;
};

#if VIS_HAS_NATIVE_BF16
inline bfloat vis_load_bf16(const device uchar* base, ulong idx) {
    return as_type<bfloat>(vis_load_u16(base, idx));
}

inline void vis_load_bf16x16(const device uchar* p_bytes, threadgroup bfloat4* dst4) {
    ulong addr = ulong(p_bytes);
    if ((addr & 7ul) == 0ul) {
        const device bfloat4* wp = (const device bfloat4*)p_bytes;
        dst4[0] = wp[0]; dst4[1] = wp[1]; dst4[2] = wp[2]; dst4[3] = wp[3];
    } else if ((addr & 3ul) == 0ul) {
        const device uint* wp = (const device uint*)p_bytes;
        dst4[0] = as_type<bfloat4>(uint2(wp[0], wp[1]));
        dst4[1] = as_type<bfloat4>(uint2(wp[2], wp[3]));
        dst4[2] = as_type<bfloat4>(uint2(wp[4], wp[5]));
        dst4[3] = as_type<bfloat4>(uint2(wp[6], wp[7]));
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; i++) {
            const device uchar* q = p_bytes + (i << 3);
            uint u0 = as_type<uint>(uchar4(*(const device packed_uchar4*)q));
            uint u1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(q + 4)));
            dst4[i] = as_type<bfloat4>(uint2(u0, u1));
        }
    }
}

template<int ACT, typename OutT>
inline void vis_bf16_gemm_native_impl(
    const device uchar*  W,
    const device uchar*  bias,
    const device bfloat* X,
    device OutT*         Y,
    constant VisGemmParams& p,
    uint2 tgid, uint tid, uint lane, uint sg,
    threadgroup bfloat (&sA)[64][36],
    threadgroup bfloat (&sB)[64][36]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m  = (sg >> 1) * 32u;
    uint sg_n  = (sg & 1u) * 32u;
    uint r_loc = tid >> 1;      // 0..63
    uint h_idx = tid & 1u;      // 0 or 1
    uint c_blk = h_idx * 16u;   // 0 or 16

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    const device bfloat* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;
    const device uchar*  w_base = W + ((ulong)(gn_ok ? gn_ld : 0u) * p.K) * 2ul;
    threadgroup bfloat4* sa_dst = (threadgroup bfloat4*)(&sA[r_loc][c_blk]);
    threadgroup bfloat4* sb_dst = (threadgroup bfloat4*)(&sB[r_loc][c_blk]);

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint k_rem = min(32u, p.K - k0);
        if (gm_ok && c_blk + 16u <= k_rem && ((ulong(x_base + k0 + c_blk) & 7ul) == 0ul)) {
            const device bfloat4* xp = (const device bfloat4*)(x_base + k0 + c_blk);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; i++) {
                uint kc = c_blk + i;
                sA[r_loc][kc] = (gm_ok && kc < k_rem) ? x_base[k0 + kc] : bfloat(0.0f);
            }
        }

        if (gn_ok && c_blk + 16u <= k_rem) {
            vis_load_bf16x16(w_base + (ulong)(k0 + c_blk) * 2ul, sb_dst);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16u; i++) {
                uint kc = c_blk + i;
                sB[r_loc][kc] = (gn_ok && kc < k_rem) ? vis_load_bf16(w_base, k0 + kc) : bfloat(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; im++) simdgroup_load(a[im], &sA[sg_m + 8u * im][kk], 36);
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[sg_n + 8u * in_][kk], 36, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; im++)
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) {
                simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float b0_vec[4], b1_vec[4];
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; in_++) {
        uint gn0 = n0 + sg_n + 8u * in_ + fn;
        b0_vec[in_] = (p.has_bias && gn0 < p.N)      ? vis_load_bf16_f32(bias, gn0)      : 0.0f;
        b1_vec[in_] = (p.has_bias && gn0 + 1u < p.N) ? vis_load_bf16_f32(bias, gn0 + 1u) : 0.0f;
    }
    const bool n_even = ((p.N & 1u) == 0u);

    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++) {
        uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device OutT* yr = Y + (ulong)gm * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) {
                uint gn0 = n0 + sg_n + 8u * in_ + fn;
                float v0 = acc[im][in_].thread_elements()[0] + b0_vec[in_];
                float v1 = acc[im][in_].thread_elements()[1] + b1_vec[in_];
                if (ACT == 1) {
                    v0 = gelu_tanh_f32(v0);
                    v1 = gelu_tanh_f32(v1);
                    if (n_even && gn0 + 1u < p.N) {
                        *((device bfloat2*)(yr + gn0)) = bfloat2(bfloat(v0), bfloat(v1));
                    } else {
                        if (gn0 < p.N)      yr[gn0]      = OutT(v0);
                        if (gn0 + 1u < p.N) yr[gn0 + 1u] = OutT(v1);
                    }
                } else if (ACT == 2) {
                    v0 = gelu_exact_f32(v0);
                    v1 = gelu_exact_f32(v1);
                    if (n_even && gn0 + 1u < p.N) {
                        *((device bfloat2*)(yr + gn0)) = bfloat2(bfloat(v0), bfloat(v1));
                    } else {
                        if (gn0 < p.N)      yr[gn0]      = OutT(v0);
                        if (gn0 + 1u < p.N) yr[gn0 + 1u] = OutT(v1);
                    }
                } else {
                    if (n_even && gn0 + 1u < p.N) {
                        device float2* yp = (device float2*)(yr + gn0);
                        float2 vv = float2(v0, v1);
                        *yp = p.add_residual ? (*yp + vv) : vv;
                    } else {
                        if (gn0 < p.N)      yr[gn0]      = p.add_residual ? (yr[gn0] + OutT(v0))      : OutT(v0);
                        if (gn0 + 1u < p.N) yr[gn0 + 1u] = p.add_residual ? (yr[gn0 + 1u] + OutT(v1)) : OutT(v1);
                    }
                }
            }
        }
    }
}

kernel void vis_bf16_gemm_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  bias  [[buffer(1)]],
    const device bfloat* X     [[buffer(2)]],
    device uchar*        Y_raw [[buffer(3)]],
    constant VisGemmParams& p  [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat sA[64][36];
    threadgroup bfloat sB[64][36];
    if (FC_VIS_ACT == 0u) {
        vis_bf16_gemm_native_impl<0, float>(W, bias, X, (device float*)Y_raw, p, tgid, tid, lane, sg, sA, sB);
    } else if (FC_VIS_ACT == 1u) {
        vis_bf16_gemm_native_impl<1, bfloat>(W, bias, X, (device bfloat*)Y_raw, p, tgid, tid, lane, sg, sA, sB);
    } else {
        vis_bf16_gemm_native_impl<2, bfloat>(W, bias, X, (device bfloat*)Y_raw, p, tgid, tid, lane, sg, sA, sB);
    }
}
#else
// Metal 3.0 fallback: BF16 bit patterns are converted to FP16 and multiplied in simdgroup_half8x8.
template<int ACT, typename OutT>
inline void vis_bf16_gemm_m30_impl(
    const device uchar*  W,
    const device uchar*  bias,
    const device ushort* X,
    device OutT*         Y,
    constant VisGemmParams& p,
    uint2 tgid, uint tid, uint lane, uint sg,
    threadgroup half (&sA)[64][36],
    threadgroup half (&sB)[64][36]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m  = (sg >> 1) * 32u;
    uint sg_n  = (sg & 1u) * 32u;
    uint r_loc = tid >> 1;
    uint h_idx = tid & 1u;
    uint c_blk = h_idx * 16u;

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    const device ushort* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;
    const device uchar*  w_base = W + ((ulong)(gn_ok ? gn_ld : 0u) * p.K) * 2ul;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint k_rem = min(32u, p.K - k0);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 16u; i++) {
            uint kc = c_blk + i;
            sA[r_loc][kc] = (gm_ok && kc < k_rem) ? vis_f32_to_f16_clamped(bf16_to_f32(x_base[k0 + kc])) : half(0.0h);
            sB[r_loc][kc] = (gn_ok && kc < k_rem) ? vis_f32_to_f16_clamped(vis_load_bf16_f32(w_base, k0 + kc)) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; im++) simdgroup_load(a[im], &sA[sg_m + 8u * im][kk], 36);
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[sg_n + 8u * in_][kk], 36, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; im++)
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) {
                simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float b0_vec[4], b1_vec[4];
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; in_++) {
        uint gn0 = n0 + sg_n + 8u * in_ + fn;
        b0_vec[in_] = (p.has_bias && gn0 < p.N)      ? vis_load_bf16_f32(bias, gn0)      : 0.0f;
        b1_vec[in_] = (p.has_bias && gn0 + 1u < p.N) ? vis_load_bf16_f32(bias, gn0 + 1u) : 0.0f;
    }
    const bool n_even = ((p.N & 1u) == 0u);

    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++) {
        uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device OutT* yr = Y + (ulong)gm * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) {
                uint gn0 = n0 + sg_n + 8u * in_ + fn;
                float v0 = acc[im][in_].thread_elements()[0] + b0_vec[in_];
                float v1 = acc[im][in_].thread_elements()[1] + b1_vec[in_];
                if (ACT == 1) {
                    v0 = gelu_tanh_f32(v0);
                    v1 = gelu_tanh_f32(v1);
                    if (n_even && gn0 + 1u < p.N) {
                        *((device ushort2*)(yr + gn0)) = ushort2(f32_to_bf16_rne(v0), f32_to_bf16_rne(v1));
                    } else {
                        if (gn0 < p.N)      yr[gn0]      = f32_to_bf16_rne(v0);
                        if (gn0 + 1u < p.N) yr[gn0 + 1u] = f32_to_bf16_rne(v1);
                    }
                } else if (ACT == 2) {
                    v0 = gelu_exact_f32(v0);
                    v1 = gelu_exact_f32(v1);
                    if (n_even && gn0 + 1u < p.N) {
                        *((device ushort2*)(yr + gn0)) = ushort2(f32_to_bf16_rne(v0), f32_to_bf16_rne(v1));
                    } else {
                        if (gn0 < p.N)      yr[gn0]      = f32_to_bf16_rne(v0);
                        if (gn0 + 1u < p.N) yr[gn0 + 1u] = f32_to_bf16_rne(v1);
                    }
                } else {
                    if (n_even && gn0 + 1u < p.N) {
                        device float2* yp = (device float2*)(yr + gn0);
                        float2 vv = float2(v0, v1);
                        *yp = p.add_residual ? (*yp + vv) : vv;
                    } else {
                        if (gn0 < p.N)      yr[gn0]      = p.add_residual ? (yr[gn0] + OutT(v0))      : OutT(v0);
                        if (gn0 + 1u < p.N) yr[gn0 + 1u] = p.add_residual ? (yr[gn0 + 1u] + OutT(v1)) : OutT(v1);
                    }
                }
            }
        }
    }
}

kernel void vis_bf16_gemm_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  bias  [[buffer(1)]],
    const device ushort* X     [[buffer(2)]],
    device uchar*        Y_raw [[buffer(3)]],
    constant VisGemmParams& p  [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[64][36];
    if (FC_VIS_ACT == 0u) {
        vis_bf16_gemm_m30_impl<0, float>(W, bias, X, (device float*)Y_raw, p, tgid, tid, lane, sg, sA, sB);
    } else if (FC_VIS_ACT == 1u) {
        vis_bf16_gemm_m30_impl<1, ushort>(W, bias, X, (device ushort*)Y_raw, p, tgid, tid, lane, sg, sA, sB);
    } else {
        vis_bf16_gemm_m30_impl<2, ushort>(W, bias, X, (device ushort*)Y_raw, p, tgid, tid, lane, sg, sA, sB);
    }
}
#endif

// ============================================================================
// LayerNorm, FP32 in and BF16 out, optionally fused with the bilinear 2D position-embedding add
//    (FC_VIS_ADD_POS = true). With D <= 1280 and 256 threads a row is read once, into registers.
// ============================================================================

struct VisNormParams {
    uint  M;
    uint  D;
    float eps;
};

kernel void vis_layernorm_f16_unified(
    device float*            x         [[buffer(0)]],
    const device uchar*      weight    [[buffer(1)]],
    const device uchar*      bias      [[buffer(2)]],
    device vis_bf16_t*       out       [[buffer(3)]],
    constant VisNormParams& p          [[buffer(4)]],
    const device uchar*      pos_embed [[buffer(5), function_constant(FC_VIS_ADD_POS)]],
    const device int4*       pos_idx   [[buffer(6), function_constant(FC_VIS_ADD_POS)]],
    const device float4*     pos_wt    [[buffer(7), function_constant(FC_VIS_ADD_POS)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    device float*      xp = x + (ulong)row * p.D;
    device vis_bf16_t* op = out + (ulong)row * p.D;
    int4 idx = int4(0);
    float4 wt = float4(0.0f);
    if (FC_VIS_ADD_POS) {
        idx = pos_idx[row];
        wt  = pos_wt[row];
    }

    // The variance partials use their own slots: a simdgroup may still be reading the mean from smem[0] when
    // another one has finished its variance sum.
    threadgroup float smem[32];
    threadgroup float svar[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;

    if (p.D <= 1280u && tg_size == 256u) {
        float vals[5];
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 5u; k++) {
            uint d = k * 256u + tid;
            if (d < p.D) {
                float v = xp[d];
                if (FC_VIS_ADD_POS) {
                    float pe = vis_load_bf16_f32(pos_embed, (ulong)idx.x * p.D + d) * wt.x
                             + vis_load_bf16_f32(pos_embed, (ulong)idx.y * p.D + d) * wt.y
                             + vis_load_bf16_f32(pos_embed, (ulong)idx.z * p.D + d) * wt.z
                             + vis_load_bf16_f32(pos_embed, (ulong)idx.w * p.D + d) * wt.w;
                    v += pe;
                    xp[d] = v;
                }
                vals[k] = v;
                sum += v;
            }
        }
        sum = simd_sum(sum);
        if (lane == 0u) smem[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = tot / float(p.D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = smem[0];

        float var = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 5u; k++) {
            uint d = k * 256u + tid;
            if (d < p.D) {
                float diff = vals[k] - mean;
                var = fma(diff, diff, var);
            }
        }
        var = simd_sum(var);
        if (lane == 0u) svar[sg] = var;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? svar[lane] : 0.0f);
            if (lane == 0u) svar[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = svar[0];

        #pragma clang loop unroll(full)
        for (uint k = 0; k < 5u; k++) {
            uint d = k * 256u + tid;
            if (d < p.D) {
                op[d] = vis_f32_to_bf16((vals[k] - mean) * inv_std * vis_load_bf16_f32(weight, d) + vis_load_bf16_f32(bias, d));
            }
        }
    } else {
        float sum = 0.0f;
        for (uint d = tid; d < p.D; d += tg_size) {
            float v = xp[d];
            if (FC_VIS_ADD_POS) {
                float pe = vis_load_bf16_f32(pos_embed, (ulong)idx.x * p.D + d) * wt.x
                         + vis_load_bf16_f32(pos_embed, (ulong)idx.y * p.D + d) * wt.y
                         + vis_load_bf16_f32(pos_embed, (ulong)idx.z * p.D + d) * wt.z
                         + vis_load_bf16_f32(pos_embed, (ulong)idx.w * p.D + d) * wt.w;
                v += pe;
                xp[d] = v;
            }
            sum += v;
        }
        sum = simd_sum(sum);
        if (lane == 0u) smem[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = tot / float(p.D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = smem[0];

        float var = 0.0f;
        for (uint d = tid; d < p.D; d += tg_size) {
            float diff = xp[d] - mean;
            var = fma(diff, diff, var);
        }
        var = simd_sum(var);
        if (lane == 0u) svar[sg] = var;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? svar[lane] : 0.0f);
            if (lane == 0u) svar[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = svar[0];

        for (uint d = tid; d < p.D; d += tg_size) {
            op[d] = vis_f32_to_bf16((xp[d] - mean) * inv_std * vis_load_bf16_f32(weight, d) + vis_load_bf16_f32(bias, d));
        }
    }
}

// ============================================================================
// Split QKV with 2D vision RoPE -> Q, K, V in FP16. One sincos per token and frequency serves all heads.
// ============================================================================

struct VisAttnParams {
    uint  N;
    uint  H;
    uint  Dh;
    uint  seq_start;
    uint  seq_len;
    float scale;
};

kernel void vis_qkv_rope_split(
    const device float* qkv       [[buffer(0)]],
    const device float* rot_freqs [[buffer(1)]],
    device half*        q_out     [[buffer(2)]],
    device half*        k_out     [[buffer(3)]],
    device half*        v_out     [[buffer(4)]],
    constant VisAttnParams& p     [[buffer(5)]],
    uint t                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    uint half_d = p.Dh >> 1;
    if (t >= p.N) return;

    ulong hd = (ulong)p.H * p.Dh;
    ulong qkv_base = (ulong)t * (3u * hd);

    if (half_d <= 64u) {
        threadgroup float s_cos[64];
        threadgroup float s_sin[64];
        for (uint d = tid; d < half_d; d += tg_size) {
            float c;
            float s = sincos(rot_freqs[(ulong)t * half_d + d], c);
            s_cos[d] = c;
            s_sin[d] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total = p.H * half_d;
        for (uint idx = tid; idx < total; idx += tg_size) {
            uint h = idx / half_d;
            uint d = idx - h * half_d;
            float c = s_cos[d];
            float s = s_sin[d];

            ulong h_off   = (ulong)h * p.Dh;
            ulong dst_off = ((ulong)h * p.N + t) * p.Dh;

            float q0 = qkv[qkv_base + h_off + d];
            float q1 = qkv[qkv_base + h_off + half_d + d];
            q_out[dst_off + d]          = vis_f32_to_f16_clamped(fma(q0, c, -q1 * s));
            q_out[dst_off + half_d + d] = vis_f32_to_f16_clamped(fma(q1, c,  q0 * s));

            float k0 = qkv[qkv_base + hd + h_off + d];
            float k1 = qkv[qkv_base + hd + h_off + half_d + d];
            k_out[dst_off + d]          = vis_f32_to_f16_clamped(fma(k0, c, -k1 * s));
            k_out[dst_off + half_d + d] = vis_f32_to_f16_clamped(fma(k1, c,  k0 * s));

            v_out[dst_off + d]          = vis_f32_to_f16_clamped(qkv[qkv_base + 2u * hd + h_off + d]);
            v_out[dst_off + half_d + d] = vis_f32_to_f16_clamped(qkv[qkv_base + 2u * hd + h_off + half_d + d]);
        }
    } else {
        for (uint d = tid; d < half_d; d += tg_size) {
            float freq = rot_freqs[(ulong)t * half_d + d];
            float c;
            float s = sincos(freq, c);

            for (uint h = 0; h < p.H; h++) {
                ulong h_off   = (ulong)h * p.Dh;
                ulong dst_off = ((ulong)h * p.N + t) * p.Dh;

                float q0 = qkv[qkv_base + h_off + d];
                float q1 = qkv[qkv_base + h_off + half_d + d];
                q_out[dst_off + d]          = vis_f32_to_f16_clamped(fma(q0, c, -q1 * s));
                q_out[dst_off + half_d + d] = vis_f32_to_f16_clamped(fma(q1, c,  q0 * s));

                float k0 = qkv[qkv_base + hd + h_off + d];
                float k1 = qkv[qkv_base + hd + h_off + half_d + d];
                k_out[dst_off + d]          = vis_f32_to_f16_clamped(fma(k0, c, -k1 * s));
                k_out[dst_off + half_d + d] = vis_f32_to_f16_clamped(fma(k1, c,  k0 * s));

                v_out[dst_off + d]          = vis_f32_to_f16_clamped(qkv[qkv_base + 2u * hd + h_off + d]);
                v_out[dst_off + half_d + d] = vis_f32_to_f16_clamped(qkv[qkv_base + 2u * hd + h_off + half_d + d]);
            }
        }
    }
}

// ============================================================================
// Bidirectional FlashAttention, BQ=32, BK=32, D=72.
//    sQ[32][76] + sKV[32][76] + sS[32][33] + sP[32][36] + sRowScale[32] = 16,384 bytes.
//    Writes BF16, the input format of the attn.proj GEMM.
// ============================================================================

kernel void vis_flash_attn_f16(
    const device half* q_in [[buffer(0)]], // [H, N, 72] FP16
    const device half* k_in [[buffer(1)]], // [H, N, 72] FP16
    const device half* v_in [[buffer(2)]], // [H, N, 72] FP16
    device vis_bf16_t* out  [[buffer(3)]], // [N, H, 72] BF16, input of the proj GEMM
    constant VisAttnParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint  tid               [[thread_index_in_threadgroup]],
    uint  lane              [[thread_index_in_simdgroup]],
    uint  sg                [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D  = 72u;
    constexpr uint DS = 76u; // D + 4: row padding meant to avoid bank conflicts in threadgroup memory

    uint t0 = tgid.x * BQ;
    uint h  = tgid.y;
    if (h >= p.H || t0 >= p.seq_len) return;

    ulong out_stride = (ulong)p.H * D;
    ulong out_h_off  = (ulong)h * D;
    // Q, K and V are head-major, [H, N, 72], so the rows of one head are contiguous.
    const device half* q_head = q_in + ((ulong)h * p.N + p.seq_start) * D;
    const device half* k_head = k_in + ((ulong)h * p.N + p.seq_start) * D;
    const device half* v_head = v_in + ((ulong)h * p.N + p.seq_start) * D;

    threadgroup half  sQ[BQ][DS];      // 4,864 bytes
    threadgroup half  sKV[BK][DS];     // 4,864 bytes
    threadgroup float sS[BQ][BK + 1u]; // 4,224 bytes (+1 column of padding, as for DS)
    threadgroup half  sP[BQ][36];      // 2,304 bytes
    threadgroup float sRowScale[BQ];   //   128 bytes: alpha inside the loop, 1/l after it. Total: 16,384 bytes.

    uint r_ld = tid >> 2;          // 0..31
    uint c_ld = (tid & 3u) * 18u;  // 0, 18, 36, 54
    {
        uint lt = t0 + r_ld;
        threadgroup half2* dst2 = (threadgroup half2*)(&sQ[r_ld][c_ld]);
        if (lt < p.seq_len) {
            const device half2* qp2 = (const device half2*)(q_head + (ulong)lt * D + c_ld);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 9u; i++) dst2[i] = qp2[i];
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 9u; i++) dst2[i] = half2(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = sg * 8u;
    uint qid  = lane >> 2;
    uint fm   = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn   = (qid & 2u) * 2u + (lane & 1u) * 2u;

    simdgroup_float8x8 O[9];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 9u; j++) {
        O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_row[8], l_row[8];
    bool  has_m[8];
    #pragma clang loop unroll(full)
    for (uint rr = 0; rr < 8u; rr++) { m_row[rr] = 0.0f; l_row[rr] = 0.0f; has_m[rr] = false; }
    const float scale_log2 = p.scale * 1.4426950408889634f;

    for (uint kb = 0; kb < p.seq_len; kb += BK) {
        uint tile_k = min(BK, p.seq_len - kb);

        {
            threadgroup half2* dst2 = (threadgroup half2*)(&sKV[r_ld][c_ld]);
            if (r_ld < tile_k) {
                const device half2* kp2 = (const device half2*)(k_head + (ulong)(kb + r_ld) * D + c_ld);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 9u; i++) dst2[i] = kp2[i];
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 9u; i++) dst2[i] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sa0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sa1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sa2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sa3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < D; kk += 8u) {
            simdgroup_half8x8 q0, q1, q2, q3, k0;
            simdgroup_load(q0, &sQ[0][kk],  DS);
            simdgroup_load(q1, &sQ[8][kk],  DS);
            simdgroup_load(q2, &sQ[16][kk], DS);
            simdgroup_load(q3, &sQ[24][kk], DS);
            simdgroup_load(k0, &sKV[sg * 8u][kk], DS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sa0, q0, k0, sa0);
            simdgroup_multiply_accumulate(sa1, q1, k0, sa1);
            simdgroup_multiply_accumulate(sa2, q2, k0, sa2);
            simdgroup_multiply_accumulate(sa3, q3, k0, sa3);
        }

        uint sn = sg * 8u + fn;
        sS[fm][sn]            = sa0.thread_elements()[0];
        sS[fm][sn + 1u]       = sa0.thread_elements()[1];
        sS[8u + fm][sn]       = sa1.thread_elements()[0];
        sS[8u + fm][sn + 1u]  = sa1.thread_elements()[1];
        sS[16u + fm][sn]      = sa2.thread_elements()[0];
        sS[16u + fm][sn + 1u] = sa2.thread_elements()[1];
        sS[24u + fm][sn]      = sa3.thread_elements()[0];
        sS[24u + fm][sn + 1u] = sa3.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_tile = (t0 + sg_m + 8u <= p.seq_len) && (tile_k == BK);
        if (full_tile) {
            #pragma clang loop unroll(full)
            for (uint rr = 0; rr < 8u; rr++) {
                uint r = sg_m + rr;
                float score = sS[r][lane] * scale_log2;
                float row_max = simd_max(score);
                float m_old = m_row[rr];
                float m_new = has_m[rr] ? max(m_old, row_max) : row_max;
                float alpha = has_m[rr] ? exp2(m_old - m_new) : 0.0f;
                float p_val = exp2(score - m_new);
                l_row[rr] = fma(l_row[rr], alpha, simd_sum(p_val));
                m_row[rr] = m_new;
                has_m[rr] = true;
                sP[r][lane] = half(p_val);
                if (lane == 0u) sRowScale[r] = alpha;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint rr = 0; rr < 8u; rr++) {
                uint r = sg_m + rr;
                bool valid = (t0 + r < p.seq_len) && (lane < tile_k);
                bool any_valid = simd_any(valid);
                float score = valid ? (sS[r][lane] * scale_log2) : -3.4e38f;
                float row_max = any_valid ? simd_max(score) : 0.0f;
                float m_old = m_row[rr];
                float m_new = has_m[rr] ? (any_valid ? max(m_old, row_max) : m_old) : row_max;
                float alpha = (has_m[rr] && any_valid) ? exp2(m_old - m_new) : (has_m[rr] ? 1.0f : 0.0f);
                float p_val = valid ? exp2(score - m_new) : 0.0f;
                l_row[rr] = fma(l_row[rr], alpha, simd_sum(p_val));
                if (any_valid) { m_row[rr] = m_new; has_m[rr] = true; }
                sP[r][lane] = half(p_val);
                if (lane == 0u) sRowScale[r] = alpha;
            }
        }

        {
            threadgroup half2* dst2 = (threadgroup half2*)(&sKV[r_ld][c_ld]);
            if (r_ld < tile_k) {
                const device half2* vp2 = (const device half2*)(v_head + (ulong)(kb + r_ld) * D + c_ld);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 9u; i++) dst2[i] = vp2[i];
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 9u; i++) dst2[i] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a_row = sRowScale[sg_m + fm];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 9u; j++) {
            O[j].thread_elements()[0] *= a_row;
            O[j].thread_elements()[1] *= a_row;
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 pm;
            simdgroup_load(pm, &sP[sg_m][kk], 36);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 9u; j++) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, &sKV[kk][8u * j], DS);
                simdgroup_multiply_accumulate(O[j], pm, vm, O[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; rr++) {
            sRowScale[sg_m + rr] = (l_row[rr] > 0.0f) ? (1.0f / l_row[rr]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lt = t0 + sg_m + fm;
    if (lt < p.seq_len) {
        float inv_l = sRowScale[sg_m + fm];
        device vis_bf16_t* op = out + (ulong)(p.seq_start + lt) * out_stride + out_h_off;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 9u; j++) {
            uint c0 = 8u * j + fn;
            *((device vis_bf16_2*)(op + c0)) = vis_f32x2_to_bf16x2(O[j].thread_elements()[0] * inv_l,
                                                                   O[j].thread_elements()[1] * inv_l);
        }
    }
}

// ============================================================================
// Register-Direct Bidirectional FlashAttention (Apple Silicon lane layout, D=72).
// Keeps Q[9], S[4], P[4], O[9] in simdgroup registers (zero sQ/sS/sP/sRowScale);
// only sK[32][76] + sV[32][76] = 9,728 bytes TG memory and 2 barriers per BK=32 tile.
// Row max/sum reduce in registers across the 4 lanes (^1, ^8) holding row fm.
// ============================================================================
kernel void vis_flash_attn_f16_reg(
    const device half* q_in [[buffer(0)]],
    const device half* k_in [[buffer(1)]],
    const device half* v_in [[buffer(2)]],
    device vis_bf16_t* out  [[buffer(3)]],
    constant VisAttnParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint  tid               [[thread_index_in_threadgroup]],
    uint  lane              [[thread_index_in_simdgroup]],
    uint  sg                [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D  = 72u;
    constexpr uint DS = 76u;

    uint t0 = tgid.x * BQ;
    uint h  = tgid.y;
    if (h >= p.H || t0 >= p.seq_len) return;

    ulong out_stride = (ulong)p.H * D;
    ulong out_h_off  = (ulong)h * D;
    const device half* q_head = q_in + ((ulong)h * p.N + p.seq_start) * D;
    const device half* k_head = k_in + ((ulong)h * p.N + p.seq_start) * D;
    const device half* v_head = v_in + ((ulong)h * p.N + p.seq_start) * D;

    threadgroup half sK[BK][DS];
    threadgroup half sV[BK][DS];

    uint r_ld = tid >> 2;
    uint c_ld = (tid & 3u) * 18u;
    uint sg_m = sg * 8u;
    uint qid  = lane >> 2;
    uint fm   = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn   = (qid & 2u) * 2u + (lane & 1u) * 2u;

    // Stage Q once through sK into 9 persistent simdgroup_half8x8 registers.
    {
        uint lt = t0 + r_ld;
        threadgroup half2* dst2 = (threadgroup half2*)(&sK[r_ld][c_ld]);
        if (lt < p.seq_len) {
            const device half2* qp2 = (const device half2*)(q_head + (ulong)lt * D + c_ld);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 9u; i++) dst2[i] = qp2[i];
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 9u; i++) dst2[i] = half2(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 Q[9];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 9u; j++) {
        simdgroup_load(Q[j], &sK[sg_m][8u * j], DS);
    }

    simdgroup_float8x8 O[9];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 9u; j++) {
        O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_row = -3.4e38f;
    float l_row = 0.0f;
    const float scale_log2 = p.scale * 1.4426950408889634f;

    for (uint kb = 0; kb < p.seq_len; kb += BK) {
        uint tile_k = min(BK, p.seq_len - kb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup half2* dk = (threadgroup half2*)(&sK[r_ld][c_ld]);
            threadgroup half2* dv = (threadgroup half2*)(&sV[r_ld][c_ld]);
            if (r_ld < tile_k) {
                const device half2* kp2 = (const device half2*)(k_head + (ulong)(kb + r_ld) * D + c_ld);
                const device half2* vp2 = (const device half2*)(v_head + (ulong)(kb + r_ld) * D + c_ld);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 9u; i++) { dk[i] = kp2[i]; dv[i] = vp2[i]; }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 9u; i++) { dk[i] = half2(0.0h); dv[i] = half2(0.0h); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[4];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; c++) {
            S[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 9u; j++) {
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; c++) {
                simdgroup_half8x8 km;
                simdgroup_load(km, &sK[c * 8u][8u * j], DS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[c], Q[j], km, S[c]);
            }
        }

        float rmax = -3.4e38f;
        const bool full_k = (tile_k == BK);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; c++) {
            uint col0 = c * 8u + fn;
            float s0 = (full_k || col0 < tile_k)      ? (S[c].thread_elements()[0] * scale_log2) : -3.4e38f;
            float s1 = (full_k || col0 + 1u < tile_k) ? (S[c].thread_elements()[1] * scale_log2) : -3.4e38f;
            S[c].thread_elements()[0] = s0;
            S[c].thread_elements()[1] = s1;
            rmax = max(rmax, max(s0, s1));
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));

        float m_new = max(m_row, rmax);
        float alpha = (kb > 0u) ? exp2(m_row - m_new) : 0.0f;
        m_row = m_new;

        simdgroup_half8x8 P[4];
        float rsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; c++) {
            uint col0 = c * 8u + fn;
            float p0 = (full_k || col0 < tile_k)      ? exp2(S[c].thread_elements()[0] - m_new) : 0.0f;
            float p1 = (full_k || col0 + 1u < tile_k) ? exp2(S[c].thread_elements()[1] - m_new) : 0.0f;
            P[c].thread_elements()[0] = half(p0);
            P[c].thread_elements()[1] = half(p1);
            rsum += p0 + p1;
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l_row = fma(l_row, alpha, rsum);

        #pragma clang loop unroll(full)
        for (uint j = 0; j < 9u; j++) {
            O[j].thread_elements()[0] *= alpha;
            O[j].thread_elements()[1] *= alpha;
        }
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; c++) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 9u; j++) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, &sV[c * 8u][8u * j], DS);
                simdgroup_multiply_accumulate(O[j], P[c], vm, O[j]);
            }
        }
    }

    uint lt = t0 + sg_m + fm;
    if (lt < p.seq_len) {
        float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
        device vis_bf16_t* op = out + (ulong)(p.seq_start + lt) * out_stride + out_h_off;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 9u; j++) {
            uint c0 = 8u * j + fn;
            *((device vis_bf16_2*)(op + c0)) = vis_f32x2_to_bf16x2(O[j].thread_elements()[0] * inv_l,
                                                                   O[j].thread_elements()[1] * inv_l);
        }
    }
}

// ============================================================================
// GPU Patchify for single images (t1 == t0) and true T=2 temporal frame pairs.
// Writes BF16 patches directly into the Conv3d input buffer in either:
//   - MLX layout     (!channel_first): [T=2, H=ps, W=ps, C=3]
//   - PyTorch layout (channel_first):  [C=3, T=2, H=ps, W=ps]
// Supports both raw linear BGRA/RGBA buffers and zero-copy IOSurface MTLTextures.
// ============================================================================

struct VisPatchifyParams {
    uint target_w;
    uint target_h;
    uint src_w;
    uint src_h;
    uint row_bytes0;
    uint row_bytes1;
    uint gh;
    uint gw;
    uint ps;
    uint ms;
    uint channel_first;
    uint is_bgra;
};

inline void vis_write_patch_pixel(
    device vis_bf16_t* dst0,
    uint k,
    uint plane_elems,
    uint channel_first,
    float3 rgb0,
    float3 rgb1
) {
    if (channel_first == 0u) {
        uint frame_elems = plane_elems * 3u;
        uint off0 = k * 3u;
        uint off1 = frame_elems + off0;
        dst0[off0 + 0u] = vis_f32_to_bf16(rgb0.x);
        dst0[off0 + 1u] = vis_f32_to_bf16(rgb0.y);
        dst0[off0 + 2u] = vis_f32_to_bf16(rgb0.z);
        dst0[off1 + 0u] = vis_f32_to_bf16(rgb1.x);
        dst0[off1 + 1u] = vis_f32_to_bf16(rgb1.y);
        dst0[off1 + 2u] = vis_f32_to_bf16(rgb1.z);
    } else {
        dst0[0u * plane_elems + k] = vis_f32_to_bf16(rgb0.x);
        dst0[1u * plane_elems + k] = vis_f32_to_bf16(rgb1.x);
        dst0[2u * plane_elems + k] = vis_f32_to_bf16(rgb0.y);
        dst0[3u * plane_elems + k] = vis_f32_to_bf16(rgb1.y);
        dst0[4u * plane_elems + k] = vis_f32_to_bf16(rgb0.z);
        dst0[5u * plane_elems + k] = vis_f32_to_bf16(rgb1.z);
    }
}

inline float3 vis_load_buf_rgb(const device uchar* base, uint row_bytes, uint x, uint y, uint is_bgra) {
    const device uchar* px = base + (ulong)y * row_bytes + (ulong)x * 4ul;
    float r = float(is_bgra ? px[2] : px[0]) * (1.0f / 127.5f) - 1.0f;
    float g = float(px[1]) * (1.0f / 127.5f) - 1.0f;
    float b = float(is_bgra ? px[0] : px[2]) * (1.0f / 127.5f) - 1.0f;
    return float3(r, g, b);
}

kernel void vis_patchify_pair_buf(
    const device uchar*        frame0      [[buffer(0)]],
    const device uchar*        frame1      [[buffer(1)]],
    device vis_bf16_t*         out_patches [[buffer(2)]],
    constant VisPatchifyParams& p          [[buffer(3)]],
    uint                       tgid        [[threadgroup_position_in_grid]],
    uint                       tid         [[thread_index_in_threadgroup]]
) {
    uint n_patches = p.gh * p.gw;
    if (tgid >= n_patches) return;

    uint merge_area = p.ms * p.ms;
    uint mw_blocks = p.gw / p.ms;
    uint blk = tgid / merge_area;
    uint sub = tgid % merge_area;
    uint bh = blk / mw_blocks;
    uint bw = blk % mw_blocks;
    uint mh = sub / p.ms;
    uint mw = sub % p.ms;
    uint y0 = (bh * p.ms + mh) * p.ps;
    uint x0 = (bw * p.ms + mw) * p.ps;

    uint plane_elems = p.ps * p.ps;
    uint patch_dim = 2u * plane_elems * 3u;
    device vis_bf16_t* dst0 = out_patches + (ulong)tgid * patch_dim;

    for (uint k = tid; k < plane_elems; k += 256u) {
        uint py = k / p.ps;
        uint px = k % p.ps;
        uint x = min(x0 + px, p.target_w - 1u);
        uint y = min(y0 + py, p.target_h - 1u);
        uint sx = (p.src_w == p.target_w) ? x : min((uint)(((ulong)x * p.src_w + (p.target_w >> 1)) / p.target_w), p.src_w - 1u);
        uint sy = (p.src_h == p.target_h) ? y : min((uint)(((ulong)y * p.src_h + (p.target_h >> 1)) / p.target_h), p.src_h - 1u);
        float3 rgb0 = vis_load_buf_rgb(frame0, p.row_bytes0, sx, sy, p.is_bgra);
        float3 rgb1 = vis_load_buf_rgb(frame1, p.row_bytes1, sx, sy, p.is_bgra);
        vis_write_patch_pixel(dst0, k, plane_elems, p.channel_first, rgb0, rgb1);
    }
}

kernel void vis_patchify_pair_tex(
    texture2d<float, access::sample> tex0        [[texture(0)]],
    texture2d<float, access::sample> tex1        [[texture(1)]],
    device vis_bf16_t*               out_patches [[buffer(0)]],
    constant VisPatchifyParams&      p           [[buffer(1)]],
    uint                             tgid        [[threadgroup_position_in_grid]],
    uint                             tid         [[thread_index_in_threadgroup]]
) {
    uint n_patches = p.gh * p.gw;
    if (tgid >= n_patches) return;

    uint merge_area = p.ms * p.ms;
    uint mw_blocks = p.gw / p.ms;
    uint blk = tgid / merge_area;
    uint sub = tgid % merge_area;
    uint bh = blk / mw_blocks;
    uint bw = blk % mw_blocks;
    uint mh = sub / p.ms;
    uint mw = sub % p.ms;
    uint y0 = (bh * p.ms + mh) * p.ps;
    uint x0 = (bw * p.ms + mw) * p.ps;

    uint plane_elems = p.ps * p.ps;
    uint patch_dim = 2u * plane_elems * 3u;
    device vis_bf16_t* dst0 = out_patches + (ulong)tgid * patch_dim;

    constexpr sampler kLinSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    const bool exact_sz = (tex0.get_width() == p.target_w && tex0.get_height() == p.target_h &&
                           tex1.get_width() == p.target_w && tex1.get_height() == p.target_h);
    const float inv_w = 1.0f / float(p.target_w);
    const float inv_h = 1.0f / float(p.target_h);

    for (uint k = tid; k < plane_elems; k += 256u) {
        uint py = k / p.ps;
        uint px = k % p.ps;
        uint x = min(x0 + px, p.target_w - 1u);
        uint y = min(y0 + py, p.target_h - 1u);
        float3 c0, c1;
        if (exact_sz) {
            c0 = tex0.read(uint2(x, y)).rgb;
            c1 = tex1.read(uint2(x, y)).rgb;
        } else {
            float2 uv = float2((float(x) + 0.5f) * inv_w, (float(y) + 0.5f) * inv_h);
            c0 = tex0.sample(kLinSampler, uv).rgb;
            c1 = tex1.sample(kLinSampler, uv).rgb;
        }
        float3 rgb0 = c0 * 2.0f - 1.0f;
        float3 rgb1 = c1 * 2.0f - 1.0f;
        vis_write_patch_pixel(dst0, k, plane_elems, p.channel_first, rgb0, rgb1);
    }
}
