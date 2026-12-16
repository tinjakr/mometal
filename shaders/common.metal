#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_math.h"
#include "mometal_abi.h"
#include "mometal_q4.h"
using namespace metal;

// Function constants that specialize the kernels in common.metal (IDs 3..4; 30 = FC_Q4_ALIGNED16, 38 = FC_HAS_PENALTIES).
constant bool FC_COMMON_OUT_F16 [[function_constant(3)]]; // false=FP32 output, true=FP16 output
constant bool FC_COMMON_DUAL    [[function_constant(4)]]; // false=single output, true=dual FP32+FP16 output
constant bool FC_HAS_PENALTIES  [[function_constant(38)]]; // mometal_fc.h slot 38: SeenBitset penalty-aware compaction

// ============================================================================
// Small-N prefill FP16-X GEMM on simdgroup_half8x8 (BM=32, BN=16, BK=64, 64 threads)
//            Smaller tiles give more threadgroups when N is small: 48 instead of 8 for N=48, M=512.
// ============================================================================

kernel void qmm_q4_g64_smalln_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint KW = (p.K + 7u) >> 3, KG = (p.K + 63u) >> 6;

    threadgroup half sA[32][68];
    threadgroup half sB[16][68];

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 2u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = sg * 16u;
    uint ar = tid >> 1, ah = tid & 1u;
    uint gm = m0 + ar;
    bool gm_ok = gm < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm : 0u) * p.K;
    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ah * 32u]);

    uint br = tid >> 2, bh = tid & 3u;
    uint gn = n0 + br;
    bool gn_ok = gn < p.N;
    const ulong w_row = (ulong)(gn_ok ? gn : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn : 0u) * KG;
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint k_a = k0 + ah * 32u;
        if (gm_ok && k_a + 32u <= p.K && (p.K & 3u) == 0u) {
            const device half4* xp = (const device half4*)(x_base + k_a);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) sa_dst[i] = xp[i];
        } else if (gm_ok && k_a < p.K) {
            const device half* xp = x_base + k_a;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) {
                uint b0 = k_a + i * 4u;
                sa_dst[i] = half4(
                    (b0 + 0u < p.K) ? xp[i * 4u + 0u] : half(0.0h),
                    (b0 + 1u < p.K) ? xp[i * 4u + 1u] : half(0.0h),
                    (b0 + 2u < p.K) ? xp[i * 4u + 2u] : half(0.0h),
                    (b0 + 3u < p.K) ? xp[i * 4u + 3u] : half(0.0h));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) sa_dst[i] = half4(0.0h);
        }
        uint k_b = k0 + bh * 16u;
        if (gn_ok && k_b < p.K) {
            uint g = k0 >> 6;
            half2 sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
            half2 bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
            uint wi = (k0 >> 3) + bh * 2u;
            uint ws[2];
            if (wi + 1u < KW) {
                uint2 uq = q4_load_u32x2(W, w_row + wi);
                ws[0] = uq.x; ws[1] = uq.y;
            } else {
                ws[0] = (wi < KW) ? q4_load_u32(W, w_row + wi) : 0u;
                ws[1] = 0u;
            }
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 2u; w++) {
                uint u = ws[w];
                half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                half4 v0 = half4(h0.x, h1.x, h2.x, h3.x);
                half4 v1 = half4(h0.y, h1.y, h2.y, h3.y);
                if (k_b + w * 8u + 8u > p.K) {
                    uint kb = k_b + w * 8u;
                    v0 = half4((kb + 0u < p.K) ? v0.x : half(0.0h), (kb + 1u < p.K) ? v0.y : half(0.0h),
                               (kb + 2u < p.K) ? v0.z : half(0.0h), (kb + 3u < p.K) ? v0.w : half(0.0h));
                    v1 = half4((kb + 4u < p.K) ? v1.x : half(0.0h), (kb + 5u < p.K) ? v1.y : half(0.0h),
                               (kb + 6u < p.K) ? v1.z : half(0.0h), (kb + 7u < p.K) ? v1.w : half(0.0h));
                }
                sb_dst[w * 2u + 0u] = v0;
                sb_dst[w * 2u + 1u] = v1;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; i++) sb_dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m][kk], 68);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 68);
            simdgroup_load(b0, &sB[0][kk], 68, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[8][kk], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; im++) {
        uint om = m0 + sg_m + 8u * im + fm;
        if (om < p.M) {
            device float* yr = Y + (ulong)om * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 2u; in_++) {
                uint on0 = n0 + 8u * in_ + fn;
                float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (on0 + 1u < p.N && ((p.N & 1u) == 0u)) {
                    device float2* yp = (device float2*)(yr + on0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else {
                    if (on0 < p.N)      yr[on0]      = p.add_residual ? (yr[on0] + vv.x)      : vv.x;
                    if (on0 + 1u < p.N) yr[on0 + 1u] = p.add_residual ? (yr[on0 + 1u] + vv.y) : vv.y;
                }
            }
        }
    }
}

inline float4 sk_reduce_f32x4(
    const device float4* partY4,
    float4               init_acc,
    ulong                total4,
    ulong                elem4,
    uint                 sk
) {
    float4 acc = init_acc;
    if (sk == 8u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) acc += partY4[(ulong)s * total4 + elem4];
    } else if (sk == 4u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) acc += partY4[(ulong)s * total4 + elem4];
    } else if (sk == 2u) {
        acc += partY4[elem4] + partY4[total4 + elem4];
    } else {
        for (uint s = 0u; s < sk; ++s) acc += partY4[(ulong)s * total4 + elem4];
    }
    return acc;
}

// Fused Split-K reduce + residual add + RMSNorm. FC_COMMON_DUAL (4) adds an FP32 output to the FP16 one.
kernel void mma_qmm8_sk_reduce_rmsnorm_f16_unified(
    const device float*       partY   [[buffer(0)]],
    device float*             hid     [[buffer(1)]],
    const device ushort*      norm_w  [[buffer(2)]],
    device half*              out_f16 [[buffer(3)]],
    constant QmmSkNormParams& p       [[buffer(4)]],
    device float*             out_f32 [[buffer(5), function_constant(FC_COMMON_DUAL)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const ulong total = (ulong)p.M * p.N;
    const ulong row_off = (ulong)row * p.N;
    device float* hp  = hid + row_off;
    device half*  y16 = out_f16 + row_off;
    device float* y32 = FC_COMMON_DUAL ? (out_f32 + row_off) : nullptr;

    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    const uint n4 = p.N >> 2;

    if ((p.N & 3u) == 0u && n4 <= tg_size * 2u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4   = (device float4*)hp;
        device half4*  y16_4 = (device half4*)y16;
        device float4* y32_4 = FC_COMMON_DUAL ? (device float4*)y32 : nullptr;

        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        float sq = 0.0f;
        const bool ok0 = tid < n4;
        const uint tid1 = tid + tg_size;
        const bool ok1 = tid1 < n4;

        if (ok0) {
            float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[tid] : float4(0.0f), total4, row_off4 + tid, p.sk);
            hp4[tid] = acc;
            v0 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }
        if (ok1) {
            float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[tid1] : float4(0.0f), total4, row_off4 + tid1, p.sk);
            hp4[tid1] = acc;
            v1 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }

        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        if (ok0) {
            float4 out = v0 * (inv_rms * bf16x4_load_f32(norm_w, tid * 4u));
            if (FC_COMMON_DUAL) y32_4[tid] = out;
            y16_4[tid] = clamp_f16x4(out);
        }
        if (ok1) {
            float4 out = v1 * (inv_rms * bf16x4_load_f32(norm_w, tid1 * 4u));
            if (FC_COMMON_DUAL) y32_4[tid1] = out;
            y16_4[tid1] = clamp_f16x4(out);
        }
    } else if ((p.N & 3u) == 0u && n4 <= tg_size * 5u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4   = (device float4*)hp;
        device half4*  y16_4 = (device half4*)y16;
        device float4* y32_4 = FC_COMMON_DUAL ? (device float4*)y32 : nullptr;

        float4 vals[5] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < n4) {
                float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[idx4] : float4(0.0f), total4, row_off4 + idx4, p.sk);
                hp4[idx4] = acc;
                vals[k] = acc;
                sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < n4) {
                float4 out = vals[k] * (inv_rms * bf16x4_load_f32(norm_w, idx4 * 4u));
                if (FC_COMMON_DUAL) y32_4[idx4] = out;
                y16_4[idx4] = clamp_f16x4(out);
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float acc = p.add_residual ? hp[idx] : 0.0f;
            for (uint s = 0u; s < p.sk; s++) {
                acc += partY[(ulong)s * total + row_off + idx];
            }
            hp[idx] = acc;
            sq = fma(acc, acc, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float v = hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]);
            if (FC_COMMON_DUAL) y32[idx] = v;
            y16[idx] = clamp_f16(v);
        }
    }
}

// Pass 1 of the multi-threadgroup Split-K reduce + residual add + RMSNorm: writes the reduced row to hid and one
// partial sum of squares per threadgroup. A row spans several threadgroups (10 for N=5120), not one.
// Grid: (n_tiles, M, 1) with n_tiles = ceil_div(N, tg_size * 4) (ceil_div(N, tg_size) if N % 4 != 0), TG: (128, 1, 1)
// part_sq holds M * n_tiles floats.
kernel void mma_sk_reduce_rmsnorm_mt_p1(
    const device float*       partY   [[buffer(0)]],
    device float*             hid     [[buffer(1)]],
    device float*             part_sq [[buffer(2)]],
    constant QmmSkNormParams& p       [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint2 n_tg                        [[threadgroups_per_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                   [[threads_per_threadgroup]]
) {
    const uint tg_size = tg_size_v.x;
    const uint row = tgid.y;
    const uint tile = tgid.x;
    if (row >= p.M) return;

    const ulong total = (ulong)p.M * p.N;
    const ulong row_off = (ulong)row * p.N;
    float sq = 0.0f;

    if ((p.N & 3u) == 0u) {
        const uint n4 = p.N >> 2;
        const uint idx4 = tile * tg_size + tid;
        if (idx4 < n4) {
            const ulong total4 = total >> 2;
            const ulong row_off4 = row_off >> 2;
            const device float4* partY4 = (const device float4*)partY;
            device float4* hp4 = (device float4*)(hid + row_off);
            float4 acc = sk_reduce_f32x4(partY4, p.add_residual ? hp4[idx4] : float4(0.0f), total4, row_off4 + idx4, p.sk);
            hp4[idx4] = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, acc.w * acc.w)));
        }
    } else {
        const uint idx = tile * tg_size + tid;
        if (idx < p.N) {
            float acc = p.add_residual ? hid[row_off + idx] : 0.0f;
            for (uint s = 0u; s < p.sk; ++s) acc += partY[(ulong)s * total + row_off + idx];
            hid[row_off + idx] = acc;
            sq = acc * acc;
        }
    }

    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
        if (lane == 0u) part_sq[(ulong)row * n_tg.x + tile] = tot;
    }
}

// Pass 2: sums a row's partial squares and writes the normalized row. Same grid as pass 1.
// FC_COMMON_DUAL (4) adds an FP32 output to the FP16 one.
kernel void mma_sk_reduce_rmsnorm_mt_p2_unified(
    const device float*       hid     [[buffer(0)]],
    const device ushort*      norm_w  [[buffer(1)]],
    const device float*       part_sq [[buffer(2)]],
    device half*              out_f16 [[buffer(3)]],
    constant QmmSkNormParams& p       [[buffer(4)]],
    device float*             out_f32 [[buffer(5), function_constant(FC_COMMON_DUAL)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint2 n_tg                        [[threadgroups_per_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size_v                   [[threads_per_threadgroup]]
) {
    const uint tg_size = tg_size_v.x;
    const uint row = tgid.y;
    const uint tile = tgid.x;
    if (row >= p.M) return;

    const device float* sq_row = part_sq + (ulong)row * n_tg.x;
    const uint sg = tid >> 5, lane = tid & 31u;
    threadgroup float s_inv_rms[1];
    if (sg == 0u) {
        float tot = 0.0f;
        for (uint i = lane; i < n_tg.x; i += 32u) tot += sq_row[i];
        tot = simd_sum(tot);
        if (lane == 0u) s_inv_rms[0] = rsqrt(tot / float(p.N) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_inv_rms[0];

    const ulong row_off = (ulong)row * p.N;
    if ((p.N & 3u) == 0u) {
        const uint n4 = p.N >> 2;
        const uint idx4 = tile * tg_size + tid;
        if (idx4 < n4) {
            const float4 v = ((const device float4*)(hid + row_off))[idx4];
            const float4 out = v * (inv_rms * bf16x4_load_f32(norm_w, idx4 * 4u));
            if (FC_COMMON_DUAL) ((device float4*)(out_f32 + row_off))[idx4] = out;
            ((device half4*)(out_f16 + row_off))[idx4] = clamp_f16x4(out);
        }
    } else {
        const uint idx = tile * tg_size + tid;
        if (idx < p.N) {
            float v = hid[row_off + idx] * inv_rms * bf16_to_f32(norm_w[idx]);
            if (FC_COMMON_DUAL) out_f32[row_off + idx] = v;
            out_f16[row_off + idx] = clamp_f16(v);
        }
    }
}

// ============================================================================
// Q8_AFFINE_G64 QMV and tiled prefill GEMM
// ============================================================================

kernel void qmm_q8_g64_f32(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);

    uint KW = (p.K + 3u) >> 2;
    uint KG = (p.K + 63u) >> 6;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;

    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 2;
        uint g  = wi >> 4;

        if (k0 + 16u <= p.K && (p.K & 3u) == 0u) {
            float4 x0 = *((const device float4*)(xr + k0));
            float4 x1 = *((const device float4*)(xr + k0 + 4u));
            float4 x2 = *((const device float4*)(xr + k0 + 8u));
            float4 x3 = *((const device float4*)(xr + k0 + 12u));
            float xs = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));

            for (uint rr = 0; rr < tn; rr++) {
                uint o = o0 + rr;
                const device uint* wp = W + (ulong)o * KW + wi;
                uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3];
                float sc = bf16_to_f32(S[(ulong)o * KG + g]);
                float bi = bf16_to_f32(B[(ulong)o * KG + g]);
                float d = 0.0f;
                d = fma(float(u0 & 255u), x0.x, d);        d = fma(float((u0 >> 8)  & 255u), x0.y, d);
                d = fma(float((u0 >> 16) & 255u), x0.z, d); d = fma(float((u0 >> 24) & 255u), x0.w, d);
                d = fma(float(u1 & 255u), x1.x, d);        d = fma(float((u1 >> 8)  & 255u), x1.y, d);
                d = fma(float((u1 >> 16) & 255u), x1.z, d); d = fma(float((u1 >> 24) & 255u), x1.w, d);
                d = fma(float(u2 & 255u), x2.x, d);        d = fma(float((u2 >> 8)  & 255u), x2.y, d);
                d = fma(float((u2 >> 16) & 255u), x2.z, d); d = fma(float((u2 >> 24) & 255u), x2.w, d);
                d = fma(float(u3 & 255u), x3.x, d);        d = fma(float((u3 >> 8)  & 255u), x3.y, d);
                d = fma(float((u3 >> 16) & 255u), x3.z, d); d = fma(float((u3 >> 24) & 255u), x3.w, d);
                acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
            }
        } else {
            uint rem = (k0 < p.K) ? min(16u, p.K - k0) : 0u;
            float xv[16];
            float xs = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16u; i++) {
                float v = (i < rem) ? xr[k0 + i] : 0.0f;
                xv[i] = v;
                xs += v;
            }
            for (uint rr = 0; rr < tn; rr++) {
                uint o = o0 + rr;
                const device uint* wp = W + (ulong)o * KW + wi;
                uint u0 = (wi + 0u < KW) ? wp[0] : 0u;
                uint u1 = (wi + 1u < KW) ? wp[1] : 0u;
                uint u2 = (wi + 2u < KW) ? wp[2] : 0u;
                uint u3 = (wi + 3u < KW) ? wp[3] : 0u;
                float sc = bf16_to_f32(S[(ulong)o * KG + g]);
                float bi = bf16_to_f32(B[(ulong)o * KG + g]);
                float d = 0.0f;
                d = fma(float(u0 & 255u), xv[0], d);         d = fma(float((u0 >> 8)  & 255u), xv[1], d);
                d = fma(float((u0 >> 16) & 255u), xv[2], d); d = fma(float((u0 >> 24) & 255u), xv[3], d);
                d = fma(float(u1 & 255u), xv[4], d);         d = fma(float((u1 >> 8)  & 255u), xv[5], d);
                d = fma(float((u1 >> 16) & 255u), xv[6], d); d = fma(float((u1 >> 24) & 255u), xv[7], d);
                d = fma(float(u2 & 255u), xv[8], d);         d = fma(float((u2 >> 8)  & 255u), xv[9], d);
                d = fma(float((u2 >> 16) & 255u), xv[10], d); d = fma(float((u2 >> 24) & 255u), xv[11], d);
                d = fma(float(u3 & 255u), xv[12], d);         d = fma(float((u3 >> 8)  & 255u), xv[13], d);
                d = fma(float((u3 >> 16) & 255u), xv[14], d); d = fma(float((u3 >> 24) & 255u), xv[15], d);
                acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
            }
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

kernel void qmm_q8_g64_tiled(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = (p.K + 3u) >> 2;
    uint KG = (p.K + 63u) >> 6;

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    uint r_loc = tid >> 2;
    uint c_blk = (tid & 3u) * 8u;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gm = m0 + r_loc;
        if (gm < p.M && k0 + c_blk < p.K) {
            const device float* xp = X + (ulong)gm * p.K + k0 + c_blk;
            if (k0 + c_blk + 8u <= p.K) {
                #pragma unroll
                for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(xp[i]);
            } else {
                #pragma unroll
                for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = (k0 + c_blk + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N && k0 + c_blk < p.K) {
            uint wi = (k0 >> 2) + (tid & 3u) * 2u;
            uint g  = k0 >> 6;
            const device uint* wp = W + (ulong)gn * KW + wi;
            float sc = bf16_to_f32(S[(ulong)gn * KG + g]);
            float bi = bf16_to_f32(B[(ulong)gn * KG + g]);
            if (k0 + c_blk + 8u <= p.K) {
                uint u0 = wp[0], u1 = wp[1];
                sB[c_blk + 0u][r_loc] = half(fma(float(u0 & 255u), sc, bi));
                sB[c_blk + 1u][r_loc] = half(fma(float((u0 >> 8)  & 255u), sc, bi));
                sB[c_blk + 2u][r_loc] = half(fma(float((u0 >> 16) & 255u), sc, bi));
                sB[c_blk + 3u][r_loc] = half(fma(float((u0 >> 24) & 255u), sc, bi));
                sB[c_blk + 4u][r_loc] = half(fma(float(u1 & 255u), sc, bi));
                sB[c_blk + 5u][r_loc] = half(fma(float((u1 >> 8)  & 255u), sc, bi));
                sB[c_blk + 6u][r_loc] = half(fma(float((u1 >> 16) & 255u), sc, bi));
                sB[c_blk + 7u][r_loc] = half(fma(float((u1 >> 24) & 255u), sc, bi));
            } else {
                uint u0 = (wi + 0u < KW) ? wp[0] : 0u;
                uint u1 = (wi + 1u < KW) ? wp[1] : 0u;
                sB[c_blk + 0u][r_loc] = (k0 + c_blk + 0u < p.K) ? half(fma(float(u0 & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 1u][r_loc] = (k0 + c_blk + 1u < p.K) ? half(fma(float((u0 >> 8)  & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 2u][r_loc] = (k0 + c_blk + 2u < p.K) ? half(fma(float((u0 >> 16) & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 3u][r_loc] = (k0 + c_blk + 3u < p.K) ? half(fma(float((u0 >> 24) & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 4u][r_loc] = (k0 + c_blk + 4u < p.K) ? half(fma(float(u1 & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 5u][r_loc] = (k0 + c_blk + 5u < p.K) ? half(fma(float((u1 >> 8)  & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 6u][r_loc] = (k0 + c_blk + 6u < p.K) ? half(fma(float((u1 >> 16) & 255u), sc, bi)) : half(0.0h);
                sB[c_blk + 7u][r_loc] = (k0 + c_blk + 7u < p.K) ? half(fma(float((u1 >> 24) & 255u), sc, bi)) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &sB[kk][sg_n + 0u], 36);
            simdgroup_load(b1, &sB[kk][sg_n + 8u], 36);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[32][32];
    simdgroup_store(acc[0][0], &sOut[sg_m + 0u][sg_n + 0u], 32);
    simdgroup_store(acc[0][1], &sOut[sg_m + 0u][sg_n + 8u], 32);
    simdgroup_store(acc[1][0], &sOut[sg_m + 8u][sg_n + 0u], 32);
    simdgroup_store(acc[1][1], &sOut[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + r_loc;
    if (gm < p.M) {
        for (uint i = 0; i < 8u; i++) {
            uint gn = n0 + c_blk + i;
            if (gn < p.N) {
                ulong idx = (ulong)gm * p.N + gn;
                float v = sOut[r_loc][c_blk + i];
                Y[idx] = p.add_residual ? (Y[idx] + v) : v;
            }
        }
    }
}

// ============================================================================
// Small-batch Q8_AFFINE_G64 GEMM on simdgroup_half8x8
// ============================================================================

// BM=8, BN=32, BK=64. Each thread loads 16 weight bytes, so 4 threads cover 64 bytes of a row, with one
// scale and bias load per group.
kernel void qmm_q8_g64_m8(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 8u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = (p.K + 3u) >> 2;
    uint KG = (p.K + 63u) >> 6;

    threadgroup half  sA[8][68];
    threadgroup half  sB[64][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_loc = tid >> 2;
    uint lane4 = tid & 3u;
    uint c_blk = lane4 * 16u;      // 0, 16, 32, 48 (16 bytes per thread, 64 bytes per row)
    uint ab    = tid >> 4;
    uint ak    = (tid & 15u) * 4u; // 0..60 (4 floats per thread)

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint gm = m0 + ab;
        if (gm < p.M && k0 + ak < p.K) {
            const device float* xp = X + (ulong)gm * p.K + k0 + ak;
            if (k0 + ak + 4u <= p.K && (p.K & 3u) == 0u) {
                float4 v = *((const device float4*)xp);
                sA[ab][ak + 0u] = half(v.x); sA[ab][ak + 1u] = half(v.y);
                sA[ab][ak + 2u] = half(v.z); sA[ab][ak + 3u] = half(v.w);
            } else {
                #pragma unroll
                for (uint i = 0; i < 4u; i++) sA[ab][ak + i] = (k0 + ak + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            sA[ab][ak + 0u] = half(0.0h); sA[ab][ak + 1u] = half(0.0h);
            sA[ab][ak + 2u] = half(0.0h); sA[ab][ak + 3u] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N && k0 + c_blk < p.K) {
            uint wi = (k0 >> 2) + lane4 * 4u;
            uint g  = k0 >> 6;
            // Safetensors buffers are 4-byte aligned but not always 16-byte aligned, so load uint, not uint4.
            const device uint* wp = W + (ulong)gn * KW + wi;
            float sc = bf16_to_f32(S[(ulong)gn * KG + g]);
            float bi = bf16_to_f32(B[(ulong)gn * KG + g]);
            if (k0 + c_blk + 16u <= p.K) {
                uint ux = wp[0], uy = wp[1], uz = wp[2], uw = wp[3];
                sB[c_blk + 0u][r_loc]  = half(fma(float(ux & 255u), sc, bi));
                sB[c_blk + 1u][r_loc]  = half(fma(float((ux >> 8)  & 255u), sc, bi));
                sB[c_blk + 2u][r_loc]  = half(fma(float((ux >> 16) & 255u), sc, bi));
                sB[c_blk + 3u][r_loc]  = half(fma(float((ux >> 24) & 255u), sc, bi));
                sB[c_blk + 4u][r_loc]  = half(fma(float(uy & 255u), sc, bi));
                sB[c_blk + 5u][r_loc]  = half(fma(float((uy >> 8)  & 255u), sc, bi));
                sB[c_blk + 6u][r_loc]  = half(fma(float((uy >> 16) & 255u), sc, bi));
                sB[c_blk + 7u][r_loc]  = half(fma(float((uy >> 24) & 255u), sc, bi));
                sB[c_blk + 8u][r_loc]  = half(fma(float(uz & 255u), sc, bi));
                sB[c_blk + 9u][r_loc]  = half(fma(float((uz >> 8)  & 255u), sc, bi));
                sB[c_blk + 10u][r_loc] = half(fma(float((uz >> 16) & 255u), sc, bi));
                sB[c_blk + 11u][r_loc] = half(fma(float((uz >> 24) & 255u), sc, bi));
                sB[c_blk + 12u][r_loc] = half(fma(float(uw & 255u), sc, bi));
                sB[c_blk + 13u][r_loc] = half(fma(float((uw >> 8)  & 255u), sc, bi));
                sB[c_blk + 14u][r_loc] = half(fma(float((uw >> 16) & 255u), sc, bi));
                sB[c_blk + 15u][r_loc] = half(fma(float((uw >> 24) & 255u), sc, bi));
            } else {
                #pragma unroll
                for (uint w = 0; w < 4u; w++) {
                    uint cb = c_blk + w * 4u;
                    if (wi + w < KW && k0 + cb < p.K) {
                        uint q = wp[w];
                        #pragma unroll
                        for (uint b = 0; b < 4u; b++) {
                            sB[cb + b][r_loc] = (k0 + cb + b < p.K)
                                ? half(fma(float((q >> (b * 8u)) & 255u), sc, bi))
                                : half(0.0h);
                        }
                    } else {
                        #pragma unroll
                        for (uint b = 0; b < 4u; b++) sB[cb + b][r_loc] = half(0.0h);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 16u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 68);
            simdgroup_load(b, &sB[kk][sg * 8u], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + ab;
    uint out_c = (tid & 15u) * 2u;
    if (gm < p.M) {
        uint gn0 = n0 + out_c;
        if (gn0 < p.N) {
            ulong idx = (ulong)gm * p.N + gn0;
            float v = sOut[ab][out_c];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            ulong idx = (ulong)gm * p.N + gn0 + 1u;
            float v = sOut[ab][out_c + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// Embedding lookup
// ============================================================================

kernel void embed_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device int*    ids   [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant EmbedParams& p    [[buffer(5)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.D || row >= p.M) return;

    uint tok = uint(ids[row]);
    uint v_lim = (p.V > 0u && p.V < 0x10000000u) ? p.V : 0x10000000u;
    if (tok >= v_lim) tok = 0u;
    uint KW = (p.D + 7u) >> 3;
    uint KG = (p.D + 63u) >> 6;
    uint w_idx = col >> 3;
    uint nib_shift = (col & 7u) * 4u;
    uint g_idx = col >> 6;

    uint word = q4_load_u32(W, (ulong)tok * KW + w_idx);
    float q = float((word >> nib_shift) & 15u);
    float sc = bf16_to_f32(q4_load_u16(S, (ulong)tok * KG + g_idx));
    float bi = bf16_to_f32(q4_load_u16(B, (ulong)tok * KG + g_idx));
    out[(ulong)row * p.D + col] = fma(q, sc, bi);
}

// ============================================================================
// RMSNorm, SwiGLU, Copy
// ============================================================================

// RMSNorm with BF16 weights. FC_COMMON_OUT_F16 (3) selects FP16 output; FC_COMMON_DUAL (4) writes
// FP32 to Y_raw and FP16 to Y_f16.
kernel void rmsnorm_f32_bf16w_unified(
    const device float*  X     [[buffer(0)]],
    const device ushort* W     [[buffer(1)]],
    device uchar*        Y_raw [[buffer(2)]], // FP32 (when !OUT_F16 || DUAL) or FP16 (when OUT_F16 && !DUAL)
    constant NormParams& p     [[buffer(3)]],
    device half*         Y_f16 [[buffer(4), function_constant(FC_COMMON_DUAL)]],
    uint  row                  [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_position_in_threadgroup]],
    uint  tg_size              [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const ulong row_off = (ulong)row * p.D;
    const device float* xr = X + row_off;

    threadgroup float shared_sums[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size + 31u) >> 5;
    const uint d4 = p.D >> 2;

    if ((p.D & 3u) == 0u && d4 <= tg_size * 5u) {
        const device float4* x4 = (const device float4*)xr;
        float4 vals[5] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < d4) {
                float4 v = x4[idx4];
                vals[k] = v;
                sum_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq))));
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float total = simd_sum((lane < nsg) ? shared_sums[lane] : 0.0f);
            if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_sums[0];

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < d4) {
                float4 out = vals[k] * (inv_rms * bf16x4_load_f32(W, idx4 * 4u));
                if (FC_COMMON_DUAL) {
                    ((device float4*)((device float*)Y_raw + row_off))[idx4] = out;
                    ((device half4*)(Y_f16 + row_off))[idx4] = clamp_f16x4(out);
                } else if (FC_COMMON_OUT_F16) {
                    ((device half4*)((device half*)Y_raw + row_off))[idx4] = clamp_f16x4(out);
                } else {
                    ((device float4*)((device float*)Y_raw + row_off))[idx4] = out;
                }
            }
        }
    } else {
        float sum_sq = 0.0f;
        for (uint i = tid; i < p.D; i += tg_size) {
            float v = xr[i];
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) shared_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float total = simd_sum((lane < nsg) ? shared_sums[lane] : 0.0f);
            if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_sums[0];
        for (uint i = tid; i < p.D; i += tg_size) {
            float out = xr[i] * inv_rms * bf16_to_f32(W[i]);
            if (FC_COMMON_DUAL) {
                ((device float*)Y_raw)[row_off + i] = out;
                Y_f16[row_off + i] = clamp_f16(out);
            } else if (FC_COMMON_OUT_F16) {
                ((device half*)Y_raw)[row_off + i] = clamp_f16(out);
            } else {
                ((device float*)Y_raw)[row_off + i] = out;
            }
        }
    }
}

// Elementwise SwiGLU. FC_COMMON_OUT_F16 (3) selects FP16 output.
kernel void swiglu_f32_unified(
    const device float* gate    [[buffer(0)]],
    const device float* up      [[buffer(1)]],
    device uchar*       out_raw [[buffer(2)]],
    constant uint&      N       [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    float v = silu_f32(gate[gid]) * up[gid];
    if (FC_COMMON_OUT_F16) {
        ((device half*)out_raw)[gid] = clamp_f16(v);
    } else {
        ((device float*)out_raw)[gid] = v;
    }
}

kernel void vec_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = src[gid];
}

kernel void vec_f32_to_f16(
    const device float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = f32_to_f16_clamped(src[gid]);
}

// ============================================================================
// Two-stage GPU argmax over logits
// ============================================================================

kernel void argmax_stage1(
    const device float* logits [[buffer(0)]],
    device ArgmaxOut*   parts  [[buffer(1)]],
    constant uint&      V      [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint2 tg_size              [[threads_per_threadgroup]],
    uint2 n_tg                 [[threadgroups_per_grid]]
) {
    uint row = tgid.y;
    const device float* lr = logits + (ulong)row * V;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint stride = tg_size.x * n_tg.x;
    for (uint i = tgid.x * tg_size.x + tid; i < V; i += stride) {
        float v = lr[i];
        if (is_finite_f32(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = (tg_size.x + 31u) >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            uint slot = row * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

kernel void argmax_stage2(
    const device ArgmaxOut* parts [[buffer(0)]],
    device uint*            out   [[buffer(1)]],
    constant uint&          N     [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size                 [[threads_per_threadgroup]]
) {
    uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * N;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < N; i += tg_size.x) {
        float v = pr[i].val;
        uint  idx = pr[i].idx;
        if (is_finite_f32(v) && (v > best_v || (v == best_v && idx < best_i))) { best_v = v; best_i = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = (tg_size.x + 31u) >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out[row] = best_i;
    }
}

// ============================================================================
// Tiled Q4 LM head fused with a per-tile argmax (BM=64, BN=64)
//     One pass writes an ArgmaxOut per row and 64-column tile, and no logits.
//     Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_lmhead_max_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    uint linear_id       = tgid.y * n_tg.x + tgid.x;
    uint tiles_per_strip = n_tg.x * GROUP_M;
    uint strip_id        = linear_id / tiles_per_strip;
    uint first_m         = strip_id * GROUP_M;
    uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    uint rem             = linear_id - strip_id * tiles_per_strip;
    uint n_tile          = rem / cur_gm;
    uint m_tile          = first_m + (rem - n_tile * cur_gm);

    uint m0 = m_tile * 64u;
    uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    uint KW = (p.K + 7u) >> 3;
    uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes of threadgroup memory. The argmax epilogue reuses sA[0].
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0u; in_ < 4u; in_++) {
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

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    half2 sc_h = half2(0.0h);
    half2 bi_h = half2(0.0h);
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
        if (gm_ok && c_blk < p.K) {
            if (c_blk + 16u <= p.K && (p.K & 3u) == 0u) {
                const device half4* xp = (const device half4*)(x_base + c_blk);
                sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 16u; i++) {
                    sA[0][r_loc][c_blk + i] = (c_blk + i < p.K) ? x_base[c_blk + i] : half(0.0h);
                }
            }
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row))));
            bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row))));
            if (c_blk < p.K) {
                uint wi = h_idx * 2u;
                uint ws[2] = {0u, 0u};
                if (wi + 1u < KW) {
                    uint2 uq = q4_load_u32x2(W, w_row + wi);
                    ws[0] = uq.x; ws[1] = uq.y;
                } else {
                    ws[0] = (wi < KW) ? q4_load_u32(W, w_row + wi) : 0u;
                }
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
                if (c_blk + 16u > p.K) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) {
                        if (c_blk + i >= p.K) sB[0][r_loc][c_blk + i] = half(0.0h);
                    }
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        } else {
            sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint k1 = k0 + 32u + c_blk;
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok && k1 < p.K) {
            if (k1 + 16u <= p.K && (p.K & 3u) == 0u) {
                const device half4* xp = (const device half4*)(x_base + k1);
                px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
            } else {
                half tv[16];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 16u; i++) tv[i] = (k1 + i < p.K) ? x_base[k1 + i] : half(0.0h);
                px0 = half4(tv[0],  tv[1],  tv[2],  tv[3]);
                px1 = half4(tv[4],  tv[5],  tv[6],  tv[7]);
                px2 = half4(tv[8],  tv[9],  tv[10], tv[11]);
                px3 = half4(tv[12], tv[13], tv[14], tv[15]);
            }
        }
        uint2 puq = uint2(0u);
        if (gn_ok && k1 < p.K) {
            uint wi1 = (k0 >> 3) + 4u + h_idx * 2u;
            if (wi1 + 1u < KW) puq = q4_load_u32x2(W, w_row + wi1);
            else if (wi1 < KW) puq.x = q4_load_u32(W, w_row + wi1);
        }

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[1][r_loc][c_blk]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok && k1 < p.K) {
                uint ws[2] = {puq.x, puq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
                if (k1 + 16u > p.K) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) {
                        if (k1 + i >= p.K) sB[1][r_loc][c_blk + i] = half(0.0h);
                    }
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < p.K;
        const uint kn = k_nxt + c_blk;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok && kn < p.K) {
                if (kn + 16u <= p.K && (p.K & 3u) == 0u) {
                    const device half4* xp = (const device half4*)(x_base + kn);
                    nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
                } else {
                    half tv[16];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; i++) tv[i] = (kn + i < p.K) ? x_base[kn + i] : half(0.0h);
                    nx0 = half4(tv[0],  tv[1],  tv[2],  tv[3]);
                    nx1 = half4(tv[4],  tv[5],  tv[6],  tv[7]);
                    nx2 = half4(tv[8],  tv[9],  tv[10], tv[11]);
                    nx3 = half4(tv[12], tv[13], tv[14], tv[15]);
                }
            }
            if (gn_ok) {
                uint g_nxt = k_nxt >> 6;
                ns_raw = q4_load_u16(S, s_row + g_nxt);
                nb_raw = q4_load_u16(B, s_row + g_nxt);
                if (kn < p.K) {
                    uint win = (k_nxt >> 3) + h_idx * 2u;
                    if (win + 1u < KW) nuq = q4_load_u32x2(W, w_row + win);
                    else if (win < KW) nuq.x = q4_load_u32(W, w_row + win);
                }
            }
        }

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_h = half2(half(bf16_to_f32(ns_raw)));
                bi_h = half2(half(bf16_to_f32(nb_raw)));
                if (kn < p.K) {
                    uint ws[2] = {nuq.x, nuq.y};
                    #pragma clang loop unroll(full)
                    for (uint w = 0u; w < 2u; w++) {
                        uint u = ws[w];
                        half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                        sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                        sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                    }
                    if (kn + 16u > p.K) {
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 16u; i++) {
                            if (kn + i >= p.K) sB[0][r_loc][c_blk + i] = half(0.0h);
                        }
                    }
                } else {
                    sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Row argmax over the tile's 64 columns. s_red reuses 1,024 bytes of sA[0], which the GEMM no longer needs.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ArgmaxOut* s_red = (threadgroup ArgmaxOut*)(&sA[0][0][0]);
    const uint qid    = lane >> 2;
    const uint fm     = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn     = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_col = sg & 1u;

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        float bv = -INFINITY;
        uint  bi = 0u;
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; in_++) {
            uint gn0 = n0 + sg_n + 8u * in_ + fn;
            float v0 = acc[im][in_].thread_elements()[0];
            float v1 = acc[im][in_].thread_elements()[1];
            if (gn0 < p.N && is_finite_f32(v0) && (v0 > bv || (v0 == bv && gn0 < bi))) { bv = v0; bi = gn0; }
            if (gn0 + 1u < p.N && is_finite_f32(v1) && (v1 > bv || (v1 == bv && (gn0 + 1u) < bi))) { bv = v1; bi = gn0 + 1u; }
        }
        // Reduce over the 4 lanes that share row fm. They differ in lane bits 0 and 3, which select fn = 0, 2, 4, 6.
        float ov = simd_shuffle_xor(bv, 1);
        uint  oi = simd_shuffle_xor(bi, 1);
        if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        ov = simd_shuffle_xor(bv, 8);
        oi = simd_shuffle_xor(bi, 8);
        if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        if (fn == 0u) {
            s_red[(sg_m + 8u * im + fm) * 2u + sg_col] = ArgmaxOut{bi, bv};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint gm = m0 + tid;
        if (gm < p.M) {
            ArgmaxOut a = s_red[tid * 2u + 0u];
            ArgmaxOut b = s_red[tid * 2u + 1u];
            bool a_fin = is_finite_f32(a.val);
            bool b_fin = is_finite_f32(b.val);
            ArgmaxOut best = (b_fin && (!a_fin || b.val > a.val || (b.val == a.val && b.idx < a.idx))) ? b : a;
            parts[(ulong)gm * n_tg.x + n_tile] = best;
        }
    }
}

// ============================================================================
// Fused LM head (FP16 X, M = 2..8) with a per-threadgroup row maximum
//     In the epilogue simdgroup sg is row m (0..7) and lane is the column (0..31), so five
//     simd_shuffle_down steps give each row's (best_v, best_i) with no further threadgroup
//     memory or barrier. This takes the place of argmax_stage1.
// ============================================================================

template <uint NB>
kernel void mma_qmm_lmhead_max_f16x_impl(
    const device uchar*  W       [[buffer(0)]],
    const device uchar*  S       [[buffer(1)]],
    const device uchar*  B       [[buffer(2)]],
    const device half*   X       [[buffer(3)]],
    device float*        Y       [[buffer(4)]],
    device ArgmaxOut*    parts   [[buffer(5)]],
    constant QmmParams&  p       [[buffer(6)]], // p.add_residual != 0 skips the Y logits write
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint2 n_tg                   [[threadgroups_per_grid]],
    uint  lane                   [[thread_index_in_simdgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    if (n0 >= N) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++) {
        orig_n[t] = min(n0 + 8u * t + fm, N - 1u);
    }

    float ct[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; c++) { ct[t][c][0] = 0.0f; ct[t][c][1] = 0.0f; }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; c++) {
        const uint gm0 = 8u * c + fn, gm1 = gm0 + 1u;
        mok[c][0] = gm0 < p.M;
        mok[c][1] = gm1 < p.M;
        xr[c][0]  = X + (ulong)(mok[c][0] ? gm0 : 0u) * K;
        xr[c][1]  = X + (ulong)(mok[c][1] ? gm1 : 0u) * K;
    }

    for (uint g = sg; g < G; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; t++) {
            uint n = orig_n[t];
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[NB][8];
        float xs[NB][2];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; c++) {
            half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);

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
        for (uint t = 0u; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t];
            simdgroup_float8x8 C[NB];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; c++) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < NB; c++)
                        simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < NB; c++) {
                ct[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], ct[t][c][0]));
                ct[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], ct[t][c][1]));
            }
        }
    }

    threadgroup float red[KS][TN][NB * 64u];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; t++)
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; c++) {
            red[sg][t][c * 64u + fm * 8u + fn]      = ct[t][c][0];
            red[sg][t][c * 64u + fm * 8u + fn + 1u] = ct[t][c][1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; c++) {
        uint m = 8u * c + sg;
        if (m < p.M) {
            uint t  = lane >> 3;
            uint r  = lane & 7u;
            uint gn = n0 + lane;
            float best_v = -INFINITY;
            uint  best_i = 0u;
            if (gn < N) {
                float acc = 0.0f;
                const uint ridx = c * 64u + r * 8u + sg;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; k++) acc += red[k][t][ridx];
                if (p.add_residual == 0u) {
                    Y[(ulong)m * N + gn] = acc;
                }
                if (is_finite_f32(acc)) {
                    best_v = acc;
                    best_i = gn;
                }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(best_v, off);
                uint  oi = simd_shuffle_down(best_i, off);
                if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
            }
            if (lane == 0u) {
                uint slot = m * n_tg.x + tgid.x;
                parts[slot].idx = best_i;
                parts[slot].val = best_v;
            }
        }
    }
}

template [[host_name("mma_qmm16_lmhead_max_f16x_unified")]] kernel void mma_qmm_lmhead_max_f16x_impl<2u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint2, uint2, uint, uint);

// ============================================================================
// GPU logit threshold compaction and sampled MTP drafting
// ============================================================================

// Stage 2 for sampled verify: reduces argmax_stage1 partials to row_max[row], zeroes cand_cnt[row]
// (and z_fixed_lo/hi[row] when FC_HAS_PENALTIES is enabled).
kernel void logit_max_stage2(
    const device ArgmaxOut* parts     [[buffer(0)]],
    device float*           row_max   [[buffer(1)]],
    device uint*            cand_cnt  [[buffer(2)]],
    constant VerifyCompactParams& p   [[buffer(3)]],
    device uint*            z_lo      [[buffer(4), function_constant(FC_HAS_PENALTIES)]],
    device uint*            z_hi      [[buffer(5), function_constant(FC_HAS_PENALTIES)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size                     [[threads_per_threadgroup]]
) {
    uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * p.n_parts;
    float best_v = -INFINITY;
    for (uint i = tid; i < p.n_parts; i += tg_size.x) {
        float v = pr[i].val;
        if (is_finite_f32(v) && v > best_v) best_v = v;
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        if (is_finite_f32(ov) && ov > best_v) best_v = ov;
    }
    threadgroup float s_v[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = (tg_size.x + 31u) >> 5;
    if (lane == 0u) s_v[sg] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < nsg) ? s_v[lane] : -INFINITY;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(m, off);
            if (is_finite_f32(ov) && ov > m) m = ov;
        }
        if (lane == 0u) {
            row_max[row] = m;
            cand_cnt[row] = 0u;
            if (FC_HAS_PENALTIES) {
                z_lo[row] = 0u;
                z_hi[row] = 0u;
            }
        }
    }
}

// Prep stage for models that already have per-row argmax IDs (e.g. Qwen4): reads row_max[row] from
// logits[row * V + argmax_ids[row]] and zeroes cand_cnt[row] (plus z_lo/z_hi when FC_HAS_PENALTIES).
kernel void v2_logit_compact_prep_argmax(
    const device float* logits     [[buffer(0)]],
    const device uint*  argmax_ids [[buffer(1)]],
    device float*       row_max    [[buffer(2)]],
    device uint*        cand_cnt   [[buffer(3)]],
    constant uint2&     vm         [[buffer(4)]], // x = V, y = M
    device uint*        z_lo       [[buffer(5), function_constant(FC_HAS_PENALTIES)]],
    device uint*        z_hi       [[buffer(6), function_constant(FC_HAS_PENALTIES)]],
    uint                tid        [[thread_position_in_grid]]
) {
    if (tid >= vm.y) return;
    const uint am = argmax_ids[tid];
    row_max[tid] = (am < vm.x) ? logits[(ulong)tid * vm.x + am] : -INFINITY;
    cand_cnt[tid] = 0u;
    if (FC_HAS_PENALTIES) {
        z_lo[tid] = 0u;
        z_hi[tid] = 0u;
    }
}

// Penalty-aware logit compaction specialized by FC_HAS_PENALTIES (slot 38).
// - FC_HAS_PENALTIES == false: 1-pass unpenalized fast path (cut = rm - margin).
// - FC_HAS_PENALTIES == true : reads 31 KB packed uint32 SeenBitset, computes exact post-penalty logits,
//   filters strictly against post-penalty cutoff, and accumulates relaxed-math-immune 64-bit unsigned
//   fixed-point Z_global (Q32.32, stored in z_fixed_lo/hi[row]).
kernel void v2_logit_compact_scan(
    const device float*           logits       [[buffer(0)]],
    const device float*           row_max      [[buffer(1)]],
    device LogitCand*             cands        [[buffer(2)]],
    device atomic_uint*           cand_cnt     [[buffer(3)]],
    constant PenaltyCompactParams& p           [[buffer(4)]],
    const device uint*            seen_bitset  [[buffer(5), function_constant(FC_HAS_PENALTIES)]],
    device atomic_uint*           z_fixed_lo   [[buffer(6), function_constant(FC_HAS_PENALTIES)]],
    device atomic_uint*           z_fixed_hi   [[buffer(7), function_constant(FC_HAS_PENALTIES)]],
    uint2 tgid                                 [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint2 tg_size                              [[threads_per_threadgroup]],
    uint2 n_tg                                 [[threadgroups_per_grid]]
) {
    constexpr uint LOCAL_CAP = 256u;
    threadgroup LogitCand   s_cands[LOCAL_CAP];
    threadgroup atomic_uint s_cnt;
    threadgroup uint        s_base[1];
    threadgroup ulong       s_z_sg[32];

    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.y;
    const float rm = row_max[row];
    const device float* lr = logits + (ulong)row * p.V;
    device LogitCand* cr = cands + (ulong)row * p.max_cands;
    const uint stride = tg_size.x * n_tg.x;
    const float rp = p.repeat_penalty;
    const float pp = p.presence_penalty;

    float cut = rm - p.margin;
    float rm_hi = rm;
    if (FC_HAS_PENALTIES) {
        const float rm_p = rm - abs(pp);
        if (rp > 1.0f) {
            cut = ((rm_p > 0.0f) ? (rm_p / rp) : (rm_p * rp)) - p.margin;
        } else if (rp > 0.0f && rp < 1.0f) {
            const float t = rm_p - p.margin;
            cut = min(t, (t > 0.0f) ? (t * rp) : (t / rp));
        } else {
            cut = rm_p - p.margin;
        }
        float boost_hi = rm - min(pp, 0.0f);
        if (rp > 0.0f && rp < 1.0f) {
            boost_hi = (boost_hi > 0.0f) ? (boost_hi / rp) : (boost_hi * rp);
        }
        rm_hi = max(rm, boost_hi);
    }

    ulong local_z_q32 = 0ul;
    if (is_finite_f32(rm)) {
        for (uint i = tgid.x * tg_size.x + tid; i < p.V; i += stride) {
            const float raw_v = lr[i];
            if (!is_finite_f32(raw_v)) continue;
            float eff_v = raw_v;
            if (FC_HAS_PENALTIES) {
                const uint widx = i >> 5u;
                const bool seen = (widx < p.seen_words) && (((seen_bitset[widx] >> (i & 31u)) & 1u) != 0u);
                if (seen) {
                    if (pp != 0.0f) eff_v -= pp;
                    if (rp != 1.0f) eff_v = (eff_v > 0.0f) ? (eff_v / rp) : (eff_v * rp);
                }
                if (eff_v >= cut && p.inv_temp > 0.0f) {
                    const float ex = exp(clamp((eff_v - rm_hi) * p.inv_temp, -40.0f, 0.0f));
                    if (is_finite_f32(ex) && ex > 0.0f) {
                        local_z_q32 += ulong(ex * 4294967296.0f);
                    }
                }
            }
            if (eff_v >= cut) {
                const uint local_slot = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (local_slot < LOCAL_CAP) {
                    s_cands[local_slot].val = raw_v;
                    s_cands[local_slot].id  = i;
                } else {
                    const uint slot = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
                    if (slot < p.max_cands) {
                        cr[slot].val = raw_v;
                        cr[slot].id  = i;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (FC_HAS_PENALTIES) {
        // Relaxed-math-immune 64-bit unsigned fixed-point reduction for Z_global (split uint2 for Metal 3.0 simd_shuffle).
        const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size.x + 31u) >> 5u;
        for (ushort off = 16; off > 0; off >>= 1) {
            const uint2 cur2 = uint2(uint(local_z_q32 & 0xFFFFFFFFul), uint(local_z_q32 >> 32u));
            const uint2 sh2 = simd_shuffle_down(cur2, off);
            local_z_q32 += (ulong(sh2.y) << 32u) | ulong(sh2.x);
        }
        if (lane == 0u) s_z_sg[sg] = local_z_q32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            ulong tg_z = 0ul;
            for (uint s = 0u; s < nsg; ++s) tg_z += s_z_sg[s];
            const uint lo = uint(tg_z & 0xFFFFFFFFul);
            const uint hi = uint(tg_z >> 32u);
            const uint prev_lo = atomic_fetch_add_explicit(&z_fixed_lo[row], lo, memory_order_relaxed);
            const uint carry = (prev_lo + lo < prev_lo) ? 1u : 0u;
            if (hi + carry != 0u) {
                atomic_fetch_add_explicit(&z_fixed_hi[row], hi + carry, memory_order_relaxed);
            }
        }
    }

    const uint n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), LOCAL_CAP);
    if (n > 0u) {
        if (tid == 0u) {
            s_base[0] = atomic_fetch_add_explicit(&cand_cnt[row], n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gbase = s_base[0];
        for (uint j = tid; j < n; j += tg_size.x) {
            const uint slot = gbase + j;
            if (slot < p.max_cands) {
                cr[slot] = s_cands[j];
            }
        }
    }
}

