#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mometal_math.h"
#include "mometal_abi.h"
#include "mometal_q4.h"
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Metal 4 (MTLLanguageVersion4_0) Q4_AFFINE_G64 tiled prefill GEMM kernels,
// built on mpp::tensor_ops::matmul2d.
//
// Each kernel can stand in for its counterpart in shaders/common.metal:
//   - qmm_q4_g64_tiled_f16x_m4            (qmm_q4_g64_tiled_f16x)
//   - qmm_q4_g64_swiglu_f16x_m4           (qmm_q4_g64_swiglu_f16x)
//   - qmm_q4_g64_tiled_lmhead_max_f16x_m4 (qmm_q4_g64_tiled_lmhead_max_f16x)
//
// Buffer bindings, dispatch grids, threadgroup size (128 = 4 simdgroups), QmmParams
// and ArgmaxOut, and the FC_Q4_ALIGNED16 (30) function constant are the same.
// ============================================================================

inline uint4 q4_load_u32x4(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint4*)p;
    }
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    uint w2 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8)));
    uint w3 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12)));
    return uint4(w0, w1, w2, w3);
}

// Loads 32 consecutive FP16 activations into a threadgroup half4[8], zero past K.
inline void m4_load_x32(
    const device half* x_base,
    threadgroup half4* sa_dst,
    uint               k_a,
    uint               K,
    bool               gm_ok
) {
    if (gm_ok && k_a + 32u <= K && (K & 3u) == 0u) {
        const device half4* xp = (const device half4*)(x_base + k_a);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sa_dst[i] = xp[i];
    } else if (gm_ok && k_a < K) {
        const device half* xp = x_base + k_a;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint b0 = k_a + i * 4u;
            sa_dst[i] = half4(
                (b0 + 0u < K) ? xp[i * 4u + 0u] : half(0.0h),
                (b0 + 1u < K) ? xp[i * 4u + 1u] : half(0.0h),
                (b0 + 2u < K) ? xp[i * 4u + 2u] : half(0.0h),
                (b0 + 3u < K) ? xp[i * 4u + 3u] : half(0.0h));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sa_dst[i] = half4(0.0h);
    }
}

// Dequantizes 32 Q4 nibbles (one uint4, half of a 64-wide group) into a threadgroup half4[8].
inline void m4_dequant_w32(
    const device uchar* W,
    const device uchar* S,
    const device uchar* B,
    threadgroup half4*  sb_dst,
    ulong               w_row,
    ulong               s_row,
    uint                k0,
    uint                h_idx,
    uint                KW,
    uint                K,
    bool                gn_ok
) {
    const uint k_b = k0 + h_idx * 32u;
    if (gn_ok && k_b < K) {
        const uint g  = k0 >> 6;
        const uint wi = (k0 >> 3) + h_idx * 4u;
        const half2 sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
        const half2 bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
        const uint4 uq = (k_b + 32u <= K)
            ? q4_load_u32x4(W, w_row + wi)
            : q4_load_u32x4_tail(W, w_row, wi, KW);
        const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            const uint u = ws[w];
            // Subtract 1024.0h before multiplying by sc_h; folding it into the bias would round in FP16.
            const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            half4 v0 = half4(h0.x, h1.x, h2.x, h3.x);
            half4 v1 = half4(h0.y, h1.y, h2.y, h3.y);
            if (k_b + w * 8u + 8u > K) {
                const uint kb = k_b + w * 8u;
                v0 = half4((kb + 0u < K) ? v0.x : half(0.0h), (kb + 1u < K) ? v0.y : half(0.0h),
                           (kb + 2u < K) ? v0.z : half(0.0h), (kb + 3u < K) ? v0.w : half(0.0h));
                v1 = half4((kb + 4u < K) ? v1.x : half(0.0h), (kb + 5u < K) ? v1.y : half(0.0h),
                           (kb + 6u < K) ? v1.z : half(0.0h), (kb + 7u < K) ? v1.w : half(0.0h));
            }
            sb_dst[w * 2u + 0u] = v0;
            sb_dst[w * 2u + 1u] = v1;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
    }
}

// ============================================================================
// qmm_q4_g64_tiled_f16x_m4 (BM=64, BN=64, BK=64, 16,384 bytes, 4 simdgroups)
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    // Tile swizzle: GROUP_M = 8 consecutive threadgroups share one weight tile.
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 8,192 + 8,192 = 16,384 bytes of threadgroup memory.
    threadgroup half sA[64][64];
    threadgroup half sB[64][64];

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (2 threads per row, 32 elements each)
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 64>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32(W, S, B, sb_dst, w_row, s_row, k0, h_idx, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                const ulong off = (ulong)gm * p.N + gn;
                const float v = cT[i];
                Y[off] = p.add_residual ? (Y[off] + v) : v;
            }
        }
    }
}

// ============================================================================
// qmm_q4_g64_swiglu_f16x_m4 (BM=64, BN=32, BK=64, 16,384 bytes, 4 simdgroups)
//    Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_swiglu_f16x_m4(
    const device uchar*  Wg    [[buffer(0)]],
    const device uchar*  Sg    [[buffer(1)]],
    const device uchar*  Bg    [[buffer(2)]],
    const device uchar*  Wu    [[buffer(3)]],
    const device uchar*  Su    [[buffer(4)]],
    const device uchar*  Bu    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device half*         Y     [[buffer(7)]],
    constant QmmParams&  p     [[buffer(8)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 32u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 8,192 + 4,096 + 4,096 = 16,384 bytes of threadgroup memory.
    threadgroup half sA[64][64];
    threadgroup half sBg[32][64];
    threadgroup half sBu[32][64];

    const uint ar    = tid >> 1;      // 0..63
    const uint ah    = tid & 1u;      // 0..1
    const uint ac    = ah * 32u;      // 0 or 32
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    const bool is_u  = (tid >= 64u);
    const uint btid  = tid & 63u;
    const uint br    = btid >> 1;     // 0..31
    const uint bh    = btid & 1u;     // 0..1
    const uint bc    = bh * 32u;      // 0 or 32
    const uint gn_ld = n0 + br;
    const bool gn_ok = gn_ld < p.N;
    const device uchar* Wp = is_u ? Wu : Wg;
    const device uchar* Sp = is_u ? Su : Sg;
    const device uchar* Bp = is_u ? Bu : Bg;
    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
    threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[br][bc] : &sBg[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 64, 64>());
    tB_t tBg(&sBg[0][0], extents<int32_t, 64, 32>());
    tB_t tBu(&sBu[0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            agT[i] = 0.0f;
            auT[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + ac, p.K, gm_ok);
        m4_dequant_w32(Wp, Sp, Bp, sb_dst, w_row, s_row, k0, bh, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, agT);
        op.run(tA, tBu, auT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                Y[(ulong)gm * p.N + gn] = clamp_f16(silu_f32(agT[i]) * auT[i]);
            }
        }
    }
}

// ============================================================================
// qmm_q4_g64_tiled_lmhead_max_f16x_m4 (BM=64, BN=64, BK=64, 16,384 bytes)
//    Q4 LM head fused with a row argmax per 64-column tile, in the GEMM's tile memory.
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_lmhead_max_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes: sA[64][64] and sB[64][64] during the GEMM, then reused as sOut[64][64] FP32 for the argmax.
    threadgroup uint4 sMem[1024];
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 64u * 64u;

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(sA + r_loc * 64u + c_blk);
    threadgroup half4* sb_dst = (threadgroup half4*)(sB + r_loc * 64u + c_blk);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(sA, extents<int32_t, 64, 64>());
    tB_t tB(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32(W, S, B, sb_dst, w_row, s_row, k0, h_idx, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    // Store the FP32 tile into sMem, free after the GEMM, for a layout that does not depend on the device.
    // Two threads then reduce each row.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using tO_t = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>;
    tO_t tO((threadgroup float*)sMem, extents<int32_t, 64, 64>());
    cT.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut = (threadgroup float*)sMem;
    const uint gm = m0 + r_loc;
    float bv = -INFINITY;
    uint  bi = 0u;
    if (gm < p.M) {
        const uint col_base = h_idx * 32u;
        threadgroup float* row_ptr = sOut + r_loc * 64u + col_base;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) {
            const uint gn = n0 + col_base + c;
            if (gn < p.N) {
                const float v = row_ptr[c];
                if (is_finite_f32(v) && (v > bv || (v == bv && gn < bi))) {
                    bv = v;
                    bi = gn;
                }
            }
        }
    }
    // Threads 2*r_loc and 2*r_loc+1 share a simdgroup, so one simd_shuffle_xor merges them without a barrier.
    const float ov = simd_shuffle_xor(bv, 1);
    const uint  oi = simd_shuffle_xor(bi, 1);
    if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
    }
    if (h_idx == 0u && gm < p.M) {
        parts[(ulong)gm * n_tg.x + n_tile] = ArgmaxOut{bi, bv};
    }
}

// ============================================================================
// Metal 4 Vision Tower BF16 GEMM (BM=32, BN=32, 2 simdgroups = 64 threads).
// Direct device tensor -> mpp::tensor_ops::matmul2d (zero TG copy, GROUP_M=8 swizzle).
// Requires W aligned to >= 4 bytes (callers fall back to vis_bf16_gemm_f16x otherwise).
// FC_VIS_M4_ACT (31): 0=none (FP32 out), 1=gelu_tanh (BF16 out), 2=gelu_exact (BF16 out).
// ============================================================================
constant uint FC_VIS_M4_ACT [[function_constant(31)]];

struct VisM4GemmParams {
    uint M;
    uint N;
    uint K;
    uint add_residual;
    uint has_bias;
};

inline float vis_m4_load_bf16_f32(const device uchar* base, ulong idx) {
    const device uchar* p = base + (idx << 1);
    return bf16_to_f32(as_type<ushort>(uchar2(*(const device packed_uchar2*)p)));
}

inline float vis_m4_gelu_tanh(float v) {
    float inner = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    return 0.5f * v * (1.0f + tanh(inner));
}

inline float vis_m4_gelu_exact(float v) {
    float ax = fabs(v * 0.7071067811865475f);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * exp(-ax * ax);
    return 0.5f * v * (1.0f + ((v >= 0.0f) ? r : -r));
}

kernel void vis_bf16_gemm_m4(
    device bfloat*             W     [[buffer(0)]],
    const device uchar*        bias  [[buffer(1)]],
    device bfloat*             X     [[buffer(2)]],
    device uchar*              Y_raw [[buffer(3)]],
    constant VisM4GemmParams&  p     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint2 n_tg                       [[threadgroups_per_grid]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const int m0 = int(m_tile * 32u);
    const int n0 = int(n_tile * 32u);
    if (m0 >= int(p.M) || n0 >= int(p.N) || p.K == 0u) return;

    auto tA_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB_full = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int(p.K), int(p.N)));
    auto sA = tA_full.slice(0, m0);
    auto sB = tB_full.slice(0, n0);

    constexpr auto desc = matmul2d_descriptor(
        32, 32, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, cT);

    const uint act = is_function_constant_defined(FC_VIS_M4_ACT) ? FC_VIS_M4_ACT : 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = uint(n0) + uint(idx[0]);
            const uint gm = uint(m0) + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                const ulong off = (ulong)gm * p.N + gn;
                float v = cT[i] + (p.has_bias ? vis_m4_load_bf16_f32(bias, gn) : 0.0f);
                if (act == 1u) {
                    ((device bfloat*)Y_raw)[off] = bfloat(vis_m4_gelu_tanh(v));
                } else if (act == 2u) {
                    ((device bfloat*)Y_raw)[off] = bfloat(vis_m4_gelu_exact(v));
                } else {
                    device float* yf = (device float*)Y_raw;
                    yf[off] = p.add_residual ? (yf[off] + v) : v;
                }
            }
        }
    }
}
