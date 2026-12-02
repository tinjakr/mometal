#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mometal_math.h"
#include "mometal_abi.h"
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Metal 4.0 (MTLLanguageVersion4_0) Q4_AFFINE_G64 Tiled Prefill GEMM Kernels
// Powered by mpp::tensor_ops::matmul2d (Apple10 / M5 GPU Neural Accelerators,
// with automatic Apple9 / M4 Metal 4 compatibility).
//
// Drop-in ABI equivalents of shaders/common.metal:
//   - qmm_q4_g64_tiled_f16x_m4            (replaces qmm_q4_g64_tiled_f16x)
//   - qmm_q4_g64_swiglu_f16x_m4           (replaces qmm_q4_g64_swiglu_f16x)
//   - qmm_q4_g64_tiled_lmhead_max_f16x_m4 (replaces qmm_q4_g64_tiled_lmhead_max_f16x)
//
// Identical buffer bindings, dispatch grids, TG size (128 = 4 simdgroups),
// QmmParams / ArgmaxOut structs, FC_Q4_ALIGNED16(30) specialization constant,
// and exact C-01 dequantization (never folds -1024.0h * sc_h in FP16).
//
// Plus direct half x uint4b variants (end of file) that skip the dequantized tile entirely:
//   - qmm_q4_g64_tiled_f16x_m4_u4   (tiled GEMM;        extra SX buffer at index 6)
//   - qmm_q4_g64_swiglu_f16x_m4_u4  (gate+up+SwiGLU;    extra SX buffer at index 9)
//   - m4_group_sums_f16x            (SX pre-pass)
// ============================================================================

constant bool FC_Q4_ALIGNED16 [[function_constant(30)]];

inline ushort q4_load_u16(const device uchar* base, ulong elem_idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (elem_idx << 1))));
}

inline uint q4_load_u32(const device uchar* base, ulong word_idx) {
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint*)(base + (word_idx << 2));
    }
    return as_type<uint>(uchar4(*(const device packed_uchar4*)(base + (word_idx << 2))));
}

inline uint2 q4_load_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint2*)p;
    }
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    return uint2(w0, w1);
}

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

inline uint4 q4_load_u32x4_tail(const device uchar* base, ulong w_row, uint wi, uint KW) {
    return uint4(
        (wi + 0u < KW) ? q4_load_u32(base, w_row + wi + 0u) : 0u,
        (wi + 1u < KW) ? q4_load_u32(base, w_row + wi + 1u) : 0u,
        (wi + 2u < KW) ? q4_load_u32(base, w_row + wi + 2u) : 0u,
        (wi + 3u < KW) ? q4_load_u32(base, w_row + wi + 3u) : 0u);
}

// Helper: load 32 contiguous FP16 activations for one thread into threadgroup half4[8]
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

// Helper: load & C-01-dequantize 32 Q4 nibbles (1 uint4 = 1/2 group-64) into threadgroup half4[8]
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
            // Exact C-01 dequant: subtract 1024.0h BEFORE multiplying by sc_h!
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
// 1. qmm_q4_g64_tiled_f16x_m4 (BM=64, BN=64, BK=64, 16,384 B exact, 4 SGs)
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
    // Column-blocked L2 tile swizzling (GROUP_M=8)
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

    // 16,384 bytes exact (8,192 + 8,192) -> fits 2 TGs/core on 32 KiB TG SRAM
    threadgroup half sA[64][64];
    threadgroup half sB[64][64];

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (2 threads/row x 32 elems = 64)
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
// 2. qmm_q4_g64_swiglu_f16x_m4 (BM=64, BN=32, BK=64, 16,384 B exact, 4 SGs)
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

    // 16,384 bytes exact (8,192 + 4,096 + 4,096) -> fits 2 TGs/core on 32 KiB TG SRAM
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
// 3. qmm_q4_g64_tiled_lmhead_max_f16x_m4 (BM=64, BN=64, BK=64, 16,384 B exact)
//    Single-pass fused Q4 LM-head + per-64-column row argmax (0 extra SRAM!)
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

    // 16,384 bytes exact: sA[64][64] + sB[64][64] during GEMM, aliased to sOut[64][64] FP32 in epilogue!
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

    // Store FP32 tile into dead sMem (layout-independent across Apple9 & Apple10!) and reduce 2 lanes/row.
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
    // Adjacent lanes (2*r_loc, 2*r_loc+1) are always in the same simdgroup -> 1 warp shuffle, 0 extra barriers!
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
// Direct half x uint4b GEMMs (Apple10 / M5 GPU Neural Accelerators)
//
// The Q4 payload is consumed straight from device memory as a uint4b tensor: no dequantized threadgroup
// tile and no barriers in the K loop. MLX affine quantization (w = q*s + b, one (s, b) per row per 64
// columns) is applied algebraically:
//
//   Y[m,n] = sum_g s[n,g] * (X[m, g] . q[n, g])  +  sum_g b[n,g] * SX[m,g],     SX[m,g] = sum_{k in g} X[m,k]
//
//   * per group g: matmul2d(half x uint4b -> fp32) on a 64(M) x 128(N) x 64(K) tile, then one fp32 fma per
//     output element with the scale (per-thread state: one accumulator + one 32-bit index per element;
//     more than ~3 registers per element spills and is ~20x slower);
//   * the bias term is a small (fp32 x bfloat) matmul per tile over K/64 columns (see M4U_ADD_BIAS).
//
// SX comes from the m4_group_sums_f16x pre-pass (host binds it at the last buffer index).
// Host requirements: K % 64 == 0, N % 128 == 0. W / scales / biases may sit at any byte offset. Exact to ~5e-7 relative vs fp64 (fp32 scale/bias, integer partial sums).
// ============================================================================

// SX[m, g] = sum of X[m, 64g .. 64g+63] in fp32.  dispatchThreads(K/64, M).
kernel void m4_group_sums_f16x(
    const device half*  X  [[buffer(0)]],
    device float*       SX [[buffer(1)]],
    constant QmmParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint KG = p.K >> 6;
    if (gid.x >= KG || gid.y >= p.M) return;
    const device half4* xp = (const device half4*)(X + (ulong)gid.y * p.K + gid.x * 64u);
    float4 s = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) s += float4(xp[i]);
    SX[(ulong)gid.y * KG + gid.x] = s.x + s.y + s.z + s.w;
}

constant uint M4U_BM  = 64u;
constant uint M4U_BN  = 128u;
constant uint M4U_NSG = 8u;     // 256 threads
constant uint M4U_CAP = 32u;    // cooperative tensor per-thread capacity for 64x128 on 256 threads

using M4U_TXd = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using M4U_TWd = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;
using M4U_TSd = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using M4U_TBt = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

// One Q4 matrix: acc[i] += sum_g s[n_i, g] * (X_g . q_g)[i]   (cP is scratch, overwritten every step)
#define M4U_ACCUMULATE(OP, TX, TW, CP, ACC, SIDX, S_PTR)                                             \
    for (uint g = 0; g < KG; ++g) {                                                                  \
        auto tB = TW.template slice<64, M4U_BN>(int(g * 64u), int(n0));                              \
        if (full_m) {                                                                                \
            auto tA = TX.template slice<64, M4U_BM>(int(g * 64u), int(m0));                          \
            OP.run(tA, tB, CP);                                                                      \
        } else {                                                                                     \
            auto tA = TX.slice(int(g * 64u), int(m0)); /* dynamic extents: bounds-checked M edge */  \
            OP.run(tA, tB, CP);                                                                      \
        }                                                                                            \
        for (uint i = 0; i < M4U_CAP; ++i) {                                                         \
            ACC[i] = fma(bf16_to_f32(q4_load_u16(S_PTR, (ulong)SIDX[i] + g)), CP[i], ACC[i]);        \
        }                                                                                            \
    }

// Bias term for one Q4 matrix: ACC[i] += sum_g b[n_i, g] * SX[m_i, g].
// The bias rows are staged into threadgroup memory 64 groups at a time with byte-safe loads (MLX
// safetensors place scales/biases at arbitrary, often odd, byte offsets, which a device bfloat tensor
// cannot address), multiplied by the SX tile with matmul2d, and the result is moved into the main
// accumulators through the same 32 KB scratch (the two ops' cooperative layouts may differ).
#define M4U_ADD_BIAS(BOP, B_PTR, CB, CP, ACC)                                                        \
    {                                                                                                \
        threadgroup ushort* stage = (threadgroup ushort*)sScratch;      /* [BN][64] bf16 bits */      \
        const uint capb = CB.get_capacity();                                                         \
        for (uint i = 0; i < capb; ++i) {                                                            \
            if (CB.is_valid_element(uint16_t(i))) CB[i] = 0.0f;                                      \
        }                                                                                            \
        const uint brow = tid >> 1, bpart = (tid & 1u) * 32u;          /* 2 threads per bias row */   \
        for (uint c0 = 0; c0 < KG; c0 += 64u) {                                                      \
            const uint cw = min(64u, KG - c0);                                                       \
            for (uint j = bpart; j < bpart + 32u; ++j) {                                             \
                stage[brow * 64u + j] = (j < cw)                                                     \
                    ? q4_load_u16(B_PTR, (ulong)(n0 + brow) * KG + c0 + j) : ushort(0);              \
            }                                                                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
            M4U_TSd sA((device float*)SX + (ulong)m0 * KG + c0,                                      \
                       dextents<int32_t, 2>(int(cw), int(p.M - m0)), array<int32_t, 2>{1, int(KG)}); \
            M4U_TBt sB((threadgroup bfloat*)stage,                                                   \
                       dextents<int32_t, 2>(int(cw), int(M4U_BN)), array<int32_t, 2>{1, 64});        \
            BOP.run(sA, sB, CB);                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
        }                                                                                            \
        for (uint i = 0; i < capb; ++i) {                                                            \
            if (!CB.is_valid_element(uint16_t(i))) continue;                                         \
            auto bi = CB.get_multidimensional_index(uint16_t(i));                                    \
            sScratch[uint(bi[1]) * M4U_BN + uint(bi[0])] = CB[i];                                    \
        }                                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
        for (uint i = 0; i < M4U_CAP; ++i) {                                                         \
            auto pi = CP.get_multidimensional_index(uint16_t(i));                                    \
            ACC[i] += sScratch[uint(pi[1]) * M4U_BN + uint(pi[0])];                                  \
        }                                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
    }

// Drop-in for qmm_q4_g64_tiled_f16x_m4 with SX at buffer 6.  Grid: (N/128, ceil(M/64)), 256 threads.
kernel void qmm_q4_g64_tiled_f16x_m4_u4(
    const device uchar*  W  [[buffer(0)]],
    const device uchar*  S  [[buffer(1)]],
    const device uchar*  B  [[buffer(2)]],
    const device half*   X  [[buffer(3)]],
    device float*        Y  [[buffer(4)]],
    constant QmmParams&  p  [[buffer(5)]],
    const device float*  SX [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
    const uint m0 = tgid.y * M4U_BM, n0 = tgid.x * M4U_BN;
    if (m0 >= p.M || n0 + M4U_BN > p.N || p.K == 0u) return;
    const uint KG = p.K >> 6;
    const bool full_m = (m0 + M4U_BM) <= p.M;
    threadgroup float sScratch[M4U_BM * M4U_BN];   // 32 KB: bias staging, then bias -> accumulator transfer

    constexpr auto desc = matmul2d_descriptor(M4U_BM, M4U_BN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    constexpr auto bdesc = matmul2d_descriptor(M4U_BM, M4U_BN, static_cast<int>(dynamic_extent), false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<M4U_NSG>> op;
    matmul2d<bdesc, execution_simdgroups<M4U_NSG>> bop;
    M4U_TXd tX((device half*)X, dextents<int32_t, 2>(p.K, p.M));
    M4U_TWd tW((device uchar*)W, dextents<int32_t, 2>(p.K, p.N));
    auto cP = op.template get_destination_cooperative_tensor<decltype(tX.template slice<64, M4U_BM>(0, 0)),
                                                             decltype(tW.template slice<64, M4U_BN>(0, 0)), float>();
    auto cB = bop.template get_destination_cooperative_tensor<M4U_TSd, M4U_TBt, float>();
    float acc[M4U_CAP];
    uint sidx[M4U_CAP];
    for (uint i = 0; i < M4U_CAP; ++i) {
        acc[i] = 0.0f;
        auto idx = cP.get_multidimensional_index(uint16_t(i));   // (n, m) in destination coordinates
        sidx[i] = (n0 + uint(idx[0])) * KG;
    }
    M4U_ACCUMULATE(op, tX, tW, cP, acc, sidx, S)
    M4U_ADD_BIAS(bop, B, cB, cP, acc)

    for (uint i = 0; i < M4U_CAP; ++i) {
        auto idx = cP.get_multidimensional_index(uint16_t(i));
        const uint om = m0 + uint(idx[1]);
        if (om >= p.M) continue;
        device float* yp = Y + (ulong)om * p.N + (n0 + uint(idx[0]));
        *yp = p.add_residual ? (*yp + acc[i]) : acc[i];
    }
}

// Drop-in for qmm_q4_g64_swiglu_f16x_m4 (fused gate + up + SwiGLU -> FP16 Y) with SX at buffer 9.
// Grid: (N/128, ceil(M/64)), 256 threads.
kernel void qmm_q4_g64_swiglu_f16x_m4_u4(
    const device uchar*  Wg [[buffer(0)]],
    const device uchar*  Sg [[buffer(1)]],
    const device uchar*  Bg [[buffer(2)]],
    const device uchar*  Wu [[buffer(3)]],
    const device uchar*  Su [[buffer(4)]],
    const device uchar*  Bu [[buffer(5)]],
    const device half*   X  [[buffer(6)]],
    device half*         Y  [[buffer(7)]],
    constant QmmParams&  p  [[buffer(8)]],
    const device float*  SX [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
    const uint m0 = tgid.y * M4U_BM, n0 = tgid.x * M4U_BN;
    if (m0 >= p.M || n0 + M4U_BN > p.N || p.K == 0u) return;
    const uint KG = p.K >> 6;
    const bool full_m = (m0 + M4U_BM) <= p.M;
    threadgroup float sScratch[M4U_BM * M4U_BN];   // 32 KB: bias staging, then bias -> accumulator transfer

    constexpr auto desc = matmul2d_descriptor(M4U_BM, M4U_BN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    constexpr auto bdesc = matmul2d_descriptor(M4U_BM, M4U_BN, static_cast<int>(dynamic_extent), false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<M4U_NSG>> op;
    matmul2d<bdesc, execution_simdgroups<M4U_NSG>> bop;
    M4U_TXd tX((device half*)X, dextents<int32_t, 2>(p.K, p.M));
    M4U_TWd tWg((device uchar*)Wg, dextents<int32_t, 2>(p.K, p.N));
    M4U_TWd tWu((device uchar*)Wu, dextents<int32_t, 2>(p.K, p.N));
    auto cP = op.template get_destination_cooperative_tensor<decltype(tX.template slice<64, M4U_BM>(0, 0)),
                                                             decltype(tWg.template slice<64, M4U_BN>(0, 0)), float>();
    auto cB = bop.template get_destination_cooperative_tensor<M4U_TSd, M4U_TBt, float>();
    float accg[M4U_CAP], accu[M4U_CAP];
    uint sidx[M4U_CAP];
    for (uint i = 0; i < M4U_CAP; ++i) {
        accg[i] = 0.0f;
        accu[i] = 0.0f;
        auto idx = cP.get_multidimensional_index(uint16_t(i));
        sidx[i] = (n0 + uint(idx[0])) * KG;
    }
    M4U_ACCUMULATE(op, tX, tWg, cP, accg, sidx, Sg)
    M4U_ACCUMULATE(op, tX, tWu, cP, accu, sidx, Su)
    M4U_ADD_BIAS(bop, Bg, cB, cP, accg)
    M4U_ADD_BIAS(bop, Bu, cB, cP, accu)

    for (uint i = 0; i < M4U_CAP; ++i) {
        auto idx = cP.get_multidimensional_index(uint16_t(i));
        const uint om = m0 + uint(idx[1]);
        if (om >= p.M) continue;
        Y[(ulong)om * p.N + (n0 + uint(idx[0]))] = clamp_f16(silu_f32(accg[i]) * accu[i]);
    }
}
