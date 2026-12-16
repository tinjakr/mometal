// Shared recursive block-triangular 64x64 unit lower-triangular inversion (I + A)^{-1} in FP32
// for chunkwise extended-WY Gated DeltaNet kernels (4 simdgroups / 128 threads per threadgroup).
#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Multiplies 8 rows (row_off = 0 or 8) of 16x16 A by 16x16 B into 8x16 C. All FP32, stride 16.
__attribute__((always_inline)) inline void mometal_wy_mm8x16_f32(
    const threadgroup float* A,
    const threadgroup float* B,
    threadgroup float*       C,
    uint row_off,
    bool negate_out
) {
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = c0;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 8u) {
        simdgroup_float8x8 a0, b0, b1;
        simdgroup_load(a0, A + row_off * 16u + k, 16u);
        simdgroup_load(b0, B + k * 16u + 0u, 16u);
        simdgroup_load(b1, B + k * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(c0, a0, b0, c0);
        simdgroup_multiply_accumulate(c1, a0, b1, c1);
    }
    if (negate_out) {
        c0.thread_elements()[0] = -c0.thread_elements()[0];
        c0.thread_elements()[1] = -c0.thread_elements()[1];
        c1.thread_elements()[0] = -c1.thread_elements()[0];
        c1.thread_elements()[1] = -c1.thread_elements()[1];
    }
    simdgroup_store(c0, C + row_off * 16u + 0u, 16u);
    simdgroup_store(c1, C + row_off * 16u + 8u, 16u);
}

// C = A0 * B0, plus A1 * B1 when has_second. All matrices are 16x16 FP32, stride 16.
__attribute__((always_inline)) inline void mometal_wy_mm16x16_f32(
    const threadgroup float* A0,
    const threadgroup float* B0,
    const threadgroup float* A1,
    const threadgroup float* B1,
    threadgroup float*       C,
    bool has_second,
    bool negate_out
) {
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 8u) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A0 + 0u * 16u + k, 16u);
        simdgroup_load(a1, A0 + 8u * 16u + k, 16u);
        simdgroup_load(b0, B0 + k * 16u + 0u, 16u);
        simdgroup_load(b1, B0 + k * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
    if (has_second) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; k += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A1 + 0u * 16u + k, 16u);
            simdgroup_load(a1, A1 + 8u * 16u + k, 16u);
            simdgroup_load(b0, B1 + k * 16u + 0u, 16u);
            simdgroup_load(b1, B1 + k * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
    }
    if (negate_out) {
        c00.thread_elements()[0] = -c00.thread_elements()[0];
        c00.thread_elements()[1] = -c00.thread_elements()[1];
        c01.thread_elements()[0] = -c01.thread_elements()[0];
        c01.thread_elements()[1] = -c01.thread_elements()[1];
        c10.thread_elements()[0] = -c10.thread_elements()[0];
        c10.thread_elements()[1] = -c10.thread_elements()[1];
        c11.thread_elements()[0] = -c11.thread_elements()[0];
        c11.thread_elements()[1] = -c11.thread_elements()[1];
    }
    simdgroup_store(c00, C + 0u * 16u + 0u, 16u);
    simdgroup_store(c01, C + 0u * 16u + 8u, 16u);
    simdgroup_store(c10, C + 8u * 16u + 0u, 16u);
    simdgroup_store(c11, C + 8u * 16u + 8u, 16u);
}

// In-place recursive block-triangular inversion of a 64x64 unit lower-triangular (I + A) in FP32.
// sBlk[10][16][16] holds lower-triangular blocks: 0:(0,0), 1:(1,0), 2:(1,1), 3:(2,0), 4:(2,1),
// 5:(2,2), 6:(3,0), 7:(3,1), 8:(3,2), 9:(3,3). sTmp[4][16][16] is scratch. 4 SGs (128 threads).
__attribute__((always_inline)) inline void mometal_wy_invert_ut64_f32(
    threadgroup float* sBlk,
    threadgroup float* sTmp,
    uint sg,
    uint lane
) {
    // Step 1: each of the 4 SGs inverts one 16x16 diagonal block by forward substitution in FP32.
    const uint diag_ids[4] = {0u, 2u, 5u, 9u};
    threadgroup float* diag_blk = sBlk + diag_ids[sg] * 256u;
    const uint c = lane & 15u;
    float t_col[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 1u; r < 16u; ++r) {
        const float lr = (lane < 16u) ? diag_blk[r * 16u + c] : 0.0f;
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < r; ++k) {
            sum = fma(simd_shuffle(lr, k), t_col[k], sum);
        }
        if (lane < r) {
            const float val = -sum;
            t_col[r] = val;
            diag_blk[r * 16u + lane] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: merge 16 -> 32: T_{1,0} = -T_{1,1} B_{1,0} T_{0,0} and T_{3,2} = -T_{3,3} B_{3,2} T_{2,2}.
    if (sg < 2u) mometal_wy_mm8x16_f32(sBlk + 1u * 256u, sBlk + 0u * 256u, sTmp + 0u * 256u, (sg & 1u) * 8u, false);
    else         mometal_wy_mm8x16_f32(sBlk + 8u * 256u, sBlk + 5u * 256u, sTmp + 1u * 256u, (sg & 1u) * 8u, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) mometal_wy_mm8x16_f32(sBlk + 2u * 256u, sTmp + 0u * 256u, sBlk + 1u * 256u, (sg & 1u) * 8u, true);
    else         mometal_wy_mm8x16_f32(sBlk + 9u * 256u, sTmp + 1u * 256u, sBlk + 8u * 256u, (sg & 1u) * 8u, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3a: merge 32 -> 64: X = B_BL * T_TL into sTmp[0..3] (one SG per 16x16 block).
    if (sg == 0u)      mometal_wy_mm16x16_f32(sBlk + 3u * 256u, sBlk + 0u * 256u, sBlk + 4u * 256u, sBlk + 1u * 256u, sTmp + 0u * 256u, true,  false);
    else if (sg == 1u) mometal_wy_mm16x16_f32(sBlk + 4u * 256u, sBlk + 2u * 256u, nullptr,          nullptr,          sTmp + 1u * 256u, false, false);
    else if (sg == 2u) mometal_wy_mm16x16_f32(sBlk + 6u * 256u, sBlk + 0u * 256u, sBlk + 7u * 256u, sBlk + 1u * 256u, sTmp + 2u * 256u, true,  false);
    else               mometal_wy_mm16x16_f32(sBlk + 7u * 256u, sBlk + 2u * 256u, nullptr,          nullptr,          sTmp + 3u * 256u, false, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3b: T_BL = -T_BR * X, written into sBlk[{3, 4, 6, 7}].
    if (sg == 0u)      mometal_wy_mm16x16_f32(sBlk + 5u * 256u, sTmp + 0u * 256u, nullptr,          nullptr,          sBlk + 3u * 256u, false, true);
    else if (sg == 1u) mometal_wy_mm16x16_f32(sBlk + 5u * 256u, sTmp + 1u * 256u, nullptr,          nullptr,          sBlk + 4u * 256u, false, true);
    else if (sg == 2u) mometal_wy_mm16x16_f32(sBlk + 8u * 256u, sTmp + 0u * 256u, sBlk + 9u * 256u, sTmp + 2u * 256u, sBlk + 6u * 256u, true,  true);
    else               mometal_wy_mm16x16_f32(sBlk + 8u * 256u, sTmp + 1u * 256u, sBlk + 9u * 256u, sTmp + 3u * 256u, sBlk + 7u * 256u, true,  true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
