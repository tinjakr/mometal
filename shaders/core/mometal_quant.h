// Unified MLX affine dynamic-bit unpacking primitives for offline Metal TFC shaders.
// Supports bits in {3, 4, 5, 6, 8} and group_size in {32, 64, 128}, plus unquantized BF16/F16.
// All bit-width / group-size branches are constant-folded by AIR specialization when `code`
// originates from FC_QUANT_SCHEME. Uniform Q4_G64 (`code == 0u`) preserves the exact upstream
// fast paths with zero extra instructions.
#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_load.h"
#include "mometal_quant_scheme.h"

using namespace metal;

// Safe unaligned scalar loads at arbitrary byte offsets (for non-4B-aligned packed chunks / mmap offsets).
inline ushort tfc_ld_u16_b(const device uchar* p) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)p));
}
inline uint tfc_ld_u32_b(const device uchar* p) {
    return as_type<uint>(uchar4(*(const device packed_uchar4*)p));
}
inline uint2 tfc_ld_u32x2_b(const device uchar* p, bool aligned) {
    if (aligned) return *(const device uint2*)p;
    return uint2(tfc_ld_u32_b(p), tfc_ld_u32_b(p + 4u));
}
inline uint4 tfc_ld_u32x4_b(const device uchar* p, bool aligned) {
    if (aligned) return *(const device uint4*)p;
    return uint4(tfc_ld_u32_b(p), tfc_ld_u32_b(p + 4u), tfc_ld_u32_b(p + 8u), tfc_ld_u32_b(p + 12u));
}

// ----------------------------------------------------------------------------
// 1. Unpack 16 contiguous elements at element offset `k_elem` (multiple of 16)
//    into four half4 vectors q[0..3] containing exact integer codes (0..2^b-1),
//    or exact half weights for BF16/F16 unquantized tensors.
//    Every multiple of 16 elements is byte-aligned: byte_off = (k_elem * bits) >> 3 = 2 * bits * (k_elem >> 4).
// ----------------------------------------------------------------------------
inline void tfc_unpack16_codes_h4(
    const device uchar* row_w, uint k_elem, uint code, bool aligned,
    thread half4& q0, thread half4& q1, thread half4& q2, thread half4& q3
) {
    const uint bc = qscheme_bits_code(code);
    if (bc == QSCHEME_BITS_Q4) {
        const uint2 w = tfc_ld_u32x2_b(row_w + (ulong(k_elem) >> 1u), aligned);
        const half2 a0 = as_type<half2>(( w.x         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 a1 = as_type<half2>(((w.x >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 a2 = as_type<half2>(((w.x >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 a3 = as_type<half2>(((w.x >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        q0 = half4(a0.x, a1.x, a2.x, a3.x);
        q1 = half4(a0.y, a1.y, a2.y, a3.y);
        const half2 b0 = as_type<half2>(( w.y         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 b1 = as_type<half2>(((w.y >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 b2 = as_type<half2>(((w.y >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 b3 = as_type<half2>(((w.y >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        q2 = half4(b0.x, b1.x, b2.x, b3.x);
        q3 = half4(b0.y, b1.y, b2.y, b3.y);
    } else if (bc == QSCHEME_BITS_Q8) {
        const uint4 w = tfc_ld_u32x4_b(row_w + ulong(k_elem), aligned);
        q0 = half4(as_type<uchar4>(w.x));
        q1 = half4(as_type<uchar4>(w.y));
        q2 = half4(as_type<uchar4>(w.z));
        q3 = half4(as_type<uchar4>(w.w));
    } else if (bc == QSCHEME_BITS_Q6) {
        // 16 * 6 = 96 bits = 12 bytes = 3 uint32 words
        const device uchar* p = row_w + ((ulong(k_elem) * 6ul) >> 3u);
        const uint w0 = tfc_ld_u32_b(p);
        const uint w1 = tfc_ld_u32_b(p + 4u);
        const uint w2 = tfc_ld_u32_b(p + 8u);
        const uint hi0 = w1 & 0xFFFFu;
        q0 = half4(half(w0 & 63u), half((w0 >> 6u) & 63u), half((w0 >> 12u) & 63u), half((w0 >> 18u) & 63u));
        q1 = half4(half((w0 >> 24u) & 63u), half(((w0 >> 30u) | (hi0 << 2u)) & 63u), half((hi0 >> 4u) & 63u), half((hi0 >> 10u) & 63u));
        const uint lo1 = (w1 >> 16u) | (w2 << 16u);
        const uint hi1 = w2 >> 16u;
        q2 = half4(half(lo1 & 63u), half((lo1 >> 6u) & 63u), half((lo1 >> 12u) & 63u), half((lo1 >> 18u) & 63u));
        q3 = half4(half((lo1 >> 24u) & 63u), half(((lo1 >> 30u) | (hi1 << 2u)) & 63u), half((hi1 >> 4u) & 63u), half((hi1 >> 10u) & 63u));
    } else if (bc == QSCHEME_BITS_Q5) {
        // 16 * 5 = 80 bits = 10 bytes = 5 ushorts
        const device uchar* p = row_w + ((ulong(k_elem) * 5ul) >> 3u);
        const uint s0 = uint(tfc_ld_u16_b(p));
        const uint s1 = uint(tfc_ld_u16_b(p + 2u));
        const uint s2 = uint(tfc_ld_u16_b(p + 4u));
        const uint s3 = uint(tfc_ld_u16_b(p + 6u));
        const uint s4 = uint(tfc_ld_u16_b(p + 8u));
        const uint lo0 = s0 | (s1 << 16u);
        const uint hi0 = s2 & 0xFFu;
        q0 = half4(half(lo0 & 31u), half((lo0 >> 5u) & 31u), half((lo0 >> 10u) & 31u), half((lo0 >> 15u) & 31u));
        q1 = half4(half((lo0 >> 20u) & 31u), half((lo0 >> 25u) & 31u), half(((lo0 >> 30u) | (hi0 << 2u)) & 31u), half((hi0 >> 3u) & 31u));
        const uint lo1 = (s2 >> 8u) | (s3 << 8u) | ((s4 & 0xFFu) << 24u);
        const uint hi1 = s4 >> 8u;
        q2 = half4(half(lo1 & 31u), half((lo1 >> 5u) & 31u), half((lo1 >> 10u) & 31u), half((lo1 >> 15u) & 31u));
        q3 = half4(half((lo1 >> 20u) & 31u), half((lo1 >> 25u) & 31u), half(((lo1 >> 30u) | (hi1 << 2u)) & 31u), half((hi1 >> 3u) & 31u));
    } else if (bc == QSCHEME_BITS_Q3) {
        // 16 * 3 = 48 bits = 6 bytes = 3 ushorts
        const device uchar* p = row_w + ((ulong(k_elem) * 3ul) >> 3u);
        const uint s0 = uint(tfc_ld_u16_b(p));
        const uint s1 = uint(tfc_ld_u16_b(p + 2u));
        const uint s2 = uint(tfc_ld_u16_b(p + 4u));
        const uint v0 = s0 | ((s1 & 0xFFu) << 16u);
        const uint v1 = (s1 >> 8u) | (s2 << 8u);
        q0 = half4(half(v0 & 7u), half((v0 >> 3u) & 7u), half((v0 >> 6u) & 7u), half((v0 >> 9u) & 7u));
        q1 = half4(half((v0 >> 12u) & 7u), half((v0 >> 15u) & 7u), half((v0 >> 18u) & 7u), half((v0 >> 21u) & 7u));
        q2 = half4(half(v1 & 7u), half((v1 >> 3u) & 7u), half((v1 >> 6u) & 7u), half((v1 >> 9u) & 7u));
        q3 = half4(half((v1 >> 12u) & 7u), half((v1 >> 15u) & 7u), half((v1 >> 18u) & 7u), half((v1 >> 21u) & 7u));
    } else if (bc == QSCHEME_BITS_BF16) {
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        const uint a0 = tfc_ld_u32_b(p),       a1 = tfc_ld_u32_b(p + 4u);
        const uint a2 = tfc_ld_u32_b(p + 8u),  a3 = tfc_ld_u32_b(p + 12u);
        const uint a4 = tfc_ld_u32_b(p + 16u), a5 = tfc_ld_u32_b(p + 20u);
        const uint a6 = tfc_ld_u32_b(p + 24u), a7 = tfc_ld_u32_b(p + 28u);
        q0 = half4(half(as_type<float>(a0 << 16u)), half(as_type<float>(a0 & 0xFFFF0000u)),
                   half(as_type<float>(a1 << 16u)), half(as_type<float>(a1 & 0xFFFF0000u)));
        q1 = half4(half(as_type<float>(a2 << 16u)), half(as_type<float>(a2 & 0xFFFF0000u)),
                   half(as_type<float>(a3 << 16u)), half(as_type<float>(a3 & 0xFFFF0000u)));
        q2 = half4(half(as_type<float>(a4 << 16u)), half(as_type<float>(a4 & 0xFFFF0000u)),
                   half(as_type<float>(a5 << 16u)), half(as_type<float>(a5 & 0xFFFF0000u)));
        q3 = half4(half(as_type<float>(a6 << 16u)), half(as_type<float>(a6 & 0xFFFF0000u)),
                   half(as_type<float>(a7 << 16u)), half(as_type<float>(a7 & 0xFFFF0000u)));
    } else { // QSCHEME_BITS_F16
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        q0 = as_type<half4>(uint2(tfc_ld_u32_b(p),       tfc_ld_u32_b(p + 4u)));
        q1 = as_type<half4>(uint2(tfc_ld_u32_b(p + 8u),  tfc_ld_u32_b(p + 12u)));
        q2 = as_type<half4>(uint2(tfc_ld_u32_b(p + 16u), tfc_ld_u32_b(p + 20u)));
        q3 = as_type<half4>(uint2(tfc_ld_u32_b(p + 24u), tfc_ld_u32_b(p + 28u)));
    }
}

// Unpack 4 contiguous elements at `k_elem` (multiple of 4) into float4.
inline float4 tfc_unpack4_codes_f4(const device uchar* row_w, uint k_elem, uint code) {
    const uint bc = qscheme_bits_code(code);
    if (bc == QSCHEME_BITS_Q4) {
        const uint w = uint(tfc_ld_u16_b(row_w + (ulong(k_elem) >> 1u)));
        return float4(uint4(w, w >> 4u, w >> 8u, w >> 12u) & 15u);
    } else if (bc == QSCHEME_BITS_Q8) {
        const uint w = tfc_ld_u32_b(row_w + ulong(k_elem));
        return float4(as_type<uchar4>(w));
    } else if (bc == QSCHEME_BITS_Q6) {
        const device uchar* p = row_w + ((ulong(k_elem) * 6ul) >> 3u);
        const uint v = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u);
        return float4(uint4(v, v >> 6u, v >> 12u, v >> 18u) & 63u);
    } else if (bc == QSCHEME_BITS_Q5) {
        const ulong bit = ulong(k_elem) * 5ul;
        const device uchar* p = row_w + (bit >> 3u);
        const uint v = (uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u)) >> uint(bit & 7u);
        return float4(uint4(v, v >> 5u, v >> 10u, v >> 15u) & 31u);
    } else if (bc == QSCHEME_BITS_Q3) {
        const ulong bit = ulong(k_elem) * 3ul;
        const device uchar* p = row_w + (bit >> 3u);
        const uint v = uint(tfc_ld_u16_b(p)) >> uint(bit & 7u);
        return float4(uint4(v, v >> 3u, v >> 6u, v >> 9u) & 7u);
    } else if (bc == QSCHEME_BITS_BF16) {
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        const uint a = tfc_ld_u32_b(p), b = tfc_ld_u32_b(p + 4u);
        return float4(as_type<float>(a << 16u), as_type<float>(a & 0xFFFF0000u),
                      as_type<float>(b << 16u), as_type<float>(b & 0xFFFF0000u));
    } else { // QSCHEME_BITS_F16
        const device uchar* p = row_w + ulong(k_elem) * 2ul;
        return float4(as_type<half4>(uint2(tfc_ld_u32_b(p), tfc_ld_u32_b(p + 4u))));
    }
}

// ----------------------------------------------------------------------------
// 2. Dequantize 16 contiguous elements at `k_elem` (multiple of 16) into threadgroup half4[4].
//    All 16 elements belong to a single group for gs in {32, 64, 128}.
// ----------------------------------------------------------------------------
inline void tfc_dequant16_to_tg(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned, threadgroup half4* dst
) {
    half4 q0, q1, q2, q3;
    tfc_unpack16_codes_h4(row_w, k_elem, code, aligned, q0, q1, q2, q3);
    if (qscheme_is_unquant(code)) {
        dst[0] = q0; dst[1] = q1; dst[2] = q2; dst[3] = q3;
    } else {
        const uint gi = qscheme_group_idx(k_elem, code);
        const half4 sc = half4(half(tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul))));
        const half4 bi = half4(half(tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul))));
        dst[0] = fma(q0, sc, bi);
        dst[1] = fma(q1, sc, bi);
        dst[2] = fma(q2, sc, bi);
        dst[3] = fma(q3, sc, bi);
    }
}

// ----------------------------------------------------------------------------
// 3. Dot product of 32 contiguous quantized elements at `k_elem` (multiple of 32)
//    with 8 half4 / float4 activation vectors, returning exact dequantized FP32 dot product.
//    Handles gs in {32, 64, 128} and unquantized BF16/F16 automatically!
// ----------------------------------------------------------------------------
inline float tfc_dot32_scheme_h4(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned,
    thread const half4 (&xv)[8], float xsum
) {
    half4 a0, a1, a2, a3, b0, b1, b2, b3;
    tfc_unpack16_codes_h4(row_w, k_elem,       code, aligned, a0, a1, a2, a3);
    tfc_unpack16_codes_h4(row_w, k_elem + 16u, code, aligned, b0, b1, b2, b3);
    float4 d0 = fma(float4(a0), float4(xv[0]), float4(a1) * float4(xv[1]));
    float4 d1 = fma(float4(a2), float4(xv[2]), float4(a3) * float4(xv[3]));
    d0 = fma(float4(b0), float4(xv[4]), fma(float4(b1), float4(xv[5]), d0));
    d1 = fma(float4(b2), float4(xv[6]), fma(float4(b3), float4(xv[7]), d1));
    const float4 dp = d0 + d1;
    const float raw = (dp.x + dp.y) + (dp.z + dp.w);
    if (qscheme_is_unquant(code)) return raw;
    const uint gi = qscheme_group_idx(k_elem, code);
    const float sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
    const float bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
    return fma(sc, raw, bi * xsum);
}

// Same for float4[8] activations (used by HC DOWNV / UPV).
inline float tfc_dot32_scheme_f4(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned,
    thread const float4 (&xv)[8], float xsum
) {
    half4 a0, a1, a2, a3, b0, b1, b2, b3;
    tfc_unpack16_codes_h4(row_w, k_elem,       code, aligned, a0, a1, a2, a3);
    tfc_unpack16_codes_h4(row_w, k_elem + 16u, code, aligned, b0, b1, b2, b3);
    float4 d0 = fma(float4(a0), xv[0], float4(a1) * xv[1]);
    float4 d1 = fma(float4(a2), xv[2], float4(a3) * xv[3]);
    d0 = fma(float4(b0), xv[4], fma(float4(b1), xv[5], d0));
    d1 = fma(float4(b2), xv[6], fma(float4(b3), xv[7], d1));
    const float4 dp = d0 + d1;
    const float raw = (dp.x + dp.y) + (dp.z + dp.w);
    if (qscheme_is_unquant(code)) return raw;
    const uint gi = qscheme_group_idx(k_elem, code);
    const float sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
    const float bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
    return fma(sc, raw, bi * xsum);
}

// Dot product of 16 contiguous elements at `k_elem` (multiple of 16) with float4[4].
inline float tfc_dot16_scheme_f4(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint k_elem, uint code, bool aligned,
    thread const float4 (&xv)[4], float xsum
) {
    half4 a0, a1, a2, a3;
    tfc_unpack16_codes_h4(row_w, k_elem, code, aligned, a0, a1, a2, a3);
    const float4 d0 = fma(float4(a0), xv[0], float4(a2) * xv[2]);
    const float4 d1 = fma(float4(a1), xv[1], float4(a3) * xv[3]);
    const float4 dp = d0 + d1;
    const float raw = (dp.x + dp.y) + (dp.z + dp.w);
    if (qscheme_is_unquant(code)) return raw;
    const uint gi = qscheme_group_idx(k_elem, code);
    const float sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
    const float bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
    return fma(sc, raw, bi * xsum);
}

// ----------------------------------------------------------------------------
// 4. Dot product of 64 contiguous elements at `g64 * 64` with half4 x[16] (or two 32-elem chunks)
//    Convenience for M=1..3 GEMV loops that stride by 64 elements per iteration.
// ----------------------------------------------------------------------------
inline float tfc_dot64_scheme_h4(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint g64, uint code, bool aligned,
    const device half* x_g64
) {
    const device half4* xp = (const device half4*)x_g64;
    half4 xlo[8], xhi[8];
    float4 slo = float4(0.0f), shi = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        xlo[i] = xp[i];      slo += float4(xlo[i]);
        xhi[i] = xp[i + 8u]; shi += float4(xhi[i]);
    }
    const float sum_lo = (slo.x + slo.y) + (slo.z + slo.w);
    const float sum_hi = (shi.x + shi.y) + (shi.z + shi.w);
    return tfc_dot32_scheme_h4(row_w, row_s, row_b, 64u * g64,       code, aligned, xlo, sum_lo)
         + tfc_dot32_scheme_h4(row_w, row_s, row_b, 64u * g64 + 32u, code, aligned, xhi, sum_hi);
}

// ----------------------------------------------------------------------------
// 5. Register-MMA helper: unpack 16 elements for lane sub-block `b` (0..3) at `64*g64 + 16*b`
//    and run 8 simdgroup_multiply_accumulate steps against Bm[NB][8].
//    For gs in {64, 128}: keeps exact FP32 (sc, bi) outside MMA -> acc += sc*C + bi*xs.
//    For gs == 32 or unquantized BF16/F16: applies dequant inside half8x8 A -> acc += C.
// ----------------------------------------------------------------------------
template <uint NB>
inline void tfc_mma64_scheme_nb(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint g64, uint b, uint code, bool aligned,
    thread const simdgroup_half8x8 (&Bm)[NB][8],
    thread const float (&xs)[NB][2],
    thread float (&acc)[NB][2]
) {
    const uint k_elem = 64u * g64 + 16u * b;
    half4 q0, q1, q2, q3;
    tfc_unpack16_codes_h4(row_w, k_elem, code, aligned, q0, q1, q2, q3);

    const bool pre_deq = qscheme_is_unquant(code) || (qscheme_gs_code(code) == QSCHEME_GS_32);
    float sc = 1.0f, bi = 0.0f;
    if (!qscheme_is_unquant(code)) {
        const uint gi = qscheme_group_idx(k_elem, code);
        sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
        bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
    }
    if (pre_deq && !qscheme_is_unquant(code)) {
        const half4 sch = half4(half(sc)), bih = half4(half(bi));
        q0 = fma(q0, sch, bih);
        q1 = fma(q1, sch, bih);
        q2 = fma(q2, sch, bih);
        q3 = fma(q3, sch, bih);
    }

    const half a_lo[8] = { q0.x, q0.y, q0.z, q0.w, q2.x, q2.y, q2.z, q2.w };
    const half a_hi[8] = { q1.x, q1.y, q1.z, q1.w, q3.x, q3.y, q3.z, q3.w };

    simdgroup_float8x8 C[NB];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NB; ++c) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 8u; ++step) {
        simdgroup_half8x8 A;
        A.thread_elements()[0] = a_lo[step];
        A.thread_elements()[1] = a_hi[step];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            simdgroup_multiply_accumulate(C[c], A, Bm[c][step], C[c]);
        }
    }

    if (pre_deq) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            acc[c][0] += C[c].thread_elements()[0];
            acc[c][1] += C[c].thread_elements()[1];
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NB; ++c) {
            acc[c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], acc[c][0]));
            acc[c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], acc[c][1]));
        }
    }
}

// Single-block (NB=1, M<=8) convenience wrapper with flat Bm[8] and float s0, s1.
inline void tfc_mma64_scheme_m8(
    const device uchar* row_w, const device uchar* row_s, const device uchar* row_b,
    uint g64, uint b, uint code, bool aligned,
    thread const simdgroup_half8x8 (&Bm)[8],
    float s0, float s1,
    thread float& acc0, thread float& acc1
) {
    const uint k_elem = 64u * g64 + 16u * b;
    half4 q0, q1, q2, q3;
    tfc_unpack16_codes_h4(row_w, k_elem, code, aligned, q0, q1, q2, q3);

    const bool pre_deq = qscheme_is_unquant(code) || (qscheme_gs_code(code) == QSCHEME_GS_32);
    float sc = 1.0f, bi = 0.0f;
    if (!qscheme_is_unquant(code)) {
        const uint gi = qscheme_group_idx(k_elem, code);
        sc = tfc_bf16f(tfc_ld_u16_b(row_s + ulong(gi) * 2ul));
        bi = tfc_bf16f(tfc_ld_u16_b(row_b + ulong(gi) * 2ul));
    }
    if (pre_deq && !qscheme_is_unquant(code)) {
        const half4 sch = half4(half(sc)), bih = half4(half(bi));
        q0 = fma(q0, sch, bih);
        q1 = fma(q1, sch, bih);
        q2 = fma(q2, sch, bih);
        q3 = fma(q3, sch, bih);
    }

    const half a_lo[8] = { q0.x, q0.y, q0.z, q0.w, q2.x, q2.y, q2.z, q2.w };
    const half a_hi[8] = { q1.x, q1.y, q1.z, q1.w, q3.x, q3.y, q3.z, q3.w };

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 8u; ++step) {
        simdgroup_half8x8 A;
        A.thread_elements()[0] = a_lo[step];
        A.thread_elements()[1] = a_hi[step];
        simdgroup_multiply_accumulate(C, A, Bm[step], C);
    }

    if (pre_deq) {
        acc0 += C.thread_elements()[0];
        acc1 += C.thread_elements()[1];
    } else {
        acc0 = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0));
        acc1 = fma(sc, C.thread_elements()[1], fma(bi, s1, acc1));
    }
}
