// Canonical MSL load & Q4_AFFINE_G64 dequantization primitives shared by offline TFC shaders.
#pragma once

#include <metal_stdlib>
using namespace metal;

inline ushort tfc_ld_u16(const device uchar* base, ulong idx) {
    const device uchar* p = base + (idx << 1);
    if ((ulong(p) & 1ul) == 0ul) return *(const device ushort*)p;
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)p));
}

inline uint2 tfc_ld_u32x2(const device uchar* base, ulong word_idx, bool aligned16) {
    const device uchar* p = base + (word_idx << 2);
    if (aligned16) {
        return *(const device uint2*)p;
    }
    if ((ulong(p) & 3ul) == 0ul) {
        return uint2(*(const device packed_uint2*)p);
    }
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline uint4 tfc_ld_u32x4(const device uchar* base, ulong word_idx, bool aligned16) {
    const device uchar* p = base + (word_idx << 2);
    if (aligned16) {
        return *(const device uint4*)p;
    }
    if ((ulong(p) & 3ul) == 0ul) {
        return uint4(*(const device packed_uint4*)p);
    }
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

// Branchless bit-exact 16-byte funnel shift from two adjacent 16B-aligned uint4 loads (`lo` at
// `p - mis`, `hi` at `p - mis + 16`, where `mis = ulong(p) & 15`). Uses 64-bit shift so `b == 0`
// has zero undefined behavior.
inline uint4 tfc_funnel_u32x4(uint4 lo, uint4 hi, uint mis) {
    const bool s2 = (mis & 8u) != 0u;
    const uint4 m0 = s2 ? uint4(lo.z, lo.w, hi.x, hi.y) : lo;
    const uint2 m1 = s2 ? uint2(hi.z, hi.w)             : uint2(hi.x, hi.y);
    const bool s1 = (mis & 4u) != 0u;
    const uint4 a  = s1 ? uint4(m0.y, m0.z, m0.w, m1.x) : m0;
    const uint  a4 = s1 ? m1.y : m1.x;
    const uint  b  = (mis & 3u) << 3u;
    return uint4(
        uint((ulong(a.x) | (ulong(a.y) << 32u)) >> b),
        uint((ulong(a.y) | (ulong(a.z) << 32u)) >> b),
        uint((ulong(a.z) | (ulong(a.w) << 32u)) >> b),
        uint((ulong(a.w) | (ulong(a4)  << 32u)) >> b)
    );
}

// Bounds-safe aligned 2x uint4 funnel-shift loader for row-strided tiled MMA kernels (where each
// lane accesses a distinct row at 16B stride and 4x packed_uchar4 stalls LSU issue).
//
// Memory safety invariant (including under MTL_SHADER_VALIDATION=1 on zero-padding buffers):
// - MTLBuffer base addresses are >= 16B-aligned, so `q = p - (ulong(p) & 15ul) >= buf_base`.
// - `has_next16 == true` promises that `[p, p + 31]` lies strictly within the bound buffer
//   (e.g. another >= 16B chunk or row follows in the same tensor). Then `q + 31 <= p + 31` is
//   strictly in-bounds for ALL `mis in [0..15]`.
// - When `has_next16 == false` (only the final 16 bytes of a tensor), falls back to packed_uchar4
//   so zero bytes are ever read past `p + 15`.
inline uint4 tfc_ld_u32x4_strided(const device uchar* p, bool aligned16, bool has_next16) {
    if (aligned16) {
        return *(const device uint4*)p;
    }
    if (!has_next16) {
        return uint4(
            as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
            as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
            as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
            as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
        );
    }
    const uint mis = uint(ulong(p) & 15ul);
    const device uint* q = (const device uint*)(p - mis);
    const uint4 lo = *(const device uint4*)q;
    const uint4 hi = *(const device uint4*)(q + 4u);
    return tfc_funnel_u32x4(lo, hi, mis);
}

inline float tfc_bf16f(ushort u) {
    return as_type<float>(uint(u) << 16u);
}

inline half tfc_clamp_h(float v) {
    return ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) ? half(0.0h) : half(clamp(v, -65504.0f, 65504.0f));
}

inline half2 tfc_clamp_h2(float2 v) {
    const bool2 nan_m = (as_type<uint2>(v) & uint2(0x7FFFFFFFu)) > uint2(0x7F800000u);
    return select(half2(clamp(v, float2(-65504.0f), float2(65504.0f))), half2(0.0h), nan_m);
}

inline half4 tfc_clamp_h4(float4 v) {
    const bool4 nan_m = (as_type<uint4>(v) & uint4(0x7FFFFFFFu)) > uint4(0x7F800000u);
    return select(half4(clamp(v, float4(-65504.0f), float4(65504.0f))), half4(0.0h), nan_m);
}

inline bool tfc_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline float tfc_sigmoid(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return 1.0f;
    return 1.0f / (1.0f + exp(-x));
}

inline float tfc_silu(float x) {
    return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

inline float tfc_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Dot product of 32 packed 4-bit nibbles (uint4 = 4 words x 8 nibbles) with 32 FP16 activations (half4[8]).
inline float tfc_dot32_q4_f16(uint4 uq, thread const half4 (&xv)[8]) {
    const uint w[4] = {uq.x, uq.y, uq.z, uq.w};
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const uint q = w[i];
        const half4 a = xv[2u * i];
        const half4 b = xv[2u * i + 1u];
        const float4 qa = float4(float(q & 0xFu), float((q >> 4u) & 0xFu),
                                 float((q >> 8u) & 0xFu), float((q >> 12u) & 0xFu));
        const float4 qb = float4(float((q >> 16u) & 0xFu), float((q >> 20u) & 0xFu),
                                 float((q >> 24u) & 0xFu), float((q >> 28u) & 0xFu));
        acc += dot(qa, float4(a)) + dot(qb, float4(b));
    }
    return acc;
}

// Fast 1024-trick Q4 nibble dot product over 32 FP16 activations (pointer-based, matches kgen dot32).
inline float tfc_dot32_q4_f16_ptr(uint4 uq, const thread half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        acc0 = fma(float4(h0.x, h1.x, h2.x, h3.x), float4(xv[2u * t]), acc0);
        acc1 = fma(float4(h0.y, h1.y, h2.y, h3.y), float4(xv[2u * t + 1u]), acc1);
    }
    const float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}

// Single-unpack 2-row Q4 dot product over 32 FP16 activations.
inline void tfc_dot32_q4_f16_m2(uint4 uq, const thread half4* xv0, const thread half4* xv1,
                                thread float& d0, thread float& d1) {
    float4 a00 = float4(0.0f), a01 = float4(0.0f), a10 = float4(0.0f), a11 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const float4 fl = float4(h0.x, h1.x, h2.x, h3.x);
        const float4 fh = float4(h0.y, h1.y, h2.y, h3.y);
        a00 = fma(fl, float4(xv0[2u * t]), a00);
        a01 = fma(fh, float4(xv0[2u * t + 1u]), a01);
        a10 = fma(fl, float4(xv1[2u * t]), a10);
        a11 = fma(fh, float4(xv1[2u * t + 1u]), a11);
    }
    const float4 s0 = a00 + a01, s1 = a10 + a11;
    d0 = (s0.x + s0.y) + (s0.z + s0.w);
    d1 = (s1.x + s1.y) + (s1.z + s1.w);
}

// Fast Q8 unsigned-byte dot product over 32 FP16 activations (2 x uint4 = 32 bytes).
inline float tfc_dot32_q8_f16_ptr(uint4 uq0, uint4 uq1, const thread half4* xv) {
    float4 a0 = fma(float4(as_type<uchar4>(uq0.x)), float4(xv[0]),
                    float4(as_type<uchar4>(uq0.y)) * float4(xv[1]));
    float4 a1 = fma(float4(as_type<uchar4>(uq0.z)), float4(xv[2]),
                    float4(as_type<uchar4>(uq0.w)) * float4(xv[3]));
    a0 = fma(float4(as_type<uchar4>(uq1.x)), float4(xv[4]), a0);
    a1 = fma(float4(as_type<uchar4>(uq1.y)), float4(xv[5]), a1);
    a0 = fma(float4(as_type<uchar4>(uq1.z)), float4(xv[6]), a0);
    a1 = fma(float4(as_type<uchar4>(uq1.w)), float4(xv[7]), a1);
    const float4 s = a0 + a1;
    return (s.x + s.y) + (s.z + s.w);
}

// Single-unpack 2-row Q8 unsigned-byte dot product over 32 FP16 activations.
inline void tfc_dot32_q8_f16_m2(uint4 uq0, uint4 uq1,
                                const thread half4* xv0, const thread half4* xv1,
                                thread float& d0, thread float& d1) {
    const uint ws[8] = {uq0.x, uq0.y, uq0.z, uq0.w, uq1.x, uq1.y, uq1.z, uq1.w};
    float4 a00 = float4(0.0f), a01 = float4(0.0f), a10 = float4(0.0f), a11 = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const float4 fl = float4(as_type<uchar4>(ws[2u * t]));
        const float4 fh = float4(as_type<uchar4>(ws[2u * t + 1u]));
        a00 = fma(fl, float4(xv0[2u * t]),      a00);
        a01 = fma(fh, float4(xv0[2u * t + 1u]), a01);
        a10 = fma(fl, float4(xv1[2u * t]),      a10);
        a11 = fma(fh, float4(xv1[2u * t + 1u]), a11);
    }
    const float4 s0 = a00 + a01, s1 = a10 + a11;
    d0 = (s0.x + s0.y) + (s0.z + s0.w);
    d1 = (s1.x + s1.y) + (s1.z + s1.w);
}
