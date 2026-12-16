#pragma once
// ============================================================================
// universal_quant_loaders.h — Shared 20-format Metal 3.0 WeightLoader<QuantKind>
//
// Used by both universal_linear.metal and universal_moe.metal so every linear,
// SwiGLU, LM-head, ANE-staging, and sparse MoE kernel automatically supports
// all 20 native QuantKinds (Q4_G64_MLX, BF16, F16, F32, FP8_E4M3, MLX_Q8/Q6,
// GGUF Q8_0..Q2_K, IQ4_NL/XS, MXFP4) via function-constant specialization
// (FC_QUANT_KIND [[function_constant(0)]]).
// ============================================================================
#include <metal_stdlib>
using namespace metal;

struct UnivLinParams {
    uint  M;
    uint  N;
    uint  K;
    uint  add_residual;   // 1 = y += x*W^T, 0 = y = x*W^T (or skip_logits in head)
    uint  row_bytes;      // byte stride of one output row in W
    uint  group_size;     // MLX affine group size (32/64/128) or FP8 block_k
    uint  scale_block_n;  // FP8 block_n (0=scalar/per-row, >0=2D block scale)
    uint  scale_dtype;    // 0=BF16, 1=F16, 2=F32, 3=NONE (unit scale 1.0)
    uint  num_splits;     // Split-K count (for *_sk kernels)
    float softcap;        // Optional logit softcap (>0 => softcap * tanh(v / softcap))
    uint  k_blocks;       // Precomputed ceil(K / group_size) (0 => compute)
    uint  shift_pack;     // bits[0..7]=log2(group_size) (0xFF=non-pow2), bits[8..15]=log2(scale_block_n) (0xFF=non-pow2)
};

struct UnivArgmaxOut {
    uint  idx;
    float val;
};

// ----------------------------------------------------------------------------
// Unaligned-safe byte readers & scalar conversions
// ----------------------------------------------------------------------------

inline ushort u_ld_u16_unaligned(const device uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint u_ld_u32_unaligned(const device uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline ushort u_ld_u16_a2(const device uchar* p) {
    if ((ulong(p) & 1ul) == 0ul) return *(const device ushort*)p;
    return u_ld_u16_unaligned(p);
}

inline float u_ld_f16_a2(const device uchar* p) {
    if ((ulong(p) & 1ul) == 0ul) return float(*(const device half*)p);
    return float(as_type<half>(u_ld_u16_unaligned(p)));
}

inline half2 u_ld_half2_safe(const device uchar* p) {
    if ((ulong(p) & 3ul) == 0ul) return *(const device half2*)p;
    return half2(as_type<half>(u_ld_u16_unaligned(p)),
                 as_type<half>(u_ld_u16_unaligned(p + 2u)));
}

inline uint u_ld_u32_a2(const device uchar* p) {
    if ((ulong(p) & 1ul) == 0ul) {
        const device ushort* q = (const device ushort*)p;
        return uint(q[0]) | (uint(q[1]) << 16u);
    }
    return u_ld_u32_unaligned(p);
}

inline uint u_ld_u32_a4(const device uchar* p) {
    if ((ulong(p) & 3ul) == 0ul) return *(const device uint*)p;
    return u_ld_u32_unaligned(p);
}

inline uint2 u_ld_u32x2_a2(const device uchar* p) {
    if ((ulong(p) & 1ul) == 0ul) {
        const device ushort* q = (const device ushort*)p;
        return uint2(uint(q[0]) | (uint(q[1]) << 16u), uint(q[2]) | (uint(q[3]) << 16u));
    }
    return uint2(u_ld_u32_unaligned(p), u_ld_u32_unaligned(p + 4u));
}

inline uint2 u_ld_u32x2_a4(const device uchar* p) {
    if ((ulong(p) & 3ul) == 0ul) {
        const device uint* q = (const device uint*)p;
        return uint2(q[0], q[1]);
    }
    return uint2(u_ld_u32_unaligned(p), u_ld_u32_unaligned(p + 4u));
}

inline uint2 u_ld_u32x2_a8(const device uchar* p) {
    if ((ulong(p) & 7ul) == 0ul) return *(const device uint2*)p;
    if ((ulong(p) & 3ul) == 0ul) {
        const device uint* q = (const device uint*)p;
        return uint2(q[0], q[1]);
    }
    return uint2(u_ld_u32_unaligned(p), u_ld_u32_unaligned(p + 4u));
}

inline float u_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline float u_read_typed_scalar(const device uchar* base, uint idx, uint dtype) {
    if (dtype == 0u) {
        return u_bf16_to_f32(u_ld_u16_a2(base + (ulong)idx * 2ul));
    }
    if (dtype == 1u) {
        return u_ld_f16_a2(base + (ulong)idx * 2ul);
    }
    if (dtype == 2u) {
        return as_type<float>(u_ld_u32_a4(base + (ulong)idx * 4ul));
    }
    return 1.0f;
}

// Bit-exact 256-entry FP8 E4M3FN -> FP16 lookup table (512B in constant cache: 1-cycle, 0 branches).
constant half kUnivFp8E4M3[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h
};

inline uint u_div_hint(uint x, uint d, uint shift_hint) {
    return (shift_hint < 32u) ? (x >> shift_hint) : (x / d);
}

constant char kUnivIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

constant float kUnivFp4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline void u_get_scale_min_k4(uint j, const device uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4u) {
        d = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6u) << 4u);
        m = (q[j + 4u] >> 4u)   | ((q[j]      >> 6u) << 4u);
    }
}

inline void u_load_x8(const device half* X, uint k, uint K, thread float xv[8]) {
    const device half* xp = X + k;
    if (k + 8u <= K && ((ulong(xp) & 7ul) == 0ul)) {
        const half4 h0 = *(const device half4*)(xp);
        const half4 h1 = *(const device half4*)(xp + 4u);
        xv[0] = float(h0.x); xv[1] = float(h0.y); xv[2] = float(h0.z); xv[3] = float(h0.w);
        xv[4] = float(h1.x); xv[5] = float(h1.y); xv[6] = float(h1.z); xv[7] = float(h1.w);
    } else {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) xv[j] = (k + j < K) ? float(xp[j]) : 0.0f;
    }
}

// ============================================================================
// WeightLoader<QuantKind> Concept:
//   static inline void load8(const device uchar* row_w,
//                            const device uchar* buf_s,
//                            const device uchar* buf_b,
//                            uint row_idx, uint k_base,
//                            constant UnivLinParams& p,
//                            thread float out[8]);
// Contract: k_base is a multiple of 8 and k_base < p.K.
//           For tail elements k_base + j >= p.K, out[j] = 0.0f.
// ============================================================================

struct LoaderQ4G64Raw {
    static inline void load8(const device uchar* row_w, const device uchar* buf_s, const device uchar* buf_b,
                             uint row_idx, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        const uint sb_idx = row_idx * p.k_blocks + (k_base >> 6u);
        const float sc = u_read_typed_scalar(buf_s, sb_idx, p.scale_dtype);
        const float bi = u_read_typed_scalar(buf_b, sb_idx, p.scale_dtype);
        const uint u = u_ld_u32_a4(row_w + (ulong)(k_base >> 3u) * 4ul);
        out[0] = fma(float((u >>  0u) & 0xFu), sc, bi);
        out[1] = fma(float((u >>  4u) & 0xFu), sc, bi);
        out[2] = fma(float((u >>  8u) & 0xFu), sc, bi);
        out[3] = fma(float((u >> 12u) & 0xFu), sc, bi);
        out[4] = fma(float((u >> 16u) & 0xFu), sc, bi);
        out[5] = fma(float((u >> 20u) & 0xFu), sc, bi);
        out[6] = fma(float((u >> 24u) & 0xFu), sc, bi);
        out[7] = fma(float((u >> 28u) & 0xFu), sc, bi);
    }
};

struct LoaderBf16 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        const device uchar* bp = row_w + (ulong)k_base * 2ul;
        if (k_base + 8u <= p.K && ((ulong(bp) & 7ul) == 0ul)) {
            const device ushort* wp = (const device ushort*)bp;
            const ushort4 v0 = *(const device ushort4*)(wp);
            const ushort4 v1 = *(const device ushort4*)(wp + 4u);
            out[0] = u_bf16_to_f32(v0.x); out[1] = u_bf16_to_f32(v0.y);
            out[2] = u_bf16_to_f32(v0.z); out[3] = u_bf16_to_f32(v0.w);
            out[4] = u_bf16_to_f32(v1.x); out[5] = u_bf16_to_f32(v1.y);
            out[6] = u_bf16_to_f32(v1.z); out[7] = u_bf16_to_f32(v1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out[j] = (k_base + j < p.K) ? u_bf16_to_f32(u_ld_u16_unaligned(bp + j * 2u)) : 0.0f;
            }
        }
    }
};

struct LoaderF16 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        const device uchar* bp = row_w + (ulong)k_base * 2ul;
        if (k_base + 8u <= p.K && ((ulong(bp) & 7ul) == 0ul)) {
            const device half* wp = (const device half*)bp;
            const half4 v0 = *(const device half4*)(wp);
            const half4 v1 = *(const device half4*)(wp + 4u);
            out[0] = float(v0.x); out[1] = float(v0.y); out[2] = float(v0.z); out[3] = float(v0.w);
            out[4] = float(v1.x); out[5] = float(v1.y); out[6] = float(v1.z); out[7] = float(v1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out[j] = (k_base + j < p.K) ? float(as_type<half>(u_ld_u16_unaligned(bp + j * 2u))) : 0.0f;
            }
        }
    }
};

struct LoaderF32 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        const device uchar* bp = row_w + (ulong)k_base * 4ul;
        if (k_base + 8u <= p.K && ((ulong(bp) & 15ul) == 0ul)) {
            const device float* wp = (const device float*)bp;
            const float4 v0 = *(const device float4*)(wp);
            const float4 v1 = *(const device float4*)(wp + 4u);
            out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
            out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out[j] = (k_base + j < p.K) ? as_type<float>(u_ld_u32_unaligned(bp + j * 4u)) : 0.0f;
            }
        }
    }
};

struct LoaderFp8E4M3 {
    static inline void load8(const device uchar* row_w, const device uchar* buf_s, const device uchar*,
                             uint row_idx, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        float sc = 1.0f;
        if (p.scale_dtype < 3u) {
            if (p.scale_block_n > 0u && p.group_size > 0u) {
                const uint sn = u_div_hint(row_idx, p.scale_block_n, (p.shift_pack >> 8u) & 0xFFu);
                const uint sk = u_div_hint(k_base,  p.group_size,    p.shift_pack & 0xFFu);
                sc = u_read_typed_scalar(buf_s, sn * p.k_blocks + sk, p.scale_dtype);
            } else if (p.group_size > 0u) {
                sc = u_read_typed_scalar(buf_s, row_idx, p.scale_dtype);
            } else {
                sc = u_read_typed_scalar(buf_s, 0u, p.scale_dtype);
            }
        }
        const device uchar* wp = row_w + (ulong)k_base;
        if (k_base + 8u <= p.K && ((ulong(wp) & 7ul) == 0ul)) {
            const uint2 w2 = *(const device uint2*)wp;
            out[0] = float(kUnivFp8E4M3[(w2.x >>  0u) & 0xFFu]) * sc;
            out[1] = float(kUnivFp8E4M3[(w2.x >>  8u) & 0xFFu]) * sc;
            out[2] = float(kUnivFp8E4M3[(w2.x >> 16u) & 0xFFu]) * sc;
            out[3] = float(kUnivFp8E4M3[(w2.x >> 24u) & 0xFFu]) * sc;
            out[4] = float(kUnivFp8E4M3[(w2.y >>  0u) & 0xFFu]) * sc;
            out[5] = float(kUnivFp8E4M3[(w2.y >>  8u) & 0xFFu]) * sc;
            out[6] = float(kUnivFp8E4M3[(w2.y >> 16u) & 0xFFu]) * sc;
            out[7] = float(kUnivFp8E4M3[(w2.y >> 24u) & 0xFFu]) * sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out[j] = (k_base + j < p.K) ? (float(kUnivFp8E4M3[wp[j]]) * sc) : 0.0f;
            }
        }
    }
};

struct LoaderMlxQ8 {
    static inline void load8(const device uchar* row_w, const device uchar* buf_s, const device uchar* buf_b,
                             uint row_idx, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        const uint sb_idx = row_idx * p.k_blocks + u_div_hint(k_base, p.group_size, p.shift_pack & 0xFFu);
        const float sc = u_read_typed_scalar(buf_s, sb_idx, p.scale_dtype);
        const float bi = u_read_typed_scalar(buf_b, sb_idx, p.scale_dtype);
        const uint2 w2 = u_ld_u32x2_a4(row_w + (ulong)k_base);
        out[0] = fma(float((w2.x >>  0u) & 0xFFu), sc, bi);
        out[1] = fma(float((w2.x >>  8u) & 0xFFu), sc, bi);
        out[2] = fma(float((w2.x >> 16u) & 0xFFu), sc, bi);
        out[3] = fma(float((w2.x >> 24u) & 0xFFu), sc, bi);
        out[4] = fma(float((w2.y >>  0u) & 0xFFu), sc, bi);
        out[5] = fma(float((w2.y >>  8u) & 0xFFu), sc, bi);
        out[6] = fma(float((w2.y >> 16u) & 0xFFu), sc, bi);
        out[7] = fma(float((w2.y >> 24u) & 0xFFu), sc, bi);
    }
};

struct LoaderMlxQ6 {
    static inline void load8(const device uchar* row_w, const device uchar* buf_s, const device uchar* buf_b,
                             uint row_idx, uint k_base, constant UnivLinParams& p, thread float out[8]) {
        const uint sb_idx = row_idx * p.k_blocks + u_div_hint(k_base, p.group_size, p.shift_pack & 0xFFu);
        const float sc = u_read_typed_scalar(buf_s, sb_idx, p.scale_dtype);
        const float bi = u_read_typed_scalar(buf_b, sb_idx, p.scale_dtype);
        const device uchar* bp = row_w + (ulong)(k_base >> 3u) * 6ul;
        const uint lo = u_ld_u32_a2(bp);
        const uint hi = uint(u_ld_u16_a2(bp + 4u));
        out[0] = fma(float((lo >>  0u) & 63u), sc, bi);
        out[1] = fma(float((lo >>  6u) & 63u), sc, bi);
        out[2] = fma(float((lo >> 12u) & 63u), sc, bi);
        out[3] = fma(float((lo >> 18u) & 63u), sc, bi);
        out[4] = fma(float((lo >> 24u) & 63u), sc, bi);
        out[5] = fma(float(((lo >> 30u) | (hi << 2u)) & 63u), sc, bi);
        out[6] = fma(float((hi >>  4u) & 63u), sc, bi);
        out[7] = fma(float((hi >> 10u) & 63u), sc, bi);
    }
};

struct LoaderQ8_0 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 34ul;
        const float d = u_ld_f16_a2(bp);
        const uint2 q2 = u_ld_u32x2_a2(bp + 2u + sub);
        const char4 c0 = as_type<char4>(q2.x);
        const char4 c1 = as_type<char4>(q2.y);
        out[0] = float(c0.x) * d; out[1] = float(c0.y) * d;
        out[2] = float(c0.z) * d; out[3] = float(c0.w) * d;
        out[4] = float(c1.x) * d; out[5] = float(c1.y) * d;
        out[6] = float(c1.z) * d; out[7] = float(c1.w) * d;
    }
};

struct LoaderQ4_0 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 18ul;
        const float d = u_ld_f16_a2(bp);
        const uint sh = (sub >= 16u) ? 4u : 0u;
        const uint2 q2 = u_ld_u32x2_a2(bp + 2u + (sub & 15u));
        const uint a = q2.x >> sh;
        const uint b = q2.y >> sh;
        out[0] = float(int((a >>  0u) & 0x0Fu) - 8) * d;
        out[1] = float(int((a >>  8u) & 0x0Fu) - 8) * d;
        out[2] = float(int((a >> 16u) & 0x0Fu) - 8) * d;
        out[3] = float(int((a >> 24u) & 0x0Fu) - 8) * d;
        out[4] = float(int((b >>  0u) & 0x0Fu) - 8) * d;
        out[5] = float(int((b >>  8u) & 0x0Fu) - 8) * d;
        out[6] = float(int((b >> 16u) & 0x0Fu) - 8) * d;
        out[7] = float(int((b >> 24u) & 0x0Fu) - 8) * d;
    }
};

struct LoaderQ4_1 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 20ul;
        const half2 dm = u_ld_half2_safe(bp);
        const float d = float(dm.x);
        const float m = float(dm.y);
        const uint sh = (sub >= 16u) ? 4u : 0u;
        const uint2 q2 = u_ld_u32x2_a4(bp + 4u + (sub & 15u));
        const uint a = q2.x >> sh;
        const uint b = q2.y >> sh;
        out[0] = fma(float((a >>  0u) & 0x0Fu), d, m);
        out[1] = fma(float((a >>  8u) & 0x0Fu), d, m);
        out[2] = fma(float((a >> 16u) & 0x0Fu), d, m);
        out[3] = fma(float((a >> 24u) & 0x0Fu), d, m);
        out[4] = fma(float((b >>  0u) & 0x0Fu), d, m);
        out[5] = fma(float((b >>  8u) & 0x0Fu), d, m);
        out[6] = fma(float((b >> 16u) & 0x0Fu), d, m);
        out[7] = fma(float((b >> 24u) & 0x0Fu), d, m);
    }
};

struct LoaderQ5_0 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 22ul;
        const float d = u_ld_f16_a2(bp);
        const uint qh = u_ld_u32_a2(bp + 2u) >> sub;
        const uint sh = (sub >= 16u) ? 4u : 0u;
        const uint2 q2 = u_ld_u32x2_a2(bp + 6u + (sub & 15u));
        const uint a = q2.x >> sh;
        const uint b = q2.y >> sh;
        out[0] = float(int(((a >>  0u) & 0x0Fu) | (((qh >> 0u) & 1u) << 4u)) - 16) * d;
        out[1] = float(int(((a >>  8u) & 0x0Fu) | (((qh >> 1u) & 1u) << 4u)) - 16) * d;
        out[2] = float(int(((a >> 16u) & 0x0Fu) | (((qh >> 2u) & 1u) << 4u)) - 16) * d;
        out[3] = float(int(((a >> 24u) & 0x0Fu) | (((qh >> 3u) & 1u) << 4u)) - 16) * d;
        out[4] = float(int(((b >>  0u) & 0x0Fu) | (((qh >> 4u) & 1u) << 4u)) - 16) * d;
        out[5] = float(int(((b >>  8u) & 0x0Fu) | (((qh >> 5u) & 1u) << 4u)) - 16) * d;
        out[6] = float(int(((b >> 16u) & 0x0Fu) | (((qh >> 6u) & 1u) << 4u)) - 16) * d;
        out[7] = float(int(((b >> 24u) & 0x0Fu) | (((qh >> 7u) & 1u) << 4u)) - 16) * d;
    }
};

struct LoaderQ5_1 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 24ul;
        const half2 dm = u_ld_half2_safe(bp);
        const float d = float(dm.x);
        const float m = float(dm.y);
        const uint qh = u_ld_u32_a4(bp + 4u) >> sub;
        const uint sh = (sub >= 16u) ? 4u : 0u;
        const uint2 q2 = u_ld_u32x2_a8(bp + 8u + (sub & 15u));
        const uint a = q2.x >> sh;
        const uint b = q2.y >> sh;
        out[0] = fma(float(((a >>  0u) & 0x0Fu) | (((qh >> 0u) & 1u) << 4u)), d, m);
        out[1] = fma(float(((a >>  8u) & 0x0Fu) | (((qh >> 1u) & 1u) << 4u)), d, m);
        out[2] = fma(float(((a >> 16u) & 0x0Fu) | (((qh >> 2u) & 1u) << 4u)), d, m);
        out[3] = fma(float(((a >> 24u) & 0x0Fu) | (((qh >> 3u) & 1u) << 4u)), d, m);
        out[4] = fma(float(((b >>  0u) & 0x0Fu) | (((qh >> 4u) & 1u) << 4u)), d, m);
        out[5] = fma(float(((b >>  8u) & 0x0Fu) | (((qh >> 5u) & 1u) << 4u)), d, m);
        out[6] = fma(float(((b >> 16u) & 0x0Fu) | (((qh >> 6u) & 1u) << 4u)), d, m);
        out[7] = fma(float(((b >> 24u) & 0x0Fu) | (((qh >> 7u) & 1u) << 4u)), d, m);
    }
};

struct LoaderQ4_K {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 8u;
        const uint off = k_base & 255u;
        const device uchar* bp = row_w + (ulong)blk * 144ul;
        const half2 dm = u_ld_half2_safe(bp);
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        const uint chunk64 = off >> 6u;
        const uint hi_nib  = (off >> 5u) & 1u;
        const uint is      = (chunk64 << 1u) | hi_nib;
        uchar sc_u = 0u, m_u = 0u;
        u_get_scale_min_k4(is, bp + 4u, sc_u, m_u);
        const float dl = d    * float(sc_u);
        const float ml = dmin * float(m_u);
        const uint2 q2 = u_ld_u32x2_a8(bp + 16u + chunk64 * 32u + (off & 31u));
        const uint sh = hi_nib << 2u;
        const uint a = q2.x >> sh;
        const uint b = q2.y >> sh;
        out[0] = fma(dl, float((a >>  0u) & 0x0Fu), -ml);
        out[1] = fma(dl, float((a >>  8u) & 0x0Fu), -ml);
        out[2] = fma(dl, float((a >> 16u) & 0x0Fu), -ml);
        out[3] = fma(dl, float((a >> 24u) & 0x0Fu), -ml);
        out[4] = fma(dl, float((b >>  0u) & 0x0Fu), -ml);
        out[5] = fma(dl, float((b >>  8u) & 0x0Fu), -ml);
        out[6] = fma(dl, float((b >> 16u) & 0x0Fu), -ml);
        out[7] = fma(dl, float((b >> 24u) & 0x0Fu), -ml);
    }
};

struct LoaderQ5_K {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 8u;
        const uint off = k_base & 255u;
        const device uchar* bp = row_w + (ulong)blk * 176ul;
        const half2 dm = u_ld_half2_safe(bp);
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        const uint chunk64 = off >> 6u;
        const uint hi_nib  = (off >> 5u) & 1u;
        const uint is      = (chunk64 << 1u) | hi_nib;
        uchar sc_u = 0u, m_u = 0u;
        u_get_scale_min_k4(is, bp + 4u, sc_u, m_u);
        const float dl = d    * float(sc_u);
        const float ml = dmin * float(m_u);
        const uint sub32 = off & 31u;
        const uint2 h2 = u_ld_u32x2_a8(bp + 16u + sub32);
        const uint2 l2 = u_ld_u32x2_a8(bp + 48u + chunk64 * 32u + sub32);
        const uint sh = hi_nib << 2u;
        const uint la = l2.x >> sh;
        const uint lb = l2.y >> sh;
        const uint ha = h2.x >> is;
        const uint hb = h2.y >> is;
        out[0] = fma(dl, float(((la >>  0u) & 0x0Fu) | (((ha >>  0u) & 1u) << 4u)), -ml);
        out[1] = fma(dl, float(((la >>  8u) & 0x0Fu) | (((ha >>  8u) & 1u) << 4u)), -ml);
        out[2] = fma(dl, float(((la >> 16u) & 0x0Fu) | (((ha >> 16u) & 1u) << 4u)), -ml);
        out[3] = fma(dl, float(((la >> 24u) & 0x0Fu) | (((ha >> 24u) & 1u) << 4u)), -ml);
        out[4] = fma(dl, float(((lb >>  0u) & 0x0Fu) | (((hb >>  0u) & 1u) << 4u)), -ml);
        out[5] = fma(dl, float(((lb >>  8u) & 0x0Fu) | (((hb >>  8u) & 1u) << 4u)), -ml);
        out[6] = fma(dl, float(((lb >> 16u) & 0x0Fu) | (((hb >> 16u) & 1u) << 4u)), -ml);
        out[7] = fma(dl, float(((lb >> 24u) & 0x0Fu) | (((hb >> 24u) & 1u) << 4u)), -ml);
    }
};

struct LoaderQ6_K {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 8u;
        const uint off = k_base & 255u;
        const device uchar* bp = row_w + (ulong)blk * 210ul;
        const float d = u_ld_f16_a2(bp + 208u);
        const uint h128  = off >> 7u;
        const uint r128  = off & 127u;
        const uint quad  = r128 >> 5u;
        const uint l     = r128 & 31u;
        const uint is    = h128 * 8u + quad * 2u + (l >> 4u);
        const float dl   = d * float(as_type<char>(bp[192u + is]));
        const uint ql_off = h128 * 64u + ((quad & 1u) * 32u) + l;
        const uint qh_off = h128 * 32u + l;
        const uint l_sh  = (quad >= 2u) ? 4u : 0u;
        const uint h_sh  = quad * 2u;
        const uint2 l2 = u_ld_u32x2_a2(bp + ql_off);
        const uint2 h2 = u_ld_u32x2_a2(bp + 128u + qh_off);
        const uint la = l2.x >> l_sh, lb = l2.y >> l_sh;
        const uint ha = h2.x >> h_sh, hb = h2.y >> h_sh;
        out[0] = dl * float(int(((la >>  0u) & 0x0Fu) | (((ha >>  0u) & 3u) << 4u)) - 32);
        out[1] = dl * float(int(((la >>  8u) & 0x0Fu) | (((ha >>  8u) & 3u) << 4u)) - 32);
        out[2] = dl * float(int(((la >> 16u) & 0x0Fu) | (((ha >> 16u) & 3u) << 4u)) - 32);
        out[3] = dl * float(int(((la >> 24u) & 0x0Fu) | (((ha >> 24u) & 3u) << 4u)) - 32);
        out[4] = dl * float(int(((lb >>  0u) & 0x0Fu) | (((hb >>  0u) & 3u) << 4u)) - 32);
        out[5] = dl * float(int(((lb >>  8u) & 0x0Fu) | (((hb >>  8u) & 3u) << 4u)) - 32);
        out[6] = dl * float(int(((lb >> 16u) & 0x0Fu) | (((hb >> 16u) & 3u) << 4u)) - 32);
        out[7] = dl * float(int(((lb >> 24u) & 0x0Fu) | (((hb >> 24u) & 3u) << 4u)) - 32);
    }
};

struct LoaderQ3_K {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 8u;
        const uint off = k_base & 255u;
        const device uchar* bp = row_w + (ulong)blk * 110ul;
        const float d = u_ld_f16_a2(bp + 108u);
        const uint h128 = off >> 7u;
        const uint r128 = off & 127u;
        const uint qj   = r128 >> 5u;
        const uint l    = r128 & 31u;
        const uint is   = h128 * 8u + qj * 2u + (l >> 4u);

        const uint b_lo = bp[96u + (is & 7u)];
        const uint b_hi = bp[104u + (is & 3u)];
        const uint sc6  = (((is >= 8u) ? (b_lo >> 4u) : (b_lo & 0x0Fu)) |
                           (((b_hi >> ((is >> 2u) * 2u)) & 3u) << 4u));
        const float dl = d * float(int(sc6) - 32);

        const uint shift = qj * 2u;
        const uint m_sh  = h128 * 4u + qj;
        const uint2 h2 = u_ld_u32x2_a2(bp + l);
        const uint2 q2 = u_ld_u32x2_a2(bp + 32u + h128 * 32u + l);
        const uint qa = q2.x >> shift, qb = q2.y >> shift;
        const uint ha = h2.x >> m_sh,  hb = h2.y >> m_sh;
        out[0] = dl * float(int(((qa >>  0u) & 3u) | (((ha >>  0u) & 1u) << 2u)) - 4);
        out[1] = dl * float(int(((qa >>  8u) & 3u) | (((ha >>  8u) & 1u) << 2u)) - 4);
        out[2] = dl * float(int(((qa >> 16u) & 3u) | (((ha >> 16u) & 1u) << 2u)) - 4);
        out[3] = dl * float(int(((qa >> 24u) & 3u) | (((ha >> 24u) & 1u) << 2u)) - 4);
        out[4] = dl * float(int(((qb >>  0u) & 3u) | (((hb >>  0u) & 1u) << 2u)) - 4);
        out[5] = dl * float(int(((qb >>  8u) & 3u) | (((hb >>  8u) & 1u) << 2u)) - 4);
        out[6] = dl * float(int(((qb >> 16u) & 3u) | (((hb >> 16u) & 1u) << 2u)) - 4);
        out[7] = dl * float(int(((qb >> 24u) & 3u) | (((hb >> 24u) & 1u) << 2u)) - 4);
    }
};

struct LoaderQ2_K {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 8u;
        const uint off = k_base & 255u;
        const device uchar* bp = row_w + (ulong)blk * 84ul;
        const half2 dm = u_ld_half2_safe(bp + 80u);
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        const uint h128  = off >> 7u;
        const uint r128  = off & 127u;
        const uint qj    = r128 >> 5u;
        const uint l     = r128 & 31u;
        const uint is    = h128 * 8u + qj * 2u + (l >> 4u);
        const uchar sc_b = bp[is];
        const float dl   = d    * float(sc_b & 0x0Fu);
        const float ml   = dmin * float(sc_b >> 4u);
        const uint shift = qj * 2u;
        const uint2 q2 = u_ld_u32x2_a4(bp + 16u + h128 * 32u + l);
        const uint a = q2.x >> shift, b = q2.y >> shift;
        out[0] = fma(dl, float((a >>  0u) & 3u), -ml);
        out[1] = fma(dl, float((a >>  8u) & 3u), -ml);
        out[2] = fma(dl, float((a >> 16u) & 3u), -ml);
        out[3] = fma(dl, float((a >> 24u) & 3u), -ml);
        out[4] = fma(dl, float((b >>  0u) & 3u), -ml);
        out[5] = fma(dl, float((b >>  8u) & 3u), -ml);
        out[6] = fma(dl, float((b >> 16u) & 3u), -ml);
        out[7] = fma(dl, float((b >> 24u) & 3u), -ml);
    }
};

struct LoaderIq4Nl {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 18ul;
        const float d = u_ld_f16_a2(bp);
        const uint sh = (sub >= 16u) ? 4u : 0u;
        const uint2 q2 = u_ld_u32x2_a2(bp + 2u + (sub & 15u));
        const uint a = q2.x >> sh, b = q2.y >> sh;
        out[0] = float(kUnivIq4Nl[(a >>  0u) & 0x0Fu]) * d;
        out[1] = float(kUnivIq4Nl[(a >>  8u) & 0x0Fu]) * d;
        out[2] = float(kUnivIq4Nl[(a >> 16u) & 0x0Fu]) * d;
        out[3] = float(kUnivIq4Nl[(a >> 24u) & 0x0Fu]) * d;
        out[4] = float(kUnivIq4Nl[(b >>  0u) & 0x0Fu]) * d;
        out[5] = float(kUnivIq4Nl[(b >>  8u) & 0x0Fu]) * d;
        out[6] = float(kUnivIq4Nl[(b >> 16u) & 0x0Fu]) * d;
        out[7] = float(kUnivIq4Nl[(b >> 24u) & 0x0Fu]) * d;
    }
};

struct LoaderIq4Xs {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 8u;
        const uint off = k_base & 255u;
        const device uchar* bp = row_w + (ulong)blk * 136ul;
        const float d   = u_ld_f16_a2(bp);
        const ushort sh = u_ld_u16_a2(bp + 2u);
        const uint ib   = off >> 5u;
        const uint sub  = off & 31u;
        const uint sl_b = bp[4u + (ib >> 1u)];
        const int ls = int(((sl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((uint(sh) >> (2u * ib)) & 3u) << 4u));
        const float dl = d * float(ls - 32);
        const uint nib_sh = (sub >= 16u) ? 4u : 0u;
        const uint2 q2 = u_ld_u32x2_a8(bp + 8u + ib * 16u + (sub & 15u));
        const uint a = q2.x >> nib_sh, b = q2.y >> nib_sh;
        out[0] = float(kUnivIq4Nl[(a >>  0u) & 0x0Fu]) * dl;
        out[1] = float(kUnivIq4Nl[(a >>  8u) & 0x0Fu]) * dl;
        out[2] = float(kUnivIq4Nl[(a >> 16u) & 0x0Fu]) * dl;
        out[3] = float(kUnivIq4Nl[(a >> 24u) & 0x0Fu]) * dl;
        out[4] = float(kUnivIq4Nl[(b >>  0u) & 0x0Fu]) * dl;
        out[5] = float(kUnivIq4Nl[(b >>  8u) & 0x0Fu]) * dl;
        out[6] = float(kUnivIq4Nl[(b >> 16u) & 0x0Fu]) * dl;
        out[7] = float(kUnivIq4Nl[(b >> 24u) & 0x0Fu]) * dl;
    }
};

struct LoaderMxfp4 {
    static inline void load8(const device uchar* row_w, const device uchar*, const device uchar*,
                             uint, uint k_base, constant UnivLinParams&, thread float out[8]) {
        const uint blk = k_base >> 5u;
        const uint sub = k_base & 31u;
        const device uchar* bp = row_w + (ulong)blk * 17ul;
        const uint e = uint(bp[0]);
        const float sc = (e == 0u) ? as_type<float>(0x00400000u)
                                   : ((e == 255u) ? 0.0f : as_type<float>(e << 23u));
        const device uchar* qp = bp + 1u + (sub >> 1u);
        const uint q = u_ld_u32_unaligned(qp);
        out[0] = kUnivFp4E2M1[(q >>  0u) & 0x0Fu] * sc;
        out[1] = kUnivFp4E2M1[(q >>  4u) & 0x0Fu] * sc;
        out[2] = kUnivFp4E2M1[(q >>  8u) & 0x0Fu] * sc;
        out[3] = kUnivFp4E2M1[(q >> 12u) & 0x0Fu] * sc;
        out[4] = kUnivFp4E2M1[(q >> 16u) & 0x0Fu] * sc;
        out[5] = kUnivFp4E2M1[(q >> 20u) & 0x0Fu] * sc;
        out[6] = kUnivFp4E2M1[(q >> 24u) & 0x0Fu] * sc;
        out[7] = kUnivFp4E2M1[(q >> 28u) & 0x0Fu] * sc;
    }
};

// ============================================================================
// Function-constant dispatch: FC_QUANT_KIND (matches mi::QuantKind enum 0..19)
// Specialized at PSO creation time: all inactive loaders are dead-code-eliminated
// by Apple Metal's backend compiler.
// ============================================================================
constant uint FC_QUANT_KIND [[function_constant(0)]];

inline void univ_load8(const device uchar* row_w,
                       const device uchar* buf_s,
                       const device uchar* buf_b,
                       uint row_idx, uint k_base,
                       constant UnivLinParams& p,
                       thread float out[8]) {
    switch (FC_QUANT_KIND) {
        case  0u: LoaderQ4G64Raw::load8(row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  1u: LoaderBf16::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  2u: LoaderF16::load8    (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  3u: LoaderF32::load8    (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  4u: LoaderFp8E4M3::load8(row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  5u: LoaderMlxQ8::load8  (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  6u: LoaderMlxQ6::load8  (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  7u: LoaderQ8_0::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  8u: LoaderQ4_0::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case  9u: LoaderQ4_1::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 10u: LoaderQ5_0::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 11u: LoaderQ5_1::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 12u: LoaderQ4_K::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 13u: LoaderQ5_K::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 14u: LoaderQ6_K::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 15u: LoaderQ3_K::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 16u: LoaderQ2_K::load8   (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 17u: LoaderIq4Nl::load8  (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 18u: LoaderIq4Xs::load8  (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        case 19u: LoaderMxfp4::load8  (row_w, buf_s, buf_b, row_idx, k_base, p, out); return;
        default:
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) out[j] = 0.0f;
            return;
    }
}
