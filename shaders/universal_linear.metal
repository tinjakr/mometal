// ============================================================================
// universal_linear.metal — Quant-Agnostic Templated Apple Silicon Metal 3.0
// Linear, SwiGLU, Split-K, and LM-Head Super-Kernels
//
// Separates compute tiling (90% of the kernel: M=1 GEMV + Split-K, M=2..8
// Apple9 MMA, M>=9 64x64x32 Tiled MMA, Fused SwiGLU, Fused LM-Head Argmax)
// from the 10% compile-time-inlined WeightLoader<QuantKind>.
//
// Supported native formats (0 lossy re-quantization, 0 LUT bank conflicts):
//   bf16, f16, f32, fp8_e4m3 (scalar/row/block-128),
//   mlx_q8, mlx_q6 (arbitrary group_size 32/64/128; BF16/F16/F32 scales),
//   q8_0, q4_0, q4_1, q5_0, q5_1, q4_k, q5_k, q6_k, q3_k, q2_k,
//   iq4_nl, iq4_xs, mxfp4
// ============================================================================
#include <metal_stdlib>
#include "mometal_math.h"
#include "universal_quant_loaders.h"
using namespace metal;

inline float u_q4k_block_dot(const device uchar* bp, uint q_off, uint off, bool hi_c,
                             float4 xl, float4 xh, float sxl, float sxh) {
    const half2 dm = u_ld_half2_safe(bp);
    const uint u0 = uint(u_ld_u16_a2(bp + 4u + off));
    const uint u1 = uint(u_ld_u16_a2(bp + 8u + off));
    const uint u2 = uint(u_ld_u16_a2(bp + 12u + off));
    const float sc0 = float(select(u0 & 63u,          (u2 & 0x0Fu) | ((u0 & 0xC0u) >> 2u),                hi_c));
    const float sc1 = float(select((u0 >> 8u) & 63u,  ((u2 >> 8u) & 0x0Fu) | (((u0 >> 8u) & 0xC0u) >> 2u), hi_c));
    const float m0  = float(select(u1 & 63u,          ((u2 >> 4u) & 0x0Fu) | ((u1 & 0xC0u) >> 2u),         hi_c));
    const float m1  = float(select((u1 >> 8u) & 63u,  ((u2 >> 12u) & 0x0Fu) | (((u1 >> 8u) & 0xC0u) >> 2u), hi_c));
    const uint q   = u_ld_u32_a4(bp + q_off);
    const float4 ql4 = float4(as_type<uchar4>(q & 0x0F0F0F0Fu));
    const float4 qh4 = float4(as_type<uchar4>((q >> 4u) & 0x0F0F0F0Fu));
    const float ql = dot(ql4, xl);
    const float qh = dot(qh4, xh);
    return fma(float(dm.x), fma(sc0, ql, sc1 * qh),
               -float(dm.y) * fma(m0, sxl, m1 * sxh));
}

inline float u_q6k_block_dot(const device uchar* bp, uint h128, uint l2, uint base_is,
                             float2 x0, float2 x1, float2 x2, float2 x3) {
    const float d   = u_ld_f16_a2(bp + 208u);
    const float sc0 = float(as_type<char>(bp[192u + base_is + 0u]));
    const float sc1 = float(as_type<char>(bp[192u + base_is + 2u]));
    const float sc2 = float(as_type<char>(bp[192u + base_is + 4u]));
    const float sc3 = float(as_type<char>(bp[192u + base_is + 6u]));
    const uint ql0  = uint(u_ld_u16_a2(bp + h128 * 64u + l2));
    const uint ql1  = uint(u_ld_u16_a2(bp + h128 * 64u + 32u + l2));
    const uint qh   = uint(u_ld_u16_a2(bp + 128u + h128 * 32u + l2));
    const float2 q0 = float2(int(((ql0 >> 0u) & 0x0Fu) | (((qh >>  0u) & 3u) << 4u)) - 32,
                             int(((ql0 >> 8u) & 0x0Fu) | (((qh >>  8u) & 3u) << 4u)) - 32);
    const float2 q1 = float2(int(((ql1 >> 0u) & 0x0Fu) | (((qh >>  2u) & 3u) << 4u)) - 32,
                             int(((ql1 >> 8u) & 0x0Fu) | (((qh >> 10u) & 3u) << 4u)) - 32);
    const float2 q2 = float2(int(((ql0 >> 4u) & 0x0Fu) | (((qh >>  4u) & 3u) << 4u)) - 32,
                             int(((ql0 >> 12u) & 0x0Fu) | (((qh >> 12u) & 3u) << 4u)) - 32);
    const float2 q3 = float2(int(((ql1 >> 4u) & 0x0Fu) | (((qh >>  6u) & 3u) << 4u)) - 32,
                             int(((ql1 >> 12u) & 0x0Fu) | (((qh >> 14u) & 3u) << 4u)) - 32);
    float s = sc0 * dot(q0, x0);
    s = fma(sc1, dot(q1, x1), s);
    s = fma(sc2, dot(q2, x2), s);
    s = fma(sc3, dot(q3, x3), s);
    return d * s;
}

inline float u_q3k_block_dot(const device uchar* bp, uint lane, uint l2, uint half16,
                             uint lo_sh, uint hi_sh0, uint hi_sh2, uint hm_sh,
                             float2 x0, float2 x1, float2 x2, float2 x3) {
    const float d  = u_ld_f16_a2(bp + 108u);
    const uint s0  = bp[96u + 0u + half16];
    const uint s1  = bp[96u + 2u + half16];
    const uint s2  = bp[96u + 4u + half16];
    const uint s3  = bp[96u + 6u + half16];
    const uint s4  = bp[104u + 0u + half16];
    const uint s5  = bp[104u + 2u + half16];
    const float sc0 = float(int(((s0 >> lo_sh) & 0x0Fu) | (((s4 >> hi_sh0) & 3u) << 4u)) - 32);
    const float sc1 = float(int(((s1 >> lo_sh) & 0x0Fu) | (((s5 >> hi_sh0) & 3u) << 4u)) - 32);
    const float sc2 = float(int(((s2 >> lo_sh) & 0x0Fu) | (((s4 >> hi_sh2) & 3u) << 4u)) - 32);
    const float sc3 = float(int(((s3 >> lo_sh) & 0x0Fu) | (((s5 >> hi_sh2) & 3u) << 4u)) - 32);
    const uint hm  = uint(u_ld_u16_a2(bp + l2)) >> hm_sh;
    const uint q   = uint(u_ld_u16_a2(bp + 32u + lane * 2u));
    const float2 q0 = float2(int(((q >>  0u) & 3u) | (((hm >>  0u) & 1u) << 2u)) - 4,
                             int(((q >>  8u) & 3u) | (((hm >>  8u) & 1u) << 2u)) - 4);
    const float2 q1 = float2(int(((q >>  2u) & 3u) | (((hm >>  1u) & 1u) << 2u)) - 4,
                             int(((q >> 10u) & 3u) | (((hm >>  9u) & 1u) << 2u)) - 4);
    const float2 q2 = float2(int(((q >>  4u) & 3u) | (((hm >>  2u) & 1u) << 2u)) - 4,
                             int(((q >> 12u) & 3u) | (((hm >> 10u) & 1u) << 2u)) - 4);
    const float2 q3 = float2(int(((q >>  6u) & 3u) | (((hm >>  3u) & 1u) << 2u)) - 4,
                             int(((q >> 14u) & 3u) | (((hm >> 11u) & 1u) << 2u)) - 4);
    float s = sc0 * dot(q0, x0);
    s = fma(sc1, dot(q1, x1), s);
    s = fma(sc2, dot(q2, x2), s);
    s = fma(sc3, dot(q3, x3), s);
    return d * s;
}

inline float u_q2k_block_dot(const device uchar* bp, uint lane, uint base_is,
                             float2 x0, float2 x1, float2 x2, float2 x3,
                             float sx0, float sx1, float sx2, float sx3) {
    const half2 dm = u_ld_half2_safe(bp + 80u);
    const uint b0  = bp[base_is + 0u];
    const uint b1  = bp[base_is + 2u];
    const uint b2  = bp[base_is + 4u];
    const uint b3  = bp[base_is + 6u];
    const uint q   = uint(u_ld_u16_a2(bp + 16u + lane * 2u));
    const float2 q0 = float2((q >>  0u) & 3u, (q >>  8u) & 3u);
    const float2 q1 = float2((q >>  2u) & 3u, (q >> 10u) & 3u);
    const float2 q2 = float2((q >>  4u) & 3u, (q >> 12u) & 3u);
    const float2 q3 = float2((q >>  6u) & 3u, (q >> 14u) & 3u);
    const float dq = fma(float(b0 & 0x0Fu), dot(q0, x0),
                     fma(float(b1 & 0x0Fu), dot(q1, x1),
                     fma(float(b2 & 0x0Fu), dot(q2, x2),
                         float(b3 & 0x0Fu) * dot(q3, x3))));
    const float dm_s = fma(float(b0 >> 4u), sx0,
                       fma(float(b1 >> 4u), sx1,
                       fma(float(b2 >> 4u), sx2,
                           float(b3 >> 4u) * sx3)));
    return fma(float(dm.x), dq, -float(dm.y) * dm_s);
}

inline uint4 u_ld_u32x4_opt(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    if ((ulong(p) & 3ul) == 0ul) return uint4(*(const device packed_uint4*)p);
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline float u_mlx_q8_g64_dot32(const device uchar* rw, const device uchar* S, const device uchar* B,
                                uint row_idx, uint k, uint k_blocks, bool w_a16,
                                const thread half4 (&xv)[8], float xs) {
    const uint sb_idx = row_idx * k_blocks + (k >> 6u);
    const float sc = u_bf16_to_f32(u_ld_u16_a2(S + (ulong)sb_idx * 2ul));
    const float bi = u_bf16_to_f32(u_ld_u16_a2(B + (ulong)sb_idx * 2ul));
    const device uchar* wp = rw + (ulong)k;
    const uint4 q0 = u_ld_u32x4_opt(wp, w_a16);
    const uint4 q1 = u_ld_u32x4_opt(wp + 16u, w_a16);
    float4 a0 = fma(float4(as_type<uchar4>(q0.x)), float4(xv[0]),
                    float4(as_type<uchar4>(q0.y)) * float4(xv[1]));
    float4 a1 = fma(float4(as_type<uchar4>(q0.z)), float4(xv[2]),
                    float4(as_type<uchar4>(q0.w)) * float4(xv[3]));
    a0 = fma(float4(as_type<uchar4>(q1.x)), float4(xv[4]), a0);
    a1 = fma(float4(as_type<uchar4>(q1.y)), float4(xv[5]), a1);
    a0 = fma(float4(as_type<uchar4>(q1.z)), float4(xv[6]), a0);
    a1 = fma(float4(as_type<uchar4>(q1.w)), float4(xv[7]), a1);
    const float4 dp = a0 + a1;
    return fma(sc, (dp.x + dp.y) + (dp.z + dp.w), bi * xs);
}

// ============================================================================
// 1. M = 1 Bandwidth-Optimal GEMV (4 simdgroups x 2 rows = 8 rows / TG;
//    branch-free fast path on full pairs for max Apple9 occupancy & cold DRAM SOL)
// Grid: (ceil(N/8), 1, 1), TG: (32, 4, 1)
// ============================================================================
kernel void univ_gemv1(
    const device uchar*     W [[buffer(0)]],
    const device uchar*     S [[buffer(1)]],
    const device uchar*     B [[buffer(2)]],
    const device half*      X [[buffer(3)]],
    device float*           Y [[buffer(4)]],
    constant UnivLinParams& p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tgid_x * 8u + sg * 2u;
    if (r0 >= p.N) return;
    const ulong rb = (ulong)p.row_bytes;
    const device uchar* rw0 = W + (ulong)r0 * rb;

    if (FC_QUANT_KIND == 5u && p.group_size == 64u && p.scale_dtype == 0u &&
        ((p.K & 63u) == 0u) && ((ulong(X) & 7ul) == 0ul)) {
        // Vectorized 32-elem/lane MLX_Q8_G64 BF16-scale fast path (4x fewer scale reads, 128-bit coalesced loads).
        const bool w_a16 = ((ulong(W) & 15ul) == 0ul) && ((p.row_bytes & 15u) == 0u);
        if (r0 + 1u < p.N) {
            const device uchar* rw1 = rw0 + rb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint k = lane * 32u; k < p.K; k += 1024u) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const half4 v = xp[j]; xv[j] = v;
                    xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
                }
                acc0 += u_mlx_q8_g64_dot32(rw0, S, B, r0,      k, p.k_blocks, w_a16, xv, xs);
                acc1 += u_mlx_q8_g64_dot32(rw1, S, B, r0 + 1u, k, p.k_blocks, w_a16, xv, xs);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                Y[r0]      = p.add_residual ? (Y[r0]      + acc0) : acc0;
                Y[r0 + 1u] = p.add_residual ? (Y[r0 + 1u] + acc1) : acc1;
            }
            return;
        }
        float acc0 = 0.0f;
        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + k);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j]; xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            acc0 += u_mlx_q8_g64_dot32(rw0, S, B, r0, k, p.k_blocks, w_a16, xv, xs);
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) Y[r0] = p.add_residual ? (Y[r0] + acc0) : acc0;
        return;
    }

    if (FC_QUANT_KIND == 12u && ((ulong(W) & 3ul) == 0ul) && ((ulong(X) & 7ul) == 0ul) && ((p.K & 255u) == 0u)) {
        // Zero-divergence, zero-shuffle direct-L1 Q4_K fast path with exact FP32 nibble dots.
        const uint chunk64 = lane >> 3u;
        const uint sub4    = (lane & 7u) * 4u;
        const uint q_off   = 16u + (chunk64 << 5u) + sub4;
        const uint off     = (chunk64 & 1u) << 1u;
        const bool hi_c    = (chunk64 >= 2u);
        const uint n_blk   = p.K >> 8u;

        if (r0 + 1u < p.N) {
            const device uchar* rw1 = rw0 + rb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint blk = 0u; blk < n_blk; ++blk) {
                const uint k_lo = (blk << 8u) + (chunk64 << 6u) + sub4;
                const float4 xl = float4(*(const device half4*)(X + k_lo));
                const float4 xh = float4(*(const device half4*)(X + k_lo + 32u));
                const float sxl = (xl.x + xl.y) + (xl.z + xl.w);
                const float sxh = (xh.x + xh.y) + (xh.z + xh.w);
                acc0 += u_q4k_block_dot(rw0 + (ulong)blk * 144ul, q_off, off, hi_c, xl, xh, sxl, sxh);
                acc1 += u_q4k_block_dot(rw1 + (ulong)blk * 144ul, q_off, off, hi_c, xl, xh, sxl, sxh);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                Y[r0]      = p.add_residual ? (Y[r0]      + acc0) : acc0;
                Y[r0 + 1u] = p.add_residual ? (Y[r0 + 1u] + acc1) : acc1;
            }
            return;
        }
        float acc0 = 0.0f;
        for (uint blk = 0u; blk < n_blk; ++blk) {
            const uint k_lo = (blk << 8u) + (chunk64 << 6u) + sub4;
            const float4 xl = float4(*(const device half4*)(X + k_lo));
            const float4 xh = float4(*(const device half4*)(X + k_lo + 32u));
            const float sxl = (xl.x + xl.y) + (xl.z + xl.w);
            const float sxh = (xh.x + xh.y) + (xh.z + xh.w);
            acc0 += u_q4k_block_dot(rw0 + (ulong)blk * 144ul, q_off, off, hi_c, xl, xh, sxl, sxh);
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) Y[r0] = p.add_residual ? (Y[r0] + acc0) : acc0;
        return;
    }

    if (FC_QUANT_KIND == 14u && ((ulong(W) & 1ul) == 0ul) && ((ulong(X) & 3ul) == 0ul) && ((p.K & 255u) == 0u)) {
        // Zero-re-read, zero-shuffle direct-L1 Q6_K fast path with exact FP32 pair dots.
        const uint h128    = lane >> 4u;
        const uint l2      = (lane & 15u) * 2u;
        const uint base_is = h128 * 8u + ((lane >> 3u) & 1u);
        const uint n_blk   = p.K >> 8u;

        if (r0 + 1u < p.N) {
            const device uchar* rw1 = rw0 + rb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint blk = 0u; blk < n_blk; ++blk) {
                const uint k0 = (blk << 8u) + (h128 << 7u) + l2;
                const float2 x0 = float2(*(const device half2*)(X + k0 +  0u));
                const float2 x1 = float2(*(const device half2*)(X + k0 + 32u));
                const float2 x2 = float2(*(const device half2*)(X + k0 + 64u));
                const float2 x3 = float2(*(const device half2*)(X + k0 + 96u));
                acc0 += u_q6k_block_dot(rw0 + (ulong)blk * 210ul, h128, l2, base_is, x0, x1, x2, x3);
                acc1 += u_q6k_block_dot(rw1 + (ulong)blk * 210ul, h128, l2, base_is, x0, x1, x2, x3);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                Y[r0]      = p.add_residual ? (Y[r0]      + acc0) : acc0;
                Y[r0 + 1u] = p.add_residual ? (Y[r0 + 1u] + acc1) : acc1;
            }
            return;
        }
        float acc0 = 0.0f;
        for (uint blk = 0u; blk < n_blk; ++blk) {
            const uint k0 = (blk << 8u) + (h128 << 7u) + l2;
            const float2 x0 = float2(*(const device half2*)(X + k0 +  0u));
            const float2 x1 = float2(*(const device half2*)(X + k0 + 32u));
            const float2 x2 = float2(*(const device half2*)(X + k0 + 64u));
            const float2 x3 = float2(*(const device half2*)(X + k0 + 96u));
            acc0 += u_q6k_block_dot(rw0 + (ulong)blk * 210ul, h128, l2, base_is, x0, x1, x2, x3);
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) Y[r0] = p.add_residual ? (Y[r0] + acc0) : acc0;
        return;
    }

    if (FC_QUANT_KIND == 15u && ((ulong(W) & 1ul) == 0ul) && ((ulong(X) & 3ul) == 0ul) && ((p.K & 255u) == 0u)) {
        // Zero-re-read, zero-shuffle direct-L1 Q3_K fast path with exact FP32 pair dots.
        const uint h128   = lane >> 4u;
        const uint l2     = (lane & 15u) * 2u;
        const uint half16 = (lane >> 3u) & 1u;
        const uint lo_sh  = h128 << 2u;
        const uint hi_sh0 = h128 << 2u;
        const uint hi_sh2 = hi_sh0 + 2u;
        const uint hm_sh  = h128 << 2u;
        const uint n_blk  = p.K >> 8u;

        if (r0 + 1u < p.N) {
            const device uchar* rw1 = rw0 + rb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint blk = 0u; blk < n_blk; ++blk) {
                const uint k0 = (blk << 8u) + (h128 << 7u) + l2;
                const float2 x0 = float2(*(const device half2*)(X + k0 +  0u));
                const float2 x1 = float2(*(const device half2*)(X + k0 + 32u));
                const float2 x2 = float2(*(const device half2*)(X + k0 + 64u));
                const float2 x3 = float2(*(const device half2*)(X + k0 + 96u));
                acc0 += u_q3k_block_dot(rw0 + (ulong)blk * 110ul, lane, l2, half16, lo_sh, hi_sh0, hi_sh2, hm_sh, x0, x1, x2, x3);
                acc1 += u_q3k_block_dot(rw1 + (ulong)blk * 110ul, lane, l2, half16, lo_sh, hi_sh0, hi_sh2, hm_sh, x0, x1, x2, x3);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                Y[r0]      = p.add_residual ? (Y[r0]      + acc0) : acc0;
                Y[r0 + 1u] = p.add_residual ? (Y[r0 + 1u] + acc1) : acc1;
            }
            return;
        }
        float acc0 = 0.0f;
        for (uint blk = 0u; blk < n_blk; ++blk) {
            const uint k0 = (blk << 8u) + (h128 << 7u) + l2;
            const float2 x0 = float2(*(const device half2*)(X + k0 +  0u));
            const float2 x1 = float2(*(const device half2*)(X + k0 + 32u));
            const float2 x2 = float2(*(const device half2*)(X + k0 + 64u));
            const float2 x3 = float2(*(const device half2*)(X + k0 + 96u));
            acc0 += u_q3k_block_dot(rw0 + (ulong)blk * 110ul, lane, l2, half16, lo_sh, hi_sh0, hi_sh2, hm_sh, x0, x1, x2, x3);
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) Y[r0] = p.add_residual ? (Y[r0] + acc0) : acc0;
        return;
    }

    if (FC_QUANT_KIND == 16u && ((ulong(W) & 3ul) == 0ul) && ((ulong(X) & 3ul) == 0ul) && ((p.K & 255u) == 0u)) {
        // Zero-re-read, zero-shuffle direct-L1 Q2_K fast path with exact FP32 pair dots.
        const uint h128    = lane >> 4u;
        const uint l2      = (lane & 15u) * 2u;
        const uint base_is = h128 * 8u + ((lane >> 3u) & 1u);
        const uint n_blk   = p.K >> 8u;

        if (r0 + 1u < p.N) {
            const device uchar* rw1 = rw0 + rb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint blk = 0u; blk < n_blk; ++blk) {
                const uint k0 = (blk << 8u) + (h128 << 7u) + l2;
                const float2 x0 = float2(*(const device half2*)(X + k0 +  0u));
                const float2 x1 = float2(*(const device half2*)(X + k0 + 32u));
                const float2 x2 = float2(*(const device half2*)(X + k0 + 64u));
                const float2 x3 = float2(*(const device half2*)(X + k0 + 96u));
                const float sx0 = x0.x + x0.y, sx1 = x1.x + x1.y;
                const float sx2 = x2.x + x2.y, sx3 = x3.x + x3.y;
                acc0 += u_q2k_block_dot(rw0 + (ulong)blk * 84ul, lane, base_is, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
                acc1 += u_q2k_block_dot(rw1 + (ulong)blk * 84ul, lane, base_is, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                Y[r0]      = p.add_residual ? (Y[r0]      + acc0) : acc0;
                Y[r0 + 1u] = p.add_residual ? (Y[r0 + 1u] + acc1) : acc1;
            }
            return;
        }
        float acc0 = 0.0f;
        for (uint blk = 0u; blk < n_blk; ++blk) {
            const uint k0 = (blk << 8u) + (h128 << 7u) + l2;
            const float2 x0 = float2(*(const device half2*)(X + k0 +  0u));
            const float2 x1 = float2(*(const device half2*)(X + k0 + 32u));
            const float2 x2 = float2(*(const device half2*)(X + k0 + 64u));
            const float2 x3 = float2(*(const device half2*)(X + k0 + 96u));
            const float sx0 = x0.x + x0.y, sx1 = x1.x + x1.y;
            const float sx2 = x2.x + x2.y, sx3 = x3.x + x3.y;
            acc0 += u_q2k_block_dot(rw0 + (ulong)blk * 84ul, lane, base_is, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) Y[r0] = p.add_residual ? (Y[r0] + acc0) : acc0;
        return;
    }

    if (r0 + 1u < p.N) {
        const device uchar* rw1 = rw0 + rb;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            float xv[8];
            u_load_x8(X, k, p.K, xv);
            float w0[8];
            univ_load8(rw0, S, B, r0, k, p, w0);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc0 = fma(w0[j], xv[j], acc0);
            float w1[8];
            univ_load8(rw1, S, B, r0 + 1u, k, p, w1);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc1 = fma(w1[j], xv[j], acc1);
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            Y[r0]      = p.add_residual ? (Y[r0]      + acc0) : acc0;
            Y[r0 + 1u] = p.add_residual ? (Y[r0 + 1u] + acc1) : acc1;
        }
        return;
    }

    float acc0 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        float xv[8];
        u_load_x8(X, k, p.K, xv);
        float w0[8];
        univ_load8(rw0, S, B, r0, k, p, w0);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) acc0 = fma(w0[j], xv[j], acc0);
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) Y[r0] = p.add_residual ? (Y[r0] + acc0) : acc0;
}

// ============================================================================
// 1b. M = 1 Split-K GEMV Partials (saturates all 40 cores on huge K, small N)
// Grid: (ceil(N/8), 1, num_splits), TG: (32, 4, 1)
// ============================================================================
kernel void univ_gemv1_sk(
    const device uchar*     W       [[buffer(0)]],
    const device uchar*     S       [[buffer(1)]],
    const device uchar*     B       [[buffer(2)]],
    const device half*      X       [[buffer(3)]],
    device float*           sk_part [[buffer(4)]],
    constant UnivLinParams& p       [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tgid.x * 8u + sg * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.N) return;
    const bool has_r1 = (r1 < p.N);

    const uint n_chunks = (p.K + 255u) >> 8u;
    const uint chunks_per_split = (n_chunks + p.num_splits - 1u) / p.num_splits;
    const uint c_beg = tgid.z * chunks_per_split;
    const uint c_end = min(n_chunks, c_beg + chunks_per_split);

    const device uchar* rw0 = W + (ulong)r0 * (ulong)p.row_bytes;
    const device uchar* rw1 = has_r1 ? (W + (ulong)r1 * (ulong)p.row_bytes) : rw0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint c = c_beg; c < c_end; ++c) {
        const uint k = c * 256u + lane * 8u;
        if (k >= p.K) continue;
        float xv[8];
        u_load_x8(X, k, p.K, xv);
        float w0[8];
        univ_load8(rw0, S, B, r0, k, p, w0);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) acc0 = fma(w0[j], xv[j], acc0);
        if (has_r1) {
            float w1[8];
            univ_load8(rw1, S, B, r1, k, p, w1);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc1 = fma(w1[j], xv[j], acc1);
        }
    }

    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);

    if (lane == 0u) {
        const ulong base = (ulong)tgid.z * (ulong)p.N;
        sk_part[base + r0] = acc0;
        if (has_r1) sk_part[base + r1] = acc1;
    }
}

kernel void univ_sk_reduce1(
    const device float*     sk_part [[buffer(0)]],
    device float*           Y       [[buffer(1)]],
    constant UnivLinParams& p       [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.N) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        acc += sk_part[(ulong)s * (ulong)p.N + gid];
    }
    Y[gid] = p.add_residual ? (Y[gid] + acc) : acc;
}

// ============================================================================
// 2. M = 2..8 Apple9 MMA Decode / Verify Kernel (32 rows x up to 8 tokens / TG)
// Grid: (ceil(N/32), 1, 1), TG: (128, 1, 1)
// ============================================================================
kernel void univ_mma8(
    const device uchar*     W [[buffer(0)]],
    const device uchar*     S [[buffer(1)]],
    const device uchar*     B [[buffer(2)]],
    const device half*      X [[buffer(3)]],
    device float*           Y [[buffer(4)]],
    constant UnivLinParams& p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  sX[8][40];
    threadgroup half  sW[32][40];
    threadgroup float sOut[4][64];

    const uint n_base = tgid_x * 32u;
    if (n_base >= p.N) return;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 2u;          // 0..31
    const uint w_c = (tid & 3u) << 3u;   // 0, 8, 16, 24
    const uint g_row = n_base + w_r;
    const bool row_ok = (g_row < p.N);
    const device uchar* rw = row_ok ? (W + (ulong)g_row * (ulong)p.row_bytes) : W;

    const uint x_m = tid >> 4u;          // 0..7
    const uint x_c = (tid & 15u) << 1u;  // 0, 2, ..., 30

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (x_m < p.M) {
            const uint gk0 = k0 + x_c;
            const device half* xp = X + (ulong)x_m * (ulong)p.K + gk0;
            sX[x_m][x_c + 0u] = (gk0 + 0u < p.K) ? xp[0] : half(0.0h);
            sX[x_m][x_c + 1u] = (gk0 + 1u < p.K) ? xp[1] : half(0.0h);
        } else {
            sX[x_m][x_c + 0u] = half(0.0h);
            sX[x_m][x_c + 1u] = half(0.0h);
        }

        if (row_ok && (k0 + w_c) < p.K) {
            float wf[8];
            univ_load8(rw, S, B, g_row, k0 + w_c, p, wf);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sW[w_r][w_c + j] = clamp_f16(wf[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sW[w_r][w_c + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_r0 = sg * 8u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_mat, b_mat;
            simdgroup_load(a_mat, &sX[0][kk], 40ul, ulong2(0ul, 0ul), false);
            simdgroup_load(b_mat, &sW[sg_r0][kk], 40ul, ulong2(0ul, 0ul), true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[sg][0], 8ul, ulong2(0ul, 0ul), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    const uint sg_n0 = n_base + sg * 8u;
    #pragma unroll
    for (uint e = lane; e < 64u; e += 32u) {
        const uint m_loc = e >> 3u;
        const uint n_loc = e & 7u;
        const uint gn = sg_n0 + n_loc;
        if (m_loc < p.M && gn < p.N) {
            const ulong yi = (ulong)m_loc * (ulong)p.N + (ulong)gn;
            const float v = sOut[sg][e];
            Y[yi] = p.add_residual ? (Y[yi] + v) : v;
        }
    }
}

inline void u_tiled_load(
    threadgroup half (&sX)[2][64][32],
    threadgroup half (&sW)[2][64][32],
    uint buf_idx, uint k0, uint r_loc, uint c_loc,
    bool x_ok, bool w_ok,
    const device half* rx,
    const device uchar* rw,
    const device uchar* S, const device uchar* B,
    uint g_rw,
    constant UnivLinParams& p)
{
    const uint gk = k0 + c_loc;
    threadgroup half4* dx = (threadgroup half4*)(&sX[buf_idx][r_loc][c_loc]);
    if (x_ok && gk + 16u <= p.K && ((ulong(rx + gk) & 7ul) == 0ul)) {
        const device half4* sx = (const device half4*)(rx + gk);
        dx[0] = sx[0]; dx[1] = sx[1]; dx[2] = sx[2]; dx[3] = sx[3];
    } else if (x_ok && gk < p.K) {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) sX[buf_idx][r_loc][c_loc + j] = (gk + j < p.K) ? rx[gk + j] : half(0.0h);
    } else {
        dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
    }

    threadgroup half4* dw = (threadgroup half4*)(&sW[buf_idx][r_loc][c_loc]);
    if (w_ok && gk < p.K) {
        if (FC_QUANT_KIND == 2u && gk + 16u <= p.K && ((ulong(rw + (ulong)gk * 2ul) & 7ul) == 0ul)) {
            // Direct F16 -> sW copy (bypasses half->float->half conversion completely).
            const device half4* sw = (const device half4*)(rw + (ulong)gk * 2ul);
            dw[0] = sw[0]; dw[1] = sw[1]; dw[2] = sw[2]; dw[3] = sw[3];
        } else if (FC_QUANT_KIND == 5u && p.group_size >= 16u && (p.group_size & 15u) == 0u &&
                   p.scale_dtype == 0u && gk + 16u <= p.K) {
            // Bulk 16-byte MLX_Q8 BF16-scale -> sW dequant (1 scale/bias fetch + 1 uint4 load per 16 weights).
            const uint sb_idx = g_rw * p.k_blocks + u_div_hint(gk, p.group_size, p.shift_pack & 0xFFu);
            const float sc = u_bf16_to_f32(u_ld_u16_a2(S + (ulong)sb_idx * 2ul));
            const float bi = u_bf16_to_f32(u_ld_u16_a2(B + (ulong)sb_idx * 2ul));
            const device uchar* wp = rw + (ulong)gk;
            const uint4 w4 = u_ld_u32x4_opt(wp, (ulong(wp) & 15ul) == 0ul);
            const float4 sc4 = float4(sc), bi4 = float4(bi);
            dw[0] = clamp_f16x4(fma(float4(as_type<uchar4>(w4.x)), sc4, bi4));
            dw[1] = clamp_f16x4(fma(float4(as_type<uchar4>(w4.y)), sc4, bi4));
            dw[2] = clamp_f16x4(fma(float4(as_type<uchar4>(w4.z)), sc4, bi4));
            dw[3] = clamp_f16x4(fma(float4(as_type<uchar4>(w4.w)), sc4, bi4));
        } else {
            float wf0[8];
            univ_load8(rw, S, B, g_rw, gk, p, wf0);
            dw[0] = clamp_f16x4(float4(wf0[0], wf0[1], wf0[2], wf0[3]));
            dw[1] = clamp_f16x4(float4(wf0[4], wf0[5], wf0[6], wf0[7]));
            if (gk + 8u < p.K) {
                float wf1[8];
                univ_load8(rw, S, B, g_rw, gk + 8u, p, wf1);
                dw[2] = clamp_f16x4(float4(wf1[0], wf1[1], wf1[2], wf1[3]));
                dw[3] = clamp_f16x4(float4(wf1[4], wf1[5], wf1[6], wf1[7]));
            } else {
                dw[2] = half4(0.0h); dw[3] = half4(0.0h);
            }
        }
    } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
    }
}

inline void u_tiled_mma(
    const threadgroup half (&sX)[2][64][32],
    const threadgroup half (&sW)[2][64][32],
    uint buf_idx, uint m_sg0_l, uint n_sg0_l,
    thread simdgroup_float8x8 (&acc)[4][4])
{
    // Software-pipelined simdgroup_load + MMA (matches common.metal SOL tiled MMA)
    simdgroup_half8x8 a_cur[4], b_cur[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        simdgroup_load(a_cur[i], &sX[buf_idx][m_sg0_l + i * 8u][0], 32ul, ulong2(0ul, 0ul), false);
        simdgroup_load(b_cur[i], &sW[buf_idx][n_sg0_l + i * 8u][0], 32ul, ulong2(0ul, 0ul), true);
    }
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 a_nxt[4], b_nxt[4];
        if (kk + 8u < 32u) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(a_nxt[i], &sX[buf_idx][m_sg0_l + i * 8u][kk + 8u], 32ul, ulong2(0ul, 0ul), false);
                simdgroup_load(b_nxt[i], &sW[buf_idx][n_sg0_l + i * 8u][kk + 8u], 32ul, ulong2(0ul, 0ul), true);
            }
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], a_cur[i], b_cur[j], acc[i][j]);
            }
        }
        if (kk + 8u < 32u) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                a_cur[i] = a_nxt[i];
                b_cur[i] = b_nxt[i];
            }
        }
    }
}

// ============================================================================
// 3. M >= 9 Tiled Apple9 MMA GEMM (64x64x32, 4 simdgroups = 128 threads/TG)
// Exact 16.0 KiB double-buffered sX[2][64][32] + sW[2][64][32] (fits 2 TGs/core = 8 SGs/core!)
// + 1-row-per-thread (16 contiguous K elems) loader + L2-swizzled GROUP_M=8
// + software-pipelined simdgroup_load + epilogue reuses sX[0] (0 extra SRAM).
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void univ_tiled(
    const device uchar*     W [[buffer(0)]],
    const device uchar*     S [[buffer(1)]],
    const device uchar*     B [[buffer(2)]],
    const device half*      X [[buffer(3)]],
    device float*           Y [[buffer(4)]],
    constant UnivLinParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[2][64][32];
    threadgroup half sW[2][64][32];

    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint n_base = n_tile * 64u;
    const uint m_base = m_tile * 64u;
    if (n_base >= p.N || m_base >= p.M || p.K == 0u) return;

    const uint sg_m = sg >> 1u; // 0..1 -> M offset sg_m * 32
    const uint sg_n = sg & 1u;  // 0..1 -> N offset sg_n * 32

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint r_loc = tid >> 1u;         // 0..63 (1 row per thread)
    const uint c_loc = (tid & 1u) << 4u;  // 0 or 16 (16 contiguous elements per thread)

    const uint g_rw = n_base + r_loc;
    const uint g_rx = m_base + r_loc;
    const bool w_ok = (g_rw < p.N);
    const bool x_ok = (g_rx < p.M);
    const device uchar* rw = w_ok ? (W + (ulong)g_rw * (ulong)p.row_bytes) : W;
    const device half*  rx = x_ok ? (X + (ulong)g_rx * (ulong)p.K) : X;

    const uint m_sg0_l = sg_m * 32u;
    const uint n_sg0_l = sg_n * 32u;

    uint cur = 0u;
    u_tiled_load(sX, sW, cur, 0u, r_loc, c_loc, x_ok, w_ok, rx, rw, S, B, g_rw, p);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 32u; k0 < p.K; k0 += 32u) {
        const uint nxt = cur ^ 1u;
        u_tiled_load(sX, sW, nxt, k0, r_loc, c_loc, x_ok, w_ok, rx, rw, S, B, g_rw, p);
        u_tiled_mma(sX, sW, cur, m_sg0_l, n_sg0_l, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
    }
    u_tiled_mma(sX, sW, cur, m_sg0_l, n_sg0_l, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut = (threadgroup float*)(&sX[0][0][0]) + sg * 64u;
    const uint lane = tid & 31u;
    const uint m_sg0 = m_base + sg_m * 32u;
    const uint n_sg0 = n_base + sg_n * 32u;

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint gm0 = m_sg0 + i * 8u;
        if (gm0 >= p.M) continue;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint gn0 = n_sg0 + j * 8u;
            if (gn0 >= p.N) continue;
            simdgroup_store(acc[i][j], sOut, 8ul, ulong2(0ul, 0ul), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = lane; e < 64u; e += 32u) {
                const uint ml = e >> 3u;
                const uint nl = e & 7u;
                if (gm0 + ml < p.M && gn0 + nl < p.N) {
                    const ulong yi = (ulong)(gm0 + ml) * (ulong)p.N + (ulong)(gn0 + nl);
                    const float v = sOut[e];
                    Y[yi] = p.add_residual ? (Y[yi] + v) : v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 4. Fused SwiGLU M = 1 GEMV (reads X once for both Gate and Up!)
// Grid: (ceil(N/8), 1, 1), TG: (32, 4, 1)
// ============================================================================
kernel void univ_swiglu1(
    const device uchar*     Wg [[buffer(0)]],
    const device uchar*     Sg [[buffer(1)]],
    const device uchar*     Bg [[buffer(2)]],
    const device uchar*     Wu [[buffer(3)]],
    const device uchar*     Su [[buffer(4)]],
    const device uchar*     Bu [[buffer(5)]],
    const device half*      X  [[buffer(6)]],
    device half*            Y  [[buffer(7)]],
    constant UnivLinParams& p  [[buffer(8)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tgid_x * 8u + sg * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.N) return;
    const bool has_r1 = (r1 < p.N);

    const device uchar* rwg0 = Wg + (ulong)r0 * (ulong)p.row_bytes;
    const device uchar* rwu0 = Wu + (ulong)r0 * (ulong)p.row_bytes;
    const device uchar* rwg1 = has_r1 ? (Wg + (ulong)r1 * (ulong)p.row_bytes) : rwg0;
    const device uchar* rwu1 = has_r1 ? (Wu + (ulong)r1 * (ulong)p.row_bytes) : rwu0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        float xv[8];
        u_load_x8(X, k, p.K, xv);
        float wg[8], wu[8];
        univ_load8(rwg0, Sg, Bg, r0, k, p, wg);
        univ_load8(rwu0, Su, Bu, r0, k, p, wu);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            g0 = fma(wg[j], xv[j], g0);
            u0 = fma(wu[j], xv[j], u0);
        }
        if (has_r1) {
            univ_load8(rwg1, Sg, Bg, r1, k, p, wg);
            univ_load8(rwu1, Su, Bu, r1, k, p, wu);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                g1 = fma(wg[j], xv[j], g1);
                u1 = fma(wu[j], xv[j], u1);
            }
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (has_r1) { g1 = simd_sum(g1); u1 = simd_sum(u1); }

    if (lane == 0u) {
        Y[r0] = clamp_f16(silu_f32(g0) * u0);
        if (has_r1) Y[r1] = clamp_f16(silu_f32(g1) * u1);
    }
}

// ============================================================================
// 5. Fused SwiGLU M = 2..8 Apple9 MMA (32 rows x up to 8 tokens / TG)
// Grid: (ceil(N/32), 1, 1), TG: (128, 1, 1)
// ============================================================================
kernel void univ_swiglu_mma8(
    const device uchar*     Wg [[buffer(0)]],
    const device uchar*     Sg [[buffer(1)]],
    const device uchar*     Bg [[buffer(2)]],
    const device uchar*     Wu [[buffer(3)]],
    const device uchar*     Su [[buffer(4)]],
    const device uchar*     Bu [[buffer(5)]],
    const device half*      X  [[buffer(6)]],
    device half*            Y  [[buffer(7)]],
    constant UnivLinParams& p  [[buffer(8)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  sX[8][40];
    threadgroup half  sWg[32][40];
    threadgroup half  sWu[32][40];
    threadgroup float sG[4][64];
    threadgroup float sU[4][64];

    const uint n_base = tgid_x * 32u;
    if (n_base >= p.N) return;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 2u;
    const uint w_c = (tid & 3u) << 3u;
    const uint g_row = n_base + w_r;
    const bool row_ok = (g_row < p.N);
    const device uchar* rwg = row_ok ? (Wg + (ulong)g_row * (ulong)p.row_bytes) : Wg;
    const device uchar* rwu = row_ok ? (Wu + (ulong)g_row * (ulong)p.row_bytes) : Wu;

    const uint x_m = tid >> 4u;
    const uint x_c = (tid & 15u) << 1u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (x_m < p.M) {
            const uint gk0 = k0 + x_c;
            const device half* xp = X + (ulong)x_m * (ulong)p.K + gk0;
            sX[x_m][x_c + 0u] = (gk0 + 0u < p.K) ? xp[0] : half(0.0h);
            sX[x_m][x_c + 1u] = (gk0 + 1u < p.K) ? xp[1] : half(0.0h);
        } else {
            sX[x_m][x_c + 0u] = half(0.0h);
            sX[x_m][x_c + 1u] = half(0.0h);
        }

        if (row_ok && (k0 + w_c) < p.K) {
            float wf[8];
            univ_load8(rwg, Sg, Bg, g_row, k0 + w_c, p, wf);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sWg[w_r][w_c + j] = clamp_f16(wf[j]);
            univ_load8(rwu, Su, Bu, g_row, k0 + w_c, p, wf);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sWu[w_r][w_c + j] = clamp_f16(wf[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sWg[w_r][w_c + j] = half(0.0h);
                sWu[w_r][w_c + j] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_r0 = sg * 8u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_mat, bg_mat, bu_mat;
            simdgroup_load(a_mat,  &sX[0][kk],      40ul, ulong2(0ul, 0ul), false);
            simdgroup_load(bg_mat, &sWg[sg_r0][kk], 40ul, ulong2(0ul, 0ul), true);
            simdgroup_load(bu_mat, &sWu[sg_r0][kk], 40ul, ulong2(0ul, 0ul), true);
            simdgroup_multiply_accumulate(acc_g, a_mat, bg_mat, acc_g);
            simdgroup_multiply_accumulate(acc_u, a_mat, bu_mat, acc_u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g, &sG[sg][0], 8ul, ulong2(0ul, 0ul), false);
    simdgroup_store(acc_u, &sU[sg][0], 8ul, ulong2(0ul, 0ul), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    const uint sg_n0 = n_base + sg * 8u;
    #pragma unroll
    for (uint e = lane; e < 64u; e += 32u) {
        const uint m_loc = e >> 3u;
        const uint n_loc = e & 7u;
        const uint gn = sg_n0 + n_loc;
        if (m_loc < p.M && gn < p.N) {
            const float gv = sG[sg][e];
            const float uv = sU[sg][e];
            Y[(ulong)m_loc * (ulong)p.N + (ulong)gn] = clamp_f16(silu_f32(gv) * uv);
        }
    }
}

// ============================================================================
// 6. Fused SwiGLU M >= 9 Tiled Apple9 MMA (64x32x32, 8 simdgroups = 256 threads)
// Grid: (ceil(N/32), ceil(M/64), 1), TG: (256, 1, 1)
// ============================================================================
kernel void univ_swiglu_tiled(
    const device uchar*     Wg [[buffer(0)]],
    const device uchar*     Sg [[buffer(1)]],
    const device uchar*     Bg [[buffer(2)]],
    const device uchar*     Wu [[buffer(3)]],
    const device uchar*     Su [[buffer(4)]],
    const device uchar*     Bu [[buffer(5)]],
    const device half*      X  [[buffer(6)]],
    device half*            Y  [[buffer(7)]],
    constant UnivLinParams& p  [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  sX[64][40];
    threadgroup half  sWg[32][40];
    threadgroup half  sWu[32][40];
    threadgroup float sG[8][64];
    threadgroup float sU[8][64];

    const uint n_base = tgid.x * 32u;
    const uint m_base = tgid.y * 64u;
    if (n_base >= p.N || m_base >= p.M) return;

    const uint sg_m = sg >> 1u; // 0..3 -> M offset sg_m * 16
    const uint sg_n = sg & 1u;  // 0..1 -> N offset sg_n * 16

    simdgroup_float8x8 ag[2][2], au[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            ag[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint x_r = tid >> 2u;
    const uint x_c = (tid & 3u) << 3u;
    const uint g_rx = m_base + x_r;
    const bool x_ok = (g_rx < p.M);
    const device half* rx = x_ok ? (X + (ulong)g_rx * (ulong)p.K) : X;

    const bool is_up = (tid >= 128u);
    const uint w_tid = tid & 127u;
    const uint w_r = w_tid >> 2u;
    const uint w_c = (w_tid & 3u) << 3u;
    const uint g_rw = n_base + w_r;
    const bool w_ok = (g_rw < p.N);
    const device uchar* rw = w_ok ? ((is_up ? Wu : Wg) + (ulong)g_rw * (ulong)p.row_bytes) : Wg;
    const device uchar* rs = is_up ? Su : Sg;
    const device uchar* rb = is_up ? Bu : Bg;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint gk_x = k0 + x_c;
        if (x_ok && gk_x + 8u <= p.K && ((ulong(rx + gk_x) & 7ul) == 0ul)) {
            const half4 h0 = *(const device half4*)(rx + gk_x);
            const half4 h1 = *(const device half4*)(rx + gk_x + 4u);
            sX[x_r][x_c + 0u] = h0.x; sX[x_r][x_c + 1u] = h0.y;
            sX[x_r][x_c + 2u] = h0.z; sX[x_r][x_c + 3u] = h0.w;
            sX[x_r][x_c + 4u] = h1.x; sX[x_r][x_c + 5u] = h1.y;
            sX[x_r][x_c + 6u] = h1.z; sX[x_r][x_c + 7u] = h1.w;
        } else if (x_ok && gk_x < p.K) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sX[x_r][x_c + j] = (gk_x + j < p.K) ? rx[gk_x + j] : half(0.0h);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sX[x_r][x_c + j] = half(0.0h);
        }

        const uint gk_w = k0 + w_c;
        if (w_ok && gk_w < p.K) {
            float wf[8];
            univ_load8(rw, rs, rb, g_rw, gk_w, p, wf);
            if (is_up) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sWu[w_r][w_c + j] = clamp_f16(wf[j]);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sWg[w_r][w_c + j] = clamp_f16(wf[j]);
            }
        } else {
            if (is_up) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sWu[w_r][w_c + j] = half(0.0h);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sWg[w_r][w_c + j] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_sg0 = sg_m * 16u;
        const uint n_sg0 = sg_n * 16u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_m[2], bg_n[2], bu_n[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_load(a_m[i], &sX[m_sg0 + i * 8u][kk], 40ul, ulong2(0ul, 0ul), false);
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(bg_n[j], &sWg[n_sg0 + j * 8u][kk], 40ul, ulong2(0ul, 0ul), true);
                simdgroup_load(bu_n[j], &sWu[n_sg0 + j * 8u][kk], 40ul, ulong2(0ul, 0ul), true);
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(ag[i][j], a_m[i], bg_n[j], ag[i][j]);
                    simdgroup_multiply_accumulate(au[i][j], a_m[i], bu_n[j], au[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tid & 31u;
    const uint m_sg0 = m_base + sg_m * 16u;
    const uint n_sg0 = n_base + sg_n * 16u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint gm0 = m_sg0 + i * 8u;
        if (gm0 >= p.M) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint gn0 = n_sg0 + j * 8u;
            if (gn0 >= p.N) continue;
            simdgroup_store(ag[i][j], &sG[sg][0], 8ul, ulong2(0ul, 0ul), false);
            simdgroup_store(au[i][j], &sU[sg][0], 8ul, ulong2(0ul, 0ul), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = lane; e < 64u; e += 32u) {
                const uint ml = e >> 3u;
                const uint nl = e & 7u;
                if (gm0 + ml < p.M && gn0 + nl < p.N) {
                    const float gv = sG[sg][e];
                    const float uv = sU[sg][e];
                    Y[(ulong)(gm0 + ml) * (ulong)p.N + (ulong)(gn0 + nl)] = clamp_f16(silu_f32(gv) * uv);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 7. Fused LM-Head M = 1 GEMV + Optional Softcap + Partial Argmax
// Grid: (ceil(V/8), 1, 1), TG: (32, 4, 1) -> emits 1 UnivArgmaxOut per TG
// ============================================================================
kernel void univ_head_argmax1(
    const device uchar*     W      [[buffer(0)]],
    const device uchar*     S      [[buffer(1)]],
    const device uchar*     B      [[buffer(2)]],
    const device half*      X      [[buffer(3)]],
    device float*           logits [[buffer(4)]],
    device UnivArgmaxOut*   parts  [[buffer(5)]],
    constant UnivLinParams& p      [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_val[8];
    threadgroup uint  tg_idx[8];

    const uint r0 = tgid_x * 8u + sg * 2u;
    const uint r1 = r0 + 1u;
    const bool has_r0 = (r0 < p.N);
    const bool has_r1 = (r1 < p.N);

    float acc0 = -INFINITY;
    float acc1 = -INFINITY;
    if (has_r0) {
        const device uchar* rw0 = W + (ulong)r0 * (ulong)p.row_bytes;
        const device uchar* rw1 = has_r1 ? (W + (ulong)r1 * (ulong)p.row_bytes) : rw0;
        float s0 = 0.0f, s1 = 0.0f;
        if (FC_QUANT_KIND == 5u && p.group_size == 64u && p.scale_dtype == 0u &&
            ((p.K & 63u) == 0u) && ((ulong(X) & 7ul) == 0ul)) {
            const bool w_a16 = ((ulong(W) & 15ul) == 0ul) && ((p.row_bytes & 15u) == 0u);
            for (uint k = lane * 32u; k < p.K; k += 1024u) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const half4 v = xp[j]; xv[j] = v;
                    xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
                }
                s0 += u_mlx_q8_g64_dot32(rw0, S, B, r0, k, p.k_blocks, w_a16, xv, xs);
                if (has_r1) s1 += u_mlx_q8_g64_dot32(rw1, S, B, r1, k, p.k_blocks, w_a16, xv, xs);
            }
        } else {
            for (uint k = lane * 8u; k < p.K; k += 256u) {
                float xv[8];
                u_load_x8(X, k, p.K, xv);
                float w0[8];
                univ_load8(rw0, S, B, r0, k, p, w0);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) s0 = fma(w0[j], xv[j], s0);
                if (has_r1) {
                    float w1[8];
                    univ_load8(rw1, S, B, r1, k, p, w1);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) s1 = fma(w1[j], xv[j], s1);
                }
            }
        }
        acc0 = simd_sum(s0);
        if (has_r1) acc1 = simd_sum(s1);
    }

    if (lane == 0u) {
        if (has_r0) {
            if (p.softcap > 0.0f && is_finite_f32(acc0)) acc0 = p.softcap * tanh(clamp(acc0 / p.softcap, -15.0f, 15.0f));
            if (p.add_residual == 0u) logits[r0] = acc0;
        }
        if (has_r1) {
            if (p.softcap > 0.0f && is_finite_f32(acc1)) acc1 = p.softcap * tanh(clamp(acc1 / p.softcap, -15.0f, 15.0f));
            if (p.add_residual == 0u) logits[r1] = acc1;
        }
        const bool ok0 = has_r0 && is_finite_f32(acc0);
        const bool ok1 = has_r1 && is_finite_f32(acc1);
        tg_val[sg * 2u + 0u] = ok0 ? acc0 : -INFINITY;
        tg_idx[sg * 2u + 0u] = ok0 ? r0   : 0xFFFFFFFFu;
        tg_val[sg * 2u + 1u] = ok1 ? acc1 : -INFINITY;
        tg_idx[sg * 2u + 1u] = ok1 ? r1   : 0xFFFFFFFFu;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float vi = tg_val[i];
            const uint  ii = tg_idx[i];
            if (ii != 0xFFFFFFFFu && is_finite_f32(vi) &&
                (bi == 0xFFFFFFFFu || vi > bv || (vi == bv && ii < bi))) {
                bv = vi;
                bi = ii;
            }
        }
        const uint fallback_idx = (tgid_x * 8u < p.N) ? (tgid_x * 8u) : 0u;
        parts[tgid_x] = UnivArgmaxOut{(bi == 0xFFFFFFFFu) ? fallback_idx : bi, bv};
    }
}

// Standalone fallback: SiLU(gate_f32) * up_f32 -> half (for heterogeneous gate/up quant pairs)
kernel void univ_silu_mul_f32_to_f16(
    const device float* gate  [[buffer(0)]],
    const device float* up    [[buffer(1)]],
    device half*        out   [[buffer(2)]],
    constant uint&      numel [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= numel) return;
    const float g = gate[gid];
    out[gid] = clamp_f16(silu_f32(g) * up[gid]);
}

// ============================================================================
// 8. Universal FastLmHead Stage-2 Exact Gather (M = 1..256, ALL QuantKinds 0..19)
//    Computes exact dot product X[m] @ W_lm[cand_ids[m, k]] (+ optional softcap)
//    for shortlisted candidates only.
//    Grid: (ceil(K_sh / 4), M, 1), TG: (32, 4, 1)
// ============================================================================
struct UnivS2GatherParams {
    UnivLinParams lin; // lin.M = M, lin.N = V, lin.K = D, lin.softcap = softcap
    uint K_sh;         // shortlist stride per token row
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void univ_s2_gather_per_tok(
    const device uchar*          W        [[buffer(0)]],
    const device uchar*          S        [[buffer(1)]],
    const device uchar*          B        [[buffer(2)]],
    const device half*           X        [[buffer(3)]],
    const device uint*           cand_ids [[buffer(4)]],
    device float*                out_vals [[buffer(5)]],
    constant UnivS2GatherParams& sp       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint k_idx = tgid.x * 4u + sg;
    const uint m     = tgid.y;
    if (k_idx >= sp.K_sh || m >= sp.lin.M) return;

    const ulong slot = (ulong)m * (ulong)sp.K_sh + (ulong)k_idx;
    const uint vid   = cand_ids[slot];
    if (vid >= sp.lin.N) {
        if (lane == 0u) out_vals[slot] = -INFINITY;
        return;
    }

    const device half*  xm = X + (ulong)m * (ulong)sp.lin.K;
    const device uchar* rw = W + (ulong)vid * (ulong)sp.lin.row_bytes;
    float acc = 0.0f;
    if (FC_QUANT_KIND == 5u && sp.lin.group_size == 64u && sp.lin.scale_dtype == 0u &&
        ((sp.lin.K & 63u) == 0u) && ((ulong(xm) & 7ul) == 0ul)) {
        const bool w_a16 = ((ulong(W) & 15ul) == 0ul) && ((sp.lin.row_bytes & 15u) == 0u);
        for (uint k = lane * 32u; k < sp.lin.K; k += 1024u) {
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xm + k);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j]; xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            acc += u_mlx_q8_g64_dot32(rw, S, B, vid, k, sp.lin.k_blocks, w_a16, xv, xs);
        }
    } else {
        for (uint k = lane * 8u; k < sp.lin.K; k += 256u) {
            float xv[8];
            u_load_x8(xm, k, sp.lin.K, xv);
            float wv[8];
            univ_load8(rw, S, B, vid, k, sp.lin, wv);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc = fma(wv[j], xv[j], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (sp.lin.softcap > 0.0f && is_finite_f32(acc)) {
            acc = sp.lin.softcap * tanh(clamp(acc / sp.lin.softcap, -15.0f, 15.0f));
        }
        out_vals[slot] = acc;
    }
}

// ============================================================================
// 9. Universal Zero-Wire Dynamic-INT8 FWHT ANE-Split Matrix Staging (ALL QuantKinds 0..19)
//    Stages submatrix W[row_start..row_start+row_count-1, col_start..col_start+col_count-1]
//    with optional contiguous H_64 FWHT along K -> transposed [col_count, row_count] INT8
//    + per-row FP16 scale into CoreML IOSurface buffers.
//    Grid: (ceil(row_count / 16), 1, 1), TG: (256, 1, 1) (8 SGs x 32 lanes)
// ============================================================================
constant float kUnivAneQ8Sc   = 0.00787353515625f;       // exact FP16(0x1.02p-7)
constant float kUnivAneQ8Span = 127.0f * 0.00787353515625f;

inline half univ_ane_safe_scale(float amax) {
    const float s = clamp(amax / kUnivAneQ8Span, 6.103515625e-5f, 65504.0f);
    half sh = half(s);
    if (float(sh) <= 0.0f) sh = half(6.103515625e-5h);
    return sh;
}

inline char univ_ane_q8(float v, float inv_s) {
    const float q = v * inv_s;
    if (is_nan_f32(v) || is_nan_f32(q)) return char(0);
    return char(int(rint(clamp(q, -127.0f, 127.0f))));
}

inline void univ_fwht64_8lane(thread float v[8], uint lane) {
    // Exact unnormalized H_64 = H_8 (x) H_8 across 8 contiguous lanes (l8 = lane & 7, 8 elems/lane).
    // Stage 1-3: H_8 in registers (bits 0, 1, 2).
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {
        const float a = v[i], b = v[i + 1u];
        v[i] = a + b; v[i + 1u] = a - b;
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 4u) {
        const float a0 = v[i], b0 = v[i + 2u], a1 = v[i + 1u], b1 = v[i + 3u];
        v[i] = a0 + b0; v[i + 2u] = a0 - b0;
        v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float a = v[j], b = v[j + 4u];
        v[j] = a + b; v[j + 4u] = a - b;
    }
    // Stage 4-6: H_8 across the 8-lane sub-warp via xor 1, 2, 4 (bits 3, 4, 5).
    const bool h0 = (lane & 1u) != 0u;
    const bool h1 = (lane & 2u) != 0u;
    const bool h2 = (lane & 4u) != 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float x = v[j];
        float p0 = simd_shuffle_xor(x, ushort(1u));
        x = h0 ? (p0 - x) : (x + p0);
        float p1 = simd_shuffle_xor(x, ushort(2u));
        x = h1 ? (p1 - x) : (x + p1);
        float p2 = simd_shuffle_xor(x, ushort(4u));
        v[j] = h2 ? (p2 - x) : (x + p2);
    }
}

struct UnivAneStageParams {
    UnivLinParams lin;   // full matrix metadata (N, K, row_bytes, group_size, k_blocks, shift_pack, ...)
    uint  row_start;
    uint  row_count;     // multiple of 16
    uint  col_start;     // multiple of 64
    uint  col_count;     // multiple of 64
    uint  dst_stride_i8; // byte stride of each row in dst_i8 ([col_count, row_count])
    uint  fwht_blk;      // 64 or 0
    float fwht_scale;    // 0.125f (gate/up) or act_inv_scale (down) when fwht_blk == 64; 1.0f otherwise
    uint  pad0;
};

inline void univ_ane_stage_mat_impl(
    const device uchar*          W,
    const device uchar*          S,
    const device uchar*          B,
    device char*                 dst_i8,
    device half*                 scale_f16,
    constant UnivAneStageParams& sp,
    threadgroup char             (&sT)[256][20],
    threadgroup float            (&sInv)[16],
    uint tgid_x,
    uint tid,
    uint lane,
    uint sg)
{
    const uint r_loc0 = tgid_x * 16u;
    if (r_loc0 >= sp.row_count) return;

    const bool  do_h64 = (sp.fwht_blk == 64u);
    const float h_sc   = do_h64 ? sp.fwht_scale : 1.0f;
    const uint  grp    = lane >> 3u;      // 0..3 (4 blocks of 64 cols = 256 cols / SG step)
    const uint  l8     = lane & 7u;       // 0..7 (8 elems/lane -> 64 elems)
    const uint  k_loc  = grp * 64u + l8 * 8u;

    const uint  r0   = r_loc0 + sg * 2u + 0u;
    const uint  r1   = r_loc0 + sg * 2u + 1u;
    const bool  ok0  = (r0 < sp.row_count);
    const bool  ok1  = (r1 < sp.row_count);
    const uint  gr0  = sp.row_start + (ok0 ? r0 : 0u);
    const uint  gr1  = sp.row_start + (ok1 ? r1 : 0u);
    const device uchar* rw0 = W + (ulong)gr0 * (ulong)sp.lin.row_bytes;
    const device uchar* rw1 = W + (ulong)gr1 * (ulong)sp.lin.row_bytes;

    // 1-Pass Bit-Exact Fast Path (col_count <= 512): buffers dequantized + FWHT64 values in FP32
    // registers (32 floats/thread, zero spills, zero precision loss), cutting DRAM weight reads by 2x.
    if (sp.col_count <= 512u) {
        float b0[2][8];
        float b1[2][8];
        float amax0 = 0.0f;
        float amax1 = 0.0f;
        const uint n_chunks = (sp.col_count + 255u) >> 8u;

        for (uint ci = 0u; ci < n_chunks; ++ci) {
            const uint k_rel = ci * 256u + k_loc;
            if (k_rel < sp.col_count) {
                if (ok0) {
                    univ_load8(rw0, S, B, gr0, sp.col_start + k_rel, sp.lin, b0[ci]);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if (k_rel + j >= sp.col_count) b0[ci][j] = 0.0f;
                    }
                    if (do_h64) univ_fwht64_8lane(b0[ci], lane);
                    float lm = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if (k_rel + j < sp.col_count) lm = max(lm, fabs(b0[ci][j]));
                    }
                    amax0 = max(amax0, lm);
                }
                if (ok1) {
                    univ_load8(rw1, S, B, gr1, sp.col_start + k_rel, sp.lin, b1[ci]);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if (k_rel + j >= sp.col_count) b1[ci][j] = 0.0f;
                    }
                    if (do_h64) univ_fwht64_8lane(b1[ci], lane);
                    float lm = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if (k_rel + j < sp.col_count) lm = max(lm, fabs(b1[ci][j]));
                    }
                    amax1 = max(amax1, lm);
                }
            }
        }
        amax0 = simd_max(amax0) * h_sc;
        amax1 = simd_max(amax1) * h_sc;
        float inv0 = 0.0f;
        float inv1 = 0.0f;
        if (lane == 0u) {
            if (ok0) {
                const half sc = univ_ane_safe_scale(amax0);
                scale_f16[r0] = sc;
                inv0 = (amax0 > 0.0f) ? (h_sc / (float(sc) * kUnivAneQ8Sc)) : 0.0f;
            }
            if (ok1) {
                const half sc = univ_ane_safe_scale(amax1);
                scale_f16[r1] = sc;
                inv1 = (amax1 > 0.0f) ? (h_sc / (float(sc) * kUnivAneQ8Sc)) : 0.0f;
            }
        }
        inv0 = simd_broadcast_first(inv0);
        inv1 = simd_broadcast_first(inv1);

        for (uint ci = 0u; ci < n_chunks; ++ci) {
            const uint k0      = ci * 256u;
            const uint chunk_k = min(256u, sp.col_count - k0);
            const uint k_rel   = k0 + k_loc;
            if (k_rel < sp.col_count) {
                if (ok0) {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        sT[k_loc + j][sg * 2u + 0u] = (k_rel + j < sp.col_count) ? univ_ane_q8(b0[ci][j], inv0) : char(0);
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sT[k_loc + j][sg * 2u + 0u] = 0;
                }
                if (ok1) {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        sT[k_loc + j][sg * 2u + 1u] = (k_rel + j < sp.col_count) ? univ_ane_q8(b1[ci][j], inv1) : char(0);
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) sT[k_loc + j][sg * 2u + 1u] = 0;
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sT[k_loc + j][sg * 2u + 0u] = 0;
                    sT[k_loc + j][sg * 2u + 1u] = 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < chunk_k) {
                device char* dst_row = dst_i8 + (ulong)(k0 + tid) * (ulong)sp.dst_stride_i8 + (ulong)r_loc0;
                if (r_loc0 + 16u <= sp.row_count && (ulong(dst_row) & 15ul) == 0ul) {
                    const threadgroup uint* sp4 = (const threadgroup uint*)(&sT[tid][0]);
                    *(device uint4*)dst_row = uint4(sp4[0], sp4[1], sp4[2], sp4[3]);
                } else {
                    for (uint j = 0u; j < 16u && r_loc0 + j < sp.row_count; ++j) {
                        dst_row[j] = sT[tid][j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // 2-Pass Streaming Path (col_count > 512): Pass 1 finds exact per-row amax (warming L2/SLC),
    // Pass 2 quantizes + transposes 256 cols at a time with coalesced uint4 writes.
    #pragma unroll
    for (uint ri = 0u; ri < 2u; ++ri) {
        const uint r_in_tg = sg * 2u + ri;
        const uint r_loc   = r_loc0 + r_in_tg;
        float amax = 0.0f;
        if (r_loc < sp.row_count) {
            const uint g_row = sp.row_start + r_loc;
            const device uchar* rw = (ri == 0u) ? rw0 : rw1;
            for (uint k0 = 0u; k0 < sp.col_count; k0 += 256u) {
                const uint k_rel = k0 + k_loc;
                if (k_rel < sp.col_count) {
                    float v[8];
                    univ_load8(rw, S, B, g_row, sp.col_start + k_rel, sp.lin, v);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if (k_rel + j >= sp.col_count) v[j] = 0.0f;
                    }
                    if (do_h64) univ_fwht64_8lane(v, lane);
                    float lm = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if (k_rel + j < sp.col_count) lm = max(lm, fabs(v[j]));
                    }
                    amax = max(amax, lm);
                }
            }
        }
        amax = simd_max(amax) * h_sc;
        if (lane == 0u) {
            if (r_loc < sp.row_count) {
                const half sc = univ_ane_safe_scale(amax);
                scale_f16[r_loc] = sc;
                sInv[r_in_tg] = (amax > 0.0f) ? (h_sc / (float(sc) * kUnivAneQ8Sc)) : 0.0f;
            } else {
                sInv[r_in_tg] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv0 = sInv[sg * 2u + 0u];
    const float inv1 = sInv[sg * 2u + 1u];

    for (uint k0 = 0u; k0 < sp.col_count; k0 += 256u) {
        const uint chunk_k = min(256u, sp.col_count - k0);
        const uint k_rel   = k0 + k_loc;
        if (k_rel < sp.col_count) {
            if (ok0) {
                float v[8];
                univ_load8(rw0, S, B, gr0, sp.col_start + k_rel, sp.lin, v);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (k_rel + j >= sp.col_count) v[j] = 0.0f;
                }
                if (do_h64) univ_fwht64_8lane(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sT[k_loc + j][sg * 2u + 0u] = (k_rel + j < sp.col_count) ? univ_ane_q8(v[j], inv0) : char(0);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sT[k_loc + j][sg * 2u + 0u] = 0;
            }
            if (ok1) {
                float v[8];
                univ_load8(rw1, S, B, gr1, sp.col_start + k_rel, sp.lin, v);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (k_rel + j >= sp.col_count) v[j] = 0.0f;
                }
                if (do_h64) univ_fwht64_8lane(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sT[k_loc + j][sg * 2u + 1u] = (k_rel + j < sp.col_count) ? univ_ane_q8(v[j], inv1) : char(0);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sT[k_loc + j][sg * 2u + 1u] = 0;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sT[k_loc + j][sg * 2u + 0u] = 0;
                sT[k_loc + j][sg * 2u + 1u] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk_k) {
            device char* dst_row = dst_i8 + (ulong)(k0 + tid) * (ulong)sp.dst_stride_i8 + (ulong)r_loc0;
            if (r_loc0 + 16u <= sp.row_count && (ulong(dst_row) & 15ul) == 0ul) {
                const threadgroup uint* sp4 = (const threadgroup uint*)(&sT[tid][0]);
                *(device uint4*)dst_row = uint4(sp4[0], sp4[1], sp4[2], sp4[3]);
            } else {
                for (uint j = 0u; j < 16u && r_loc0 + j < sp.row_count; ++j) {
                    dst_row[j] = sT[tid][j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void univ_ane_stage_mat_i8(
    const device uchar*          W         [[buffer(0)]],
    const device uchar*          S         [[buffer(1)]],
    const device uchar*          B         [[buffer(2)]],
    device char*                 dst_i8    [[buffer(3)]],
    device half*                 scale_f16 [[buffer(4)]],
    constant UnivAneStageParams& sp        [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup char  sT[256][20];        // 5.0 KiB bank-conflict-free transpose staging
    threadgroup float sInv[16];
    univ_ane_stage_mat_impl(W, S, B, dst_i8, scale_f16, sp, sT, sInv, tgid, tid, lane, sg);
}

// Fused Gate + Up universal ANE staging (1 dispatch for both matrices, tgid.y=0 -> gate, tgid.y=1 -> up).
// Grid: (ceil(row_count / 16), 2, 1), TG: (256, 1, 1), 5.0 KiB SRAM (zero occupancy loss).
kernel void univ_ane_stage_gateup_i8(
    const device uchar*          Wg         [[buffer(0)]],
    const device uchar*          Sg         [[buffer(1)]],
    const device uchar*          Bg         [[buffer(2)]],
    const device uchar*          Wu         [[buffer(3)]],
    const device uchar*          Su         [[buffer(4)]],
    const device uchar*          Bu         [[buffer(5)]],
    device char*                 dst_g_i8   [[buffer(6)]],
    device half*                 scale_g    [[buffer(7)]],
    device char*                 dst_u_i8   [[buffer(8)]],
    device half*                 scale_u    [[buffer(9)]],
    constant UnivAneStageParams& sp         [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup char  sT[256][20];        // 5.0 KiB bank-conflict-free transpose staging
    threadgroup float sInv[16];
    if (tgid.y == 0u) {
        univ_ane_stage_mat_impl(Wg, Sg, Bg, dst_g_i8, scale_g, sp, sT, sInv, tgid.x, tid, lane, sg);
    } else {
        univ_ane_stage_mat_impl(Wu, Su, Bu, dst_u_i8, scale_u, sp, sT, sInv, tgid.x, tid, lane, sg);
    }
}

// End of universal_linear.metal (specialized via FC_QUANT_KIND [[function_constant(0)]])
