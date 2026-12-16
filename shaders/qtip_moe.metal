// Apple9 Zero-LUT QTIP-256st (L=8) Bitshift Trellis MoE Metal 3.0 Kernels
//
// Highlights:
//   - V4 Zero-Branch Compile-Time-Constant-Shift 32-Lane SOA payload + 1-byte tail
//     (exact 16/20/24/28 uint32s per 256-weight K-block for R=2.0/2.5/3.0/3.5, zero padding waste).
//   - Unified V=2 Zero-LUT 1Mul + 0x3C00 Half2 BitTrick + Poly7-BT edge decoder (0-diff CPU <-> GPU):
//       * Zero LUT DRAM, zero TG-LUT SRAM, zero L1D cache thrashing on real random Viterbi bitstreams!
//       * Exact IEEE-754 binary16 constants -> verified 0 bit diffs across all 65,536 FP16 weights vs ARM NEON.
//       * Beats optimal Gaussian `ndtri` at R=2.0 (-5.7% MSE) & R=3.0 (-3.1% MSE); 2.0x-2.4x faster than LUT!
//   - Fused in-register Block-256 FWHT inside M=1 kernels -> exact 2 dispatches total for M=1 (`GU` + `DN`)!
//   - Standalone zero-SMEM `qtip_fwht256_f16` (< 0.005 ms) + GPU bucket sort + indirect hybrid M=2..16 dispatch:
//       * cnt <= 2 -> V4 SOA + Zero-LUT Poly7-BT (fast paths cnt=1, cnt=2)
//       * cnt >= 3 -> simdgroup_half8x8 MMA8 + Zero-LUT Poly7-BT (BK=64, SB_STRIDE=66, layout-free simdgroup_store)
//   - Compiles cleanly with: xcrun -sdk macosx metal -std=metal3.0 -O3 -Wall -Wextra -Werror
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// ABI Parameter Structs (match src/core/qtip_moe_cache.hpp)
// ============================================================================
struct QtipMoeParams {
    uint E;
    uint D;
    uint I;
    uint M;
    uint top_k;
    uint HC;
    uint seed_gu;
    uint seed_dn;
};

struct QtipMoeItem {
    uint expert_id;
    uint slot_off;
    uint tok_count;
    uint pad0;
};

struct QtipFwhtParams {
    uint num_rows;
    uint K;
    uint seed;
    uint pad0;
};

struct QtipDequantParams {
    uint N;
    uint K;
    uint expert_idx;
    uint pad0;
};

struct QtipEncPrepParams {
    uint E_chunk;
    uint N;
    uint K;
    uint seed;
    uint sb_is_fp16;
    uint src_is_bf16;
    uint pad0;
    uint pad1;
};

struct QtipEncVitParams {
    uint E_chunk;
    uint N;
    uint n_kblks;
    uint pad0;
};

struct QtipEncLdlqVitParams {
    uint E_chunk;
    uint N;
    uint K;
    uint kb;
    uint write_err;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct QtipEncGemmParams {
    uint  M;
    uint  N;
    uint  K;
    uint  ldA;
    uint  ldB;
    uint  ldC;
    float alpha;
    float beta;
};

struct QtipEncScaleParams {
    uint R;
    uint K;
    uint has_qh;
    uint pad0;
};

// ============================================================================
// Common Math, Sign, Zero-LUT Poly7-BT, Q4 Shared-Expert & Bitshift Helpers
// ============================================================================
inline float qtip_sign(uint seed, uint col) {
    uint h = (col ^ (seed * 2654435761u)) * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

inline float qtip_silu(float x) {
    return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

// Compile-time constant-shift (L+B)-bit extraction from register array `w[]` (L+B <= 15).
inline uint cext(const thread uint* w, uint bit, uint mask) {
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    if (sh == 0u) return w[wi] & mask;
    if (sh + 15u <= 32u) return (w[wi] >> sh) & mask;
    return ((w[wi] >> sh) | (w[wi + 1u] << (32u - sh))) & mask;
}

// Zero-LUT 1Mul + 0x3C00 Half2 BitTrick + Odd Poly7 Gaussian Shaper (V=2).
// Exact binary16-representable constants guarantee 0 bit diffs against CPU ARMv8.2 FP16 FMA!
inline half2 qtip_poly7_bt(uint edge) {
    uint h = edge * 0x9E3779B1u;
    h ^= (h >> 16u);
    const half2 u  = as_type<half2>((h & 0x03FF03FFu) | 0x3C003C00u);
    const half2 z  = fma(u, half2(2.0h), half2(-2.998046875h));
    const half2 zz = z * z;
    const half2 p  = fma(zz,
                         fma(zz,
                             fma(zz, half2(6.16015625h), half2(-7.77734375h)),
                             half2(3.306640625h)),
                         half2(0.98583984375h));
    return (z * p).yx;
}

// Unaligned-safe Q4_G64 helpers for optional exact shared_expert.down_proj fusion.
inline uint qtip_ld_u32u(const device uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline uint4 qtip_ld_u16bu(const device uchar* p) {
    return uint4(qtip_ld_u32u(p + 0u), qtip_ld_u32u(p + 4u),
                 qtip_ld_u32u(p + 8u), qtip_ld_u32u(p + 12u));
}

inline float qtip_ld_bf16u(const device uchar* p) {
    const uint bits = (uint(p[0]) | (uint(p[1]) << 8u)) << 16u;
    return as_type<float>(bits);
}

inline float qtip_q4_dot32_tg(uint4 uq, const threadgroup half4* xv) {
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

// Rate metadata helpers (RATE_CODE: 0=R2.0, 1=R2.5, 2=R3.0, 3=R3.5; all V=2).
template <uint RATE_CODE>
constexpr uint rate_pay_u32() {
    return (RATE_CODE == 0u) ? 16u : ((RATE_CODE == 1u) ? 20u : ((RATE_CODE == 2u) ? 24u : 28u));
}

// In-register simdgroup Block-256 FWHT helper (3 local + 5 simd_shuffle_xor stages + 1/16 scale).
inline void qtip_fwht256_regs(const device half* row_base, uint kb_col_base, uint seed, uint lane,
                              thread half4& out0, thread half4& out1) {
    const uint col_base = kb_col_base + lane * 8u;
    const device half4* src4 = (const device half4*)(row_base + col_base);
    const half4 h0 = src4[0];
    const half4 h1 = src4[1];

    float v[8];
    v[0] = float(h0.x) * qtip_sign(seed, col_base + 0u);
    v[1] = float(h0.y) * qtip_sign(seed, col_base + 1u);
    v[2] = float(h0.z) * qtip_sign(seed, col_base + 2u);
    v[3] = float(h0.w) * qtip_sign(seed, col_base + 3u);
    v[4] = float(h1.x) * qtip_sign(seed, col_base + 4u);
    v[5] = float(h1.y) * qtip_sign(seed, col_base + 5u);
    v[6] = float(h1.z) * qtip_sign(seed, col_base + 6u);
    v[7] = float(h1.w) * qtip_sign(seed, col_base + 7u);

    // Stage 0 (stride 1)
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; i += 2u) {
        const float a = v[i], b = v[i + 1u];
        v[i] = a + b; v[i + 1u] = a - b;
    }
    // Stage 1 (stride 2)
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; i += 4u) {
        const float a0 = v[i], b0 = v[i + 2u];
        const float a1 = v[i + 1u], b1 = v[i + 3u];
        v[i] = a0 + b0; v[i + 2u] = a0 - b0;
        v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
    }
    // Stage 2 (stride 4)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const float a = v[j], b = v[j + 4u];
        v[j] = a + b; v[j + 4u] = a - b;
    }
    // Stages 3..7 (strides 8, 16, 32, 64, 128 across simdgroup lanes)
    const ushort masks[5] = {1u, 2u, 4u, 8u, 16u};
    #pragma clang loop unroll(full)
    for (uint st = 0u; st < 5u; ++st) {
        const ushort m = masks[st];
        const bool hi = ((lane & uint(m)) != 0u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float peer = simd_shuffle_xor(v[j], m);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }

    constexpr float kInvSqrt256 = 0.0625f;
    out0 = half4(half(v[0] * kInvSqrt256), half(v[1] * kInvSqrt256),
                 half(v[2] * kInvSqrt256), half(v[3] * kInvSqrt256));
    out1 = half4(half(v[4] * kInvSqrt256), half(v[5] * kInvSqrt256),
                 half(v[6] * kInvSqrt256), half(v[7] * kInvSqrt256));
}

// ============================================================================
// 1. Standalone Block-256 FWHT Kernel (`qtip_fwht256_f16`, < 0.005 ms)
//    Grid: (K / 256, num_rows, 1), TG: (32, 1, 1)
// ============================================================================
kernel void qtip_fwht256_f16(
    const device half*       X_IN  [[buffer(0)]],
    device half*             X_OUT [[buffer(1)]],
    constant QtipFwhtParams& p     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint kb  = tgid.x;
    const uint row = tgid.y;
    if (kb >= (p.K >> 8u) || row >= p.num_rows) return;

    const ulong row_off = ulong(row) * ulong(p.K);
    half4 o0, o1;
    qtip_fwht256_regs(X_IN + row_off, kb * 256u, p.seed, lane, o0, o1);

    device half4* dst4 = (device half4*)(X_OUT + row_off + kb * 256u + lane * 8u);
    dst4[0] = o0;
    dst4[1] = o1;
}

// ============================================================================
// 2. V4 Constant-Shift Zero-LUT Poly7-BT 256-Weight K-Block Dot Products
//    Dual-accumulator FP32 float2 FMA runs in parallel with FP16 Poly7-BT
//    on Apple9 dual pipes (<1e-4 rel_L2, zero FP16 overflow, 0 LUT reads!).
// ============================================================================
template <uint RATE_CODE, typename Half2Ptr>
inline float qtip_dot_kblock_1(
    const device uint* bp,
    uint               tail_b,
    Half2Ptr           xp
) {
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    if (RATE_CODE == 0u) {
        // R=2.0 (B=4, V=2): 16 chunks x 1 uint32 (8 steps = 16 weights = 8 half2s each)
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 16u; ++ch) {
            uint w[2];
            w[0] = w_next;
            w[1] = (ch < 15u) ? bp[(ch + 1u) * 32u] : tail_b;
            w_next = w[1];
            Half2Ptr xch = xp + ch * 8u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) {
                const half2 wv = qtip_poly7_bt(cext(w, s * 4u, 0x0FFFu));
                if ((s & 1u) == 0u) a0 = fma(float2(wv), float2(xch[s]), a0);
                else                a1 = fma(float2(wv), float2(xch[s]), a1);
            }
        }
    } else if (RATE_CODE == 1u) {
        // R=2.5 (B=5, V=2): 4 chunks x 5 uint32s (32 steps = 64 weights = 32 half2s each)
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint w[6];
            w[0] = w_next;
            w[1] = bp[(ch * 5u + 1u) * 32u];
            w[2] = bp[(ch * 5u + 2u) * 32u];
            w[3] = bp[(ch * 5u + 3u) * 32u];
            w[4] = bp[(ch * 5u + 4u) * 32u];
            w[5] = (ch < 3u) ? bp[(ch * 5u + 5u) * 32u] : tail_b;
            w_next = w[5];
            Half2Ptr xch = xp + ch * 32u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 32u; ++s) {
                const half2 wv = qtip_poly7_bt(cext(w, s * 5u, 0x1FFFu));
                if ((s & 1u) == 0u) a0 = fma(float2(wv), float2(xch[s]), a0);
                else                a1 = fma(float2(wv), float2(xch[s]), a1);
            }
        }
    } else if (RATE_CODE == 2u) {
        // R=3.0 (B=6, V=2): 8 chunks x 3 uint32s (16 steps = 32 weights = 16 half2s each)
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 8u; ++ch) {
            uint w[4];
            w[0] = w_next;
            w[1] = bp[(ch * 3u + 1u) * 32u];
            w[2] = bp[(ch * 3u + 2u) * 32u];
            w[3] = (ch < 7u) ? bp[(ch * 3u + 3u) * 32u] : tail_b;
            w_next = w[3];
            Half2Ptr xch = xp + ch * 16u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 16u; ++s) {
                const half2 wv = qtip_poly7_bt(cext(w, s * 6u, 0x3FFFu));
                if ((s & 1u) == 0u) a0 = fma(float2(wv), float2(xch[s]), a0);
                else                a1 = fma(float2(wv), float2(xch[s]), a1);
            }
        }
    } else {
        // R=3.5 (B=7, V=2): 4 chunks x 7 uint32s (32 steps = 64 weights = 32 half2s each)
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint w[8];
            w[0] = w_next;
            w[1] = bp[(ch * 7u + 1u) * 32u];
            w[2] = bp[(ch * 7u + 2u) * 32u];
            w[3] = bp[(ch * 7u + 3u) * 32u];
            w[4] = bp[(ch * 7u + 4u) * 32u];
            w[5] = bp[(ch * 7u + 5u) * 32u];
            w[6] = bp[(ch * 7u + 6u) * 32u];
            w[7] = (ch < 3u) ? bp[(ch * 7u + 7u) * 32u] : tail_b;
            w_next = w[7];
            Half2Ptr xch = xp + ch * 32u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 32u; ++s) {
                const half2 wv = qtip_poly7_bt(cext(w, s * 7u, 0x7FFFu));
                if ((s & 1u) == 0u) a0 = fma(float2(wv), float2(xch[s]), a0);
                else                a1 = fma(float2(wv), float2(xch[s]), a1);
            }
        }
    }
    const float2 s = a0 + a1;
    return s.x + s.y;
}

template <uint RATE_CODE>
inline void qtip_dot_kblock_2(
    const device uint*  bp,
    uint                tail_b,
    const device half2* xp0,
    const device half2* xp1,
    thread float&       acc0,
    thread float&       acc1
) {
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    if (RATE_CODE == 0u) {
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 16u; ++ch) {
            uint w[2];
            w[0] = w_next;
            w[1] = (ch < 15u) ? bp[(ch + 1u) * 32u] : tail_b;
            w_next = w[1];
            const device half2* x0 = xp0 + ch * 8u;
            const device half2* x1 = xp1 + ch * 8u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) {
                const float2 wv = float2(qtip_poly7_bt(cext(w, s * 4u, 0x0FFFu)));
                a0 = fma(wv, float2(x0[s]), a0);
                a1 = fma(wv, float2(x1[s]), a1);
            }
        }
    } else if (RATE_CODE == 1u) {
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint w[6];
            w[0] = w_next;
            w[1] = bp[(ch * 5u + 1u) * 32u];
            w[2] = bp[(ch * 5u + 2u) * 32u];
            w[3] = bp[(ch * 5u + 3u) * 32u];
            w[4] = bp[(ch * 5u + 4u) * 32u];
            w[5] = (ch < 3u) ? bp[(ch * 5u + 5u) * 32u] : tail_b;
            w_next = w[5];
            const device half2* x0 = xp0 + ch * 32u;
            const device half2* x1 = xp1 + ch * 32u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 32u; ++s) {
                const float2 wv = float2(qtip_poly7_bt(cext(w, s * 5u, 0x1FFFu)));
                a0 = fma(wv, float2(x0[s]), a0);
                a1 = fma(wv, float2(x1[s]), a1);
            }
        }
    } else if (RATE_CODE == 2u) {
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 8u; ++ch) {
            uint w[4];
            w[0] = w_next;
            w[1] = bp[(ch * 3u + 1u) * 32u];
            w[2] = bp[(ch * 3u + 2u) * 32u];
            w[3] = (ch < 7u) ? bp[(ch * 3u + 3u) * 32u] : tail_b;
            w_next = w[3];
            const device half2* x0 = xp0 + ch * 16u;
            const device half2* x1 = xp1 + ch * 16u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 16u; ++s) {
                const float2 wv = float2(qtip_poly7_bt(cext(w, s * 6u, 0x3FFFu)));
                a0 = fma(wv, float2(x0[s]), a0);
                a1 = fma(wv, float2(x1[s]), a1);
            }
        }
    } else {
        uint w_next = bp[0];
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint w[8];
            w[0] = w_next;
            w[1] = bp[(ch * 7u + 1u) * 32u];
            w[2] = bp[(ch * 7u + 2u) * 32u];
            w[3] = bp[(ch * 7u + 3u) * 32u];
            w[4] = bp[(ch * 7u + 4u) * 32u];
            w[5] = bp[(ch * 7u + 5u) * 32u];
            w[6] = bp[(ch * 7u + 6u) * 32u];
            w[7] = (ch < 3u) ? bp[(ch * 7u + 7u) * 32u] : tail_b;
            w_next = w[7];
            const device half2* x0 = xp0 + ch * 32u;
            const device half2* x1 = xp1 + ch * 32u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 32u; ++s) {
                const float2 wv = float2(qtip_poly7_bt(cext(w, s * 7u, 0x7FFFu)));
                a0 = fma(wv, float2(x0[s]), a0);
                a1 = fma(wv, float2(x1[s]), a1);
            }
        }
    }
    acc0 += a0.x + a0.y;
    acc1 += a1.x + a1.y;
}

// Decode 1 BK=64 chunk (`ch in 0..3`) of a 256-weight K-block into 32 half2s in threadgroup SRAM (for MMA8).
template <uint RATE_CODE>
inline void qtip_decode_bk64_to_tg(
    const device uint* bp,
    uint               tail_b,
    uint               ch,
    threadgroup half2* dst_h2
) {
    if (RATE_CODE == 0u) {
        // 4 sub-chunks of 16 weights = 64 weights (4 uint32s + 1 lookahead)
        const uint w0_idx = ch * 4u;
        uint w_next = bp[w0_idx * 32u];
        #pragma clang loop unroll(full)
        for (uint sc = 0u; sc < 4u; ++sc) {
            uint w[2];
            w[0] = w_next;
            w[1] = (ch == 3u && sc == 3u) ? tail_b : bp[(w0_idx + sc + 1u) * 32u];
            w_next = w[1];
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) {
                dst_h2[sc * 8u + s] = qtip_poly7_bt(cext(w, s * 4u, 0x0FFFu));
            }
        }
    } else if (RATE_CODE == 1u) {
        // 1 chunk of 64 weights (5 uint32s + 1 lookahead)
        const uint w0_idx = ch * 5u;
        uint w[6];
        w[0] = bp[(w0_idx + 0u) * 32u];
        w[1] = bp[(w0_idx + 1u) * 32u];
        w[2] = bp[(w0_idx + 2u) * 32u];
        w[3] = bp[(w0_idx + 3u) * 32u];
        w[4] = bp[(w0_idx + 4u) * 32u];
        w[5] = (ch < 3u) ? bp[(w0_idx + 5u) * 32u] : tail_b;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 32u; ++s) {
            dst_h2[s] = qtip_poly7_bt(cext(w, s * 5u, 0x1FFFu));
        }
    } else if (RATE_CODE == 2u) {
        // 2 sub-chunks of 32 weights = 64 weights (6 uint32s + 1 lookahead)
        const uint w0_idx = ch * 6u;
        uint w_next = bp[w0_idx * 32u];
        #pragma clang loop unroll(full)
        for (uint sc = 0u; sc < 2u; ++sc) {
            uint w[4];
            w[0] = w_next;
            w[1] = bp[(w0_idx + sc * 3u + 1u) * 32u];
            w[2] = bp[(w0_idx + sc * 3u + 2u) * 32u];
            w[3] = (ch == 3u && sc == 1u) ? tail_b : bp[(w0_idx + sc * 3u + 3u) * 32u];
            w_next = w[3];
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 16u; ++s) {
                dst_h2[sc * 16u + s] = qtip_poly7_bt(cext(w, s * 6u, 0x3FFFu));
            }
        }
    } else {
        // 1 chunk of 64 weights (7 uint32s + 1 lookahead)
        const uint w0_idx = ch * 7u;
        uint w[8];
        w[0] = bp[(w0_idx + 0u) * 32u];
        w[1] = bp[(w0_idx + 1u) * 32u];
        w[2] = bp[(w0_idx + 2u) * 32u];
        w[3] = bp[(w0_idx + 3u) * 32u];
        w[4] = bp[(w0_idx + 4u) * 32u];
        w[5] = bp[(w0_idx + 5u) * 32u];
        w[6] = bp[(w0_idx + 6u) * 32u];
        w[7] = (ch < 3u) ? bp[(w0_idx + 7u) * 32u] : tail_b;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 32u; ++s) {
            dst_h2[s] = qtip_poly7_bt(cext(w, s * 7u, 0x7FFFu));
        }
    }
}

// ============================================================================
// 3. Exact 0-Diff GPU Weight Decode Verification Kernel
//    Grid: (N / 32, K / 256, 1), TG: (32, 1, 1)
// ============================================================================
template <uint RATE_CODE>
kernel void qtip_dequant_verify_impl(
    const device uint*          PAY    [[buffer(0)]],
    const device uchar*         TAIL   [[buffer(1)]],
    const device half*          SCALES [[buffer(2)]],
    device float*               W_OUT  [[buffer(3)]],
    constant QtipDequantParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();
    const uint row_grp = tgid.x;
    const uint kb = tgid.y;
    const uint n_kblks = p.K >> 8u;
    const uint row = row_grp * 32u + lane;
    if (row >= p.N || kb >= n_kblks) return;

    const ulong blk_pay = ulong(PAY_U32) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.N >> 5u) * grp_pay;
    const device uint* bp = PAY + ulong(p.expert_idx) * mat_pay + ulong(row_grp) * grp_pay + ulong(kb) * blk_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.N >> 5u) * grp_t;
    const uint tail_b = uint(TAIL[ulong(p.expert_idx) * mat_t + ulong(row_grp) * grp_t + ulong(kb) * 32ul + lane]);
    const float sc = float(SCALES[ulong(p.expert_idx) * ulong(p.N) + row]);

    device float* dst = W_OUT + ulong(row) * ulong(p.K) + ulong(kb) * 256ul;

    for (uint ch = 0u; ch < 4u; ++ch) {
        if (RATE_CODE == 0u) {
            const uint w0_idx = ch * 4u;
            uint w_next = bp[w0_idx * 32u];
            #pragma clang loop unroll(full)
            for (uint sc_i = 0u; sc_i < 4u; ++sc_i) {
                uint w[2];
                w[0] = w_next;
                w[1] = (ch == 3u && sc_i == 3u) ? tail_b : bp[(w0_idx + sc_i + 1u) * 32u];
                w_next = w[1];
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 8u; ++s) {
                    const half2 h = qtip_poly7_bt(cext(w, s * 4u, 0x0FFFu));
                    dst[ch * 64u + sc_i * 16u + 2u * s]      = float(h.x) * sc;
                    dst[ch * 64u + sc_i * 16u + 2u * s + 1u] = float(h.y) * sc;
                }
            }
        } else if (RATE_CODE == 1u) {
            const uint w0_idx = ch * 5u;
            uint w[6];
            w[0] = bp[(w0_idx + 0u) * 32u]; w[1] = bp[(w0_idx + 1u) * 32u];
            w[2] = bp[(w0_idx + 2u) * 32u]; w[3] = bp[(w0_idx + 3u) * 32u];
            w[4] = bp[(w0_idx + 4u) * 32u];
            w[5] = (ch < 3u) ? bp[(w0_idx + 5u) * 32u] : tail_b;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 32u; ++s) {
                const half2 h = qtip_poly7_bt(cext(w, s * 5u, 0x1FFFu));
                dst[ch * 64u + 2u * s]      = float(h.x) * sc;
                dst[ch * 64u + 2u * s + 1u] = float(h.y) * sc;
            }
        } else if (RATE_CODE == 2u) {
            const uint w0_idx = ch * 6u;
            uint w_next = bp[w0_idx * 32u];
            #pragma clang loop unroll(full)
            for (uint sc_i = 0u; sc_i < 2u; ++sc_i) {
                uint w[4];
                w[0] = w_next;
                w[1] = bp[(w0_idx + sc_i * 3u + 1u) * 32u];
                w[2] = bp[(w0_idx + sc_i * 3u + 2u) * 32u];
                w[3] = (ch == 3u && sc_i == 1u) ? tail_b : bp[(w0_idx + sc_i * 3u + 3u) * 32u];
                w_next = w[3];
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 16u; ++s) {
                    const half2 h = qtip_poly7_bt(cext(w, s * 6u, 0x3FFFu));
                    dst[ch * 64u + sc_i * 32u + 2u * s]      = float(h.x) * sc;
                    dst[ch * 64u + sc_i * 32u + 2u * s + 1u] = float(h.y) * sc;
                }
            }
        } else {
            const uint w0_idx = ch * 7u;
            uint w[8];
            w[0] = bp[(w0_idx + 0u) * 32u]; w[1] = bp[(w0_idx + 1u) * 32u];
            w[2] = bp[(w0_idx + 2u) * 32u]; w[3] = bp[(w0_idx + 3u) * 32u];
            w[4] = bp[(w0_idx + 4u) * 32u]; w[5] = bp[(w0_idx + 5u) * 32u];
            w[6] = bp[(w0_idx + 6u) * 32u];
            w[7] = (ch < 3u) ? bp[(w0_idx + 7u) * 32u] : tail_b;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 32u; ++s) {
                const half2 h = qtip_poly7_bt(cext(w, s * 7u, 0x7FFFu));
                dst[ch * 64u + 2u * s]      = float(h.x) * sc;
                dst[ch * 64u + 2u * s + 1u] = float(h.y) * sc;
            }
        }
    }
}

// ============================================================================
// 4. M=1 Fused-FWHT Grouped MoE Kernels (EXACT 2 Dispatches Total: GU -> DN!)
// ============================================================================

// M=1 Fused FWHT(X) + Gate+Up+SwiGLU: Grid (I / 32, top_k, 1), TG (512, 1, 1)
// 16 simdgroups/TG: sg 0..7 gate (1 K-block/sg on D=2048!), sg 8..15 up.
// Supports independent gate/up Fisher rates (RATE_G, RATE_U) with zero warp divergence!
template <uint RATE_G, uint RATE_U>
kernel void qtip_m1_gu_swiglu_impl(
    const device uint*      G_PAY  [[buffer(0)]],
    const device uchar*     G_TAIL [[buffer(1)]],
    const device half*      G_SC   [[buffer(2)]],
    const device uint*      U_PAY  [[buffer(3)]],
    const device uchar*     U_TAIL [[buffer(4)]],
    const device half*      U_SC   [[buffer(5)]],
    const device half*      X_ORIG [[buffer(6)]],
    const device uint*      EIDS   [[buffer(7)]],
    device half*            MID    [[buffer(8)]],
    constant QtipMoeParams& p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32_G = rate_pay_u32<RATE_G>();
    constexpr uint PAY_U32_U = rate_pay_u32<RATE_U>();
    threadgroup half  s_x[8][256];
    threadgroup float s_red[16][32];

    const uint row_grp = tgid.x;
    const uint slot = tgid.y;
    const uint row = row_grp * 32u + lane;
    if (row_grp >= (p.I >> 5u) || slot >= p.top_k) return;

    const uint e = EIDS[slot];
    const uint n_kblks = p.D >> 8u;
    const bool is_up   = (sg >= 8u);
    const uint kb0     = sg & 7u;

    const ulong blk_pay = ulong(is_up ? PAY_U32_U : PAY_U32_G) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.I >> 5u) * grp_pay;
    const ulong off_pay = ulong(e) * mat_pay + ulong(row_grp) * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.I >> 5u) * grp_t;
    const ulong off_t = ulong(e) * mat_t + ulong(row_grp) * grp_t + lane;

    const device uint*  pay_base  = (is_up ? U_PAY  : G_PAY)  + off_pay;
    const device uchar* tail_base = (is_up ? U_TAIL : G_TAIL) + off_t;

    float acc = 0.0f;
    for (uint kb_base = 0u; kb_base < n_kblks; kb_base += 8u) {
        const uint kb = kb_base + kb0;
        if (!is_up && kb < n_kblks) {
            half4 o0, o1;
            qtip_fwht256_regs(X_ORIG, kb * 256u, p.seed_gu, lane, o0, o1);
            threadgroup half4* dst4 = (threadgroup half4*)(&s_x[kb0][lane * 8u]);
            dst4[0] = o0;
            dst4[1] = o1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb < n_kblks) {
            const device uint* bp = pay_base + ulong(kb) * blk_pay;
            const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);
            if (is_up) {
                acc += qtip_dot_kblock_1<RATE_U>(bp, tail_b, (const threadgroup half2*)(&s_x[kb0][0]));
            } else {
                acc += qtip_dot_kblock_1<RATE_G>(bp, tail_b, (const threadgroup half2*)(&s_x[kb0][0]));
            }
        }
        if (kb_base + 8u < n_kblks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    s_red[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const ulong sc_idx = ulong(e) * ulong(p.I) + row;
        const float g_sum = ((s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]))
                          + ((s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]));
        const float u_sum = ((s_red[8][lane] + s_red[9][lane]) + (s_red[10][lane] + s_red[11][lane]))
                          + ((s_red[12][lane] + s_red[13][lane]) + (s_red[14][lane] + s_red[15][lane]));
        const float g = g_sum * float(G_SC[sc_idx]);
        const float u = u_sum * float(U_SC[sc_idx]);
        MID[ulong(slot) * ulong(p.I) + row] = half(clamp(qtip_silu(g) * u, -65504.0f, 65504.0f));
    }
}

// M=1 Fused FWHT(MID) + Down helper: 16 simdgroups (8 slots x 2-way Split-K = 1,024 sg on D=2048!)
// Each simdgroup transforms its own 256-elem MID block into s_mid[sg][256] (only simdgroup_barrier!).
template <uint RATE_CODE>
inline float qtip_m1_dn_routed_sum(
    const device uint*      D_PAY,
    const device uchar*     D_TAIL,
    const device half*      D_SC,
    const device half*      MID_ORIG,
    const device uint*      EIDS,
    const device float*     EWTS,
    threadgroup half        s_mid[16][256],
    threadgroup float       s_part[16][32],
    constant QtipMoeParams& p,
    uint row_grp,
    uint row,
    uint lane,
    uint sg
) {
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();
    const uint n_kblks = p.I >> 8u;
    const uint kb_mid  = (n_kblks + 1u) >> 1u;
    const uint slot_sg = sg & 7u;
    const uint k_half  = sg >> 3u;
    const uint kb_lo   = (k_half == 0u) ? 0u : kb_mid;
    const uint kb_hi   = (k_half == 0u) ? kb_mid : n_kblks;

    const ulong blk_pay = ulong(PAY_U32) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.D >> 5u) * grp_pay;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.D >> 5u) * grp_t;

    float my_sum = 0.0f;
    for (uint j = slot_sg; j < p.top_k; j += 8u) {
        const uint e = EIDS[j];
        const device uint*  pay_base  = D_PAY  + ulong(e) * mat_pay + ulong(row_grp) * grp_pay + lane;
        const device uchar* tail_base = D_TAIL + ulong(e) * mat_t   + ulong(row_grp) * grp_t   + lane;
        const device half*  mid_j     = MID_ORIG + ulong(j) * ulong(p.I);

        float acc = 0.0f;
        for (uint kb = kb_lo; kb < kb_hi; ++kb) {
            half4 o0, o1;
            qtip_fwht256_regs(mid_j, kb * 256u, p.seed_dn, lane, o0, o1);
            threadgroup half4* dst4 = (threadgroup half4*)(&s_mid[sg][lane * 8u]);
            dst4[0] = o0;
            dst4[1] = o1;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const device uint* bp = pay_base + ulong(kb) * blk_pay;
            const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);
            acc += qtip_dot_kblock_1<RATE_CODE>(bp, tail_b, (const threadgroup half2*)(&s_mid[sg][0]));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float sc = float(D_SC[ulong(e) * ulong(p.D) + row]);
        my_sum = fma(EWTS[j], acc * sc, my_sum);
    }
    s_part[sg][lane] = my_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_acc = 0.0f;
    if (sg == 0u) {
        const uint n_active = min(8u, p.top_k);
        for (uint s = 0u; s < n_active; ++s) {
            y_acc += (s_part[s][lane] + s_part[s + 8u][lane]);
        }
    }
    return y_acc;
}

// M=1 Fused FWHT(MID) + Down + Deterministic Slot-Order Weighted Reduce (routed-only)
// Grid: (D / 32, 1, 1), TG: (512, 1, 1)
template <uint RATE_CODE>
kernel void qtip_m1_dn_reduce_impl(
    const device uint*      D_PAY    [[buffer(0)]],
    const device uchar*     D_TAIL   [[buffer(1)]],
    const device half*      D_SC     [[buffer(2)]],
    const device half*      MID_ORIG [[buffer(3)]],
    const device uint*      EIDS     [[buffer(4)]],
    const device float*     EWTS     [[buffer(5)]],
    device float*           Y_OUT    [[buffer(6)]],
    constant QtipMoeParams& p        [[buffer(7)]],
    uint  tgid_x [[threadgroup_position_in_grid]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_mid[16][256];
    threadgroup float s_part[16][32];

    const uint row_grp = tgid_x;
    const uint row = row_grp * 32u + lane;
    if (row_grp >= (p.D >> 5u)) return;

    const float y_acc = qtip_m1_dn_routed_sum<RATE_CODE>(
        D_PAY, D_TAIL, D_SC, MID_ORIG, EIDS, EWTS, s_mid, s_part, p, row_grp, row, lane, sg);
    if (sg == 0u) {
        Y_OUT[row] = y_acc;
    }
}

// M=1 Fused FWHT(MID) + Down + Deterministic Slot-Order Reduce + Exact Q4_G64 Shared Down + HC Inject
// Grid: (D / 32, 1, 1), TG: (512, 1, 1)
template <uint RATE_CODE>
kernel void qtip_m1_dn_inject_impl(
    const device uint*      D_PAY    [[buffer(0)]],
    const device uchar*     D_TAIL   [[buffer(1)]],
    const device half*      D_SC     [[buffer(2)]],
    const device half*      MID_ORIG [[buffer(3)]],
    const device uint*      EIDS     [[buffer(4)]],
    const device float*     EWTS     [[buffer(5)]],
    device float*           Y_OUT    [[buffer(6)]],
    constant QtipMoeParams& p        [[buffer(7)]],
    const device uchar*     SH_W     [[buffer(8)]],
    const device uchar*     SH_S     [[buffer(9)]],
    const device uchar*     SH_B     [[buffer(10)]],
    const device float*     SGT      [[buffer(11)]],
    device float*           H_BUF    [[buffer(12)]],
    const device float*     INJ      [[buffer(13)]],
    uint  tgid_x [[threadgroup_position_in_grid]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_mid[16][256];
    threadgroup float s_part[16][32];

    const uint row_grp = tgid_x;
    const uint row = row_grp * 32u + lane;
    if (row_grp >= (p.D >> 5u)) return;

    float y_acc = qtip_m1_dn_routed_sum<RATE_CODE>(
        D_PAY, D_TAIL, D_SC, MID_ORIG, EIDS, EWTS, s_mid, s_part, p, row_grp, row, lane, sg);
    if (sg == 0u) {
        // Reuse s_mid[0][0..63] safely (all 16 simdgroups already finished threadgroup_barrier above).
        threadgroup half* sh_s = &s_mid[0][0];
        const float sg_w = SGT[0];
        if (sg_w != 0.0f) {
            const uint KW = p.I >> 3u;
            const uint G  = p.I >> 6u;
            const device half*  sh_mid = MID_ORIG + ulong(p.top_k) * ulong(p.I);
            const device uchar* wp = SH_W + ulong(row) * ulong(KW) * 4ul;
            const device uchar* sp = SH_S + ulong(row) * ulong(G)  * 2ul;
            const device uchar* bp = SH_B + ulong(row) * ulong(G)  * 2ul;

            float sh_acc = 0.0f;
            for (uint g = 0u; g < G; ++g) {
                const half2 h2 = *(const device half2*)(sh_mid + g * 64u + lane * 2u);
                ((threadgroup half2*)sh_s)[lane] = h2;
                const float xs = simd_sum(float(h2.x) + float(h2.y));
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const uint4 q0 = qtip_ld_u16bu(wp + (g * 8u + 0u) * 4u);
                const uint4 q1 = qtip_ld_u16bu(wp + (g * 8u + 4u) * 4u);
                const float sc = qtip_ld_bf16u(sp + g * 2u);
                const float bi = qtip_ld_bf16u(bp + g * 2u);
                const float d0 = qtip_q4_dot32_tg(q0, (const threadgroup half4*)sh_s);
                const float d1 = qtip_q4_dot32_tg(q1, (const threadgroup half4*)(sh_s + 32u));
                sh_acc = fma(sc, d0 + d1, fma(bi, xs, sh_acc));
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            y_acc = fma(sg_w, sh_acc, y_acc);
        }
        Y_OUT[row] = y_acc;
        for (uint hc = 0u; hc < p.HC; ++hc) {
            const ulong hi = ulong(hc) * ulong(p.D) + row;
            H_BUF[hi] = fma(y_acc, INJ[hc], H_BUF[hi]);
        }
    }
}

// ============================================================================
// 5. M=2..512 Deterministic Zero-Atomic GPU Bucket Sort & 3-Way Hybrid Partitioner
//    Splits experts into:
//      - sparse  (cnt <= 2)      -> V4 SOA + Zero-LUT Poly7-BT
//      - dense8  (3 <= cnt <= 8) -> BM=8  simdgroup_half8x8 MMA8
//      - dense16 (9 <= cnt <=16) -> BM=16 simdgroup_half8x8 MMA8 (branchless 2x decode reuse!)
//    Writes 6 MTLDispatchThreadgroupsIndirectArguments entries (zero CPU readback!).
//    Supports up to 4096 active slots (e.g. M=512, top_k=8) in 16 KiB TG SRAM.
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void qtip_moe_bucket_sort(
    const device uint*      EIDS          [[buffer(0)]],
    device uint*            SORTED_SLOTS  [[buffer(1)]],
    device QtipMoeItem*     ITEMS_SPARSE  [[buffer(2)]],
    device QtipMoeItem*     ITEMS_DENSE   [[buffer(3)]],
    device uint4*           DISPATCH_ARGS [[buffer(4)]],
    device uint*            BUCKET_COUNTS [[buffer(5)]],
    constant QtipMoeParams& p             [[buffer(6)]],
    device QtipMoeItem*     ITEMS_DENSE16 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint   s_cnt[1024];
    threadgroup uint   s_off[1024];
    threadgroup ushort s_pos[4096];

    const uint n_exp = min(p.E, 1024u);
    const uint total_slots = min(p.M * p.top_k, 4096u);

    for (uint e = tid; e < n_exp; e += 256u) {
        s_cnt[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint s = 0u; s < total_slots; ++s) {
            const uint e = EIDS[s];
            const uint pos = s_cnt[e];
            s_pos[s] = ushort(pos);
            s_cnt[e] = pos + 1u;
        }
        uint cur_off = 0u;
        uint n_sp = 0u;
        uint n_dn = 0u;
        uint n_dn16 = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            const uint c = s_cnt[e];
            s_off[e] = cur_off;
            uint rem = c;
            uint loc = 0u;
            while (rem > 0u) {
                QtipMoeItem it;
                it.expert_id = e;
                it.slot_off  = cur_off + loc;
                it.pad0      = 0u;
                if (rem >= 9u) {
                    const uint chunk = (rem > 16u) ? 16u : rem;
                    it.tok_count = chunk;
                    ITEMS_DENSE16[n_dn16++] = it;
                    loc += chunk;
                    rem -= chunk;
                } else {
                    const uint chunk = rem;
                    it.tok_count = chunk;
                    if (chunk <= 2u) {
                        ITEMS_SPARSE[n_sp++] = it;
                    } else {
                        ITEMS_DENSE[n_dn++] = it;
                    }
                    loc += chunk;
                    rem -= chunk;
                }
            }
            cur_off += c;
        }
        DISPATCH_ARGS[0] = uint4(p.I >> 5u,          1u, n_sp,   0u); // gu_sparse : 32 rows/TG
        DISPATCH_ARGS[1] = uint4(p.I >> 5u,          1u, n_dn,   0u); // gu_dense8 : 32 rows/TG
        DISPATCH_ARGS[2] = uint4((p.D + 127u) >> 7u, 1u, n_sp,   0u); // dn_sparse : 128 rows/TG
        DISPATCH_ARGS[3] = uint4((p.D + 63u) >> 6u,  1u, n_dn,   0u); // dn_dense8 : 64 rows/TG
        DISPATCH_ARGS[4] = uint4(p.I >> 5u,          1u, n_dn16, 0u); // gu_dense16: 32 rows/TG
        DISPATCH_ARGS[5] = uint4((p.D + 63u) >> 6u,  1u, n_dn16, 0u); // dn_dense16: 64 rows/TG
        BUCKET_COUNTS[0] = n_sp;
        BUCKET_COUNTS[1] = n_dn;
        BUCKET_COUNTS[2] = total_slots;
        BUCKET_COUNTS[3] = n_dn16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = EIDS[s];
        SORTED_SLOTS[s_off[e] + uint(s_pos[s])] = s;
    }
}

// ============================================================================
// 6. M=2..16 Sparse Routed Gate+Up+SwiGLU (cnt <= 2 -> 4-way Split-K V4 SOA + Poly7-BT!)
//    Indirect Grid: (I / 32, 1, n_sparse), TG: (256, 1, 1) [sg0..3=gate, sg4..7=up]
// ============================================================================
template <uint RATE_G, uint RATE_U>
kernel void qtip_moe_gu_sparse_impl(
    const device uint*        G_PAY        [[buffer(0)]],
    const device uchar*       G_TAIL       [[buffer(1)]],
    const device half*        G_SC         [[buffer(2)]],
    const device uint*        U_PAY        [[buffer(3)]],
    const device uchar*       U_TAIL       [[buffer(4)]],
    const device half*        U_SC         [[buffer(5)]],
    const device half*        X_ROT        [[buffer(6)]],
    const device QtipMoeItem* ITEMS_SPARSE [[buffer(7)]],
    const device uint*        SORTED_SLOTS [[buffer(8)]],
    device half*              MID          [[buffer(9)]],
    constant QtipMoeParams&   p            [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32_G = rate_pay_u32<RATE_G>();
    constexpr uint PAY_U32_U = rate_pay_u32<RATE_U>();
    threadgroup float s_red[8][2][32];

    const uint row_grp = tgid.x;
    const uint row = row_grp * 32u + lane;
    if (row >= p.I) return;

    const QtipMoeItem it = ITEMS_SPARSE[tgid.z];
    const uint e   = it.expert_id;
    const uint p0  = it.slot_off;
    const uint cnt = it.tok_count;

    const uint slot0 = SORTED_SLOTS[p0];
    const uint tok0  = slot0 / p.top_k;
    const uint slot1 = (cnt == 2u) ? SORTED_SLOTS[p0 + 1u] : 0u;
    const uint tok1  = (cnt == 2u) ? (slot1 / p.top_k) : 0u;

    const bool is_up = (sg >= 4u);
    const uint kp    = sg & 3u;
    const uint n_kblks = p.D >> 8u;
    const ulong blk_pay = ulong(is_up ? PAY_U32_U : PAY_U32_G) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.I >> 5u) * grp_pay;
    const ulong off_pay = ulong(e) * mat_pay + ulong(row_grp) * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.I >> 5u) * grp_t;
    const ulong off_t = ulong(e) * mat_t + ulong(row_grp) * grp_t + lane;

    const device uint*  pay_base  = (is_up ? U_PAY  : G_PAY)  + off_pay;
    const device uchar* tail_base = (is_up ? U_TAIL : G_TAIL) + off_t;

    const device half2* x0 = (const device half2*)(X_ROT + ulong(tok0) * ulong(p.D));
    float a0 = 0.0f, a1 = 0.0f;
    if (cnt == 1u) {
        for (uint kb = kp; kb < n_kblks; kb += 4u) {
            const device uint* bp = pay_base + ulong(kb) * blk_pay;
            const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);
            if (is_up) a0 += qtip_dot_kblock_1<RATE_U>(bp, tail_b, x0 + kb * 128u);
            else       a0 += qtip_dot_kblock_1<RATE_G>(bp, tail_b, x0 + kb * 128u);
        }
    } else {
        const device half2* x1 = (const device half2*)(X_ROT + ulong(tok1) * ulong(p.D));
        for (uint kb = kp; kb < n_kblks; kb += 4u) {
            const device uint* bp = pay_base + ulong(kb) * blk_pay;
            const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);
            if (is_up) qtip_dot_kblock_2<RATE_U>(bp, tail_b, x0 + kb * 128u, x1 + kb * 128u, a0, a1);
            else       qtip_dot_kblock_2<RATE_G>(bp, tail_b, x0 + kb * 128u, x1 + kb * 128u, a0, a1);
        }
    }

    s_red[sg][0][lane] = a0;
    if (cnt == 2u) s_red[sg][1][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const ulong sc_idx = ulong(e) * ulong(p.I) + row;
        const float sc_g = float(G_SC[sc_idx]);
        const float sc_u = float(U_SC[sc_idx]);
        const float g0 = ((s_red[0][0][lane] + s_red[1][0][lane]) + (s_red[2][0][lane] + s_red[3][0][lane])) * sc_g;
        const float u0 = ((s_red[4][0][lane] + s_red[5][0][lane]) + (s_red[6][0][lane] + s_red[7][0][lane])) * sc_u;
        MID[ulong(slot0) * ulong(p.I) + row] = half(clamp(qtip_silu(g0) * u0, -65504.0f, 65504.0f));
        if (cnt == 2u) {
            const float g1 = ((s_red[0][1][lane] + s_red[1][1][lane]) + (s_red[2][1][lane] + s_red[3][1][lane])) * sc_g;
            const float u1 = ((s_red[4][1][lane] + s_red[5][1][lane]) + (s_red[6][1][lane] + s_red[7][1][lane])) * sc_u;
            MID[ulong(slot1) * ulong(p.I) + row] = half(clamp(qtip_silu(g1) * u1, -65504.0f, 65504.0f));
        }
    }
}

// ============================================================================
// 7. M=2..16 Dense Routed Gate+Up+SwiGLU (cnt >= 3 -> simdgroup_half8x8 MMA8!)
//    Indirect Grid: (I / 32, 1, n_dense), TG: (64, 1, 1) [sg0=gate, sg1=up]
//    BK=64 exact LCM chunk, SB_STRIDE=66 (0 bank conflicts), ~11.1 KiB TG SRAM!
// ============================================================================
template <uint RATE_G, uint RATE_U>
kernel void qtip_moe_gu_dense_mma8_impl(
    const device uint*        G_PAY        [[buffer(0)]],
    const device uchar*       G_TAIL       [[buffer(1)]],
    const device half*        G_SC         [[buffer(2)]],
    const device uint*        U_PAY        [[buffer(3)]],
    const device uchar*       U_TAIL       [[buffer(4)]],
    const device half*        U_SC         [[buffer(5)]],
    const device half*        X_ROT        [[buffer(6)]],
    const device QtipMoeItem* ITEMS_DENSE  [[buffer(7)]],
    const device uint*        SORTED_SLOTS [[buffer(8)]],
    device half*              MID          [[buffer(9)]],
    constant QtipMoeParams&   p            [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32_G = rate_pay_u32<RATE_G>();
    constexpr uint PAY_U32_U = rate_pay_u32<RATE_U>();
    constexpr uint BK = 64u;
    constexpr uint SB_STRIDE = 66u;
    threadgroup half  sA[8][BK];
    threadgroup half  sB[2][32][SB_STRIDE];
    threadgroup float s_out[2][8][32];
    threadgroup uint  s_slot[8];
    threadgroup uint  s_tok[8];

    const uint tid = sg * 32u + lane;
    const uint row_grp = tgid.x;
    const uint row = row_grp * 32u + lane;
    if (row_grp >= (p.I >> 5u)) return;

    const QtipMoeItem it = ITEMS_DENSE[tgid.z];
    const uint e   = it.expert_id;
    const uint p0  = it.slot_off;
    const uint cnt = it.tok_count;

    if (tid < cnt) {
        const uint sl = SORTED_SLOTS[p0 + tid];
        s_slot[tid] = sl;
        s_tok[tid]  = sl / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_up = (sg == 1u);
    const uint n_kblks = p.D >> 8u;
    const ulong blk_pay = ulong(is_up ? PAY_U32_U : PAY_U32_G) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.I >> 5u) * grp_pay;
    const ulong off_pay = ulong(e) * mat_pay + ulong(row_grp) * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.I >> 5u) * grp_t;
    const ulong off_t = ulong(e) * mat_t + ulong(row_grp) * grp_t + lane;

    const device uint*  pay_base  = (is_up ? U_PAY  : G_PAY)  + off_pay;
    const device uchar* tail_base = (is_up ? U_TAIL : G_TAIL) + off_t;

    simdgroup_float8x8 acc[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ar = tid >> 3u;
    const uint ac = (tid & 7u) * 8u;
    const bool aok = (ar < cnt);
    const device half* ap = X_ROT + ulong(aok ? s_tok[ar] : 0u) * ulong(p.D) + ac;

    for (uint kb = 0u; kb < n_kblks; ++kb) {
        const device uint* bp = pay_base + ulong(kb) * blk_pay;
        const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);

        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint k0 = kb * 256u + ch * BK;
            *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
            if (is_up) qtip_decode_bk64_to_tg<RATE_U>(bp, tail_b, ch, (threadgroup half2*)(&sB[sg][lane][0]));
            else       qtip_decode_bk64_to_tg<RATE_G>(bp, tail_b, ch, (threadgroup half2*)(&sB[sg][lane][0]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a;
                simdgroup_load(a, &sA[0][kk], BK);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, &sB[sg][j * 8u][kk], SB_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc[j], &s_out[sg][0][j * 8u], 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const ulong sc_idx = ulong(e) * ulong(p.I) + row;
        const float sc_g = float(G_SC[sc_idx]);
        const float sc_u = float(U_SC[sc_idx]);
        for (uint m = 0u; m < cnt; ++m) {
            const float g = s_out[0][m][lane] * sc_g;
            const float u = s_out[1][m][lane] * sc_u;
            MID[ulong(s_slot[m]) * ulong(p.I) + row] = half(clamp(qtip_silu(g) * u, -65504.0f, 65504.0f));
        }
    }
}

// ============================================================================
// 7b. Prefill Dense16 Routed Gate+Up+SwiGLU (9 <= cnt <= 16 -> BM=16 MMA8!)
//     Branchless 2x8 accumulator design (zero register spill, 12.6 KiB TG SRAM).
//     Indirect Grid: (I / 32, 1, n_dense16), TG: (64, 1, 1)
// ============================================================================
template <uint RATE_G, uint RATE_U>
kernel void qtip_moe_gu_dense16_mma8_impl(
    const device uint*        G_PAY         [[buffer(0)]],
    const device uchar*       G_TAIL        [[buffer(1)]],
    const device half*        G_SC          [[buffer(2)]],
    const device uint*        U_PAY         [[buffer(3)]],
    const device uchar*       U_TAIL        [[buffer(4)]],
    const device half*        U_SC          [[buffer(5)]],
    const device half*        X_ROT         [[buffer(6)]],
    const device QtipMoeItem* ITEMS_DENSE16 [[buffer(7)]],
    const device uint*        SORTED_SLOTS  [[buffer(8)]],
    device half*              MID           [[buffer(9)]],
    constant QtipMoeParams&   p             [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32_G = rate_pay_u32<RATE_G>();
    constexpr uint PAY_U32_U = rate_pay_u32<RATE_U>();
    constexpr uint BK = 64u;
    constexpr uint SB_STRIDE = 66u;
    threadgroup half  sA[16][BK];
    threadgroup half  sB[2][32][SB_STRIDE];
    threadgroup float s_out[2][8][32];
    threadgroup uint  s_slot[16];
    threadgroup uint  s_tok[16];

    const uint tid = sg * 32u + lane;
    const uint row_grp = tgid.x;
    const uint row = row_grp * 32u + lane;
    if (row_grp >= (p.I >> 5u)) return;

    const QtipMoeItem it = ITEMS_DENSE16[tgid.z];
    const uint e   = it.expert_id;
    const uint p0  = it.slot_off;
    const uint cnt = it.tok_count;

    if (tid < cnt) {
        const uint sl = SORTED_SLOTS[p0 + tid];
        s_slot[tid] = sl;
        s_tok[tid]  = sl / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_up = (sg == 1u);
    const uint n_kblks = p.D >> 8u;
    const ulong blk_pay = ulong(is_up ? PAY_U32_U : PAY_U32_G) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.I >> 5u) * grp_pay;
    const ulong off_pay = ulong(e) * mat_pay + ulong(row_grp) * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.I >> 5u) * grp_t;
    const ulong off_t = ulong(e) * mat_t + ulong(row_grp) * grp_t + lane;

    const device uint*  pay_base  = (is_up ? U_PAY  : G_PAY)  + off_pay;
    const device uchar* tail_base = (is_up ? U_TAIL : G_TAIL) + off_t;

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ar0 = tid >> 3u;
    const uint ac  = (tid & 7u) * 8u;
    const bool aok1 = ((ar0 + 8u) < cnt);
    const device half* ap0 = X_ROT + ulong(s_tok[ar0]) * ulong(p.D) + ac;
    const device half* ap1 = X_ROT + ulong(aok1 ? s_tok[ar0 + 8u] : 0u) * ulong(p.D) + ac;

    for (uint kb = 0u; kb < n_kblks; ++kb) {
        const device uint* bp = pay_base + ulong(kb) * blk_pay;
        const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);

        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint k0 = kb * 256u + ch * BK;
            *(threadgroup uint4*)(&sA[ar0][ac])      = *(const device uint4*)(ap0 + k0);
            *(threadgroup uint4*)(&sA[ar0 + 8u][ac]) = aok1 ? *(const device uint4*)(ap1 + k0) : uint4(0u);
            if (is_up) qtip_decode_bk64_to_tg<RATE_U>(bp, tail_b, ch, (threadgroup half2*)(&sB[sg][lane][0]));
            else       qtip_decode_bk64_to_tg<RATE_G>(bp, tail_b, ch, (threadgroup half2*)(&sB[sg][lane][0]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, &sA[0][kk], BK);
                simdgroup_load(a1, &sA[8][kk], BK);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, &sB[sg][j * 8u][kk], SB_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[j], a0, b, acc0[j]);
                    simdgroup_multiply_accumulate(acc1[j], a1, b, acc1[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const ulong sc_idx = ulong(e) * ulong(p.I) + row;
    const float sc_g = (sg == 0u) ? float(G_SC[sc_idx]) : 0.0f;
    const float sc_u = (sg == 0u) ? float(U_SC[sc_idx]) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc0[j], &s_out[sg][0][j * 8u], 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint m = 0u; m < 8u; ++m) {
            const float g = s_out[0][m][lane] * sc_g;
            const float u = s_out[1][m][lane] * sc_u;
            MID[ulong(s_slot[m]) * ulong(p.I) + row] = half(clamp(qtip_silu(g) * u, -65504.0f, 65504.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc1[j], &s_out[sg][0][j * 8u], 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint m_lim = cnt - 8u;
        for (uint m = 0u; m < m_lim; ++m) {
            const float g = s_out[0][m][lane] * sc_g;
            const float u = s_out[1][m][lane] * sc_u;
            MID[ulong(s_slot[8u + m]) * ulong(p.I) + row] = half(clamp(qtip_silu(g) * u, -65504.0f, 65504.0f));
        }
    }
}

// ============================================================================
// 8. M=2..16 Sparse Routed Down (cnt <= 2 -> 2-way Split-K V4 SOA + Poly7-BT, 128 rows/TG!)
//    Indirect Grid: ((D + 127) / 128, 1, n_sparse), TG: (256, 1, 1) [4 row_grps x 2 K-halves]
// ============================================================================
template <uint RATE_CODE>
kernel void qtip_moe_dn_sparse_impl(
    const device uint*        D_PAY        [[buffer(0)]],
    const device uchar*       D_TAIL       [[buffer(1)]],
    const device half*        D_SC         [[buffer(2)]],
    const device half*        MID_ROT      [[buffer(3)]],
    const device QtipMoeItem* ITEMS_SPARSE [[buffer(4)]],
    const device uint*        SORTED_SLOTS [[buffer(5)]],
    device float*             SLOTS_OUT    [[buffer(6)]],
    constant QtipMoeParams&   p            [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();
    threadgroup float s_red[4][2][32];

    const uint rg_loc = sg & 3u;
    const uint kp     = sg >> 2u;
    const uint row_grp = tgid.x * 4u + rg_loc;
    const uint row = row_grp * 32u + lane;
    const bool row_ok = (row < p.D);

    const QtipMoeItem it = ITEMS_SPARSE[tgid.z];
    const uint e   = it.expert_id;
    const uint p0  = it.slot_off;
    const uint cnt = it.tok_count;

    const uint slot0 = SORTED_SLOTS[p0];
    const uint slot1 = (cnt == 2u) ? SORTED_SLOTS[p0 + 1u] : 0u;

    const uint n_kblks = p.I >> 8u;
    const ulong blk_pay = ulong(PAY_U32) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.D >> 5u) * grp_pay;
    const ulong safe_rg = min(row_grp, (p.D >> 5u) - 1u);
    const device uint* pay_base = D_PAY + ulong(e) * mat_pay + safe_rg * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.D >> 5u) * grp_t;
    const device uchar* tail_base = D_TAIL + ulong(e) * mat_t + safe_rg * grp_t + lane;

    const device half2* x0 = (const device half2*)(MID_ROT + ulong(slot0) * ulong(p.I));
    float a0 = 0.0f, a1 = 0.0f;
    if (row_ok) {
        if (cnt == 1u) {
            for (uint kb = kp; kb < n_kblks; kb += 2u) {
                const device uint* bp = pay_base + ulong(kb) * blk_pay;
                const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);
                a0 += qtip_dot_kblock_1<RATE_CODE>(bp, tail_b, x0 + kb * 128u);
            }
        } else {
            const device half2* x1 = (const device half2*)(MID_ROT + ulong(slot1) * ulong(p.I));
            for (uint kb = kp; kb < n_kblks; kb += 2u) {
                const device uint* bp = pay_base + ulong(kb) * blk_pay;
                const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);
                qtip_dot_kblock_2<RATE_CODE>(bp, tail_b, x0 + kb * 128u, x1 + kb * 128u, a0, a1);
            }
        }
    }
    if (kp == 1u) {
        s_red[rg_loc][0][lane] = a0;
        if (cnt == 2u) s_red[rg_loc][1][lane] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kp == 0u && row_ok) {
        const float sc = float(D_SC[ulong(e) * ulong(p.D) + row]);
        SLOTS_OUT[ulong(slot0) * ulong(p.D) + row] = (a0 + s_red[rg_loc][0][lane]) * sc;
        if (cnt == 2u) {
            SLOTS_OUT[ulong(slot1) * ulong(p.D) + row] = (a1 + s_red[rg_loc][1][lane]) * sc;
        }
    }
}

// ============================================================================
// 9. M=2..16 Dense Routed Down (cnt >= 3 -> simdgroup_half8x8 MMA8, 64 rows/TG!)
//    Indirect Grid: ((D + 63) / 64, 1, n_dense), TG: (64, 1, 1)
// ============================================================================
template <uint RATE_CODE>
kernel void qtip_moe_dn_dense_mma8_impl(
    const device uint*        D_PAY        [[buffer(0)]],
    const device uchar*       D_TAIL       [[buffer(1)]],
    const device half*        D_SC         [[buffer(2)]],
    const device half*        MID_ROT      [[buffer(3)]],
    const device QtipMoeItem* ITEMS_DENSE  [[buffer(4)]],
    const device uint*        SORTED_SLOTS [[buffer(5)]],
    device float*             SLOTS_OUT    [[buffer(6)]],
    constant QtipMoeParams&   p            [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();
    constexpr uint BK = 64u;
    constexpr uint SB_STRIDE = 66u;
    threadgroup half  sA[8][BK];
    threadgroup half  sB[2][32][SB_STRIDE];
    threadgroup float s_out[2][8][32];
    threadgroup uint  s_slot[8];

    const uint tid = sg * 32u + lane;
    const QtipMoeItem it = ITEMS_DENSE[tgid.z];
    const uint e   = it.expert_id;
    const uint p0  = it.slot_off;
    const uint cnt = it.tok_count;

    if (tid < cnt) {
        s_slot[tid] = SORTED_SLOTS[p0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_grp = tgid.x * 2u + sg;
    const uint row = row_grp * 32u + lane;
    const bool row_ok = (row < p.D);

    const uint n_kblks = p.I >> 8u;
    const ulong blk_pay = ulong(PAY_U32) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.D >> 5u) * grp_pay;
    const device uint* pay_base = D_PAY + ulong(e) * mat_pay + ulong(min(row_grp, (p.D >> 5u) - 1u)) * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.D >> 5u) * grp_t;
    const device uchar* tail_base = D_TAIL + ulong(e) * mat_t + ulong(min(row_grp, (p.D >> 5u) - 1u)) * grp_t + lane;

    simdgroup_float8x8 acc[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ar = tid >> 3u;
    const uint ac = (tid & 7u) * 8u;
    const bool aok = (ar < cnt);
    const device half* ap = MID_ROT + ulong(aok ? s_slot[ar] : 0u) * ulong(p.I) + ac;

    for (uint kb = 0u; kb < n_kblks; ++kb) {
        const device uint* bp = pay_base + ulong(kb) * blk_pay;
        const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);

        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint k0 = kb * 256u + ch * BK;
            *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
            if (row_ok) {
                qtip_decode_bk64_to_tg<RATE_CODE>(bp, tail_b, ch, (threadgroup half2*)(&sB[sg][lane][0]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a;
                simdgroup_load(a, &sA[0][kk], BK);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, &sB[sg][j * 8u][kk], SB_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc[j], &s_out[sg][0][j * 8u], 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (row_ok) {
        const float sc = float(D_SC[ulong(e) * ulong(p.D) + row]);
        for (uint m = 0u; m < cnt; ++m) {
            SLOTS_OUT[ulong(s_slot[m]) * ulong(p.D) + row] = s_out[sg][m][lane] * sc;
        }
    }
}

// ============================================================================
// 9b. Prefill Dense16 Routed Down (9 <= cnt <= 16 -> BM=16 MMA8, 64 rows/TG!)
//     Indirect Grid: ((D + 63) / 64, 1, n_dense16), TG: (64, 1, 1), 12.6 KiB TG!
// ============================================================================
template <uint RATE_CODE>
kernel void qtip_moe_dn_dense16_mma8_impl(
    const device uint*        D_PAY         [[buffer(0)]],
    const device uchar*       D_TAIL        [[buffer(1)]],
    const device half*        D_SC          [[buffer(2)]],
    const device half*        MID_ROT       [[buffer(3)]],
    const device QtipMoeItem* ITEMS_DENSE16 [[buffer(4)]],
    const device uint*        SORTED_SLOTS  [[buffer(5)]],
    device float*             SLOTS_OUT     [[buffer(6)]],
    constant QtipMoeParams&   p             [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();
    constexpr uint BK = 64u;
    constexpr uint SB_STRIDE = 66u;
    threadgroup half  sA[16][BK];
    threadgroup half  sB[2][32][SB_STRIDE];
    threadgroup float s_out[2][8][32];
    threadgroup uint  s_slot[16];

    const uint tid = sg * 32u + lane;
    const QtipMoeItem it = ITEMS_DENSE16[tgid.z];
    const uint e   = it.expert_id;
    const uint p0  = it.slot_off;
    const uint cnt = it.tok_count;

    if (tid < cnt) {
        s_slot[tid] = SORTED_SLOTS[p0 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_grp = tgid.x * 2u + sg;
    const uint row = row_grp * 32u + lane;
    const bool row_ok = (row < p.D);

    const uint n_kblks = p.I >> 8u;
    const ulong blk_pay = ulong(PAY_U32) * 32ul;
    const ulong grp_pay = ulong(n_kblks) * blk_pay;
    const ulong mat_pay = ulong(p.D >> 5u) * grp_pay;
    const device uint* pay_base = D_PAY + ulong(e) * mat_pay + ulong(min(row_grp, (p.D >> 5u) - 1u)) * grp_pay + lane;

    const ulong grp_t = ulong(n_kblks) * 32ul;
    const ulong mat_t = ulong(p.D >> 5u) * grp_t;
    const device uchar* tail_base = D_TAIL + ulong(e) * mat_t + ulong(min(row_grp, (p.D >> 5u) - 1u)) * grp_t + lane;

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ar0 = tid >> 3u;
    const uint ac  = (tid & 7u) * 8u;
    const bool aok1 = ((ar0 + 8u) < cnt);
    const device half* ap0 = MID_ROT + ulong(s_slot[ar0]) * ulong(p.I) + ac;
    const device half* ap1 = MID_ROT + ulong(aok1 ? s_slot[ar0 + 8u] : 0u) * ulong(p.I) + ac;

    for (uint kb = 0u; kb < n_kblks; ++kb) {
        const device uint* bp = pay_base + ulong(kb) * blk_pay;
        const uint tail_b = uint(tail_base[ulong(kb) * 32ul]);

        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint k0 = kb * 256u + ch * BK;
            *(threadgroup uint4*)(&sA[ar0][ac])      = *(const device uint4*)(ap0 + k0);
            *(threadgroup uint4*)(&sA[ar0 + 8u][ac]) = aok1 ? *(const device uint4*)(ap1 + k0) : uint4(0u);
            if (row_ok) {
                qtip_decode_bk64_to_tg<RATE_CODE>(bp, tail_b, ch, (threadgroup half2*)(&sB[sg][lane][0]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, &sA[0][kk], BK);
                simdgroup_load(a1, &sA[8][kk], BK);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, &sB[sg][j * 8u][kk], SB_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0[j], a0, b, acc0[j]);
                    simdgroup_multiply_accumulate(acc1[j], a1, b, acc1[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float sc = row_ok ? float(D_SC[ulong(e) * ulong(p.D) + row]) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc0[j], &s_out[sg][0][j * 8u], 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
        for (uint m = 0u; m < 8u; ++m) {
            SLOTS_OUT[ulong(s_slot[m]) * ulong(p.D) + row] = s_out[sg][m][lane] * sc;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc1[j], &s_out[sg][0][j * 8u], 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
        const uint m_lim = cnt - 8u;
        for (uint m = 0u; m < m_lim; ++m) {
            SLOTS_OUT[ulong(s_slot[8u + m]) * ulong(p.D) + row] = s_out[sg][m][lane] * sc;
        }
    }
}

// ============================================================================
// 10. Deterministic Slot-Order Weighted Reduce (+ optional Q4 Shared & HC Inject)
//     Grid: (D / 32, M, 1), TG: (32, 1, 1)
// ============================================================================
kernel void qtip_moe_reduce_weighted(
    const device float*     SLOTS_OUT [[buffer(0)]],
    const device float*     EWTS      [[buffer(1)]],
    device float*           Y_OUT     [[buffer(2)]],
    constant QtipMoeParams& p         [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 32u + lane;
    const uint m   = tgid.y;
    if (m >= p.M || row >= p.D) return;

    float y_acc = 0.0f;
    const ulong slot_base = ulong(m) * ulong(p.top_k);
    for (uint j = 0u; j < p.top_k; ++j) {
        const ulong sl = slot_base + j;
        y_acc = fma(EWTS[sl], SLOTS_OUT[sl * ulong(p.D) + row], y_acc);
    }
    Y_OUT[ulong(m) * ulong(p.D) + row] = y_acc;
}

kernel void qtip_moe_reduce_inject(
    const device float*     SLOTS_OUT [[buffer(0)]],
    const device float*     EWTS      [[buffer(1)]],
    const device uchar*     SH_W      [[buffer(2)]],
    const device uchar*     SH_S      [[buffer(3)]],
    const device uchar*     SH_B      [[buffer(4)]],
    const device half*      MID_ORIG  [[buffer(5)]],
    const device float*     SGT       [[buffer(6)]],
    device float*           Y_OUT     [[buffer(7)]],
    device float*           H_BUF     [[buffer(8)]],
    const device float*     INJ       [[buffer(9)]],
    constant QtipMoeParams& p         [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.x * 32u + lane;
    if (p.M <= 8u) {
        // Fast M <= 8 single-pass path (Grid = (D/32, 1, 1), TG = (256, 1, 1)):
        // 8 simdgroups split G = I/64 and read SH_W/SH_S/SH_B ONCE across all M tokens!
        threadgroup half  s_mid8[8][64];
        threadgroup float s_sh[8][8][32];
        if (row >= p.D) return;

        const uint KW = p.I >> 3u;
        const uint G  = p.I >> 6u;
        const ulong mk = ulong(p.M) * ulong(p.top_k);
        const device uchar* wp = SH_W + ulong(row) * ulong(KW) * 4ul;
        const device uchar* sp = SH_S + ulong(row) * ulong(G)  * 2ul;
        const device uchar* bp = SH_B + ulong(row) * ulong(G)  * 2ul;

        float sh_acc[8];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) sh_acc[m] = 0.0f;

        for (uint g = sg; g < G; g += 8u) {
            const uint4 q0 = qtip_ld_u16bu(wp + (g * 8u + 0u) * 4u);
            const uint4 q1 = qtip_ld_u16bu(wp + (g * 8u + 4u) * 4u);
            const float sc = qtip_ld_bf16u(sp + g * 2u);
            const float bi = qtip_ld_bf16u(bp + g * 2u);
            for (uint m = 0u; m < p.M; ++m) {
                const device half* sh_mid = MID_ORIG + (mk + m) * ulong(p.I);
                const half2 h2 = *(const device half2*)(sh_mid + g * 64u + lane * 2u);
                ((threadgroup half2*)s_mid8[sg])[lane] = h2;
                const float xs = simd_sum(float(h2.x) + float(h2.y));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const float d0 = qtip_q4_dot32_tg(q0, (const threadgroup half4*)s_mid8[sg]);
                const float d1 = qtip_q4_dot32_tg(q1, (const threadgroup half4*)(s_mid8[sg] + 32u));
                sh_acc[m] = fma(sc, d0 + d1, fma(bi, xs, sh_acc[m]));
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint m = 0u; m < p.M; ++m) s_sh[sg][m][lane] = sh_acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < p.M) {
            const uint m = sg;
            float y_acc = 0.0f;
            const ulong slot_base = ulong(m) * ulong(p.top_k);
            for (uint j = 0u; j < p.top_k; ++j) {
                const ulong sl = slot_base + j;
                y_acc = fma(EWTS[sl], SLOTS_OUT[sl * ulong(p.D) + row], y_acc);
            }
            const float sg_w = SGT[m];
            if (sg_w != 0.0f) {
                const float sh_tot = ((s_sh[0][m][lane] + s_sh[1][m][lane]) + (s_sh[2][m][lane] + s_sh[3][m][lane]))
                                   + ((s_sh[4][m][lane] + s_sh[5][m][lane]) + (s_sh[6][m][lane] + s_sh[7][m][lane]));
                y_acc = fma(sg_w, sh_tot, y_acc);
            }
            Y_OUT[ulong(m) * ulong(p.D) + row] = y_acc;
            for (uint hc = 0u; hc < p.HC; ++hc) {
                const ulong hi = (ulong(m) * ulong(p.HC) + hc) * ulong(p.D) + row;
                H_BUF[hi] = fma(y_acc, INJ[ulong(m) * ulong(p.HC) + hc], H_BUF[hi]);
            }
        }
        return;
    }

    threadgroup half s_mid[64];
    const uint m = tgid.y;
    if (m >= p.M || row >= p.D) return;

    float y_acc = 0.0f;
    const ulong slot_base = ulong(m) * ulong(p.top_k);
    for (uint j = 0u; j < p.top_k; ++j) {
        const ulong sl = slot_base + j;
        y_acc = fma(EWTS[sl], SLOTS_OUT[sl * ulong(p.D) + row], y_acc);
    }

    const float sg_w = SGT[m];
    if (sg_w != 0.0f) {
        const uint KW = p.I >> 3u;
        const uint G  = p.I >> 6u;
        const ulong mk = ulong(p.M) * ulong(p.top_k);
        const device half*  sh_mid = MID_ORIG + (mk + m) * ulong(p.I);
        const device uchar* wp = SH_W + ulong(row) * ulong(KW) * 4ul;
        const device uchar* sp = SH_S + ulong(row) * ulong(G)  * 2ul;
        const device uchar* bp = SH_B + ulong(row) * ulong(G)  * 2ul;

        float sh_acc = 0.0f;
        for (uint g = 0u; g < G; ++g) {
            const half2 h2 = *(const device half2*)(sh_mid + g * 64u + lane * 2u);
            ((threadgroup half2*)s_mid)[lane] = h2;
            const float xs = simd_sum(float(h2.x) + float(h2.y));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint4 q0 = qtip_ld_u16bu(wp + (g * 8u + 0u) * 4u);
            const uint4 q1 = qtip_ld_u16bu(wp + (g * 8u + 4u) * 4u);
            const float sc = qtip_ld_bf16u(sp + g * 2u);
            const float bi = qtip_ld_bf16u(bp + g * 2u);
            const float d0 = qtip_q4_dot32_tg(q0, (const threadgroup half4*)s_mid);
            const float d1 = qtip_q4_dot32_tg(q1, (const threadgroup half4*)(s_mid + 32u));
            sh_acc = fma(sc, d0 + d1, fma(bi, xs, sh_acc));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        y_acc = fma(sg_w, sh_acc, y_acc);
    }

    Y_OUT[ulong(m) * ulong(p.D) + row] = y_acc;
    for (uint hc = 0u; hc < p.HC; ++hc) {
        const ulong hi = (ulong(m) * ulong(p.HC) + hc) * ulong(p.D) + row;
        H_BUF[hi] = fma(y_acc, INJ[ulong(m) * ulong(p.HC) + hc], H_BUF[hi]);
    }
}

// Prefill reduce consuming precomputed shared-expert down output SH_OUT[M, D] (half, from
// tiled MMA `tfc_moe_dnt64` or 3-slot ANE `PACK_SH`) -> zero scalar shared-down GEMV!
kernel void qtip_moe_reduce_sh_buf(
    const device float*     SLOTS_OUT [[buffer(0)]],
    const device float*     EWTS      [[buffer(1)]],
    const device half*      SH_OUT    [[buffer(2)]],
    const device float*     SGT       [[buffer(3)]],
    device float*           Y_OUT     [[buffer(4)]],
    device float*           H_BUF     [[buffer(5)]],
    const device float*     INJ       [[buffer(6)]],
    constant QtipMoeParams& p         [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 32u + lane;
    const uint m   = tgid.y;
    if (m >= p.M || row >= p.D) return;

    float y_acc = 0.0f;
    const ulong slot_base = ulong(m) * ulong(p.top_k);
    for (uint j = 0u; j < p.top_k; ++j) {
        const ulong sl = slot_base + j;
        y_acc = fma(EWTS[sl], SLOTS_OUT[sl * ulong(p.D) + row], y_acc);
    }
    const ulong idx = ulong(m) * ulong(p.D) + row;
    y_acc = fma(SGT[m], float(SH_OUT[idx]), y_acc);
    Y_OUT[idx] = y_acc;
    for (uint hc = 0u; hc < p.HC; ++hc) {
        const ulong hi = (ulong(m) * ulong(p.HC) + hc) * ulong(p.D) + row;
        H_BUF[hi] = fma(y_acc, INJ[ulong(m) * ulong(p.HC) + hc], H_BUF[hi]);
    }
}

// In-place add of ANE/tiled shared-expert output: Y_OUT[m, d] += SGT[m] * float(SH_OUT[m, d]).
kernel void qtip_moe_add_shared(
    device float*           Y_OUT  [[buffer(0)]],
    const device half*      SH_OUT [[buffer(1)]],
    const device float*     SGT    [[buffer(2)]],
    constant QtipMoeParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 32u + lane;
    const uint m   = tgid.y;
    if (m >= p.M || row >= p.D) return;
    const ulong idx = ulong(m) * ulong(p.D) + row;
    Y_OUT[idx] = fma(SGT[m], float(SH_OUT[idx]), Y_OUT[idx]);
}

// ============================================================================
// 8. GPU Offline QTIP-256st Encoder (Prep: Q4/BF16 Dequant + Block-256 FWHT +
//    Row-RMS Normalize; Viterbi: 256-Thread Exact L=8 V=2 Bitshift Trellis)
// ============================================================================
inline float qtip_ld_f16u(const device uchar* p) {
    const ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

kernel void qtip_enc_prep_blk256(
    const device uchar*        W_SRC      [[buffer(0)]],
    const device uchar*        S_SRC      [[buffer(1)]],
    const device uchar*        B_SRC      [[buffer(2)]],
    device float*              ROT_F32    [[buffer(3)]],
    device half*               NORM_H     [[buffer(4)]],
    device ushort*             OUT_SCALES [[buffer(5)]],
    constant QtipEncPrepParams& p         [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint n = tgid.x;
    const uint e = tgid.y;
    if (n >= p.N || e >= p.E_chunk) return;

    const uint n_kblks = p.K >> 8u;
    const ulong row_idx = ulong(e) * ulong(p.N) + ulong(n);
    const ulong row_k_base = row_idx * ulong(p.K);
    const uint kw = p.K >> 3u;
    const uint ng = p.K >> 6u;

    float row_s2 = 0.0f;
    for (uint kb = 0u; kb < n_kblks; ++kb) {
        const uint col_base = kb * 256u + lane * 8u;
        float v[8];
        if (p.src_is_bf16 != 0u) {
            const ulong off_b = (row_k_base + ulong(col_base)) * 2ul;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                v[j] = qtip_ld_bf16u(W_SRC + off_b + ulong(j) * 2ul);
            }
        } else {
            const uint g = col_base >> 6u;
            const ulong sb_off = (row_idx * ulong(ng) + ulong(g)) * 2ul;
            const float sc = (p.sb_is_fp16 != 0u) ? qtip_ld_f16u(S_SRC + sb_off) : qtip_ld_bf16u(S_SRC + sb_off);
            const float bi = (p.sb_is_fp16 != 0u) ? qtip_ld_f16u(B_SRC + sb_off) : qtip_ld_bf16u(B_SRC + sb_off);
            const ulong w_off = (row_idx * ulong(kw) + ulong(kb * 32u + lane)) * 4ul;
            const uint u = qtip_ld_u32u(W_SRC + w_off);
            v[0] = float((u >>  0u) & 15u) * sc + bi;
            v[1] = float((u >>  4u) & 15u) * sc + bi;
            v[2] = float((u >>  8u) & 15u) * sc + bi;
            v[3] = float((u >> 12u) & 15u) * sc + bi;
            v[4] = float((u >> 16u) & 15u) * sc + bi;
            v[5] = float((u >> 20u) & 15u) * sc + bi;
            v[6] = float((u >> 24u) & 15u) * sc + bi;
            v[7] = float((u >> 28u) & 15u) * sc + bi;
        }

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            v[j] *= qtip_sign(p.seed, col_base + j);
        }

        // Exact Block-256 Sylvester Walsh-Hadamard transform (3 local + 5 shuffle stages + 1/16)
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i += 2u) {
            const float a = v[i], b = v[i + 1u];
            v[i] = a + b; v[i + 1u] = a - b;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i += 4u) {
            const float a0 = v[i], b0 = v[i + 2u];
            const float a1 = v[i + 1u], b1 = v[i + 3u];
            v[i] = a0 + b0; v[i + 2u] = a0 - b0;
            v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const float a = v[j], b = v[j + 4u];
            v[j] = a + b; v[j + 4u] = a - b;
        }
        const ushort masks[5] = {1u, 2u, 4u, 8u, 16u};
        #pragma clang loop unroll(full)
        for (uint st = 0u; st < 5u; ++st) {
            const ushort m = masks[st];
            const bool hi = ((lane & uint(m)) != 0u);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const float peer = simd_shuffle_xor(v[j], m);
                v[j] = hi ? (peer - v[j]) : (v[j] + peer);
            }
        }

        constexpr float kInvSqrt256 = 0.0625f;
        device float4* dst_f4 = (device float4*)(ROT_F32 + row_k_base + ulong(col_base));
        const float4 f0 = float4(v[0], v[1], v[2], v[3]) * kInvSqrt256;
        const float4 f1 = float4(v[4], v[5], v[6], v[7]) * kInvSqrt256;
        dst_f4[0] = f0;
        dst_f4[1] = f1;
        row_s2 += dot(f0, f0) + dot(f1, f1);
    }

    const float tot_s2 = simd_sum(row_s2);
    const float rms = sqrt(tot_s2 / float(p.K) + 1e-12f);
    half sc_h = half(rms);
    if (float(sc_h) <= 0.0f) sc_h = half(1e-4f);
    if (lane == 0u) {
        OUT_SCALES[row_idx] = as_type<ushort>(sc_h);
    }
    const float inv_sc = 1.0f / float(sc_h);

    for (uint kb = 0u; kb < n_kblks; ++kb) {
        const ulong off = row_k_base + ulong(kb * 256u + lane * 8u);
        const device float4* src_f4 = (const device float4*)(ROT_F32 + off);
        device half4* dst_h4 = (device half4*)(NORM_H + off);
        dst_h4[0] = half4(src_f4[0] * inv_sc);
        dst_h4[1] = half4(src_f4[1] * inv_sc);
    }
}

template <uint RATE_CODE>
kernel void qtip_enc_viterbi_blk256_impl(
    const device half*         NORM_H   [[buffer(0)]],
    const device half4*        CB_E0    [[buffer(1)]],
    const device half4*        CB_E1    [[buffer(2)]],
    const device half4*        CB_EN2   [[buffer(3)]],
    device uint*               OUT_PAY  [[buffer(4)]],
    device uchar*              OUT_TAIL [[buffer(5)]],
    constant QtipEncVitParams& p        [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sn   [[thread_index_in_threadgroup]]
) {
    constexpr uint B = (RATE_CODE == 0u) ? 4u : ((RATE_CODE == 1u) ? 5u : ((RATE_CODE == 2u) ? 6u : 7u));
    constexpr uint P = 1u << B;
    constexpr uint P4 = P >> 2u;
    constexpr uint KEEP_MASK = (1u << (8u - B)) - 1u;
    constexpr uint LO_MASK = P - 1u;
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();

    const uint total_blks = p.E_chunk * p.N * p.n_kblks;
    if (tgid >= total_blks) return;

    threadgroup half dp_a[256];
    threadgroup half dp_b[256];
    threadgroup half blk_x[256];
    threadgroup half sg_min[8];
    threadgroup uint bp_mem[256u * PAY_U32];

    blk_x[sn] = NORM_H[ulong(tgid) * 256ul + ulong(sn)];
    dp_a[sn]  = half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sp_base4 = ((sn & KEEP_MASK) << B) >> 2u;
    const uint ed_base4 = (sn << B) >> 2u;
    const uint bp_base  = sn * PAY_U32;
    const uint sgi      = sn >> 5u;
    const uint sgl      = sn & 31u;

    uint bp_acc = 0u;
    uint bp_bit = 0u;
    uint bp_wi  = 0u;
    bool cur_is_b = false;

    for (uint t = 0u; t < 128u; ++t) {
        const threadgroup half4* dp_cur4 = cur_is_b ? (const threadgroup half4*)dp_b : (const threadgroup half4*)dp_a;
        threadgroup half* dp_nxt = cur_is_b ? dp_a : dp_b;

        const half4 vnw0 = half4(-blk_x[2u * t]);
        const half4 vnw1 = half4(-blk_x[2u * t + 1u]);

        half4   vm = half4(60000.0h);
        ushort4 vi = ushort4(0u);
        ushort4 vl = ushort4(0u, 1u, 2u, 3u);

        for (uint lo4 = 0u; lo4 < P4; ++lo4) {
            const half4 e0  = CB_E0[ed_base4 + lo4];
            const half4 e1  = CB_E1[ed_base4 + lo4];
            const half4 en2 = CB_EN2[ed_base4 + lo4];
            const half4 dp4 = dp_cur4[sp_base4 + lo4];
            half4 c = fma(vnw0, e0, en2);
            c = fma(vnw1, e1, c) + dp4;
            const bool4 lt = (c < vm);
            vm = select(vm, c, lt);
            vi = select(vi, vl, lt);
            vl += ushort4(4u);
        }

        half best_c  = vm.x;
        uint best_lo = uint(vi.x);
        if (vm.y < best_c || (vm.y == best_c && uint(vi.y) < best_lo)) { best_c = vm.y; best_lo = uint(vi.y); }
        if (vm.z < best_c || (vm.z == best_c && uint(vi.z) < best_lo)) { best_c = vm.z; best_lo = uint(vi.z); }
        if (vm.w < best_c || (vm.w == best_c && uint(vi.w) < best_lo)) { best_c = vm.w; best_lo = uint(vi.w); }

        bp_acc |= (best_lo << bp_bit);
        bp_bit += B;
        if (bp_bit >= 32u) {
            bp_mem[bp_base + bp_wi] = bp_acc;
            ++bp_wi;
            bp_bit -= 32u;
            bp_acc = (bp_bit > 0u) ? (best_lo >> (B - bp_bit)) : 0u;
        }

        if ((t & 3u) == 3u) {
            const half sm = simd_min(best_c);
            if (sgl == 0u) sg_min[sgi] = sm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const half m0 = min(min(sg_min[0], sg_min[1]), min(sg_min[2], sg_min[3]));
            const half m1 = min(min(sg_min[4], sg_min[5]), min(sg_min[6], sg_min[7]));
            dp_nxt[sn] = best_c - min(m0, m1);
        } else {
            dp_nxt[sn] = best_c;
        }
        cur_is_b = !cur_is_b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sn == 0u) {
        // After 128 flips, final re-centered dp is in dp_a.
        uint best_sn = 0u;
        half best_val = dp_a[0];
        for (uint s = 1u; s < 256u; ++s) {
            const half v = dp_a[s];
            if (v < best_val) { best_val = v; best_sn = s; }
        }

        uint out_w[PAY_U32];
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < PAY_U32; ++w) out_w[w] = 0u;

        uint cur_sn = best_sn;
        for (int t = 127; t >= 0; --t) {
            const uint bit = uint(t) * B;
            const uint w   = bit >> 5u;
            const uint sh  = bit & 31u;
            const uint bpb = cur_sn * PAY_U32;
            uint lo = 0u;
            if (sh + B <= 32u) {
                lo = (bp_mem[bpb + w] >> sh) & LO_MASK;
            } else {
                lo = ((bp_mem[bpb + w] >> sh) | (bp_mem[bpb + w + 1u] << (32u - sh))) & LO_MASK;
            }
            out_w[w] |= (lo << sh);
            if (sh + B > 32u) {
                out_w[w + 1u] |= (lo >> (32u - sh));
            }
            cur_sn = ((cur_sn & KEEP_MASK) << B) | lo;
        }

        const uint per_e = p.N * p.n_kblks;
        const uint e     = tgid / per_e;
        const uint rem   = tgid - e * per_e;
        const uint n     = rem / p.n_kblks;
        const uint kb    = rem - n * p.n_kblks;
        const uint rg    = n >> 5u;
        const uint ln    = n & 31u;
        const ulong blk_slot = (ulong(e) * ulong(p.N >> 5u) + ulong(rg)) * ulong(p.n_kblks) + ulong(kb);

        OUT_TAIL[blk_slot * 32ul + ulong(ln)] = uchar(best_sn & 0xFFu);
        const ulong pay_base = blk_slot * ulong(PAY_U32) * 32ul + ulong(ln);
        for (uint w = 0u; w < PAY_U32; ++w) {
            OUT_PAY[pay_base + ulong(w) * 32ul] = out_w[w];
        }
    }
}

// ============================================================================
// 11. GPU Block-256 Hessian LDLQ Encoder & H-Optimal Row Scale Kernels
// ============================================================================
template <uint RATE_CODE>
kernel void qtip_enc_viterbi_ldlq_blk256_impl(
    const device float*          U_F32     [[buffer(0)]],
    const device float*          W_ROT     [[buffer(1)]],
    const device ushort*         SCALES    [[buffer(2)]],
    const device half4*          CB_E0     [[buffer(3)]],
    const device half4*          CB_E1     [[buffer(4)]],
    const device half4*          CB_EN2    [[buffer(5)]],
    device uint*                 OUT_PAY   [[buffer(6)]],
    device uchar*                OUT_TAIL  [[buffer(7)]],
    device float*                Q_UNIT    [[buffer(8)]],
    device float*                ERR_BLK   [[buffer(9)]],
    constant QtipEncLdlqVitParams& p       [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sn   [[thread_index_in_threadgroup]]
) {
    constexpr uint B = (RATE_CODE == 0u) ? 4u : ((RATE_CODE == 1u) ? 5u : ((RATE_CODE == 2u) ? 6u : 7u));
    constexpr uint P = 1u << B;
    constexpr uint P4 = P >> 2u;
    constexpr uint KEEP_MASK = (1u << (8u - B)) - 1u;
    constexpr uint LO_MASK = P - 1u;
    constexpr uint PAY_U32 = rate_pay_u32<RATE_CODE>();

    const uint total_rows = p.E_chunk * p.N;
    if (tgid >= total_rows) return;

    threadgroup half  dp_a[256];
    threadgroup half  dp_b[256];
    threadgroup half  blk_x[256];
    threadgroup half  sg_min[8];
    threadgroup uint  bp_mem[256u * PAY_U32];
    threadgroup float s_qu[256];

    const float sc = float(as_type<half>(SCALES[tgid]));
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 1.0f;
    const ulong elem_off = ulong(tgid) * ulong(p.K) + ulong(p.kb) * 256ul + ulong(sn);
    const float u_val = U_F32[elem_off];
    blk_x[sn] = half(clamp(u_val * inv_sc, -32.0f, 32.0f));
    dp_a[sn]  = half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sp_base4 = ((sn & KEEP_MASK) << B) >> 2u;
    const uint ed_base4 = (sn << B) >> 2u;
    const uint bp_base  = sn * PAY_U32;
    const uint sgi      = sn >> 5u;
    const uint sgl      = sn & 31u;

    uint bp_acc = 0u;
    uint bp_bit = 0u;
    uint bp_wi  = 0u;
    bool cur_is_b = false;

    for (uint t = 0u; t < 128u; ++t) {
        const threadgroup half4* dp_cur4 = cur_is_b ? (const threadgroup half4*)dp_b : (const threadgroup half4*)dp_a;
        threadgroup half* dp_nxt = cur_is_b ? dp_a : dp_b;

        const half4 vnw0 = half4(-blk_x[2u * t]);
        const half4 vnw1 = half4(-blk_x[2u * t + 1u]);

        half4   vm = half4(60000.0h);
        ushort4 vi = ushort4(0u);
        ushort4 vl = ushort4(0u, 1u, 2u, 3u);

        for (uint lo4 = 0u; lo4 < P4; ++lo4) {
            const half4 e0  = CB_E0[ed_base4 + lo4];
            const half4 e1  = CB_E1[ed_base4 + lo4];
            const half4 en2 = CB_EN2[ed_base4 + lo4];
            const half4 dp4 = dp_cur4[sp_base4 + lo4];
            half4 c = fma(vnw0, e0, en2);
            c = fma(vnw1, e1, c) + dp4;
            const bool4 lt = (c < vm);
            vm = select(vm, c, lt);
            vi = select(vi, vl, lt);
            vl += ushort4(4u);
        }

        half best_c  = vm.x;
        uint best_lo = uint(vi.x);
        if (vm.y < best_c || (vm.y == best_c && uint(vi.y) < best_lo)) { best_c = vm.y; best_lo = uint(vi.y); }
        if (vm.z < best_c || (vm.z == best_c && uint(vi.z) < best_lo)) { best_c = vm.z; best_lo = uint(vi.z); }
        if (vm.w < best_c || (vm.w == best_c && uint(vi.w) < best_lo)) { best_c = vm.w; best_lo = uint(vi.w); }

        bp_acc |= (best_lo << bp_bit);
        bp_bit += B;
        if (bp_bit >= 32u) {
            bp_mem[bp_base + bp_wi] = bp_acc;
            ++bp_wi;
            bp_bit -= 32u;
            bp_acc = (bp_bit > 0u) ? (best_lo >> (B - bp_bit)) : 0u;
        }

        if ((t & 3u) == 3u) {
            const half sm = simd_min(best_c);
            if (sgl == 0u) sg_min[sgi] = sm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const half m0 = min(min(sg_min[0], sg_min[1]), min(sg_min[2], sg_min[3]));
            const half m1 = min(min(sg_min[4], sg_min[5]), min(sg_min[6], sg_min[7]));
            dp_nxt[sn] = best_c - min(m0, m1);
        } else {
            dp_nxt[sn] = best_c;
        }
        cur_is_b = !cur_is_b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sn == 0u) {
        uint best_sn = 0u;
        half best_val = dp_a[0];
        for (uint s = 1u; s < 256u; ++s) {
            const half v = dp_a[s];
            if (v < best_val) { best_val = v; best_sn = s; }
        }

        uint out_w[PAY_U32];
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < PAY_U32; ++w) out_w[w] = 0u;

        const device half* cb_e0_s = (const device half*)CB_E0;
        const device half* cb_e1_s = (const device half*)CB_E1;

        uint cur_sn = best_sn;
        for (int t = 127; t >= 0; --t) {
            const uint bit = uint(t) * B;
            const uint w   = bit >> 5u;
            const uint sh  = bit & 31u;
            const uint bpb = cur_sn * PAY_U32;
            uint lo = 0u;
            if (sh + B <= 32u) {
                lo = (bp_mem[bpb + w] >> sh) & LO_MASK;
            } else {
                lo = ((bp_mem[bpb + w] >> sh) | (bp_mem[bpb + w + 1u] << (32u - sh))) & LO_MASK;
            }
            out_w[w] |= (lo << sh);
            if (sh + B > 32u) {
                out_w[w + 1u] |= (lo >> (32u - sh));
            }
            const uint edge = (cur_sn << B) | lo;
            s_qu[2u * uint(t)]      = float(cb_e0_s[edge]);
            s_qu[2u * uint(t) + 1u] = float(cb_e1_s[edge]);
            cur_sn = ((cur_sn & KEEP_MASK) << B) | lo;
        }

        const uint n_kblks = p.K >> 8u;
        const uint e       = tgid / p.N;
        const uint n       = tgid - e * p.N;
        const uint rg      = n >> 5u;
        const uint ln      = n & 31u;
        const ulong blk_slot = (ulong(e) * ulong(p.N >> 5u) + ulong(rg)) * ulong(n_kblks) + ulong(p.kb);

        OUT_TAIL[blk_slot * 32ul + ulong(ln)] = uchar(best_sn & 0xFFu);
        const ulong pay_base = blk_slot * ulong(PAY_U32) * 32ul + ulong(ln);
        for (uint w = 0u; w < PAY_U32; ++w) {
            OUT_PAY[pay_base + ulong(w) * 32ul] = out_w[w];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float qv = s_qu[sn];
    Q_UNIT[elem_off] = qv;
    if (p.write_err != 0u) {
        ERR_BLK[ulong(tgid) * 256ul + ulong(sn)] = fma(qv, sc, -W_ROT[elem_off]);
    }
}

// Tiled FP32 MMA GEMM for Block-LDLQ feedback (`U[:, :N] -= E_blk @ L_row`) and H-optimal scale (`QH = Q_UNIT @ H_reg`).
// Grid: (N / 32, M / 32, 1), TG: (128, 1, 1) [4 simdgroups in 2x2 over 32x32 tile, BK=16]
kernel void qtip_enc_gemm_f32(
    const device float*        A [[buffer(0)]],
    const device float*        B [[buffer(1)]],
    device float*              C [[buffer(2)]],
    constant QtipEncGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    constexpr uint SA_STRIDE = 18u;
    constexpr uint SB_STRIDE = 34u;
    constexpr uint SC_STRIDE = 34u;
    threadgroup float sA[BM][SA_STRIDE];
    threadgroup float sB[BK][SB_STRIDE];
    threadgroup float sC[BM][SC_STRIDE];

    const uint c0 = tgid.x * BN;
    const uint r0 = tgid.y * BM;
    if (r0 >= p.M || c0 >= p.N) return;

    const uint sg_r = (sg >> 1u) * 16u;
    const uint sg_c = (sg & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint ar = tid >> 2u;       // 0..31
    const uint ac = (tid & 3u) * 4u; // 0,4,8,12
    const uint br = tid >> 3u;       // 0..15
    const uint bc = (tid & 7u) * 4u; // 0,4,...,28

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint gr = r0 + ar;
            const uint gk = k0 + ac + j;
            sA[ar][ac + j] = (gr < p.M && gk < p.K) ? A[ulong(gr) * ulong(p.ldA) + ulong(gk)] : 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint gk = k0 + br;
            const uint gc = c0 + bc + j;
            sB[br][bc + j] = (gk < p.K && gc < p.N) ? B[ulong(gk) * ulong(p.ldB) + ulong(gc)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_r + 0u][kk], SA_STRIDE);
            simdgroup_load(a1, &sA[sg_r + 8u][kk], SA_STRIDE);
            simdgroup_load(b0, &sB[kk][sg_c + 0u], SB_STRIDE);
            simdgroup_load(b1, &sB[kk][sg_c + 8u], SB_STRIDE);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], &sC[sg_r + i * 8u][sg_c + j * 8u], SC_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads cooperatively store 32x32 = 1024 floats (8 floats/thread).
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint lr = idx >> 5u;
        const uint lc = idx & 31u;
        const uint gr = r0 + lr;
        const uint gc = c0 + lc;
        if (gr < p.M && gc < p.N) {
            const ulong coff = ulong(gr) * ulong(p.ldC) + ulong(gc);
            const float val = p.alpha * sC[lr][lc];
            C[coff] = (p.beta != 0.0f) ? fma(p.beta, C[coff], val) : val;
        }
    }
}

// Per-row H-optimal (or Euclidean-optimal when has_qh==0) scale re-solve:
//   s* = dot(QH[r], W_ROT[r]) / dot(QH[r], Q_UNIT[r]), clamped to [0.5, 1.5] * old_sc.
// Grid: (R, 1, 1), TG: (32, 1, 1)
kernel void qtip_enc_opt_scale_f32(
    const device float*         Q_UNIT [[buffer(0)]],
    const device float*         QH     [[buffer(1)]],
    const device float*         W_ROT  [[buffer(2)]],
    device ushort*              SCALES [[buffer(3)]],
    constant QtipEncScaleParams& p     [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.R) return;
    const ulong base = ulong(row) * ulong(p.K);
    float num = 0.0f;
    float den = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        const float q  = Q_UNIT[base + k];
        const float qh = (p.has_qh != 0u) ? QH[base + k] : q;
        const float w  = W_ROT[base + k];
        num = fma(qh, w, num);
        den = fma(qh, q, den);
    }
    num = simd_sum(num);
    den = simd_sum(den);
    if (lane == 0u) {
        const float old_sc = float(as_type<half>(SCALES[row]));
        float best_sc = old_sc;
        if (den > 1e-18f && num > 0.0f) {
            const float s_opt = num / den;
            best_sc = clamp(s_opt, 0.5f * old_sc, 1.5f * old_sc);
        }
        half sc_h = half(best_sc);
        if (float(sc_h) <= 0.0f) sc_h = half(1e-4f);
        SCALES[row] = as_type<ushort>(sc_h);
    }
}

// ============================================================================
// Explicit Template Instantiations (Rates R=2.0, R=2.5, R=3.0, R=3.5 + Fisher Pairs)
// ============================================================================
#define QTIP_INST_GU_PAIR(TAG, RCG, RCU) \
    template [[host_name("qtip_m1_gu_" TAG)]] kernel void qtip_m1_gu_swiglu_impl<RCG##u, RCU##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device uint*, device half*, \
        constant QtipMoeParams&, uint2, uint, uint); \
    template [[host_name("qtip_moe_gu_sparse_" TAG)]] kernel void qtip_moe_gu_sparse_impl<RCG##u, RCU##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device QtipMoeItem*, const device uint*, device half*, \
        constant QtipMoeParams&, uint3, uint, uint); \
    template [[host_name("qtip_moe_gu_dense_" TAG)]] kernel void qtip_moe_gu_dense_mma8_impl<RCG##u, RCU##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device QtipMoeItem*, const device uint*, device half*, \
        constant QtipMoeParams&, uint3, uint, uint); \
    template [[host_name("qtip_moe_gu_dense16_" TAG)]] kernel void qtip_moe_gu_dense16_mma8_impl<RCG##u, RCU##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device QtipMoeItem*, const device uint*, device half*, \
        constant QtipMoeParams&, uint3, uint, uint)

#define QTIP_INST_RATE(TAG, RC) \
    QTIP_INST_GU_PAIR(TAG, RC, RC); \
    template [[host_name("qtip_dequant_" TAG)]] kernel void qtip_dequant_verify_impl<RC##u>( \
        const device uint*, const device uchar*, const device half*, \
        device float*, constant QtipDequantParams&, uint2, uint); \
    template [[host_name("qtip_m1_dn_" TAG)]] kernel void qtip_m1_dn_reduce_impl<RC##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device uint*, const device float*, device float*, \
        constant QtipMoeParams&, uint, uint, uint); \
    template [[host_name("qtip_m1_dn_inject_" TAG)]] kernel void qtip_m1_dn_inject_impl<RC##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device uint*, const device float*, device float*, \
        constant QtipMoeParams&, \
        const device uchar*, const device uchar*, const device uchar*, \
        const device float*, device float*, const device float*, \
        uint, uint, uint); \
    template [[host_name("qtip_moe_dn_sparse_" TAG)]] kernel void qtip_moe_dn_sparse_impl<RC##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device QtipMoeItem*, const device uint*, device float*, \
        constant QtipMoeParams&, uint3, uint, uint); \
    template [[host_name("qtip_moe_dn_dense_" TAG)]] kernel void qtip_moe_dn_dense_mma8_impl<RC##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device QtipMoeItem*, const device uint*, device float*, \
        constant QtipMoeParams&, uint3, uint, uint); \
    template [[host_name("qtip_moe_dn_dense16_" TAG)]] kernel void qtip_moe_dn_dense16_mma8_impl<RC##u>( \
        const device uint*, const device uchar*, const device half*, \
        const device half*, const device QtipMoeItem*, const device uint*, device float*, \
        constant QtipMoeParams&, uint3, uint, uint); \
    template [[host_name("qtip_enc_viterbi_" TAG)]] kernel void qtip_enc_viterbi_blk256_impl<RC##u>( \
        const device half*, const device half4*, const device half4*, const device half4*, \
        device uint*, device uchar*, constant QtipEncVitParams&, uint, uint); \
    template [[host_name("qtip_enc_viterbi_ldlq_" TAG)]] kernel void qtip_enc_viterbi_ldlq_blk256_impl<RC##u>( \
        const device float*, const device float*, const device ushort*, \
        const device half4*, const device half4*, const device half4*, \
        device uint*, device uchar*, device float*, device float*, \
        constant QtipEncLdlqVitParams&, uint, uint)

QTIP_INST_RATE("r20", 0);
QTIP_INST_RATE("r25", 1);
QTIP_INST_RATE("r30", 2);
QTIP_INST_RATE("r35", 3);

// Wave-3 Asymmetric Fisher-Rao Gate<Up pairs (zero extra dispatch, zero warp divergence)
QTIP_INST_GU_PAIR("r20_r25", 0, 1);
QTIP_INST_GU_PAIR("r25_r30", 1, 2);
QTIP_INST_GU_PAIR("r30_r35", 2, 3);
QTIP_INST_GU_PAIR("r20_r30", 0, 2);

#undef QTIP_INST_RATE
#undef QTIP_INST_GU_PAIR
