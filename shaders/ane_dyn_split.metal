// Zero-Wire Dynamic-INT8 Horizontal ANE-Split Kernels
//   1) qwen_ane_pack_dyn_i8          : [M, H] FP16 -> H_64/H_0 -> [blk, H] INT8 + [blk, 1] FP16 scale
//   2) qwen_ane_stage_gateup_i8_h64  : Tile544/576 -> H_64/H_0 -> transposed [H, I_b] INT8 + [I_b] FP16
//   3) qwen_ane_stage_down_i8_h64    : Tile272/288 -> H_64/H_0 -> transposed [I_b, H] INT8 + [H] FP16
#include <metal_stdlib>
#include "mometal_math.h"
using namespace metal;

struct AneDynPackXParams {
    uint M, H, block_rows, stride_xq_bytes, stride_xm_half, fwht_blk, pad0, pad1;
};

struct AneStageGateUpParams {
    uint H, I_total, row_start, I_branch, stride_w_i8, is_packed544, exp_base0, exp_base1, fwht_blk, pad0;
};

struct AneStageDownParams {
    uint  H, I_total, col_start, I_branch, stride_d_i8, is_packed272, exp_base0, fwht_act_blk;
    float act_inv_scale;
    uint  row_start;
};

constant float kQwenPsbNegK[32] = {
    -6.f,-6.f,-6.f, -7.f,-7.f,-7.f, -8.f,-8.f,-8.f, -9.f,-9.f,-9.f,
   -10.f,-10.f,-10.f,-11.f,-11.f,-11.f,-12.f,-12.f,-12.f,-13.f,-13.f,-13.f,
   -14.f,-14.f,-14.f,-15.f,-15.f,-15.f,-16.f,-16.f
};

constant uint kQwenPsbRoundAdd[32] = {
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,  0xFFFF7FFFu, 0x00007FFFu, 0x00017FFFu,
    0xFFFF7FFFu, 0x00007FFFu
};

inline float2 qwen_unpack_psb_f2(ushort p, uint eb_sh23) {
    const uint pu = uint(p);
    const uint s_bits = ((pu << 16u) & 0x80000000u) | (((pu << 11u) & 0x03FF0000u) + eb_sh23);
    const float sc = as_type<float>(s_bits);
    const uint c5 = pu & 31u;
    const uint bu = as_type<uint>(kQwenPsbNegK[c5] * sc);
    const uint b_bits = (bu + kQwenPsbRoundAdd[c5] + ((bu >> 16u) & 1u)) & 0xFFFF0000u;
    return float2(sc, as_type<float>(b_bits));
}

// Exact FP16(0x1.02p-7) = 129 / 16384 = 0.00787353515625f used by CoreML MIL dequantize(int8).
constant float kQwenAneQ8Sc   = 0.00787353515625f;
constant float kQwenAneQ8Span = 127.0f * 0.00787353515625f;

inline half qwen_ane_safe_scale(float amax) {
    const float s = clamp(amax / kQwenAneQ8Span, 6.103515625e-5f, 65504.0f);
    half sh = half(s);
    if (float(sh) <= 0.0f) sh = half(6.103515625e-5h);
    return sh;
}

inline char qwen_ane_q8(float v, float inv_s) {
    const float q = v * inv_s;
    if (is_nan_f32(v) || is_nan_f32(q)) return char(0);
    return char(int(rint(clamp(q, -127.0f, 127.0f))));
}

inline void qwen_fwht4_reg(thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
    const float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2; v1 = t1 + t3; v3 = t1 - t3;
}

inline void qwen_fwht_shfl(thread float& v0, thread float& v1, thread float& v2, thread float& v3,
                           uint lane, uint max_m) {
    for (uint m = 1u; m <= max_m; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float p0 = simd_shuffle_xor(v0, ushort(m));
        const float p1 = simd_shuffle_xor(v1, ushort(m));
        const float p2 = simd_shuffle_xor(v2, ushort(m));
        const float p3 = simd_shuffle_xor(v3, ushort(m));
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
}

// Grid: (block_rows, 1, 1), TG: (256, 1, 1)
kernel void qwen_ane_pack_dyn_i8(
    const device half*          normed  [[buffer(0)]],
    device char*                ane_xq  [[buffer(1)]],
    device half*                ane_xm  [[buffer(2)]],
    constant AneDynPackXParams& p       [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid;
    if (row >= p.block_rows || p.H > 8192u) return;

    device char* dst_x = ane_xq + (ulong)row * p.stride_xq_bytes;
    if (row >= p.M) {
        for (uint c = tid * 16u; c < p.H; c += 256u * 16u) {
            *(device uint4*)(dst_x + c) = uint4(0u);
        }
        if (tid == 0u) ane_xm[(ulong)row * p.stride_xm_half] = half(1.0h);
        return;
    }

    threadgroup half  sRot[8192];
    threadgroup float sMax[8];

    const device half* src = normed + (ulong)row * p.H;
    float local_amax = 0.0f;

    if (p.fwht_blk == 64u) {
        for (uint c0 = 0u; c0 < p.H; c0 += 1024u) {
            const uint col = c0 + tid * 4u;
            const bool act = col < p.H;
            const half4 h4 = act ? *(const device half4*)(src + col) : half4(0.0h);
            float v0 = float(h4.x), v1 = float(h4.y), v2 = float(h4.z), v3 = float(h4.w);
            qwen_fwht4_reg(v0, v1, v2, v3);
            qwen_fwht_shfl(v0, v1, v2, v3, lane, 8u);
            v0 *= 0.125f; v1 *= 0.125f; v2 *= 0.125f; v3 *= 0.125f;
            if (act) {
                local_amax = max(local_amax, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
                sRot[col + 0u] = f32_to_f16_clamped(v0);
                sRot[col + 1u] = f32_to_f16_clamped(v1);
                sRot[col + 2u] = f32_to_f16_clamped(v2);
                sRot[col + 3u] = f32_to_f16_clamped(v3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint col = tid * 4u; col < p.H; col += 1024u) {
            const half4 h4 = *(const device half4*)(src + col);
            const float v0 = float(h4.x), v1 = float(h4.y), v2 = float(h4.z), v3 = float(h4.w);
            local_amax = max(local_amax, max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
            sRot[col + 0u] = h4.x; sRot[col + 1u] = h4.y; sRot[col + 2u] = h4.z; sRot[col + 3u] = h4.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    local_amax = simd_max(local_amax);
    if (lane == 0u) sMax[sg] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gmax = (lane < 8u) ? sMax[lane] : 0.0f;
        gmax = simd_max(gmax);
        if (lane == 0u) sMax[0] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = sMax[0];
    const half xm_h = qwen_ane_safe_scale(amax);
    if (tid == 0u) ane_xm[(ulong)row * p.stride_xm_half] = xm_h;
    const float inv = (amax > 0.0f) ? (1.0f / (float(xm_h) * kQwenAneQ8Sc)) : 0.0f;

    for (uint col = tid * 4u; col < p.H; col += 1024u) {
        const char4 q4 = char4(
            qwen_ane_q8(float(sRot[col + 0u]), inv),
            qwen_ane_q8(float(sRot[col + 1u]), inv),
            qwen_ane_q8(float(sRot[col + 2u]), inv),
            qwen_ane_q8(float(sRot[col + 3u]), inv)
        );
        *(device char4*)(dst_x + col) = q4;
    }
}

inline void qwen_fwht16_reg(thread float v[16]) {
    // Exact 16-point unnormalized Walsh-Hadamard transform in registers (4 butterfly stages).
    for (uint i = 0u; i < 16u; i += 2u) {
        const float a = v[i], b = v[i + 1u];
        v[i] = a + b; v[i + 1u] = a - b;
    }
    for (uint i = 0u; i < 16u; i += 4u) {
        const float a0 = v[i], b0 = v[i + 2u], a1 = v[i + 1u], b1 = v[i + 3u];
        v[i] = a0 + b0; v[i + 2u] = a0 - b0;
        v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
    }
    for (uint i = 0u; i < 16u; i += 8u) {
        for (uint j = 0u; j < 4u; ++j) {
            const float a = v[i + j], b = v[i + j + 4u];
            v[i + j] = a + b; v[i + j + 4u] = a - b;
        }
    }
    for (uint j = 0u; j < 8u; ++j) {
        const float a = v[j], b = v[j + 8u];
        v[j] = a + b; v[j + 8u] = a - b;
    }
}

inline void qwen_fwht64_tile_shfl(thread float v[16], uint lane) {
    // Complete H_64 = H_4 (x) H_16 across the 4 b-subblock lanes of the same fm row:
    // tile_lane = ((fm & 4)<<2) | ((b & 2)<<2) | ((fm & 3)<<1) | (b & 1)
    // => b bit0 is lane bit0 (xor 1), b bit1 is lane bit3 (xor 8).
    qwen_fwht16_reg(v);
    const bool hi0 = (lane & 1u) != 0u;
    const bool hi1 = (lane & 8u) != 0u;
    for (uint k = 0u; k < 16u; ++k) {
        const float p0 = simd_shuffle_xor(v[k], ushort(1u));
        float t = hi0 ? (p0 - v[k]) : (v[k] + p0);
        const float p1 = simd_shuffle_xor(t, ushort(8u));
        v[k] = hi1 ? (p1 - t) : (t + p1);
    }
}

inline void qwen_dequant_u2_16(uint2 raw, float2 sb, thread float v[16]) {
    uint w0 = raw.x, w1 = raw.y;
    v[ 0] = fma(float( w0         & 15u), sb.x, sb.y);
    v[ 1] = fma(float((w0 >>  4u) & 15u), sb.x, sb.y);
    v[ 2] = fma(float((w0 >>  8u) & 15u), sb.x, sb.y);
    v[ 3] = fma(float((w0 >> 12u) & 15u), sb.x, sb.y);
    v[ 4] = fma(float((w0 >> 16u) & 15u), sb.x, sb.y);
    v[ 5] = fma(float((w0 >> 20u) & 15u), sb.x, sb.y);
    v[ 6] = fma(float((w0 >> 24u) & 15u), sb.x, sb.y);
    v[ 7] = fma(float((w0 >> 28u) & 15u), sb.x, sb.y);
    v[ 8] = fma(float( w1         & 15u), sb.x, sb.y);
    v[ 9] = fma(float((w1 >>  4u) & 15u), sb.x, sb.y);
    v[10] = fma(float((w1 >>  8u) & 15u), sb.x, sb.y);
    v[11] = fma(float((w1 >> 12u) & 15u), sb.x, sb.y);
    v[12] = fma(float((w1 >> 16u) & 15u), sb.x, sb.y);
    v[13] = fma(float((w1 >> 20u) & 15u), sb.x, sb.y);
    v[14] = fma(float((w1 >> 24u) & 15u), sb.x, sb.y);
    v[15] = fma(float((w1 >> 28u) & 15u), sb.x, sb.y);
}

// High-occupancy (~5.6 KiB SMEM, coalesced uint2 tile loads, 0 FWHT barriers) Gate+Up staging for H_64 or H_0.
// Grid: (I_branch / 16, 1, 1), TG: (256, 1, 1)
kernel void qwen_ane_stage_gateup_i8_h64(
    const device uchar*            tile_gu [[buffer(0)]],
    device char*                   wg_i8   [[buffer(1)]],
    device half*                   sg_f16  [[buffer(2)]],
    device char*                   wu_i8   [[buffer(3)]],
    device half*                   su_f16  [[buffer(4)]],
    constant AneStageGateUpParams& p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint o_local0 = tgid * 16u;
    if (o_local0 >= p.I_branch) return;
    const uint o_glob0 = p.row_start + o_local0;
    const uint G = p.H >> 6u;
    const ulong tile_bytes = p.is_packed544 ? 544ul : 576ul;
    const uint eb0_sh23 = p.exp_base0 << 23u;
    const uint eb1_sh23 = p.exp_base1 << 23u;
    const bool do_h64 = (p.fwht_blk == 64u);
    const float h_sc = do_h64 ? 0.125f : 1.0f;

    const uint sg_mat = sg >> 2u;       // 0 => rows 0..7, 1 => rows 8..15
    const uint sg_g   = sg & 3u;        // 0..3 => 4 G64 groups (256 cols) in parallel
    const uint g_row  = o_glob0 + (sg_mat << 3u);
    const uint slab   = g_row >> 5u;
    const uint t      = (g_row & 31u) >> 3u;
    const ulong slab_base = (ulong)slab * G;
    const uint fm     = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint b      = ((lane >> 2u) & 2u) | (lane & 1u);
    const uint r      = (sg_mat << 3u) | fm;

    threadgroup char  sT[256][20];      // 5.0 KiB, stride 20B (coprime to 32 banks, 4B aligned)
    threadgroup float sRedG[16][4];     // 256 B
    threadgroup float sRedU[16][4];     // 256 B
    threadgroup float sInvG[16];        // 64 B
    threadgroup float sInvU[16];        // 64 B

    float max_g = 0.0f;
    float max_u = 0.0f;

    for (uint g0 = 0u; g0 < G; g0 += 4u) {
        const uint g = g0 + sg_g;
        if (g < G) {
            const device uchar* tp = tile_gu + ((slab_base + (ulong)g) * 4ul + (ulong)t) * tile_bytes;
            float v[16];
            // Gate
            {
                float2 sb;
                if (p.is_packed544 != 0u) {
                    sb = qwen_unpack_psb_f2(((const device ushort*)(tp + 512ul))[fm], eb0_sh23);
                } else {
                    const ushort2 su = ((const device ushort2*)(tp + 512ul))[fm];
                    sb = float2(bf16_to_f32(su.x), bf16_to_f32(su.y));
                }
                qwen_dequant_u2_16(((const device uint2*)tp)[lane], sb, v);
                if (do_h64) qwen_fwht64_tile_shfl(v, lane);
                float lm = 0.0f;
                for (uint k = 0u; k < 16u; ++k) lm = max(lm, fabs(v[k]));
                max_g = max(max_g, lm);
            }
            // Up
            {
                float2 sb;
                if (p.is_packed544 != 0u) {
                    sb = qwen_unpack_psb_f2(((const device ushort*)(tp + 528ul))[fm], eb1_sh23);
                } else {
                    const ushort2 su = ((const device ushort2*)(tp + 544ul))[fm];
                    sb = float2(bf16_to_f32(su.x), bf16_to_f32(su.y));
                }
                qwen_dequant_u2_16(((const device uint2*)(tp + 256ul))[lane], sb, v);
                if (do_h64) qwen_fwht64_tile_shfl(v, lane);
                float lm = 0.0f;
                for (uint k = 0u; k < 16u; ++k) lm = max(lm, fabs(v[k]));
                max_u = max(max_u, lm);
            }
        }
    }

    // Reduce across the 4 b-subblocks of each fm row inside the simdgroup
    max_g = max(max_g, simd_shuffle_xor(max_g, ushort(1u)));
    max_g = max(max_g, simd_shuffle_xor(max_g, ushort(8u)));
    max_u = max(max_u, simd_shuffle_xor(max_u, ushort(1u)));
    max_u = max(max_u, simd_shuffle_xor(max_u, ushort(8u)));
    if (b == 0u) {
        sRedG[r][sg_g] = max_g * h_sc;
        sRedU[r][sg_g] = max_u * h_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const float gm = max(max(sRedG[tid][0], sRedG[tid][1]), max(sRedG[tid][2], sRedG[tid][3]));
        const half gsc = qwen_ane_safe_scale(gm);
        sg_f16[o_local0 + tid] = gsc;
        sInvG[tid] = (gm > 0.0f) ? (h_sc / (float(gsc) * kQwenAneQ8Sc)) : 0.0f;

        const float um = max(max(sRedU[tid][0], sRedU[tid][1]), max(sRedU[tid][2], sRedU[tid][3]));
        const half usc = qwen_ane_safe_scale(um);
        su_f16[o_local0 + tid] = usc;
        sInvU[tid] = (um > 0.0f) ? (h_sc / (float(usc) * kQwenAneQ8Sc)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_g = sInvG[r];
    const float inv_u = sInvU[r];
    const uint k_s_base = sg_g * 64u + b * 16u;

    for (uint g0 = 0u; g0 < G; g0 += 4u) {
        const uint g = g0 + sg_g;
        const uint k0 = g0 * 64u;
        const uint chunk_k = min(256u, p.H - k0);
        const device uchar* tp = (g < G) ? (tile_gu + ((slab_base + (ulong)g) * 4ul + (ulong)t) * tile_bytes) : nullptr;
        float v[16];

        // Gate quantize + transpose
        if (g < G) {
            float2 sb;
            if (p.is_packed544 != 0u) {
                sb = qwen_unpack_psb_f2(((const device ushort*)(tp + 512ul))[fm], eb0_sh23);
            } else {
                const ushort2 su = ((const device ushort2*)(tp + 512ul))[fm];
                sb = float2(bf16_to_f32(su.x), bf16_to_f32(su.y));
            }
            qwen_dequant_u2_16(((const device uint2*)tp)[lane], sb, v);
            if (do_h64) qwen_fwht64_tile_shfl(v, lane);
            for (uint k = 0u; k < 16u; ++k) sT[k_s_base + k][r] = qwen_ane_q8(v[k], inv_g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk_k) {
            const threadgroup uint* sp = (const threadgroup uint*)(&sT[tid][0]);
            *(device uint4*)(wg_i8 + (ulong)(k0 + tid) * p.stride_w_i8 + o_local0) =
                uint4(sp[0], sp[1], sp[2], sp[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Up quantize + transpose
        if (g < G) {
            float2 sb;
            if (p.is_packed544 != 0u) {
                sb = qwen_unpack_psb_f2(((const device ushort*)(tp + 528ul))[fm], eb1_sh23);
            } else {
                const ushort2 su = ((const device ushort2*)(tp + 544ul))[fm];
                sb = float2(bf16_to_f32(su.x), bf16_to_f32(su.y));
            }
            qwen_dequant_u2_16(((const device uint2*)(tp + 256ul))[lane], sb, v);
            if (do_h64) qwen_fwht64_tile_shfl(v, lane);
            for (uint k = 0u; k < 16u; ++k) sT[k_s_base + k][r] = qwen_ane_q8(v[k], inv_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk_k) {
            const threadgroup uint* sp = (const threadgroup uint*)(&sT[tid][0]);
            *(device uint4*)(wu_i8 + (ulong)(k0 + tid) * p.stride_w_i8 + o_local0) =
                uint4(sp[0], sp[1], sp[2], sp[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// High-occupancy (~5.4 KiB SMEM, coalesced uint2 tile loads, 0 FWHT barriers) Down staging for H_64 or H_0.
// Grid: (H / 16, 1, 1), TG: (256, 1, 1)
kernel void qwen_ane_stage_down_i8_h64(
    const device uchar*          tile_dn [[buffer(0)]],
    device char*                 wd_i8   [[buffer(1)]],
    device half*                 sd_f16  [[buffer(2)]],
    constant AneStageDownParams& p       [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint h_base = tgid * 16u;
    if (h_base >= p.H) return;
    const uint g_row0 = p.row_start + h_base;
    const uint G_tot = p.I_total >> 6u;
    const uint G_br  = p.I_branch >> 6u;
    const uint g_start = p.col_start >> 6u;
    const ulong tile_bytes = p.is_packed272 ? 272ul : 288ul;
    const uint eb_sh23 = p.exp_base0 << 23u;
    const bool do_h64 = (p.fwht_act_blk == 64u);
    const float h_sc = do_h64 ? p.act_inv_scale : 1.0f;

    const uint sg_mat = sg >> 2u;
    const uint sg_g   = sg & 3u;
    const uint g_row  = g_row0 + (sg_mat << 3u);
    const uint slab   = g_row >> 5u;
    const uint t      = (g_row & 31u) >> 3u;
    const ulong slab_base = (ulong)slab * G_tot;
    const uint fm     = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint b      = ((lane >> 2u) & 2u) | (lane & 1u);
    const uint r      = (sg_mat << 3u) | fm;

    threadgroup char  sT[256][20];
    threadgroup float sRedD[16][4];
    threadgroup float sInvD[16];

    float max_d = 0.0f;
    for (uint g0 = 0u; g0 < G_br; g0 += 4u) {
        const uint g_rel = g0 + sg_g;
        if (g_rel < G_br) {
            const device uchar* tp = tile_dn + ((slab_base + (ulong)(g_start + g_rel)) * 4ul + (ulong)t) * tile_bytes;
            float2 sb;
            if (p.is_packed272 != 0u) {
                sb = qwen_unpack_psb_f2(((const device ushort*)(tp + 256ul))[fm], eb_sh23);
            } else {
                const ushort2 su = ((const device ushort2*)(tp + 256ul))[fm];
                sb = float2(bf16_to_f32(su.x), bf16_to_f32(su.y));
            }
            float v[16];
            qwen_dequant_u2_16(((const device uint2*)tp)[lane], sb, v);
            if (do_h64) qwen_fwht64_tile_shfl(v, lane);
            float lm = 0.0f;
            for (uint k = 0u; k < 16u; ++k) lm = max(lm, fabs(v[k]));
            max_d = max(max_d, lm);
        }
    }

    max_d = max(max_d, simd_shuffle_xor(max_d, ushort(1u)));
    max_d = max(max_d, simd_shuffle_xor(max_d, ushort(8u)));
    if (b == 0u) sRedD[r][sg_g] = max_d * h_sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const float dm = max(max(sRedD[tid][0], sRedD[tid][1]), max(sRedD[tid][2], sRedD[tid][3]));
        const half dsc = qwen_ane_safe_scale(dm);
        sd_f16[h_base + tid] = dsc;
        sInvD[tid] = (dm > 0.0f) ? (h_sc / (float(dsc) * kQwenAneQ8Sc)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_d = sInvD[r];
    const uint k_s_base = sg_g * 64u + b * 16u;
    for (uint g0 = 0u; g0 < G_br; g0 += 4u) {
        const uint g_rel = g0 + sg_g;
        const uint i0 = g0 * 64u;
        const uint chunk_i = min(256u, p.I_branch - i0);
        if (g_rel < G_br) {
            const device uchar* tp = tile_dn + ((slab_base + (ulong)(g_start + g_rel)) * 4ul + (ulong)t) * tile_bytes;
            float2 sb;
            if (p.is_packed272 != 0u) {
                sb = qwen_unpack_psb_f2(((const device ushort*)(tp + 256ul))[fm], eb_sh23);
            } else {
                const ushort2 su = ((const device ushort2*)(tp + 256ul))[fm];
                sb = float2(bf16_to_f32(su.x), bf16_to_f32(su.y));
            }
            float v[16];
            qwen_dequant_u2_16(((const device uint2*)tp)[lane], sb, v);
            if (do_h64) qwen_fwht64_tile_shfl(v, lane);
            for (uint k = 0u; k < 16u; ++k) sT[k_s_base + k][r] = qwen_ane_q8(v[k], inv_d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk_i) {
            const threadgroup uint* sp = (const threadgroup uint*)(&sT[tid][0]);
            *(device uint4*)(wd_i8 + (ulong)(i0 + tid) * p.stride_d_i8 + h_base) =
                uint4(sp[0], sp[1], sp[2], sp[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
