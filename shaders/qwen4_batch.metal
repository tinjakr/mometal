// Offline Metal 3.0 batched decode kernels for Qwen4-35B-A3B multi-sequence continuous batching
// and COW shared-prefix tree decoding (B = 1..16 ragged sequences).
//
// Kernels:
//  1. q4b_gdn_prework_batch      : In-place per-slot conv1d+SiLU, L2 Q/K norm, g/beta for B sequences
//  2. q4b_gdn_recurrence_batch   : In-place per-slot FP32 delta-rule update + gated RMSNorm -> half
//     (1024-thread 1-pass and 512-thread 2-pass variants)
//  3. q4b_ple_conv_batch         : In-place ring-indexed dilated causal PLE conv + residual add to H
//  4. q4b_attn_prep_paged_batch  : Ragged Q/K RMSNorm + partial RoPE + Z-gate + KV16/8/4 paged write
//                                  + per-slot 4-row QSA tail & paged bk_slab write (f16 / f32 bkeys)
//  5. q4b_attn_dec_paged_batch   : Ragged GQA FlashDecoding over 32-slab paged KV16/8/4 (dense < 2051)
//  6. q4b_qsa_score_paged_batch  : Ragged paged QSA indexer block scoring (f16 / f32 bkeys)
//  7. q4b_qsa_topk_{whole,part,merge}_batch : Ragged radix top-K block selection (1024t / 512t)
//  8. q4b_qsa_attn_batch_bk{16,32}: Ragged paged QSA sparse attention (KV16/8/4, fused Z-gate or split-KV)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_fc.h"
#include "core/mometal_load.h"
#include "core/kv_codec.h"

using namespace metal;

#define Q4B_UNROLL _Pragma("clang loop unroll(full)")

constant uint kQ4bHq          [[function_constant(FC_NUM_Q_HEADS)]];
constant uint kQ4bHkv         [[function_constant(FC_NUM_KV_HEADS)]];
constant uint kQ4bKvBits      [[function_constant(FC_KV_BITS)]];
constant uint kQ4bQsaIh       [[function_constant(FC_IDX_HEADS)]];
constant uint kQ4bQsaCr       [[function_constant(FC_IDX_COMPRESS)]];
constant uint kQ4bGdnHk       [[function_constant(FC_GDN_HK)]];
constant uint kQ4bGdnHv       [[function_constant(FC_GDN_HV)]];
constant bool kQ4bGateSigmoid [[function_constant(FC_GATE_SIGMOID)]];
constant uint kQ4bDimD        [[function_constant(FC_DIM_D)]];
constant uint kQ4bHc          [[function_constant(FC_HC_BRANCHES)]];
constant uint kQ4bConvWidth   [[function_constant(FC_CONV_WIDTH)]];

#define Q4B_MAX_BATCH 16u
#define Q4B_MAX_ROWS  32u

// GPU pointer table for up to 16 active sequence slots' packed private state buffers.
struct Q4bSlotPtrs {
    device uchar* slot[Q4B_MAX_BATCH];
};

struct Q4bGdnParams {
    uint  B;
    uint  Dk;
    uint  Dv;
    uint  conv_off_bytes;
    uint  ssm_off_bytes;
    float eps_qk;
    float eps_norm;
    uint  S;
};

struct Q4bGdnCommitParams {
    uint B;
    uint S;
    uint Dk;
    uint Dv;
    uint conv_off_bytes;
    uint ssm_off_bytes;
    uint keep[Q4B_MAX_BATCH];
};

struct Q4bPleParams {
    uint B;
    uint dil;
    uint ple_off_bytes;
    uint S;
    uint head[Q4B_MAX_BATCH];
    uint valid[Q4B_MAX_BATCH];
    uint keep[Q4B_MAX_BATCH];
};

struct Q4bAttnPrepParams {
    uint  B;
    uint  pt_stride;
    uint  rotary_dim;
    uint  proj_stride;
    uint  k_off;
    uint  do_q;
    uint  qsa_tail_off_bytes;
    uint  S;
    float rope_theta;
    float eps;
    uint  seq_pos[Q4B_MAX_ROWS];
    int   seq_rope_pos[Q4B_MAX_ROWS];
    int   partial_pos3d[Q4B_MAX_BATCH][3];
    uint  has_partial_pos3d[Q4B_MAX_BATCH];
};

struct Q4bQsaTailCommitParams {
    uint B;
    uint S;
    uint qsa_tail_off_bytes;
    uint pad;
    uint old_pos[Q4B_MAX_BATCH];
    uint keep[Q4B_MAX_BATCH];
};

struct Q4bAttnDecParams {
    uint  B;
    uint  pt_stride;
    uint  num_splits;
    uint  S;
    float scale_log2;
    uint  seq_kv_len[Q4B_MAX_ROWS];
};

struct Q4bQsaParams {
    uint  B;
    uint  pt_stride;
    uint  score_stride;
    uint  topk;
    uint  sel_stride;
    uint  num_splits;
    uint  slice;
    uint  cand_stride;
    float score_div;
    float scale_log2;
    uint  S;
    uint  seq_pos[Q4B_MAX_ROWS];
};

// ============================================================================
// Shared RoPE, KV Quantization, and Radix Helpers
// ============================================================================

inline void q4b_rope_regs(thread float (&v)[8], uint rotary_dim, float rope_theta, int pos_val, uint lane) {
    const uint rot = min(rotary_dim, 256u) & ~1u;
    const uint half_rot = rot >> 1u;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5u, 4u);
    const float pos_f = float(pos_val);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        float c;
        const float s = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * s);
        v[b + hr_blocks] = fma(x1, c,  x0 * s);
    }
}

inline void q4b_qsa_rope(thread float (&v)[4], uint rotary_dim, float rope_theta, int pos_val,
                         int3 pos3d_val, bool use_mrope, uint lane) {
    const uint rot = min(rotary_dim, 128u) & ~1u;
    const uint half_rot = rot >> 1u;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    const uint hr_blocks = min(half_rot >> 5u, 2u);
    for (uint b = 0u; b < hr_blocks; ++b) {
        const uint j = b * 32u + lane;
        const float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
        const uint axis = j % 3u;
        const float pos_f = use_mrope ? float(axis == 0u ? pos3d_val.x : (axis == 1u ? pos3d_val.y : pos3d_val.z))
                                      : float(pos_val);
        float c;
        const float sn = sincos(pos_f * freq, c);
        const float x0 = v[b], x1 = v[b + hr_blocks];
        v[b]             = fma(x0, c, -x1 * sn);
        v[b + hr_blocks] = fma(x1, c,  x0 * sn);
    }
}

inline void q4b_store_bk_elem(device half* dst, uint idx, float v)  { dst[idx] = tfc_clamp_h(v); }
inline void q4b_store_bk_elem(device float* dst, uint idx, float v) { dst[idx] = v; }

inline void q4b_quant_store_g64_q8(float qa_in, float qb_in, device half2* sb_dst, device uchar* dst, uint g, uint lane) {
    const float qa = clamp(qa_in, -65504.0f, 65504.0f), qb = clamp(qb_in, -65504.0f, 65504.0f);
    const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
    const half mn_h = tfc_clamp_h(mn);
    const float mn_q = float(mn_h);
    const float rng = max(0.0f, mx - mn_q);
    const half fs_h = tfc_clamp_h((rng > 1e-12f) ? (rng / 255.0f) : 0.0f);
    const float fs_q = float(fs_h);
    const float inv = (fs_q > 0.0f && tfc_is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
    if (lane == 0u) sb_dst[g] = half2(fs_h, mn_h);
    dst[(2u * g) * 32u + lane]      = uchar(uint(clamp(rint((qa - mn_q) * inv), 0.0f, 255.0f)));
    dst[(2u * g + 1u) * 32u + lane] = uchar(uint(clamp(rint((qb - mn_q) * inv), 0.0f, 255.0f)));
}

inline void q4b_quant_store_g64_q4(float qa_in, float qb_in, device half2* sb_dst, device uchar* dst, uint g, uint lane) {
    const float qa = clamp(qa_in, -65504.0f, 65504.0f), qb = clamp(qb_in, -65504.0f, 65504.0f);
    const float mn = simd_min(min(qa, qb)), mx = simd_max(max(qa, qb));
    const half mn_h = tfc_clamp_h(mn);
    const float mn_q = float(mn_h);
    const float rng = max(0.0f, mx - mn_q);
    const half fs_h = tfc_clamp_h((rng > 1e-12f) ? (rng / 15.0f) : 0.0f);
    const float fs_q = float(fs_h);
    const float inv = (fs_q > 0.0f && tfc_is_finite(fs_q)) ? (1.0f / fs_q) : 0.0f;
    if (lane == 0u) sb_dst[g] = half2(fs_h, mn_h);
    const uint q0 = uint(clamp(rint((qa - mn_q) * inv), 0.0f, 15.0f));
    const uint q1 = uint(clamp(rint((qb - mn_q) * inv), 0.0f, 15.0f));
    dst[g * 32u + lane] = uchar(q0 | (q1 << 4u));
}

inline uint q4b_radix_key(float s) { return s > 0.0f ? as_type<uint>(s) : 0u; }

template <uint NSG>
inline uint q4b_excl_scan(uint v, threadgroup uint* sW, uint lane, uint sg) {
    const uint incl = simd_prefix_inclusive_sum(v);
    if (lane == 31u) sW[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint w = (lane < NSG) ? sW[lane] : 0u;
        const uint e = simd_prefix_exclusive_sum(w);
        if (lane < NSG) sW[lane] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = sW[sg] + incl - v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

template <uint NT>
inline uint2 q4b_radix_threshold(const device float* v, uint n, uint K, threadgroup atomic_uint* hist,
                                 threadgroup uint* sW, threadgroup uint* sD, uint tid, uint lane, uint sg) {
    constexpr uint NSG = NT / 32u;
    constexpr uint MAX_PER = 4096u / NT;
    uint prefix = 0u, pmask = 0u, remaining = K;
    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = pass == 0u ? 20u : (pass == 1u ? 10u : 0u);
        const uint nbins = pass == 0u ? 4096u : 1024u;
        const uint per = nbins / NT;
        for (uint i = tid; i < nbins; i += NT) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < n; j += NT) {
            const uint key = q4b_radix_key(v[j]);
            if ((key & pmask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & (nbins - 1u)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c[MAX_PER];
        uint tot = 0u;
        for (uint k = 0u; k < per; ++k) {
            c[k] = atomic_load_explicit(&hist[nbins - 1u - (tid * per + k)], memory_order_relaxed);
            tot += c[k];
        }
        uint run = q4b_excl_scan<NSG>(tot, sW, lane, sg);
        for (uint k = 0u; k < per; ++k) {
            if (run < remaining && remaining <= run + c[k]) {
                sD[0] = nbins - 1u - (tid * per + k);
                sD[1] = run;
            }
            run += c[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sD[0] << shift;
        pmask |= (nbins - 1u) << shift;
        remaining -= sD[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return uint2(prefix, remaining);
}

// ============================================================================
// 1. Batched GDN Prework & Recurrence (FP32 state, in-place per slot)
// ============================================================================

kernel void q4b_gdn_prework_batch(
    const device float*  qkv_in   [[buffer(0)]],
    const device ushort* conv_w   [[buffer(1)]],
    const device float*  a_in     [[buffer(2)]],
    const device float*  b_in     [[buffer(3)]],
    const device ushort* A_log    [[buffer(4)]],
    const device ushort* dt_bias  [[buffer(5)]],
    constant Q4bSlotPtrs& slots   [[buffer(6)]],
    device float*        q_out    [[buffer(7)]],
    device float*        k_out    [[buffer(8)]],
    device float*        v_out    [[buffer(9)]],
    device float*        g_out    [[buffer(10)]],
    device float*        beta_out [[buffer(11)]],
    constant Q4bGdnParams& p      [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u;
    const uint HK = kQ4bGdnHk, HV = kQ4bGdnHv;
    const uint KEY = HK * DK, C = 2u * KEY + HV * DV;
    const uint g_idx = tgid.x, b = tgid.y;
    if (b >= p.B || g_idx >= 2u * HK + HV || tid >= 128u) return;

    device float* conv_st = (device float*)(slots.slot[b] + p.conv_off_bytes);
    const uint c = (g_idx < HK) ? (g_idx * DK + tid)
                 : ((g_idx < 2u * HK) ? (KEY + (g_idx - HK) * DK + tid)
                                      : (2u * KEY + (g_idx - 2u * HK) * DV + tid));

    const ushort4 cw = ushort4(*(const device packed_ushort4*)(conv_w + c * 4u));
    const float w0 = tfc_bf16f(cw.x), w1 = tfc_bf16f(cw.y), w2 = tfc_bf16f(cw.z), w3 = tfc_bf16f(cw.w);
    const float t0 = conv_st[c];
    const float t1 = conv_st[C + c];
    const float t2 = conv_st[2u * C + c];
    const float x  = qkv_in[(ulong)b * C + c];

    const float sv = tfc_silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
    // In-place shift: channel c is unique per threadgroup for sequence b (zero race).
    conv_st[c]        = t1;
    conv_st[C + c]    = t2;
    conv_st[2u * C + c] = x;

    if (g_idx < 2u * HK) {
        threadgroup float s_sq[4];
        const float sq = simd_sum(sv * sv);
        if (lane == 0u) s_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]);
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale = (g_idx >= HK) ? inv_scale : (inv_scale * inv_scale);
        const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
        const float out_v = sv * mul;
        if (g_idx < HK) q_out[(ulong)b * KEY + g_idx * DK + tid] = out_v;
        else            k_out[(ulong)b * KEY + (g_idx - HK) * DK + tid] = out_v;
    } else {
        const uint hv = g_idx - 2u * HK;
        v_out[(ulong)b * (HV * DV) + hv * DV + tid] = sv;
        if (tid == 0u) {
            const float neg_ea = -exp(tfc_bf16f(A_log[hv]));
            const float dtb = tfc_bf16f(dt_bias[hv]);
            g_out[(ulong)b * HV + hv]    = exp(neg_ea * tfc_softplus(a_in[(ulong)b * HV + hv] + dtb));
            beta_out[(ulong)b * HV + hv] = tfc_sigmoid(b_in[(ulong)b * HV + hv]);
        }
    }
}

template <uint NSG>
kernel void q4b_gdn_recurrence_batch_impl(
    const device float*  q_in    [[buffer(0)]],
    const device float*  k_in    [[buffer(1)]],
    const device float*  v_in    [[buffer(2)]],
    const device float*  g_in    [[buffer(3)]],
    const device float*  beta_in [[buffer(4)]],
    const device float*  z_in    [[buffer(5)]],
    const device ushort* norm_w  [[buffer(6)]],
    constant Q4bSlotPtrs& slots  [[buffer(7)]],
    device half*         out     [[buffer(8)]],
    constant Q4bGdnParams& p     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, NV = 4u, PASSES = 32u / NSG;
    const uint HK = kQ4bGdnHk, HV = kQ4bGdnHv, GQ = HV / HK;
    const uint hv = tgid.x, b = tgid.y;
    if (b >= p.B || hv >= HV) return;

    const uint hk = hv / GQ;
    const uint base_k = lane * 4u;
    const float4 kv = *((const device float4*)(k_in + ((ulong)b * HK + hk) * DK + base_k));
    const float4 qv = *((const device float4*)(q_in + ((ulong)b * HK + hk) * DK + base_k));
    const float gv_dec = g_in[(ulong)b * HV + hv];
    const float bv_dec = beta_in[(ulong)b * HV + hv];
    device float* ssm = (device float*)(slots.slot[b] + p.ssm_off_bytes);

    threadgroup float s_y[DV];

    Q4B_UNROLL for (uint pass = 0u; pass < PASSES; ++pass) {
        const uint dv0 = (pass * NSG + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(ssm + st_base));
        float4 s1 = *((const device float4*)(ssm + st_base + DK));
        float4 s2 = *((const device float4*)(ssm + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(ssm + st_base + 3u * DK));
        const float4 vv = *((const device float4*)(v_in + ((ulong)b * HV + hv) * DV + dv0));

        s0 *= gv_dec; s1 *= gv_dec; s2 *= gv_dec; s3 *= gv_dec;
        const float d0 = simd_sum(dot(s0, kv));
        const float d1 = simd_sum(dot(s1, kv));
        const float d2 = simd_sum(dot(s2, kv));
        const float d3 = simd_sum(dot(s3, kv));
        const float del0 = (vv.x - d0) * bv_dec;
        const float del1 = (vv.y - d1) * bv_dec;
        const float del2 = (vv.z - d2) * bv_dec;
        const float del3 = (vv.w - d3) * bv_dec;
        s0 = fma(kv, float4(del0), s0);
        s1 = fma(kv, float4(del1), s1);
        s2 = fma(kv, float4(del2), s2);
        s3 = fma(kv, float4(del3), s3);

        *((device float4*)(ssm + st_base))           = s0;
        *((device float4*)(ssm + st_base + DK))      = s1;
        *((device float4*)(ssm + st_base + 2u * DK)) = s2;
        *((device float4*)(ssm + st_base + 3u * DK)) = s3;

        const float o0 = simd_sum(dot(s0, qv));
        const float o1 = simd_sum(dot(s1, qv));
        const float o2 = simd_sum(dot(s2, qv));
        const float o3 = simd_sum(dot(s3, qv));
        if (lane == 0u) {
            s_y[dv0]      = o0;
            s_y[dv0 + 1u] = o1;
            s_y[dv0 + 2u] = o2;
            s_y[dv0 + 3u] = o3;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const ulong off = ((ulong)b * HV + hv) * DV;
        float yv[NV];
        float sq = 0.0f;
        Q4B_UNROLL for (uint j = 0u; j < NV; ++j) {
            yv[j] = s_y[j * 32u + lane];
            sq = fma(yv[j], yv[j], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
        Q4B_UNROLL for (uint j = 0u; j < NV; ++j) {
            const uint idx = j * 32u + lane;
            const float gate_v = kQ4bGateSigmoid ? tfc_sigmoid(z_in[off + idx]) : tfc_silu(z_in[off + idx]);
            out[off + idx] = tfc_clamp_h(yv[j] * inv_rms * tfc_bf16f(norm_w[idx]) * gate_v);
        }
    }
}

template [[host_name("q4b_gdn_recurrence_batch_1024")]]
kernel void q4b_gdn_recurrence_batch_impl<32u>(const device float*, const device float*, const device float*, const device float*, const device float*, const device float*, const device ushort*, constant Q4bSlotPtrs&, device half*, constant Q4bGdnParams&, uint2, uint, uint);

template [[host_name("q4b_gdn_recurrence_batch_512")]]
kernel void q4b_gdn_recurrence_batch_impl<16u>(const device float*, const device float*, const device float*, const device float*, const device float*, const device float*, const device ushort*, constant Q4bSlotPtrs&, device half*, constant Q4bGdnParams&, uint2, uint, uint);

// ============================================================================
// 1b. Non-Mutating Batched Speculative GDN Verify & Commit (B <= 4, S <= 8)
// ============================================================================

kernel void q4b_gdn_prework_verify_batch(
    const device float*  qkv_in   [[buffer(0)]],
    const device ushort* conv_w   [[buffer(1)]],
    const device float*  a_in     [[buffer(2)]],
    const device float*  b_in     [[buffer(3)]],
    const device ushort* A_log    [[buffer(4)]],
    const device ushort* dt_bias  [[buffer(5)]],
    constant Q4bSlotPtrs& slots   [[buffer(6)]],
    device float*        q_out    [[buffer(7)]],
    device float*        k_out    [[buffer(8)]],
    device float*        v_out    [[buffer(9)]],
    device float*        g_out    [[buffer(10)]],
    device float*        beta_out [[buffer(11)]],
    device float*        qkv_tape [[buffer(12)]],
    constant Q4bGdnParams& p      [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u;
    const uint HK = kQ4bGdnHk, HV = kQ4bGdnHv;
    const uint KEY = HK * DK, C = 2u * KEY + HV * DV;
    const uint g_idx = tgid.x, b = tgid.y;
    if (b >= p.B || g_idx >= 2u * HK + HV || tid >= 128u) return;

    const device float* conv_st = (const device float*)(slots.slot[b] + p.conv_off_bytes);
    const uint c = (g_idx < HK) ? (g_idx * DK + tid)
                 : ((g_idx < 2u * HK) ? (KEY + (g_idx - HK) * DK + tid)
                                      : (2u * KEY + (g_idx - 2u * HK) * DV + tid));

    const ushort4 cw = ushort4(*(const device packed_ushort4*)(conv_w + c * 4u));
    const float w0 = tfc_bf16f(cw.x), w1 = tfc_bf16f(cw.y), w2 = tfc_bf16f(cw.z), w3 = tfc_bf16f(cw.w);
    float t0 = conv_st[c];
    float t1 = conv_st[C + c];
    float t2 = conv_st[2u * C + c];

    threadgroup float s_sq[4];
    const float inv_scale = rsqrt(float(p.Dk));
    const float qk_scale = (g_idx >= HK) ? inv_scale : (inv_scale * inv_scale);
    const uint hv = (g_idx >= 2u * HK) ? (g_idx - 2u * HK) : 0u;
    const float neg_ea = (g_idx >= 2u * HK && tid == 0u) ? (-exp(tfc_bf16f(A_log[hv]))) : 0.0f;
    const float dtb    = (g_idx >= 2u * HK && tid == 0u) ? tfc_bf16f(dt_bias[hv]) : 0.0f;

    for (uint s = 0u; s < p.S; ++s) {
        const uint row = b * p.S + s;
        const float x = qkv_in[(ulong)row * C + c];
        qkv_tape[(ulong)row * C + c] = x;

        const float sv = tfc_silu(fma(t0, w0, fma(t1, w1, fma(t2, w2, x * w3))));
        t0 = t1; t1 = t2; t2 = x;

        if (g_idx < 2u * HK) {
            const float sq = simd_sum(sv * sv);
            if (lane == 0u) s_sq[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps_qk) * qk_scale;
            const float out_v = sv * mul;
            if (g_idx < HK) q_out[(ulong)row * KEY + g_idx * DK + tid] = out_v;
            else            k_out[(ulong)row * KEY + (g_idx - HK) * DK + tid] = out_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            v_out[(ulong)row * (HV * DV) + hv * DV + tid] = sv;
            if (tid == 0u) {
                g_out[(ulong)row * HV + hv]    = exp(neg_ea * tfc_softplus(a_in[(ulong)row * HV + hv] + dtb));
                beta_out[(ulong)row * HV + hv] = tfc_sigmoid(b_in[(ulong)row * HV + hv]);
            }
        }
    }
}

template <uint NSG>
kernel void q4b_gdn_rec_verify_batch_impl(
    const device float*  q_in    [[buffer(0)]],
    const device float*  k_in    [[buffer(1)]],
    const device float*  v_in    [[buffer(2)]],
    const device float*  g_in    [[buffer(3)]],
    const device float*  beta_in [[buffer(4)]],
    const device float*  z_in    [[buffer(5)]],
    const device ushort* norm_w  [[buffer(6)]],
    constant Q4bSlotPtrs& slots  [[buffer(7)]],
    device half*         out     [[buffer(8)]],
    constant Q4bGdnParams& p     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, NV = 4u, PASSES = 32u / NSG;
    const uint HK = kQ4bGdnHk, HV = kQ4bGdnHv, GQ = HV / HK;
    const uint hv = tgid.x, b = tgid.y;
    if (b >= p.B || hv >= HV || p.S == 0u || p.S > 8u) return;

    const uint hk = hv / GQ;
    const uint base_k = lane * 4u;
    const device float* ssm = (const device float*)(slots.slot[b] + p.ssm_off_bytes);

    threadgroup float s_y[8][DV];

    Q4B_UNROLL for (uint pass = 0u; pass < PASSES; ++pass) {
        const uint dv0 = (pass * NSG + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(ssm + st_base));
        float4 s1 = *((const device float4*)(ssm + st_base + DK));
        float4 s2 = *((const device float4*)(ssm + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(ssm + st_base + 3u * DK));

        for (uint s = 0u; s < p.S; ++s) {
            const uint row = b * p.S + s;
            const float4 kv = *((const device float4*)(k_in + ((ulong)row * HK + hk) * DK + base_k));
            const float4 qv = *((const device float4*)(q_in + ((ulong)row * HK + hk) * DK + base_k));
            const float gv_dec = g_in[(ulong)row * HV + hv];
            const float bv_dec = beta_in[(ulong)row * HV + hv];
            const float4 vv = *((const device float4*)(v_in + ((ulong)row * HV + hv) * DV + dv0));

            s0 *= gv_dec; s1 *= gv_dec; s2 *= gv_dec; s3 *= gv_dec;
            const float d0 = simd_sum(dot(s0, kv));
            const float d1 = simd_sum(dot(s1, kv));
            const float d2 = simd_sum(dot(s2, kv));
            const float d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * bv_dec;
            const float del1 = (vv.y - d1) * bv_dec;
            const float del2 = (vv.z - d2) * bv_dec;
            const float del3 = (vv.w - d3) * bv_dec;
            s0 = fma(kv, float4(del0), s0);
            s1 = fma(kv, float4(del1), s1);
            s2 = fma(kv, float4(del2), s2);
            s3 = fma(kv, float4(del3), s3);

            const float o0 = simd_sum(dot(s0, qv));
            const float o1 = simd_sum(dot(s1, qv));
            const float o2 = simd_sum(dot(s2, qv));
            const float o3 = simd_sum(dot(s3, qv));
            if (lane == 0u) {
                s_y[s][dv0]      = o0;
                s_y[s][dv0 + 1u] = o1;
                s_y[s][dv0 + 2u] = o2;
                s_y[s][dv0 + 3u] = o3;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.S) {
        const uint row = b * p.S + sg;
        const ulong off = ((ulong)row * HV + hv) * DV;
        float yv[NV];
        float sq = 0.0f;
        Q4B_UNROLL for (uint j = 0u; j < NV; ++j) {
            yv[j] = s_y[sg][j * 32u + lane];
            sq = fma(yv[j], yv[j], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps_norm);
        Q4B_UNROLL for (uint j = 0u; j < NV; ++j) {
            const uint idx = j * 32u + lane;
            const float gate_v = kQ4bGateSigmoid ? tfc_sigmoid(z_in[off + idx]) : tfc_silu(z_in[off + idx]);
            out[off + idx] = tfc_clamp_h(yv[j] * inv_rms * tfc_bf16f(norm_w[idx]) * gate_v);
        }
    }
}

template [[host_name("q4b_gdn_rec_verify_batch_1024")]]
kernel void q4b_gdn_rec_verify_batch_impl<32u>(const device float*, const device float*, const device float*, const device float*, const device float*, const device float*, const device ushort*, constant Q4bSlotPtrs&, device half*, constant Q4bGdnParams&, uint2, uint, uint);

template [[host_name("q4b_gdn_rec_verify_batch_512")]]
kernel void q4b_gdn_rec_verify_batch_impl<16u>(const device float*, const device float*, const device float*, const device float*, const device float*, const device float*, const device ushort*, constant Q4bSlotPtrs&, device half*, constant Q4bGdnParams&, uint2, uint, uint);

kernel void q4b_gdn_conv_commit_batch(
    const device float*         qkv_tape [[buffer(0)]],
    constant Q4bSlotPtrs&       slots    [[buffer(1)]],
    constant Q4bGdnCommitParams& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    constexpr uint DK = 128u, DV = 128u;
    const uint C = 2u * kQ4bGdnHk * DK + kQ4bGdnHv * DV;
    const uint c = gid.x, b = gid.y;
    if (c >= C || b >= p.B) return;
    const uint k = p.keep[b];
    if (k == 0u) return;

    device float* conv_st = (device float*)(slots.slot[b] + p.conv_off_bytes);
    const ulong base_row = (ulong)b * p.S;
    if (k == 1u) {
        const float t1 = conv_st[C + c];
        const float t2 = conv_st[2u * C + c];
        conv_st[c]          = t1;
        conv_st[C + c]      = t2;
        conv_st[2u * C + c] = qkv_tape[base_row * C + c];
    } else if (k == 2u) {
        const float t2 = conv_st[2u * C + c];
        conv_st[c]          = t2;
        conv_st[C + c]      = qkv_tape[base_row * C + c];
        conv_st[2u * C + c] = qkv_tape[(base_row + 1ul) * C + c];
    } else {
        conv_st[c]          = qkv_tape[(base_row + k - 3ul) * C + c];
        conv_st[C + c]      = qkv_tape[(base_row + k - 2ul) * C + c];
        conv_st[2u * C + c] = qkv_tape[(base_row + k - 1ul) * C + c];
    }
}

template <uint NSG>
kernel void q4b_gdn_commit_batch_impl(
    const device float*         k_tape    [[buffer(0)]],
    const device float*         v_tape    [[buffer(1)]],
    const device float*         g_tape    [[buffer(2)]],
    const device float*         beta_tape [[buffer(3)]],
    constant Q4bSlotPtrs&       slots     [[buffer(4)]],
    constant Q4bGdnCommitParams& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, PASSES = 32u / NSG;
    const uint HK = kQ4bGdnHk, HV = kQ4bGdnHv, GQ = HV / HK;
    const uint hv = tgid.x, b = tgid.y;
    if (b >= p.B || hv >= HV) return;
    const uint keep = p.keep[b];
    if (keep == 0u) return;

    const uint hk = hv / GQ;
    const uint base_k = lane * 4u;
    device float* ssm = (device float*)(slots.slot[b] + p.ssm_off_bytes);

    Q4B_UNROLL for (uint pass = 0u; pass < PASSES; ++pass) {
        const uint dv0 = (pass * NSG + sg) * 4u;
        const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
        float4 s0 = *((const device float4*)(ssm + st_base));
        float4 s1 = *((const device float4*)(ssm + st_base + DK));
        float4 s2 = *((const device float4*)(ssm + st_base + 2u * DK));
        float4 s3 = *((const device float4*)(ssm + st_base + 3u * DK));

        for (uint s = 0u; s < keep; ++s) {
            const uint row = b * p.S + s;
            const float4 kv = *((const device float4*)(k_tape + ((ulong)row * HK + hk) * DK + base_k));
            const float gv_dec = g_tape[(ulong)row * HV + hv];
            const float bv_dec = beta_tape[(ulong)row * HV + hv];
            const float4 vv = *((const device float4*)(v_tape + ((ulong)row * HV + hv) * DV + dv0));

            s0 *= gv_dec; s1 *= gv_dec; s2 *= gv_dec; s3 *= gv_dec;
            const float d0 = simd_sum(dot(s0, kv));
            const float d1 = simd_sum(dot(s1, kv));
            const float d2 = simd_sum(dot(s2, kv));
            const float d3 = simd_sum(dot(s3, kv));
            const float del0 = (vv.x - d0) * bv_dec;
            const float del1 = (vv.y - d1) * bv_dec;
            const float del2 = (vv.z - d2) * bv_dec;
            const float del3 = (vv.w - d3) * bv_dec;
            s0 = fma(kv, float4(del0), s0);
            s1 = fma(kv, float4(del1), s1);
            s2 = fma(kv, float4(del2), s2);
            s3 = fma(kv, float4(del3), s3);
        }

        *((device float4*)(ssm + st_base))           = s0;
        *((device float4*)(ssm + st_base + DK))      = s1;
        *((device float4*)(ssm + st_base + 2u * DK)) = s2;
        *((device float4*)(ssm + st_base + 3u * DK)) = s3;
    }
}

template [[host_name("q4b_gdn_commit_batch_1024")]]
kernel void q4b_gdn_commit_batch_impl<32u>(const device float*, const device float*, const device float*, const device float*, constant Q4bSlotPtrs&, constant Q4bGdnCommitParams&, uint2, uint, uint);

template [[host_name("q4b_gdn_commit_batch_512")]]
kernel void q4b_gdn_commit_batch_impl<16u>(const device float*, const device float*, const device float*, const device float*, constant Q4bSlotPtrs&, constant Q4bGdnCommitParams&, uint2, uint, uint);

// ============================================================================
// 2. Batched Ring-Indexed Dilated Causal PLE Conv (in-place per slot)
// ============================================================================

kernel void q4b_ple_conv_batch(
    device float*         H     [[buffer(0)]],
    const device float*   NC    [[buffer(1)]],
    const device float*   V     [[buffer(2)]],
    const device float*   SIG   [[buffer(3)]],
    const device float*   CW    [[buffer(4)]],
    constant Q4bSlotPtrs& slots [[buffer(5)]],
    constant Q4bPleParams& p    [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D    = kQ4bDimD;
    const uint HC   = kQ4bHc;
    const uint C    = HC * D;
    const uint TAPS = kQ4bConvWidth;
    const uint DIL  = max(p.dil, 1u);
    const uint NS   = (TAPS - 1u) * DIL;
    const uint c = gid.x, b = gid.y;
    if (c >= C || b >= p.B) return;

    device float* ST = (device float*)(slots.slot[b] + p.ple_off_bytes);
    const uint hd = p.head[b];
    const bool vld = (p.valid[b] != 0u);
    const float nc_val = NC[(ulong)b * C + c];

    float acc = 0.0f;
    for (uint j = 0u; j < TAPS; ++j) {
        const uint f = j * DIL;
        float x = nc_val;
        if (f < NS) {
            if (vld) {
                uint idx = hd + f;
                if (idx >= NS) idx -= NS;
                x = ST[(ulong)idx * C + c];
            } else {
                x = 0.0f;
            }
        }
        acc = fma(CW[c * TAPS + j], x, acc);
    }

    const uint s = c / D, d = c - s * D;
    const float gated = SIG[b * HC + s] * V[(ulong)b * D + d];
    const ulong ho = (ulong)b * C + c;
    H[ho] = H[ho] + (gated + tfc_silu(acc));

    // Advance ring state in-place: thread c owns channel c exclusively.
    if (NS > 0u) {
        if (!vld) {
            for (uint r = 0u; r < NS; ++r) {
                if (r != hd) ST[(ulong)r * C + c] = 0.0f;
            }
        }
        ST[(ulong)hd * C + c] = nc_val;
    }
}

kernel void q4b_ple_verify_batch(
    device float*         H       [[buffer(0)]],
    const device float*   NC      [[buffer(1)]],
    const device float*   V       [[buffer(2)]],
    const device float*   SIG     [[buffer(3)]],
    const device float*   CW      [[buffer(4)]],
    device float*         nc_tape [[buffer(5)]],
    constant Q4bSlotPtrs& slots   [[buffer(6)]],
    constant Q4bPleParams& p      [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D    = kQ4bDimD;
    const uint HC   = kQ4bHc;
    const uint C    = HC * D;
    const uint TAPS = kQ4bConvWidth;
    const uint DIL  = max(p.dil, 1u);
    const uint NS   = (TAPS - 1u) * DIL;
    const uint c = gid.x, b = gid.y;
    if (c >= C || b >= p.B) return;

    const device float* ST = (const device float*)(slots.slot[b] + p.ple_off_bytes);
    const uint hd = p.head[b];
    const bool vld = (p.valid[b] != 0u);
    const uint s_ch = c / D, d_ch = c - s_ch * D;

    for (uint s = 0u; s < p.S; ++s) {
        const uint row = b * p.S + s;
        const float nc_val = NC[(ulong)row * C + c];
        nc_tape[(ulong)row * C + c] = nc_val;

        float acc = 0.0f;
        for (uint j = 0u; j < TAPS; ++j) {
            const uint f = j * DIL;
            const uint fs = f + s;
            float x = 0.0f;
            if (fs < NS) {
                if (vld) {
                    const uint idx = (hd + fs) % NS;
                    x = ST[(ulong)idx * C + c];
                }
            } else {
                const uint prev_s = fs - NS;
                x = NC[(ulong)(b * p.S + prev_s) * C + c];
            }
            acc = fma(CW[c * TAPS + j], x, acc);
        }

        const float gated = SIG[(ulong)row * HC + s_ch] * V[(ulong)row * D + d_ch];
        const ulong ho = (ulong)row * C + c;
        H[ho] = H[ho] + (gated + tfc_silu(acc));
    }
}

kernel void q4b_ple_commit_batch(
    const device float*   nc_tape [[buffer(0)]],
    constant Q4bSlotPtrs& slots   [[buffer(1)]],
    constant Q4bPleParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint C    = kQ4bHc * kQ4bDimD;
    const uint TAPS = kQ4bConvWidth;
    const uint DIL  = max(p.dil, 1u);
    const uint NS   = (TAPS - 1u) * DIL;
    const uint c = gid.x, b = gid.y;
    if (c >= C || b >= p.B || NS == 0u) return;
    const uint keep = p.keep[b];
    if (keep == 0u) return;

    device float* ST = (device float*)(slots.slot[b] + p.ple_off_bytes);
    const uint hd = p.head[b];
    if (p.valid[b] == 0u) {
        for (uint r = 0u; r < NS; ++r) ST[(ulong)r * C + c] = 0.0f;
    }
    for (uint s = 0u; s < keep; ++s) {
        const uint idx = (hd + s) % NS;
        ST[(ulong)idx * C + c] = nc_tape[(ulong)(b * p.S + s) * C + c];
    }
}

// ============================================================================
// 3. Batched Paged Attention + QSA Indexer Prep (KV16/8/4, f16/f32 bkeys)
// ============================================================================

template <typename BkT>
kernel void q4b_attn_prep_paged_batch_impl(
    const device float*          q_proj    [[buffer(0)]],
    const device float*          k_proj    [[buffer(1)]],
    const device float*          v_proj    [[buffer(2)]],
    const device ushort*         q_norm    [[buffer(3)]],
    const device ushort*         k_norm    [[buffer(4)]],
    device float*                q_out     [[buffer(5)]],
    device float*                gate_out  [[buffer(6)]],
    constant TfcQ4KvSlabTableRW& slabs     [[buffer(7)]],
    const device uint*           batch_pt  [[buffer(8)]],
    const device float*          qsa_proj  [[buffer(9)]],
    const device ushort*         qsa_q_ln  [[buffer(10)]],
    const device ushort*         qsa_k_ln  [[buffer(11)]],
    device BkT*                  qsa_q_out [[buffer(12)]],
    constant Q4bSlotPtrs&        slots     [[buffer(13)]],
    constant Q4bAttnPrepParams&  p         [[buffer(14)]],
    device float*                qsa_k_tape [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 256u, ID = 128u;
    const uint HQ = kQ4bHq, HKV = kQ4bHkv, IH = kQ4bQsaIh, CR = kQ4bQsaCr;
    const uint g = tgid.x, b = tgid.y;
    if (b >= p.B) return;

    const uint S_blk = max(p.S, 1u);
    const uint seq_idx = b / S_blk;
    const uint tok = p.seq_pos[b];
    const int tok_rope = p.seq_rope_pos[b];
    const device uint* phys_pt = batch_pt + (ulong)seq_idx * p.pt_stride;

    if (g < HQ) {
        const device float* src = q_proj + ((ulong)b * HQ + g) * (2u * D);
        device float* gdst = gate_out + ((ulong)b * HQ + g) * D;
        float v[8];
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = i * 32u + lane;
            const float x = src[idx];
            v[i] = x;
            sq = fma(x, x, sq);
            gdst[idx] = src[D + idx];
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint i = 0u; i < 8u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(q_norm[i * 32u + lane]);
        q4b_rope_regs(v, p.rotary_dim, p.rope_theta, tok_rope, lane);
        device float* qdst = q_out + ((ulong)b * HQ + g) * D;
        for (uint i = 0u; i < 8u; ++i) qdst[i * 32u + lane] = v[i];
        return;
    }

    if (g < HQ + HKV) {
        const uint h = g - HQ;
        const device float* ksrc = k_proj + ((ulong)b * HKV + h) * D;
        const device float* vsrc = v_proj + ((ulong)b * HKV + h) * D;
        float kv[8], vv[8];
        float sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = i * 32u + lane;
            kv[i] = ksrc[idx];
            vv[i] = vsrc[idx];
            sq = fma(kv[i], kv[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint i = 0u; i < 8u; ++i) kv[i] = kv[i] * inv_rms * tfc_bf16f(k_norm[i * 32u + lane]);
        q4b_rope_regs(kv, p.rotary_dim, p.rope_theta, tok_rope, lane);

        const uint kv_bits = kQ4bKvBits;
        const ulong row_bytes = (kv_bits == 16u) ? 512ul : ((kv_bits == 8u) ? 256ul : 128ul);
        const uint entry = phys_pt[tok >> MOMETAL_KV_PAGE_SHIFT];
        const uint sidx = kv_slab_idx(entry);
        const uint pg_s = kv_slot_idx(entry);
        const uint tok_pg = tok & MOMETAL_KV_PAGE_MASK;
        const ulong row = ((ulong)pg_s * HKV + h) * 32ul + tok_pg;
        device uchar* kdst = slabs.k_slab[sidx] + row * row_bytes;
        device uchar* vdst = slabs.v_slab[sidx] + row * row_bytes;

        if (kv_bits == 16u) {
            device half* kh = (device half*)kdst;
            device half* vh = (device half*)vdst;
            for (uint i = 0u; i < 8u; ++i) {
                const uint idx = i * 32u + lane;
                kh[idx] = tfc_clamp_h(kv[i]);
                vh[idx] = tfc_clamp_h(vv[i]);
            }
        } else if (kv_bits == 8u) {
            device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
            device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;
            for (uint grp = 0u; grp < 4u; ++grp) {
                q4b_quant_store_g64_q8(kv[2u * grp], kv[2u * grp + 1u], ksbd, kdst, grp, lane);
                q4b_quant_store_g64_q8(vv[2u * grp], vv[2u * grp + 1u], vsbd, vdst, grp, lane);
            }
        } else {
            device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
            device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;
            for (uint grp = 0u; grp < 4u; ++grp) {
                q4b_quant_store_g64_q4(kv[2u * grp], kv[2u * grp + 1u], ksbd, kdst, grp, lane);
                q4b_quant_store_g64_q4(vv[2u * grp], vv[2u * grp + 1u], vsbd, vdst, grp, lane);
            }
        }
        return;
    }

    if (IH == 0u || CR == 0u) return;
    const uint qh = g - (HQ + HKV);
    float v[4];
    float sq = 0.0f;
    if (qh < IH) {
        if (p.do_q == 0u) return;
        const device float* src = qsa_proj + (ulong)b * p.proj_stride + qh * ID;
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = src[i * 32u + lane];
            sq = fma(v[i], v[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
        for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(qsa_q_ln[i * 32u + lane]);
        q4b_qsa_rope(v, p.rotary_dim, p.rope_theta, tok_rope, int3(0), false, lane);
        device BkT* dst = qsa_q_out + ((ulong)b * IH + qh) * ID;
        for (uint i = 0u; i < 4u; ++i) q4b_store_bk_elem(dst, i * 32u + lane, v[i]);
        return;
    }

    // Raw indexer key -> per-slot CR-row tail buffer; seal completed block key on (tok % CR) == CR - 1.
    if (S_blk == 1u) {
        const device float* ksrc = qsa_proj + (ulong)b * p.proj_stride + p.k_off;
        device float* tail = (device float*)(slots.slot[seq_idx] + p.qsa_tail_off_bytes);
        const uint slot_r = tok % CR;
        float cur_k[4];
        for (uint i = 0u; i < 4u; ++i) {
            cur_k[i] = ksrc[i * 32u + lane];
            tail[slot_r * ID + i * 32u + lane] = cur_k[i];
        }
        if (slot_r != CR - 1u) return;

        for (uint i = 0u; i < 4u; ++i) {
            float acc = 0.0f;
            for (uint r = 0u; r < CR; ++r) {
                const float x = (r == CR - 1u) ? cur_k[i] : tail[r * ID + i * 32u + lane];
                acc = (r == 0u) ? x : (acc + x);
            }
            v[i] = acc / float(CR);
            sq = fma(v[i], v[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
        for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(qsa_k_ln[i * 32u + lane]);

        const bool use_p3d = (p.has_partial_pos3d[seq_idx] != 0u);
        const int3 k_pos3d = use_p3d ? int3(p.partial_pos3d[seq_idx][0], p.partial_pos3d[seq_idx][1], p.partial_pos3d[seq_idx][2]) : int3(0);
        q4b_qsa_rope(v, p.rotary_dim, p.rope_theta, tok_rope - int(CR - 1u), k_pos3d, use_p3d, lane);

        const uint bk_entry = phys_pt[tok >> MOMETAL_KV_PAGE_SHIFT];
        const uint bk_sidx = kv_slab_idx(bk_entry);
        const uint bk_pg = kv_slot_idx(bk_entry);
        const uint bk_in_pg = (tok & MOMETAL_KV_PAGE_MASK) >> 2u;
        device BkT* bdst = (device BkT*)(slabs.bk_slab[bk_sidx]) + ((ulong)bk_pg * 8ul + bk_in_pg) * ID;
        for (uint i = 0u; i < 4u; ++i) q4b_store_bk_elem(bdst, i * 32u + lane, v[i]);
    } else {
        // Non-mutating verify path: row 0 of each stream steps sequentially through s = 0..S_blk-1 in registers,
        // sealing speculative block keys to slabs.bk_slab and recording raw keys into qsa_k_tape for commit.
        if ((b % S_blk) != 0u) return;
        const device float* tail = (const device float*)(slots.slot[seq_idx] + p.qsa_tail_off_bytes);
        float reg_tail[4][4];
        for (uint r = 0u; r < min(CR, 4u); ++r) {
            for (uint i = 0u; i < 4u; ++i) reg_tail[r][i] = tail[r * ID + i * 32u + lane];
        }
        const uint first_tok = p.seq_pos[b];
        for (uint s = 0u; s < S_blk; ++s) {
            const uint row_s = b + s;
            const uint tok_s = p.seq_pos[row_s];
            const int rope_s = p.seq_rope_pos[row_s];
            const device float* ksrc = qsa_proj + (ulong)row_s * p.proj_stride + p.k_off;
            const uint slot_r = tok_s % CR;
            for (uint i = 0u; i < 4u; ++i) {
                const float kv = ksrc[i * 32u + lane];
                reg_tail[slot_r][i] = kv;
                qsa_k_tape[(ulong)row_s * ID + i * 32u + lane] = kv;
            }
            if (slot_r != CR - 1u) continue;
            float sq_s = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                float acc = 0.0f;
                for (uint r = 0u; r < CR; ++r) acc = (r == 0u) ? reg_tail[r][i] : (acc + reg_tail[r][i]);
                v[i] = acc / float(CR);
                sq_s = fma(v[i], v[i], sq_s);
            }
            const float inv_rms = rsqrt(simd_sum(sq_s) / float(ID) + p.eps);
            for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(qsa_k_ln[i * 32u + lane]);
            const bool use_p3d = (p.has_partial_pos3d[seq_idx] != 0u) && (tok_s - (CR - 1u) < first_tok);
            const int3 k_pos3d = use_p3d ? int3(p.partial_pos3d[seq_idx][0], p.partial_pos3d[seq_idx][1], p.partial_pos3d[seq_idx][2]) : int3(0);
            q4b_qsa_rope(v, p.rotary_dim, p.rope_theta, rope_s - int(CR - 1u), k_pos3d, use_p3d, lane);

            const uint bk_entry = phys_pt[tok_s >> MOMETAL_KV_PAGE_SHIFT];
            const uint bk_sidx = kv_slab_idx(bk_entry);
            const uint bk_pg = kv_slot_idx(bk_entry);
            const uint bk_in_pg = (tok_s & MOMETAL_KV_PAGE_MASK) >> 2u;
            device BkT* bdst = (device BkT*)(slabs.bk_slab[bk_sidx]) + ((ulong)bk_pg * 8ul + bk_in_pg) * ID;
            for (uint i = 0u; i < 4u; ++i) q4b_store_bk_elem(bdst, i * 32u + lane, v[i]);
        }
    }
}

template [[host_name("q4b_attn_prep_paged_batch_f16")]]
kernel void q4b_attn_prep_paged_batch_impl<half>(const device float*, const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*, constant TfcQ4KvSlabTableRW&, const device uint*, const device float*, const device ushort*, const device ushort*, device half*, constant Q4bSlotPtrs&, constant Q4bAttnPrepParams&, device float*, uint2, uint);

template [[host_name("q4b_attn_prep_paged_batch_f32")]]
kernel void q4b_attn_prep_paged_batch_impl<float>(const device float*, const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*, constant TfcQ4KvSlabTableRW&, const device uint*, const device float*, const device ushort*, const device ushort*, device float*, constant Q4bSlotPtrs&, constant Q4bAttnPrepParams&, device float*, uint2, uint);

kernel void q4b_qsa_tail_commit_batch(
    const device float*              qsa_k_tape [[buffer(0)]],
    constant Q4bSlotPtrs&            slots      [[buffer(1)]],
    constant Q4bQsaTailCommitParams& p          [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint ID = 128u;
    const uint CR = kQ4bQsaCr;
    const uint b = tgid.y;
    if (b >= p.B || CR == 0u) return;
    const uint keep = p.keep[b];
    if (keep == 0u) return;
    const uint old_p = p.old_pos[b];
    device float* tail = (device float*)(slots.slot[b] + p.qsa_tail_off_bytes);
    for (uint s = 0u; s < keep; ++s) {
        const uint slot_r = (old_p + s) % CR;
        const ulong src_row = (ulong)(b * p.S + s) * ID;
        for (uint i = 0u; i < 4u; ++i) {
            tail[slot_r * ID + i * 32u + lane] = qsa_k_tape[src_row + i * 32u + lane];
        }
    }
}

// ============================================================================
// 4. Ragged Dense GQA FlashDecoding (32-Slab Paged KV16/8/4, all seqs < 2051)
// ============================================================================

inline void q4b_load_kv_tile_paged(
    constant TfcQ4KvSlabTableRO& slabs, const device uint* phys_pt,
    threadgroup half (&sK)[8][256], threadgroup half (&sV)[8][256],
    uint t0, uint n_valid, uint kv_h, uint HKV, uint GQA, uint kv_bits, uint tid)
{
    const uint entry = phys_pt[t0 >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx = kv_slab_idx(entry);
    const uint pg_s = kv_slot_idx(entry);
    const uint toff = t0 & MOMETAL_KV_PAGE_MASK;
    const ulong row_base = ((ulong)pg_s * HKV + kv_h) * 32ul + toff;
    const device uchar* kslab = slabs.k_slab[sidx];
    const device uchar* vslab = slabs.v_slab[sidx];

    if (kv_bits == 16u) {
        for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5u, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                *(threadgroup uint4*)(&sK[b][l * 8u]) = *(const device uint4*)(kslab + row * 512ul + l * 16u);
                *(threadgroup uint4*)(&sV[b][l * 8u]) = *(const device uint4*)(vslab + row * 512ul + l * 16u);
            }
        }
    } else if (kv_bits == 8u) {
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5u, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3u;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 256ul + l * 8u);
                const uint2 qv = *(const device uint2*)(vslab + row * 256ul + l * 8u);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4(as_type<uchar4>(qk.x)), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qk.y)), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4(as_type<uchar4>(qv.x)), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4(as_type<uchar4>(qv.y)), hsv, hbv);
            }
        }
    } else {
        const device half2* ksslab = slabs.ks_slab[sidx];
        const device half2* vsslab = slabs.vs_slab[sidx];
        for (uint idx = tid; idx < 8u * 32u; idx += GQA * 32u) {
            const uint b = idx >> 5u, l = idx & 31u;
            if (b < n_valid) {
                const ulong row = row_base + b;
                const uint grp = l >> 3u, shift = l & 4u, boff = grp * 32u + (l & 3u) * 8u;
                const half2 sbk = ksslab[row * 4ul + grp], sbv = vsslab[row * 4ul + grp];
                const half4 hsk = half4(sbk.x), hbk = half4(sbk.y), hsv = half4(sbv.x), hbv = half4(sbv.y);
                const uint2 qk = *(const device uint2*)(kslab + row * 128ul + boff);
                const uint2 qv = *(const device uint2*)(vslab + row * 128ul + boff);
                const uchar4 m = uchar4(0x0Fu);
                *(threadgroup half4*)(&sK[b][l * 8u])      = fma(half4((as_type<uchar4>(qk.x) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sK[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qk.y) >> shift) & m), hsk, hbk);
                *(threadgroup half4*)(&sV[b][l * 8u])      = fma(half4((as_type<uchar4>(qv.x) >> shift) & m), hsv, hbv);
                *(threadgroup half4*)(&sV[b][l * 8u + 4u]) = fma(half4((as_type<uchar4>(qv.y) >> shift) & m), hsv, hbv);
            }
        }
    }
}

kernel void q4b_attn_dec_paged_batch(
    const device float*          Q            [[buffer(0)]],
    constant TfcQ4KvSlabTableRO& slabs        [[buffer(1)]],
    const device uint*           batch_pt     [[buffer(2)]],
    const device float*          Z_gate       [[buffer(3)]],
    device half*                 Out_or_PartO [[buffer(4)]],
    device float*                Part_LSE     [[buffer(5)]],
    constant Q4bAttnDecParams&   p            [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 256u, BK = 8u;
    const uint HQ = kQ4bHq, HKV = kQ4bHkv, GQA = HQ / HKV;
    const uint kv_h = tgid.x, sp = tgid.y, b = tgid.z;
    if (b >= p.B || kv_h >= HKV) return;

    threadgroup half sK[8][256];
    threadgroup half sV[8][256];

    const uint qh = kv_h * GQA + sg;
    const uint kv_end = p.seq_kv_len[b];
    const uint S = p.num_splits;
    const uint chunk = ((kv_end + S - 1u) / S + 7u) & ~7u;
    const uint t_start = min(kv_end, sp * chunk);
    const uint t_end = min(kv_end, t_start + chunk);
    const uint d0 = lane * 8u;
    const ulong q_off = ((ulong)b * HQ + qh) * D;
    const float4 q0 = *(const device float4*)(Q + q_off + d0) * p.scale_log2;
    const float4 q1 = *(const device float4*)(Q + q_off + d0 + 4u) * p.scale_log2;
    const uint seq_idx = b / max(p.S, 1u);
    const device uint* phys_pt = batch_pt + (ulong)seq_idx * p.pt_stride;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float row_max = -INFINITY, row_sum = 0.0f;

    for (uint t0 = t_start; t0 < t_end; t0 += BK) {
        const uint n_valid = min(BK, t_end - t0);
        q4b_load_kv_tile_paged(slabs, phys_pt, sK, sV, t0, n_valid, kv_h, HKV, GQA, kQ4bKvBits, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[BK];
        float tmax = -INFINITY;
        Q4B_UNROLL for (uint k = 0u; k < BK; ++k) {
            if (k < n_valid) {
                const half4 k0 = *(const threadgroup half4*)(&sK[k][d0]);
                const half4 k1 = *(const threadgroup half4*)(&sK[k][d0 + 4u]);
                const float s = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1)));
                sc[k] = s;
                tmax = max(tmax, s);
            } else {
                sc[k] = -INFINITY;
            }
        }
        if (tmax > -INFINITY) {
            if (tmax > row_max) {
                const float alpha = (row_max > -INFINITY) ? exp2(row_max - tmax) : 0.0f;
                o0 *= alpha; o1 *= alpha; row_sum *= alpha; row_max = tmax;
            }
            Q4B_UNROLL for (uint k = 0u; k < BK; ++k) {
                if (k < n_valid) {
                    const float pw = exp2(sc[k] - row_max);
                    row_sum += pw;
                    const half4 v0 = *(const threadgroup half4*)(&sV[k][d0]);
                    const half4 v1 = *(const threadgroup half4*)(&sV[k][d0 + 4u]);
                    o0 = fma(float4(pw), float4(v0), o0);
                    o1 = fma(float4(pw), float4(v1), o1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool valid = (row_sum > 0.0f && isfinite(row_max));
    const float inv_l = valid ? (1.0f / row_sum) : 0.0f;
    o0 *= inv_l; o1 *= inv_l;
    if (S == 1u) {
        const float4 z0 = *(const device float4*)(Z_gate + q_off + d0);
        const float4 z1 = *(const device float4*)(Z_gate + q_off + d0 + 4u);
        o0 *= float4(tfc_sigmoid(z0.x), tfc_sigmoid(z0.y), tfc_sigmoid(z0.z), tfc_sigmoid(z0.w));
        o1 *= float4(tfc_sigmoid(z1.x), tfc_sigmoid(z1.y), tfc_sigmoid(z1.z), tfc_sigmoid(z1.w));
        *(device half2*)(Out_or_PartO + q_off + d0)      = tfc_clamp_h2(o0.xy);
        *(device half2*)(Out_or_PartO + q_off + d0 + 2u) = tfc_clamp_h2(o0.zw);
        *(device half2*)(Out_or_PartO + q_off + d0 + 4u) = tfc_clamp_h2(o1.xy);
        *(device half2*)(Out_or_PartO + q_off + d0 + 6u) = tfc_clamp_h2(o1.zw);
    } else {
        const ulong slot = ((ulong)b * HQ + qh) * S + sp;
        if (lane == 0u) Part_LSE[slot] = valid ? (row_max + log2(row_sum)) : -INFINITY;
        const ulong po = slot * D + d0;
        *(device half2*)(Out_or_PartO + po)      = tfc_clamp_h2(o0.xy);
        *(device half2*)(Out_or_PartO + po + 2u) = tfc_clamp_h2(o0.zw);
        *(device half2*)(Out_or_PartO + po + 4u) = tfc_clamp_h2(o1.xy);
        *(device half2*)(Out_or_PartO + po + 6u) = tfc_clamp_h2(o1.zw);
    }
}

// ============================================================================
// 5. Ragged Paged QSA Indexer Scoring, Radix Top-K, & Sparse Attention
// ============================================================================

template <typename ElemT, typename MatT>
kernel void q4b_qsa_score_paged_batch_impl(
    const device ElemT*              q        [[buffer(0)]],
    const device TfcQ4KvSlabTableRO* slabs    [[buffer(1)]],
    device float*                    scores   [[buffer(2)]],
    const device uint*               batch_pt [[buffer(3)]],
    constant Q4bQsaParams&           p        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint ID = 128u;
    const uint IH = kQ4bQsaIh, CR = kQ4bQsaCr;
    threadgroup ElemT sQ[8u * ID];
    threadgroup float sS[4u * 64u];
    const uint b = tgid.y;
    if (b >= p.B) return;

    const uint nc = (p.seq_pos[b] + 1u) / CR;
    if (nc <= p.topk) return; // short seq attends all blocks without scoring
    const uint j_base = tgid.x * 32u;
    if (j_base >= nc) return;

    // Load sequence b's IH query heads into padded [8, 128] threadgroup scratch for 8x8 MMA.
    const device ElemT* qb = q + (ulong)b * IH * ID;
    for (uint i = tid; i < 8u * ID; i += 128u) {
        const uint r = i / ID;
        sQ[i] = (r < IH) ? qb[i] : ElemT(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint j0 = j_base + sg * 8u;
    if (j0 >= nc) return;

    const uint seq_idx = b / max(p.S, 1u);
    const device uint* phys_pt = batch_pt + (ulong)seq_idx * p.pt_stride;
    const uint entry = phys_pt[j0 >> 3u];
    const uint sidx = kv_slab_idx(entry), pg_s = kv_slot_idx(entry);
    const device ElemT* kb = (const device ElemT*)(slabs->bk_slab[sidx]) + (ulong)pg_s * 8ul * ID;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint d = 0u; d < ID; d += 8u) {
        MatT qf, kf;
        simdgroup_load(qf, sQ + d, ID);
        simdgroup_load(kf, kb + d, ID, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, qf, kf, acc);
    }

    threadgroup float* my_sS = sS + sg * 64u;
    simdgroup_store(acc, my_sS, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 8u) {
        const uint j = j0 + lane;
        if (j < nc) {
            float sum = 0.0f;
            for (uint hh = 0u; hh < IH; ++hh) sum += max(my_sS[hh * 8u + lane], 0.0f);
            scores[(ulong)b * p.score_stride + j] = sum / p.score_div;
        }
    }
}

template [[host_name("q4b_qsa_score_paged_batch_f16")]]
kernel void q4b_qsa_score_paged_batch_impl<half, simdgroup_half8x8>(const device half*, const device TfcQ4KvSlabTableRO*, device float*, const device uint*, constant Q4bQsaParams&, uint2, uint, uint, uint);

template [[host_name("q4b_qsa_score_paged_batch_f32")]]
kernel void q4b_qsa_score_paged_batch_impl<float, simdgroup_float8x8>(const device float*, const device TfcQ4KvSlabTableRO*, device float*, const device uint*, constant Q4bQsaParams&, uint2, uint, uint, uint);

template <uint NT>
kernel void q4b_qsa_topk_whole_batch_impl(
    const device float*    scores [[buffer(0)]],
    device uint*           sel    [[buffer(1)]],
    device uint*           cnt    [[buffer(2)]],
    constant Q4bQsaParams& p      [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint CR = kQ4bQsaCr;
    constexpr uint NSG = NT / 32u;
    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[NSG], sD[2];
    const uint b = tg;
    if (b >= p.B) return;

    const uint tok = p.seq_pos[b];
    const uint nc = (tok + 1u) / CR;
    const uint own = ((tok + 1u) % CR) != 0u ? 1u : 0u;
    device uint* out = sel + (ulong)b * p.sel_stride;
    const uint K = p.topk;
    if (nc <= K) {
        for (uint j = tid; j < nc; j += NT) out[j] = j;
        if (tid == 0u) {
            if (own != 0u) out[nc] = nc;
            cnt[b] = nc + own;
        }
        return;
    }

    const device float* sc = scores + (ulong)b * p.score_stride;
    const uint2 thr = q4b_radix_threshold<NT>(sc, nc, K, hist, sW, sD, tid, lane, sg);
    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (nc + NT - 1u) / NT;
    const uint j0 = min(nc, tid * chunk), j1 = min(nc, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = q4b_radix_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = q4b_excl_scan<NSG>(gt, sW, lane, sg);
    uint eq_b = q4b_excl_scan<NSG>(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = q4b_radix_key(sc[j]);
        if (key > T) {
            const uint o = gt_b + min(eq_b, need_eq);
            out[o] = j;
            ++gt_b;
        } else if (key == T) {
            if (eq_b < need_eq) {
                const uint o = gt_b + eq_b;
                out[o] = j;
            }
            ++eq_b;
        }
    }
    if (tid == 0u) {
        if (own != 0u) out[K] = nc;
        cnt[b] = K + own;
    }
}

template <uint NT>
kernel void q4b_qsa_topk_part_batch_impl(
    const device float*    scores [[buffer(0)]],
    device float*          cand_s [[buffer(1)]],
    device uint*           cand_i [[buffer(2)]],
    constant Q4bQsaParams& p      [[buffer(3)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint CR = kQ4bQsaCr;
    constexpr uint NSG = NT / 32u;
    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[NSG], sD[2];
    const uint part = tgp.x, b = tgp.y;
    if (b >= p.B) return;

    const uint nc = (p.seq_pos[b] + 1u) / CR;
    const uint K = p.topk;
    if (nc <= K) return;
    const uint lo = part * p.slice;
    if (lo >= nc) return;
    const uint n = min(nc - lo, p.slice);
    const device float* sc = scores + (ulong)b * p.score_stride + lo;
    device float* os = cand_s + (ulong)b * p.cand_stride + part * K;
    device uint*  oi = cand_i + (ulong)b * p.cand_stride + part * K;
    if (n <= K) {
        for (uint j = tid; j < n; j += NT) {
            os[j] = sc[j];
            oi[j] = lo + j;
        }
        return;
    }
    const uint2 thr = q4b_radix_threshold<NT>(sc, n, K, hist, sW, sD, tid, lane, sg);
    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (n + NT - 1u) / NT;
    const uint j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = q4b_radix_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = q4b_excl_scan<NSG>(gt, sW, lane, sg);
    uint eq_b = q4b_excl_scan<NSG>(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = q4b_radix_key(sc[j]);
        if (key > T) {
            const uint o = gt_b + min(eq_b, need_eq);
            os[o] = sc[j]; oi[o] = lo + j;
            ++gt_b;
        } else if (key == T) {
            if (eq_b < need_eq) {
                const uint o = gt_b + eq_b;
                os[o] = sc[j]; oi[o] = lo + j;
            }
            ++eq_b;
        }
    }
}

template <uint NT>
kernel void q4b_qsa_topk_merge_batch_impl(
    const device float*    cand_s [[buffer(0)]],
    const device uint*     cand_i [[buffer(1)]],
    device uint*           sel    [[buffer(2)]],
    device uint*           cnt    [[buffer(3)]],
    constant Q4bQsaParams& p      [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint CR = kQ4bQsaCr;
    constexpr uint NSG = NT / 32u;
    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[NSG], sD[2];
    const uint b = tg;
    if (b >= p.B) return;

    const uint tok = p.seq_pos[b];
    const uint nc = (tok + 1u) / CR;
    const uint own = ((tok + 1u) % CR) != 0u ? 1u : 0u;
    device uint* out = sel + (ulong)b * p.sel_stride;
    const uint K = p.topk;
    if (nc <= K) {
        for (uint j = tid; j < nc; j += NT) out[j] = j;
        if (tid == 0u) {
            if (own != 0u) out[nc] = nc;
            cnt[b] = nc + own;
        }
        return;
    }
    const uint last = (nc - 1u) / p.slice;
    const uint n = last * K + min(K, nc - last * p.slice);
    const device float* sc = cand_s + (ulong)b * p.cand_stride;
    const device uint*  ci = cand_i + (ulong)b * p.cand_stride;
    const uint2 thr = q4b_radix_threshold<NT>(sc, n, K, hist, sW, sD, tid, lane, sg);
    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (n + NT - 1u) / NT;
    const uint j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = q4b_radix_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = q4b_excl_scan<NSG>(gt, sW, lane, sg);
    uint eq_b = q4b_excl_scan<NSG>(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = q4b_radix_key(sc[j]);
        if (key > T) {
            const uint o = gt_b + min(eq_b, need_eq);
            out[o] = ci[j];
            ++gt_b;
        } else if (key == T) {
            if (eq_b < need_eq) {
                const uint o = gt_b + eq_b;
                out[o] = ci[j];
            }
            ++eq_b;
        }
    }
    if (tid == 0u) {
        if (own != 0u) out[K] = nc;
        cnt[b] = K + own;
    }
}

template [[host_name("q4b_qsa_topk_whole_batch")]]       kernel void q4b_qsa_topk_whole_batch_impl<1024u>(const device float*, device uint*, device uint*, constant Q4bQsaParams&, uint, uint, uint, uint);
template [[host_name("q4b_qsa_topk_whole_batch_tg512")]] kernel void q4b_qsa_topk_whole_batch_impl<512u> (const device float*, device uint*, device uint*, constant Q4bQsaParams&, uint, uint, uint, uint);
template [[host_name("q4b_qsa_topk_part_batch")]]        kernel void q4b_qsa_topk_part_batch_impl<1024u> (const device float*, device float*, device uint*, constant Q4bQsaParams&, uint2, uint, uint, uint);
template [[host_name("q4b_qsa_topk_part_batch_tg512")]]  kernel void q4b_qsa_topk_part_batch_impl<512u>  (const device float*, device float*, device uint*, constant Q4bQsaParams&, uint2, uint, uint, uint);
template [[host_name("q4b_qsa_topk_merge_batch")]]       kernel void q4b_qsa_topk_merge_batch_impl<1024u>(const device float*, const device uint*, device uint*, device uint*, constant Q4bQsaParams&, uint, uint, uint, uint);
template [[host_name("q4b_qsa_topk_merge_batch_tg512")]] kernel void q4b_qsa_topk_merge_batch_impl<512u> (const device float*, const device uint*, device uint*, device uint*, constant Q4bQsaParams&, uint, uint, uint, uint);

inline void q4b_qsa_unpack_kv_paged(
    bool is_k, const device TfcQ4KvSlabTableRO* slabs,
    bool ok, uint sidx, ulong kv_row, uint g, uint b, thread half2 (&dst)[8]
) {
    if (!ok) {
        Q4B_UNROLL for (uint d = 0u; d < 8u; ++d) dst[d] = half2(0.0h);
        return;
    }
    if (kQ4bKvBits == 16u) {
        const device uchar* slab = is_k ? slabs->k_slab[sidx] : slabs->v_slab[sidx];
        const device uint4* hp = (const device uint4*)(slab + kv_row * 512ul + g * 128u + b * 32u);
        const uint4 u0 = hp[0], u1 = hp[1];
        dst[0] = as_type<half2>(u0.x); dst[1] = as_type<half2>(u0.y);
        dst[2] = as_type<half2>(u0.z); dst[3] = as_type<half2>(u0.w);
        dst[4] = as_type<half2>(u1.x); dst[5] = as_type<half2>(u1.y);
        dst[6] = as_type<half2>(u1.z); dst[7] = as_type<half2>(u1.w);
    } else if (kQ4bKvBits == 8u) {
        const device uchar* slab = is_k ? slabs->k_slab[sidx] : slabs->v_slab[sidx];
        const device half2* ss   = is_k ? slabs->ks_slab[sidx] : slabs->vs_slab[sidx];
        const half2 sb = ss[kv_row * 4ul + g];
        const half2 hs = half2(sb.x), hb = half2(sb.y);
        const uint4 u = *(const device uint4*)(slab + kv_row * 256ul + g * 64u + b * 16u);
        const uchar4 c0 = as_type<uchar4>(u.x), c1 = as_type<uchar4>(u.y);
        const uchar4 c2 = as_type<uchar4>(u.z), c3 = as_type<uchar4>(u.w);
        dst[0] = fma(half2(c0.x, c0.y), hs, hb); dst[1] = fma(half2(c0.z, c0.w), hs, hb);
        dst[2] = fma(half2(c1.x, c1.y), hs, hb); dst[3] = fma(half2(c1.z, c1.w), hs, hb);
        dst[4] = fma(half2(c2.x, c2.y), hs, hb); dst[5] = fma(half2(c2.z, c2.w), hs, hb);
        dst[6] = fma(half2(c3.x, c3.y), hs, hb); dst[7] = fma(half2(c3.z, c3.w), hs, hb);
    } else {
        const device uchar* slab = is_k ? slabs->k_slab[sidx] : slabs->v_slab[sidx];
        const device half2* ss   = is_k ? slabs->ks_slab[sidx] : slabs->vs_slab[sidx];
        const half2 sb = ss[kv_row * 4ul + g];
        const half2 hs = half2(sb.x), hb = half2(sb.y);
        const uint4 u = *(const device uint4*)(slab + kv_row * 128ul + g * 32u + (b & 1u) * 16u);
        const bool hi = (b >= 2u);
        const uchar4 c0 = hi ? (as_type<uchar4>(u.x) >> uchar4(4u)) : (as_type<uchar4>(u.x) & uchar4(0x0Fu));
        const uchar4 c1 = hi ? (as_type<uchar4>(u.y) >> uchar4(4u)) : (as_type<uchar4>(u.y) & uchar4(0x0Fu));
        const uchar4 c2 = hi ? (as_type<uchar4>(u.z) >> uchar4(4u)) : (as_type<uchar4>(u.z) & uchar4(0x0Fu));
        const uchar4 c3 = hi ? (as_type<uchar4>(u.w) >> uchar4(4u)) : (as_type<uchar4>(u.w) & uchar4(0x0Fu));
        dst[0] = fma(half2(c0.x, c0.y), hs, hb); dst[1] = fma(half2(c0.z, c0.w), hs, hb);
        dst[2] = fma(half2(c1.x, c1.y), hs, hb); dst[3] = fma(half2(c1.z, c1.w), hs, hb);
        dst[4] = fma(half2(c2.x, c2.y), hs, hb); dst[5] = fma(half2(c2.z, c2.w), hs, hb);
        dst[6] = fma(half2(c3.x, c3.y), hs, hb); dst[7] = fma(half2(c3.z, c3.w), hs, hb);
    }
}

template <uint BK>
kernel void q4b_qsa_attn_batch_impl(
    const device float*              Q            [[buffer(0)]],
    const device TfcQ4KvSlabTableRO* slabs        [[buffer(1)]],
    const device uint*               batch_pt     [[buffer(2)]],
    const device uint*               sel          [[buffer(3)]],
    const device uint*               cnt          [[buffer(4)]],
    const device float*              Z_gate       [[buffer(5)]],
    device half*                     Out_or_PartO [[buffer(6)]],
    device float*                    Part_LSE     [[buffer(7)]],
    constant Q4bQsaParams&           p            [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 256u, NK8 = BK / 8u, RSTR = BK + 4u, PSTR = BK + 4u, KPL = BK / 16u;
    const uint HQ = kQ4bHq, HKV = kQ4bHkv, GQA = HQ / HKV, CR = kQ4bQsaCr, BPT = BK / CR;
    threadgroup float sRed[4u * 8u * RSTR];
    threadgroup half  sP[8u * PSTR];
    threadgroup float sAlpha[8u];
    threadgroup uchar sValid[BK];

    const uint qt = tgid.x, kv_h = tgid.y, split_idx = tgid.z;
    if (qt >= p.B || kv_h >= HKV) return;
    const uint q_pos = p.seq_pos[qt];
    const uint n_list = cnt[qt];
    const device uint* list = sel + (ulong)qt * p.sel_stride;
    const uint seq_idx = qt / max(p.S, 1u);
    const device uint* phys_pt = batch_pt + (ulong)seq_idx * p.pt_stride;
    const uint n_tiles = (n_list + BPT - 1u) / BPT;
    const uint per_split = (n_tiles + p.num_splits - 1u) / p.num_splits;
    const uint v_start = min(n_tiles, split_idx * per_split), v_end = min(n_tiles, v_start + per_split);
    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            if (tid < GQA) Part_LSE[((ulong)qt * HQ + kv_h * GQA + tid) * p.num_splits + split_idx] = -INFINITY;
        } else {
            for (uint r = 0u; r < GQA; ++r) {
                const ulong row_off = ((ulong)qt * HQ + kv_h * GQA + r) * D;
                *(device half2*)(Out_or_PartO + row_off + tid * 2u) = half2(0.0h);
            }
        }
        return;
    }

    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, g = sg;

    simdgroup_half8x8 Q_perm[8];
    const uint q_dim_base = g * 64u + 16u * (fm >> 1u) + (fm & 1u);
    {
        const bool ok0 = (fn < GQA), ok1 = (fn + 1u < GQA);
        const ulong off0 = ok0 ? (((ulong)qt * HQ + kv_h * GQA + fn) * D) : 0ul;
        const ulong off1 = ok1 ? (((ulong)qt * HQ + kv_h * GQA + fn + 1u) * D) : 0ul;
        Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
            const uint dim = q_dim_base + di * 2u;
            Q_perm[di].thread_elements()[0] = ok0 ? half(Q[off0 + dim] * p.scale_log2) : half(0.0h);
            Q_perm[di].thread_elements()[1] = ok1 ? half(Q[off1 + dim] * p.scale_log2) : half(0.0h);
        }
    }

    simdgroup_float8x8 O_f[8];
    Q4B_UNROLL for (uint d = 0u; d < 8u; ++d) O_f[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sm_half = lane >> 4u, sm_k = lane & 15u;
    const uint sm_r = sg * 2u + sm_half;
    const bool sm_qok = (sm_r < GQA);
    float m_ref = -INFINITY, row_sum = 0.0f;

    threadgroup float* my_sRed = sRed + g * (8u * RSTR);
    threadgroup float* sRed0 = sRed;
    threadgroup float* sRed1 = sRed + 1u * (8u * RSTR);
    threadgroup float* sRed2 = sRed + 2u * (8u * RSTR);
    threadgroup float* sRed3 = sRed + 3u * (8u * RSTR);

    for (uint vt = v_start; vt < v_end; ++vt) {
        bool  ok_k[NK8];
        uint  sidx_k[NK8];
        ulong kv_row_k[NK8];
        Q4B_UNROLL for (uint ki = 0u; ki < NK8; ++ki) {
            const uint kr = ki * 8u + fm;
            const uint li = vt * BPT + (kr / CR);
            bool ok = false;
            uint sidx = 0u;
            ulong kv_row = 0ul;
            if (li < n_list) {
                const uint t = list[li] * CR + (kr % CR);
                if (t <= q_pos) {
                    ok = true;
                    const uint entry = phys_pt[t >> MOMETAL_KV_PAGE_SHIFT];
                    sidx = kv_slab_idx(entry);
                    kv_row = ((ulong)kv_slot_idx(entry) * HKV + kv_h) * 32ul + (t & MOMETAL_KV_PAGE_MASK);
                }
            }
            ok_k[ki] = ok;
            sidx_k[ki] = sidx;
            kv_row_k[ki] = kv_row;
            if (sg == 0u && b == 0u) sValid[kr] = ok ? uchar(1u) : uchar(0u);
        }

        if (BK == 16u) {
            half2 kf0[8], kf1[8];
            q4b_qsa_unpack_kv_paged(true, slabs, ok_k[0], sidx_k[0], kv_row_k[0], g, b, kf0);
            q4b_qsa_unpack_kv_paged(true, slabs, ok_k[1], sidx_k[1], kv_row_k[1], g, b, kf1);
            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 K0, K1;
                K0.thread_elements()[0] = kf0[di].x; K0.thread_elements()[1] = kf0[di].y;
                K1.thread_elements()[0] = kf1[di].x; K1.thread_elements()[1] = kf1[di].y;
                simdgroup_multiply_accumulate(S0, K0, Q_perm[di], S0);
                simdgroup_multiply_accumulate(S1, K1, Q_perm[di], S1);
            }
            my_sRed[(fn + 0u) * RSTR + 0u + fm] = S0.thread_elements()[0];
            my_sRed[(fn + 1u) * RSTR + 0u + fm] = S0.thread_elements()[1];
            my_sRed[(fn + 0u) * RSTR + 8u + fm] = S1.thread_elements()[0];
            my_sRed[(fn + 1u) * RSTR + 8u + fm] = S1.thread_elements()[1];
        } else {
            Q4B_UNROLL for (uint ki = 0u; ki < NK8; ++ki) {
                half2 kf[8];
                q4b_qsa_unpack_kv_paged(true, slabs, ok_k[ki], sidx_k[ki], kv_row_k[ki], g, b, kf);
                simdgroup_float8x8 S_T = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                    simdgroup_half8x8 K_mat;
                    K_mat.thread_elements()[0] = kf[di].x;
                    K_mat.thread_elements()[1] = kf[di].y;
                    simdgroup_multiply_accumulate(S_T, K_mat, Q_perm[di], S_T);
                }
                my_sRed[(fn + 0u) * RSTR + ki * 8u + fm] = S_T.thread_elements()[0];
                my_sRed[(fn + 1u) * RSTR + ki * 8u + fm] = S_T.thread_elements()[1];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc_v[KPL];
        float rmax = -INFINITY;
        Q4B_UNROLL for (uint kp = 0u; kp < KPL; ++kp) {
            const uint kk = kp * 16u + sm_k;
            const uint idx = sm_r * RSTR + kk;
            const bool vis = sm_qok && (sValid[kk] != 0u);
            const float sc = vis ? ((sRed0[idx] + sRed1[idx]) + (sRed2[idx] + sRed3[idx])) : -INFINITY;
            sc_v[kp] = sc;
            rmax = max(rmax, sc);
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float al = 1.0f;
        if (rmax > -INFINITY) {
            const float mp = m_ref;
            if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
            else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
            float tl = 0.0f;
            Q4B_UNROLL for (uint kp = 0u; kp < KPL; ++kp) {
                const uint kk = kp * 16u + sm_k;
                const float pv = (sc_v[kp] > -INFINITY) ? exp2(sc_v[kp] - m_ref) : 0.0f;
                tl += pv;
                sP[sm_r * PSTR + kk] = half(pv);
            }
            tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
            tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
            row_sum = fma(row_sum, al, tl);
        } else {
            Q4B_UNROLL for (uint kp = 0u; kp < KPL; ++kp) sP[sm_r * PSTR + kp * 16u + sm_k] = half(0.0h);
        }
        if (sm_k == 0u) sAlpha[sm_r] = al;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const float al_r = sAlpha[fm];
            if (simd_any(al_r != 1.0f)) {
                Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                    O_f[di].thread_elements()[0] = (al_r == 0.0f) ? 0.0f : (O_f[di].thread_elements()[0] * al_r);
                    O_f[di].thread_elements()[1] = (al_r == 0.0f) ? 0.0f : (O_f[di].thread_elements()[1] * al_r);
                }
            }
        }

        if (BK == 16u) {
            half2 vf0[8], vf1[8];
            q4b_qsa_unpack_kv_paged(false, slabs, ok_k[0], sidx_k[0], kv_row_k[0], g, b, vf0);
            q4b_qsa_unpack_kv_paged(false, slabs, ok_k[1], sidx_k[1], kv_row_k[1], g, b, vf1);
            simdgroup_half8x8 P0, P1;
            simdgroup_load(P0, sP + 0u, PSTR);
            simdgroup_load(P1, sP + 8u, PSTR);
            Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 V0, V1;
                V0.thread_elements()[0] = vf0[di].x; V0.thread_elements()[1] = vf0[di].y;
                V1.thread_elements()[0] = vf1[di].x; V1.thread_elements()[1] = vf1[di].y;
                simdgroup_multiply_accumulate(O_f[di], P0, V0, O_f[di]);
                simdgroup_multiply_accumulate(O_f[di], P1, V1, O_f[di]);
            }
        } else {
            Q4B_UNROLL for (uint ki = 0u; ki < NK8; ++ki) {
                half2 vf[8];
                q4b_qsa_unpack_kv_paged(false, slabs, ok_k[ki], sidx_k[ki], kv_row_k[ki], g, b, vf);
                simdgroup_half8x8 P_mat;
                simdgroup_load(P_mat, sP + ki * 8u, PSTR);
                Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                    simdgroup_half8x8 V_mat;
                    V_mat.thread_elements()[0] = vf[di].x;
                    V_mat.thread_elements()[1] = vf[di].y;
                    simdgroup_multiply_accumulate(O_f[di], P_mat, V_mat, O_f[di]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_k == 0u) {
        const bool valid = (row_sum > 0.0f && m_ref > -INFINITY);
        sAlpha[sm_r] = valid ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && sm_qok)
            Part_LSE[((ulong)qt * HQ + kv_h * GQA + sm_r) * p.num_splits + split_idx] = valid ? (m_ref + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = fm;
    if (r < GQA) {
        const uint qh = kv_h * GQA + r;
        const float inv_l = sAlpha[r];
        if (p.num_splits == 1u) {
            const ulong row_off = ((ulong)qt * HQ + qh) * D;
            Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                const uint col = g * 64u + b * 16u + di * 2u;
                float v0 = O_f[di].thread_elements()[0] * inv_l;
                float v1 = O_f[di].thread_elements()[1] * inv_l;
                const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                v0 *= tfc_sigmoid(zv.x);
                v1 *= tfc_sigmoid(zv.y);
                *(device half2*)(Out_or_PartO + row_off + col) = tfc_clamp_h2(float2(v0, v1));
            }
        } else {
            device half* po_dst = Out_or_PartO + (((ulong)qt * HQ + qh) * p.num_splits + split_idx) * D;
            Q4B_UNROLL for (uint di = 0u; di < 8u; ++di) {
                const uint col = g * 64u + b * 16u + di * 2u;
                *(device half2*)(po_dst + col) = tfc_clamp_h2(float2(O_f[di].thread_elements()[0] * inv_l,
                                                                     O_f[di].thread_elements()[1] * inv_l));
            }
        }
    }
}

template [[host_name("q4b_qsa_attn_batch_bk16")]]
kernel void q4b_qsa_attn_batch_impl<16u>(const device float*, const device TfcQ4KvSlabTableRO*, const device uint*, const device uint*, const device uint*, const device float*, device half*, device float*, constant Q4bQsaParams&, uint3, uint, uint, uint);

template [[host_name("q4b_qsa_attn_batch_bk32")]]
kernel void q4b_qsa_attn_batch_impl<32u>(const device float*, const device TfcQ4KvSlabTableRO*, const device uint*, const device uint*, const device uint*, const device float*, device half*, device float*, constant Q4bQsaParams&, uint3, uint, uint, uint);
