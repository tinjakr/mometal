// Offline Metal 3.0 shader library for the declarative BlockGraphModel runtime.
// Supports Llama, Mistral, Qwen2, Qwen3, Gemma2/3, and Liquid LFM3:
// - Pre-norm & sandwich-norm RMSNorm (direct `w` and `(1 + w)` via FC_NORM_PLUS_ONE)
// - Fused bias + optional QK-norm + 4 RoPE modes (NEOX_FULL, NEOX_PARTIAL, ZERO_TAIL_PARTIAL, INTERLEAVED_NORM)
// - 32-slab paged KV16 / KV8 / KV4 writer, COW page copy, and paged <-> flat MICACHE3 transfer
// - Gated short depthwise causal conv1d (L=7 fast path + generic L<=16)
// - Per-head scalar sigmoid attention gate + small-N gate_proj GEMV
// - GeGLU (tanh approx) activation for Gemma2/3
// - Tile288 LM head GEMV + fused argmax (with optional logit softcapping and skip-store)

#include <metal_stdlib>
#include "mometal_fc.h"
#include "mometal_abi.h"
#include "mometal_math.h"
#include "core/mometal_load.h"
#include "core/kv_codec.h"

using namespace metal;

constant uint FC_BLOCK_KV_BITS  [[function_constant(FC_KV_BITS)]];
constant uint FC_BLOCK_DIM_N    [[function_constant(FC_DIM_N)]];
constant uint FC_BLOCK_DIM_K    [[function_constant(FC_DIM_K)]];
constant bool FC_BLOCK_PLUS1    [[function_constant(FC_NORM_PLUS_ONE)]];
constant uint FC_BLOCK_HEAD_DIM [[function_constant(FC_HEAD_DIM)]];

struct BlockNormParams {
    uint  M;
    uint  D;
    float eps;
    uint  flags;       // bit 0: copy src->h; bit 1: apply post_norm; bit 2: compute next pre_norm
    float embed_scale; // applied during embed_norm when != 1.0f
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct BlockConvParams {
    uint M;
    uint D;
    uint L;
    uint has_bias;
};

struct BlockGateProjParams {
    uint M;
    uint Hq;
    uint D;
    uint pad0;
};

struct BlockAttnPrepParams {
    uint  M;
    uint  H;
    uint  Dh;
    uint  rope_angles;
    uint  start_pos;
    uint  rope_kind; // 0=NEOX_FULL, 1=NEOX_PARTIAL, 2=ZERO_TAIL_PARTIAL, 3=INTERLEAVED_NORM
    uint  flags;     // bit 0: apply QK-norm; bit 1: add bias
    float eps;
    float neg_log2_theta;
    uint  pt_stride; // per-row page-table stride for batched kernels (0 for single-seq)
    uint  pad1;
    uint  pad2;
};

struct BlockBatchConvParams {
    uint B;
    uint D;
    uint L;
    uint has_bias;
    uint state_stride_f32;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct BlockBatchAttnParams {
    uint  B;
    uint  Hq;
    uint  Hkv;
    uint  Dh;
    uint  pt_stride;
    uint  window_size;
    uint  num_splits;
    float scale_log2;
};

struct BlockArgmaxBatchParams {
    uint B;
    uint n_parts;
    uint pad0;
    uint pad1;
};

struct BlockHeadGateParams {
    uint M;
    uint Hq;
    uint Dh;
    uint pad0;
};

struct BlockHeadParams {
    uint  M;
    uint  N;
    uint  K;
    uint  skip_store;
    float softcap; // > 0 enables tanh softcapping: softcap * tanh(v / softcap)
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct BlockElemParams {
    uint M;
    uint N;
    uint pad0;
    uint pad1;
};

struct BlockTile288 {
    uint2   w[32];
    ushort2 sb[8];
};

inline float block_norm_w(const device ushort* w, uint idx) {
    const float v = bf16_to_f32(w[idx]);
    return (is_function_constant_defined(FC_BLOCK_PLUS1) && FC_BLOCK_PLUS1) ? (1.0f + v) : v;
}

inline float4 block_norm_w4(const device ushort* w, uint idx) {
    const float4 v = bf16x4_load_f32(w, idx);
    return (is_function_constant_defined(FC_BLOCK_PLUS1) && FC_BLOCK_PLUS1) ? (float4(1.0f) + v) : v;
}

inline void block_unpack8_h4(uint u, thread half4& qlo, thread half4& qhi) {
    const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    qlo = half4(h0.x, h1.x, h2.x, h3.x);
    qhi = half4(h0.y, h1.y, h2.y, h3.y);
}

inline float block_dot16_q4_f16_regs(uint2 wq, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 ql0, qh0, ql1, qh1;
    block_unpack8_h4(wq.x, ql0, qh0);
    block_unpack8_h4(wq.y, ql1, qh1);
    float4 acc = fma(float4(ql0), float4(x0), float4(qh0) * float4(x1));
    acc        = fma(float4(ql1), float4(x2), fma(float4(qh1), float4(x3), acc));
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// ============================================================================
// 1. Copy (optional) + optional embed_scale + RMSNorm -> FP16
//    Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void block_embed_norm_f16(
    const device float*       src     [[buffer(0)]],
    device float*             dst_h   [[buffer(1)]],
    const device ushort*      norm_w  [[buffer(2)]],
    device half*              out_f16 [[buffer(3)]],
    constant BlockNormParams& p       [[buffer(4)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D = p.D;
    const ulong off = (ulong)row * D;
    const device float* sp = src + off;
    device float* hp = dst_h + off;
    device half* yp = out_f16 + off;
    const bool do_copy = (p.flags & 1u) != 0u;
    const float es = (p.embed_scale != 0.0f) ? p.embed_scale : 1.0f;

    threadgroup float smem[32];
    const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size + 31u) >> 5u;

    if ((D & 3u) == 0u && (D >> 2u) <= tg_size * 2u) {
        const uint n4 = D >> 2u;
        const device float4* sp4 = (const device float4*)sp;
        device float4* hp4 = (device float4*)hp;
        device half4* yp4 = (device half4*)yp;
        const uint tid1 = tid + tg_size;
        const bool ok0 = tid < n4;
        const bool ok1 = tid1 < n4;

        float4 v0 = ok0 ? (sp4[tid] * es) : float4(0.0f);
        float4 v1 = ok1 ? (sp4[tid1] * es) : float4(0.0f);
        if (do_copy) {
            if (ok0) hp4[tid] = v0;
            if (ok1) hp4[tid1] = v1;
        }
        float sq = dot(v0, v0) + dot(v1, v1);
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        if (ok0) yp4[tid]  = clamp_f16x4(v0 * (inv_rms * block_norm_w4(norm_w, tid * 4u)));
        if (ok1) yp4[tid1] = clamp_f16x4(v1 * (inv_rms * block_norm_w4(norm_w, tid1 * 4u)));
    } else {
        float sq = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float v = sp[i] * es;
            if (do_copy) hp[i] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        for (uint i = tid; i < D; i += tg_size) {
            const float v = do_copy ? hp[i] : (sp[i] * es);
            yp[i] = clamp_f16(v * inv_rms * block_norm_w(norm_w, i));
        }
    }
}

// ============================================================================
// 2. Fused Optional Post-Norm + Residual Add + Optional Next Pre-Norm -> FP16
//    y_n = use_post ? rmsnorm(y, w_post) : y
//    h   = h + y_n
//    if do_next: out_f16 = clamp_f16(rmsnorm(h, w_next))
//    Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void block_residual_norm_f16(
    const device float*       branch_y [[buffer(0)]],
    device float*             hid      [[buffer(1)]],
    const device ushort*      w_post   [[buffer(2)]],
    const device ushort*      w_next   [[buffer(3)]],
    device half*              out_f16  [[buffer(4)]],
    constant BlockNormParams& p        [[buffer(5)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D = p.D;
    const ulong off = (ulong)row * D;
    const device float* yp = branch_y + off;
    device float* hp = hid + off;
    device half* outp = out_f16 + off;
    const bool use_post = (p.flags & 2u) != 0u;
    const bool do_next  = (p.flags & 4u) != 0u;

    threadgroup float smem[32];
    const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size + 31u) >> 5u;

    if ((D & 3u) == 0u && (D >> 2u) <= tg_size * 2u) {
        const uint n4 = D >> 2u;
        const device float4* yp4 = (const device float4*)yp;
        device float4* hp4 = (device float4*)hp;
        device half4* out4 = (device half4*)outp;
        const uint tid1 = tid + tg_size;
        const bool ok0 = tid < n4;
        const bool ok1 = tid1 < n4;

        float4 y0 = ok0 ? yp4[tid] : float4(0.0f);
        float4 y1 = ok1 ? yp4[tid1] : float4(0.0f);

        if (use_post) {
            float sq_y = simd_sum(dot(y0, y0) + dot(y1, y1));
            if (lane == 0u) smem[sg] = sq_y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_y = smem[0];
            if (ok0) y0 *= inv_y * block_norm_w4(w_post, tid * 4u);
            if (ok1) y1 *= inv_y * block_norm_w4(w_post, tid1 * 4u);
        }

        float4 h0 = ok0 ? (hp4[tid] + y0) : float4(0.0f);
        float4 h1 = ok1 ? (hp4[tid1] + y1) : float4(0.0f);
        if (ok0) hp4[tid] = h0;
        if (ok1) hp4[tid1] = h1;

        if (do_next) {
            float sq_h = simd_sum(dot(h0, h0) + dot(h1, h1));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) smem[sg] = sq_h;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_h = smem[0];
            if (ok0) out4[tid]  = clamp_f16x4(h0 * (inv_h * block_norm_w4(w_next, tid * 4u)));
            if (ok1) out4[tid1] = clamp_f16x4(h1 * (inv_h * block_norm_w4(w_next, tid1 * 4u)));
        }
    } else {
        float inv_y = 1.0f;
        if (use_post) {
            float sq_y = 0.0f;
            for (uint i = tid; i < D; i += tg_size) {
                float v = yp[i];
                sq_y = fma(v, v, sq_y);
            }
            sq_y = simd_sum(sq_y);
            if (lane == 0u) smem[sg] = sq_y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_y = smem[0];
        }

        float sq_h = 0.0f;
        for (uint i = tid; i < D; i += tg_size) {
            float yn = use_post ? (yp[i] * inv_y * block_norm_w(w_post, i)) : yp[i];
            float hv = hp[i] + yn;
            hp[i] = hv;
            sq_h = fma(hv, hv, sq_h);
        }

        if (do_next) {
            sq_h = simd_sum(sq_h);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) smem[sg] = sq_h;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
                if (lane == 0u) smem[0] = rsqrt(tot / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_h = smem[0];
            for (uint i = tid; i < D; i += tg_size) {
                outp[i] = clamp_f16(hp[i] * inv_h * block_norm_w(w_next, i));
            }
        }
    }
}

// ============================================================================
// 3. Universal RoPE Helper (4 modes) + Fused Bias + Optional QK-Norm + Paged KV
// ============================================================================
inline void block_apply_rope(
    thread float (&v)[8],
    uint  Dh,
    uint  rope_angles,
    uint  rope_kind,
    float neg_log2_theta,
    uint  pos,
    uint  lane,
    threadgroup float* tg_v
) {
    const uint half_d = Dh >> 1u;
    const uint angles = (rope_angles == 0u || rope_angles > half_d) ? half_d : rope_angles;
    const uint n_vec  = min((Dh + 31u) >> 5u, 8u);

    if (rope_kind == 3u) {
        // INTERLEAVED_NORM: adjacent pairs (2*j, 2*j + 1), inv_freq[j] = theta^(-2*j / rot_dim)
        const float inv_rot_2 = 1.0f / float(angles); // 2 / (2*angles)
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            const uint j   = idx >> 1u;
            const float x  = v[i];
            const float partner = simd_shuffle_xor(x, 1);
            if (j < angles && idx < Dh) {
                const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_rot_2));
                float c;
                const float s = sincos(float(pos) * inv_freq, c);
                const float x0 = ((lane & 1u) == 0u) ? x : partner;
                const float x1 = ((lane & 1u) == 0u) ? partner : x;
                v[i] = ((lane & 1u) == 0u) ? fma(x0, c, -x1 * s) : fma(x1, c, x0 * s);
            }
        }
        return;
    }

    const bool full_stride = (rope_kind == 0u || rope_kind == 2u || angles == half_d);
    if (full_stride && (half_d & 31u) == 0u) {
        // NEOX_FULL or ZERO_TAIL_PARTIAL: pairs (j, j + Dh/2) with inv_freq[j] = theta^(-2*j / Dh)
        const uint half_vecs = half_d >> 5u;
        const float inv_dh_2 = 2.0f / float(Dh);
        for (uint b = 0u; b < half_vecs; ++b) {
            const uint j = b * 32u + lane;
            if (j < angles) {
                const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_dh_2));
                float c;
                const float s = sincos(float(pos) * inv_freq, c);
                const float x0 = v[b];
                const float x1 = v[b + half_vecs];
                v[b]             = fma(x0, c, -x1 * s);
                v[b + half_vecs] = fma(x1, c,  x0 * s);
            }
        }
        return;
    }

    // NEOX_PARTIAL (rope_kind == 1, angles < Dh/2) register fast path, or tg_v fallback for non-multiple-of-32 half_d/angles
    if (!full_stride && (angles & 31u) == 0u) {
        const uint rot_vecs = angles >> 5u;
        const float inv_rot_2 = 1.0f / float(angles);
        for (uint b = 0u; b < rot_vecs; ++b) {
            const uint j = b * 32u + lane;
            const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_rot_2));
            float c;
            const float s = sincos(float(pos) * inv_freq, c);
            const float x0 = v[b];
            const float x1 = v[b + rot_vecs];
            v[b]            = fma(x0, c, -x1 * s);
            v[b + rot_vecs] = fma(x1, c,  x0 * s);
        }
    } else {
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < Dh) tg_v[idx] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint  pair_stride = full_stride ? half_d : angles;
        const float inv_denom   = full_stride ? (2.0f / float(Dh)) : (1.0f / float(angles));
        for (uint j = lane; j < angles; j += 32u) {
            const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_denom));
            float c;
            const float s = sincos(float(pos) * inv_freq, c);
            const float x0 = tg_v[j];
            const float x1 = tg_v[j + pair_stride];
            tg_v[j]               = fma(x0, c, -x1 * s);
            tg_v[j + pair_stride] = fma(x1, c,  x0 * s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < Dh) v[i] = tg_v[idx];
        }
    }
}

inline void block_q_prep_impl(
    device float*                 q_buf,
    const device ushort*          q_norm,
    const device ushort*          q_bias,
    constant BlockAttnPrepParams& p,
    uint h, uint row_idx, uint rope_pos, uint lane,
    threadgroup float*            tg_v
) {
    device float* qptr = q_buf + ((ulong)row_idx * p.H + h) * p.Dh;
    const bool has_norm = (p.flags & 1u) != 0u;
    const bool has_bias = (p.flags & 2u) != 0u;
    const uint bias_off = h * p.Dh;
    const uint n_vec = min((p.Dh + 31u) >> 5u, 8u);
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        float x = (idx < p.Dh) ? qptr[idx] : 0.0f;
        if (has_bias && idx < p.Dh) x += bf16_to_f32(q_bias[bias_off + idx]);
        qv[i] = x;
        sq = fma(x, x, sq);
    }
    if (has_norm) {
        const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dh) + p.eps);
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < p.Dh) qv[i] = qv[i] * inv_rms * block_norm_w(q_norm, idx);
        }
    }
    block_apply_rope(qv, p.Dh, p.rope_angles, p.rope_kind, p.neg_log2_theta, rope_pos, lane, tg_v);
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        if (idx < p.Dh) qptr[idx] = qv[i];
    }
}

inline void block_quant_kv_group(
    float raw_a, float raw_b, float QMAX, uint kv_bits, uint g, uint lane,
    device uchar* dst_raw, device half2* sbd
) {
    const float a = clamp_f16_f32(raw_a);
    const float b = clamp_f16_f32(raw_b);
    const float mn = simd_min(min(a, b));
    const float mx = simd_max(max(a, b));
    const half mn_h = clamp_f16(mn);
    const float mn_q = float(mn_h);
    const float rng = max(0.0f, mx - mn_q);
    const half fs_h = clamp_f16((rng > 1e-12f) ? (rng / QMAX) : 0.0f);
    const float fs_q = float(fs_h);
    const float inv = (fs_q > 0.0f && is_finite_f32(fs_q)) ? (1.0f / fs_q) : 0.0f;
    if (lane == 0u) sbd[g] = half2(fs_h, mn_h);
    const uint q0 = uint(clamp(rint((a - mn_q) * inv), 0.0f, QMAX));
    const uint q1 = uint(clamp(rint((b - mn_q) * inv), 0.0f, QMAX));
    if (kv_bits == 8u) {
        dst_raw[(2u * g) * 32u + lane]      = uchar(q0);
        dst_raw[(2u * g + 1u) * 32u + lane] = uchar(q1);
    } else {
        dst_raw[g * 32u + lane] = uchar(q0 | (q1 << 4u));
    }
}

inline void block_kv_prep_paged_impl(
    const device float*           k_in,
    const device float*           v_in,
    const device ushort*          k_norm,
    const device ushort*          k_bias,
    const device ushort*          v_bias,
    constant KvSlabTableRW&       slabs,
    const device uint*            phys_page_table_row,
    constant BlockAttnPrepParams& p,
    uint h, uint row_idx, uint log_tok, uint lane,
    threadgroup float*            tg_v
) {
    const device float* ksrc = k_in + ((ulong)row_idx * p.H + h) * p.Dh;
    const device float* vsrc = v_in + ((ulong)row_idx * p.H + h) * p.Dh;
    const bool has_norm = (p.flags & 1u) != 0u;
    const bool has_bias = (p.flags & 2u) != 0u;
    const uint bias_off = h * p.Dh;

    const uint n_vec = min((p.Dh + 31u) >> 5u, 8u);
    float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        float x = (idx < p.Dh) ? ksrc[idx] : 0.0f;
        float y = (idx < p.Dh) ? vsrc[idx] : 0.0f;
        if (has_bias && idx < p.Dh) {
            x += bf16_to_f32(k_bias[bias_off + idx]);
            y += bf16_to_f32(v_bias[bias_off + idx]);
        }
        kv[i] = x;
        vv[i] = y;
        sq = fma(x, x, sq);
    }
    if (has_norm) {
        const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dh) + p.eps);
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < p.Dh) kv[i] = kv[i] * inv_rms * block_norm_w(k_norm, idx);
        }
    }

    block_apply_rope(kv, p.Dh, p.rope_angles, p.rope_kind, p.neg_log2_theta, log_tok, lane, tg_v);

    const uint entry  = phys_page_table_row[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx   = kv_slab_idx(entry);
    const uint pg_s   = kv_slot_idx(entry);
    const uint tok_pg = log_tok & MOMETAL_KV_PAGE_MASK;
    const ulong row   = ((ulong)pg_s * p.H + h) * 32ul + tok_pg;

    const uint kv_bits = is_function_constant_defined(FC_BLOCK_KV_BITS) ? FC_BLOCK_KV_BITS : 16u;
    const ulong elem_bytes = (ulong)kv_row_bytes(p.Dh, kv_bits);
    device uchar* kdst_raw = slabs.k_slab[sidx] + row * elem_bytes;
    device uchar* vdst_raw = slabs.v_slab[sidx] + row * elem_bytes;

    if (kv_bits == 16u) {
        device half* kdst = (device half*)kdst_raw;
        device half* vdst = (device half*)vdst_raw;
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < p.Dh) {
                kdst[idx] = clamp_f16(kv[i]);
                vdst[idx] = clamp_f16(vv[i]);
            }
        }
    } else {
        const uint n_grp = min(p.Dh >> 6u, 4u);
        const float QMAX = (kv_bits == 8u) ? 255.0f : 15.0f;
        device half2* ksbd = slabs.ks_slab[sidx] + row * n_grp;
        device half2* vsbd = slabs.vs_slab[sidx] + row * n_grp;
        for (uint g = 0u; g < n_grp; ++g) {
            block_quant_kv_group(kv[2u * g], kv[2u * g + 1u], QMAX, kv_bits, g, lane, kdst_raw, ksbd);
            block_quant_kv_group(vv[2u * g], vv[2u * g + 1u], QMAX, kv_bits, g, lane, vdst_raw, vsbd);
        }
    }
}

// In-place Q bias + optional Q-RMSNorm + RoPE on FP32 Q [M, Hq, Dh].
// Grid: (Hq, M, 1), TG: (32, 1, 1)
kernel void block_q_prep(
    device float*                 q_buf  [[buffer(0)]],
    const device ushort*          q_norm [[buffer(1)]],
    const device ushort*          q_bias [[buffer(2)]],
    constant BlockAttnPrepParams& p      [[buffer(3)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint  lane                           [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.H || tgid.y >= p.M) return;
    threadgroup float tg_v[256];
    block_q_prep_impl(q_buf, q_norm, q_bias, p, tgid.x, tgid.y, p.start_pos + tgid.y, lane, tg_v);
}

// K/V bias + optional K-RMSNorm + RoPE + 32-slab paged KV16 / KV8 / KV4 write (exact unified_attn layout).
// Grid: (Hkv, M, 1), TG: (32, 1, 1)
kernel void block_kv_prep_paged(
    const device float*           k_in            [[buffer(0)]],
    const device float*           v_in            [[buffer(1)]],
    const device ushort*          k_norm          [[buffer(2)]],
    const device ushort*          k_bias          [[buffer(3)]],
    const device ushort*          v_bias          [[buffer(4)]],
    constant KvSlabTableRW&       slabs           [[buffer(5)]],
    const device uint*            phys_page_table [[buffer(6)]],
    constant BlockAttnPrepParams& p               [[buffer(7)]],
    uint2 tgid                                    [[threadgroup_position_in_grid]],
    uint  lane                                    [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.H || tgid.y >= p.M) return;
    threadgroup float tg_v[256];
    block_kv_prep_paged_impl(k_in, v_in, k_norm, k_bias, v_bias, slabs, phys_page_table,
                             p, tgid.x, tgid.y, p.start_pos + tgid.y, lane, tg_v);
}

// ============================================================================
// 4. GeGLU (tanh-approx) & Additive BF16 Bias Helpers
// ============================================================================
kernel void block_geglu_f16(
    const device float*       gate [[buffer(0)]],
    const device float*       up   [[buffer(1)]],
    device half*              out  [[buffer(2)]],
    constant BlockElemParams& p    [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= p.N || gid.y >= p.M) return;
    const ulong idx = (ulong)gid.y * p.N + gid.x;
    const float x = gate[idx];
    float g;
    if (is_nan_f32(x) || x <= -15.0f) {
        g = 0.0f;
    } else if (x >= 15.0f) {
        g = x;
    } else {
        const float inner = 0.7978845608f * fma(0.044715f * x * x, x, x);
        g = 0.5f * x * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
    }
    out[idx] = clamp_f16(g * up[idx]);
}

kernel void block_add_bias_f32(
    device float*             y    [[buffer(0)]],
    const device ushort*      bias [[buffer(1)]],
    constant BlockElemParams& p    [[buffer(2)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= p.N || gid.y >= p.M) return;
    const ulong idx = (ulong)gid.y * p.N + gid.x;
    y[idx] += bf16_to_f32(bias[gid.x]);
}

kernel void block_softcap_f32(
    device float*             y [[buffer(0)]],
    constant BlockHeadParams& p [[buffer(1)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= p.N || p.softcap <= 0.0f) return;
    const float v = y[i];
    if (is_finite_f32(v)) {
        y[i] = p.softcap * tanh(clamp(v / p.softcap, -15.0f, 15.0f));
    }
}

// ============================================================================
// 5. Gated Short Depthwise Causal Conv1D (L = 7 fast path + generic L <= 16)
// ============================================================================
kernel void block_short_conv_seq(
    const device float*       bcx        [[buffer(0)]],
    const device ushort*      conv_w     [[buffer(1)]],
    const device ushort*      conv_bias  [[buffer(2)]],
    device float*             conv_state [[buffer(3)]],
    device half*              out_f16    [[buffer(4)]],
    constant BlockConvParams& p          [[buffer(5)]],
    uint d                               [[thread_position_in_grid]]
) {
    const uint D = p.D;
    if (d >= D || p.M == 0u || p.L == 0u) return;
    const ulong stride_bcx = (ulong)D * 3ul;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(conv_bias[d]) : 0.0f;

    if (p.L == 7u) {
        const device ushort* wp = conv_w + (ulong)d * 7ul;
        const float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]), w2 = bf16_to_f32(wp[2]);
        const float w3 = bf16_to_f32(wp[3]), w4 = bf16_to_f32(wp[4]), w5 = bf16_to_f32(wp[5]), w6 = bf16_to_f32(wp[6]);
        float s0 = conv_state[0ul * D + d], s1 = conv_state[1ul * D + d], s2 = conv_state[2ul * D + d];
        float s3 = conv_state[3ul * D + d], s4 = conv_state[4ul * D + d], s5 = conv_state[5ul * D + d];

        for (uint t = 0u; t < p.M; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row], cv = bcx[row + D], xv = bcx[row + 2ul * D];
            const float uv = bv * xv;
            float acc = fma(s0, w0, bias);
            acc = fma(s1, w1, acc); acc = fma(s2, w2, acc); acc = fma(s3, w3, acc);
            acc = fma(s4, w4, acc); acc = fma(s5, w5, acc); acc = fma(uv, w6, acc);
            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = uv;
        }
        conv_state[0ul * D + d] = s0; conv_state[1ul * D + d] = s1; conv_state[2ul * D + d] = s2;
        conv_state[3ul * D + d] = s3; conv_state[4ul * D + d] = s4; conv_state[5ul * D + d] = s5;
    } else {
        const uint L = min(p.L, 16u);
        const uint K = L - 1u;
        float w[16], s[16];
        const device ushort* wp = conv_w + (ulong)d * L;
        for (uint k = 0u; k < L; ++k) w[k] = bf16_to_f32(wp[k]);
        for (uint k = 0u; k < K; ++k) s[k] = conv_state[(ulong)k * D + d];
        for (uint t = 0u; t < p.M; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row], cv = bcx[row + D], xv = bcx[row + 2ul * D];
            const float uv = bv * xv;
            float acc = bias;
            for (uint k = 0u; k < K; ++k) acc = fma(s[k], w[k], acc);
            acc = fma(uv, w[K], acc);
            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);
            for (uint k = 0u; k + 1u < K; ++k) s[k] = s[k + 1u];
            if (K > 0u) s[K - 1u] = uv;
        }
        for (uint k = 0u; k < K; ++k) conv_state[(ulong)k * D + d] = s[k];
    }
}

kernel void block_short_conv_prefill(
    const device float*       bcx        [[buffer(0)]],
    const device ushort*      conv_w     [[buffer(1)]],
    const device ushort*      conv_bias  [[buffer(2)]],
    const device float*       conv_state [[buffer(3)]],
    device half*              out_f16    [[buffer(4)]],
    constant BlockConvParams& p          [[buffer(5)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]]
) {
    const uint D = p.D;
    const uint d = tgid.x * 64u + tid;
    const uint t0 = tgid.y * 32u;
    if (d >= D || t0 >= p.M || p.L == 0u) return;
    const uint t_end = min(p.M, t0 + 32u);
    const ulong stride_bcx = (ulong)D * 3ul;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(conv_bias[d]) : 0.0f;

    if (p.L == 7u) {
        const device ushort* wp = conv_w + (ulong)d * 7ul;
        const float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]), w2 = bf16_to_f32(wp[2]);
        const float w3 = bf16_to_f32(wp[3]), w4 = bf16_to_f32(wp[4]), w5 = bf16_to_f32(wp[5]), w6 = bf16_to_f32(wp[6]);
        float s[6];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 6u; ++j) {
            const int pos = int(t0) - 6 + int(j);
            if (pos < 0) s[j] = conv_state[(ulong)(pos + 6) * D + d];
            else {
                const ulong r = (ulong)uint(pos) * stride_bcx + d;
                s[j] = bcx[r] * bcx[r + 2ul * D];
            }
        }
        float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], s4 = s[4], s5 = s[5];
        for (uint t = t0; t < t_end; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row], cv = bcx[row + D], xv = bcx[row + 2ul * D];
            const float uv = bv * xv;
            float acc = fma(s0, w0, bias);
            acc = fma(s1, w1, acc); acc = fma(s2, w2, acc); acc = fma(s3, w3, acc);
            acc = fma(s4, w4, acc); acc = fma(s5, w5, acc); acc = fma(uv, w6, acc);
            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = uv;
        }
    } else {
        const uint L = min(p.L, 16u);
        const uint K = L - 1u;
        float w[16], s[16];
        const device ushort* wp = conv_w + (ulong)d * L;
        for (uint k = 0u; k < L; ++k) w[k] = bf16_to_f32(wp[k]);
        for (uint j = 0u; j < K; ++j) {
            const int pos = int(t0) - int(K) + int(j);
            if (pos < 0) s[j] = conv_state[(ulong)(pos + int(K)) * D + d];
            else {
                const ulong r = (ulong)uint(pos) * stride_bcx + d;
                s[j] = bcx[r] * bcx[r + 2ul * D];
            }
        }
        for (uint t = t0; t < t_end; ++t) {
            const ulong row = (ulong)t * stride_bcx + d;
            const float bv = bcx[row], cv = bcx[row + D], xv = bcx[row + 2ul * D];
            const float uv = bv * xv;
            float acc = bias;
            for (uint k = 0u; k < K; ++k) acc = fma(s[k], w[k], acc);
            acc = fma(uv, w[K], acc);
            out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);
            for (uint k = 0u; k + 1u < K; ++k) s[k] = s[k + 1u];
            if (K > 0u) s[K - 1u] = uv;
        }
    }
}

kernel void block_short_conv_state_tail(
    const device float*       bcx        [[buffer(0)]],
    device float*             conv_state [[buffer(1)]],
    constant BlockConvParams& p          [[buffer(2)]],
    uint d                               [[thread_position_in_grid]]
) {
    if (p.L <= 1u || p.M == 0u) return;
    const uint D = p.D;
    if (d >= D) return;
    const uint K = min(p.L, 16u) - 1u;
    const ulong stride_bcx = (ulong)D * 3ul;
    if (p.M >= K) {
        const uint base_t = p.M - K;
        for (uint j = 0u; j < K; ++j) {
            const ulong r = (ulong)(base_t + j) * stride_bcx + d;
            conv_state[(ulong)j * D + d] = bcx[r] * bcx[r + 2ul * D];
        }
    } else {
        const uint keep = K - p.M;
        for (uint j = 0u; j < keep; ++j) {
            conv_state[(ulong)j * D + d] = conv_state[(ulong)(j + p.M) * D + d];
        }
        for (uint t = 0u; t < p.M; ++t) {
            const ulong r = (ulong)t * stride_bcx + d;
            conv_state[(ulong)(keep + t) * D + d] = bcx[r] * bcx[r + 2ul * D];
        }
    }
}

// ============================================================================
// 6. Small-N Q4_g64 Attention Gate Projection & Per-Head Sigmoid Output Gate
// ============================================================================
kernel void block_gate_proj_gemv(
    const device uchar*           W [[buffer(0)]],
    const device uchar*           S [[buffer(1)]],
    const device uchar*           B [[buffer(2)]],
    const device half*            X [[buffer(3)]],
    device float*                 Y [[buffer(4)]],
    constant BlockGateProjParams& p [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint o = tgid.x * 4u + sg;
    const uint m = tgid.y;
    if (o >= p.Hq || m >= p.M) return;

    const uint K = p.D;
    const uint KW = K >> 3u;
    const uint KG = K >> 6u;
    const device half* xr = X + (ulong)m * K;

    float acc = 0.0f;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u;
        const uint g  = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(xr + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        const uint4 uq = tfc_ld_u32x4(W, (ulong)o * KW + wi, false);
        const float sc = tfc_bf16f(tfc_ld_u16(S, (ulong)o * KG + g));
        const float bi = tfc_bf16f(tfc_ld_u16(B, (ulong)o * KG + g));
        acc = fma(sc, tfc_dot32_q4_f16_ptr(uq, xv), fma(bi, xs, acc));
    }
    const float v = simd_sum(acc);
    if (lane == 0u) Y[(ulong)m * p.Hq + o] = v;
}

kernel void block_apply_head_gate_f16(
    device half*                  attn_out [[buffer(0)]],
    const device float*           gate_f32 [[buffer(1)]],
    constant BlockHeadGateParams& p        [[buffer(2)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.Hq || m >= p.M) return;

    const float g = sigmoid_f32(gate_f32[(ulong)m * p.Hq + h]);
    device half* row = attn_out + ((ulong)m * p.Hq + h) * p.Dh;
    if (p.Dh == 128u) {
        device half4* row4 = (device half4*)row;
        row4[lane] = clamp_f16x4(float4(row4[lane]) * g);
    } else {
        for (uint d = lane; d < p.Dh; d += 32u) {
            row[d] = clamp_f16(float(row[d]) * g);
        }
    }
}

// ============================================================================
// 7. 1-Row Tile288 LM Head + Fused Argmax (optional softcap & skip-store)
//    Grid: (ceil_div(N, 32), 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void block_head_t288_gemv1_argmax(
    const device BlockTile288* TILES [[buffer(0)]],
    const device half*         X     [[buffer(1)]],
    device float*              Y     [[buffer(2)]],
    device ArgmaxOut*          parts [[buffer(3)]],
    constant BlockHeadParams&  p     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    const uint N = (is_function_constant_defined(FC_BLOCK_DIM_N) && FC_BLOCK_DIM_N > 0u) ? FC_BLOCK_DIM_N : p.N;
    const uint K = (is_function_constant_defined(FC_BLOCK_DIM_K) && FC_BLOCK_DIM_K > 0u) ? FC_BLOCK_DIM_K : p.K;
    const uint G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    threadgroup float red[KS][TN * 8u];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u;
    float a[TN] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device BlockTile288* tg_base = TILES + (ulong)tgid.x * G * TN;

    for (uint g = sg; g < G; g += KS) {
        const device BlockTile288* gp = tg_base + (ulong)g * TN;
        const device half4* xp = (const device half4*)(X + 64u * g + 16u * b);
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float xs = ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)))
                       + ((float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w)))
                       + ((float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w)));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 q = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            a[t] = fma(tfc_bf16f(u.x), block_dot16_q4_f16_regs(q, x0, x1, x2, x3), fma(tfc_bf16f(u.y), xs, a[t]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        float v = a[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 8);
        if (b == 0u) red[sg][t * 8u + fm] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint o = n0 + lane;
        float v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) v += red[k][lane];
        if (p.softcap > 0.0f && is_finite_f32(v)) {
            v = p.softcap * tanh(clamp(v / p.softcap, -15.0f, 15.0f));
        }
        if (o < N && p.skip_store == 0u) Y[o] = v;
        float best_v = -INFINITY;
        uint  best_i = 0u;
        if (o < N && is_finite_f32(v)) {
            best_v = v;
            best_i = o;
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            parts[tgid.x].idx = best_i;
            parts[tgid.x].val = best_v;
        }
    }
}

// ============================================================================
// 8. 32-Slab Paged KV COW Page Copy & Paged <-> Flat MICACHE3 Transfer
// ============================================================================
kernel void block_kv_copy_page(
    constant KvSlabTableRW&    slabs [[buffer(0)]],
    constant KvCopyPageParams& p     [[buffer(1)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint2 tg_size                    [[threads_per_threadgroup]]
) {
    if (tgid.x >= p.Hkv || tgid.y >= p.num_tokens || tgid.y >= 32u || p.src_entry == p.dst_entry) return;
    kv_copy_page_core(slabs, p.src_entry, p.dst_entry, p.Hkv, p.D, p.kv_bits, tgid.x, tgid.y, tid, tg_size.x);
}

kernel void block_kv_paged_transfer(
    constant KvSlabTableRW&         slabs           [[buffer(0)]],
    const device uint*              phys_page_table [[buffer(1)]],
    device uchar*                   flat_k          [[buffer(2)]],
    device uchar*                   flat_v          [[buffer(3)]],
    device half2*                   flat_ksb        [[buffer(4)]],
    device half2*                   flat_vsb        [[buffer(5)]],
    constant KvPagedTransferParams& p               [[buffer(6)]],
    uint2 tgid                                      [[threadgroup_position_in_grid]],
    uint  tid                                       [[thread_index_in_threadgroup]],
    uint2 tg_size                                   [[threads_per_threadgroup]]
) {
    if (tgid.x >= p.Hkv || tgid.y >= p.num_tokens) return;
    kv_paged_transfer_core(slabs, phys_page_table, flat_k, flat_v, flat_ksb, flat_vsb,
                           p.start_tok, p.flat_offset, p.Hkv, p.D, p.kv_bits, p.dir,
                           tgid.x, tgid.y, tid, tg_size.x);
}

// ============================================================================
// 9. Continuous Batching Decode Kernels (Ragged Per-Sequence Pos / Page Tables)
// ============================================================================

// In-place Q bias + optional Q-RMSNorm + per-sequence RoPE on FP32 Q [B, Hq, Dh].
// Grid: (Hq, B, 1), TG: (32, 1, 1)
kernel void block_q_prep_batch(
    device float*                 q_buf   [[buffer(0)]],
    const device ushort*          q_norm  [[buffer(1)]],
    const device ushort*          q_bias  [[buffer(2)]],
    const device uint*            seq_pos [[buffer(3)]],
    constant BlockAttnPrepParams& p       [[buffer(4)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.H || tgid.y >= p.M) return;
    threadgroup float tg_v[256];
    block_q_prep_impl(q_buf, q_norm, q_bias, p, tgid.x, tgid.y, seq_pos[tgid.y], lane, tg_v);
}

// Per-sequence K/V bias + optional K-RMSNorm + RoPE + 32-slab paged KV16 / KV8 / KV4 write.
// phys_page_table has shape [B, p.pt_stride]. Grid: (Hkv, B, 1), TG: (32, 1, 1)
kernel void block_kv_prep_paged_batch(
    const device float*           k_in            [[buffer(0)]],
    const device float*           v_in            [[buffer(1)]],
    const device ushort*          k_norm          [[buffer(2)]],
    const device ushort*          k_bias          [[buffer(3)]],
    const device ushort*          v_bias          [[buffer(4)]],
    constant KvSlabTableRW&       slabs           [[buffer(5)]],
    const device uint*            phys_page_table [[buffer(6)]],
    const device uint*            seq_pos         [[buffer(7)]],
    constant BlockAttnPrepParams& p               [[buffer(8)]],
    uint2 tgid                                    [[threadgroup_position_in_grid]],
    uint  lane                                    [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.H || tgid.y >= p.M) return;
    threadgroup float tg_v[256];
    block_kv_prep_paged_impl(k_in, v_in, k_norm, k_bias, v_bias, slabs,
                             phys_page_table + (ulong)tgid.y * p.pt_stride,
                             p, tgid.x, tgid.y, seq_pos[tgid.y], lane, tg_v);
}

// Batched 1-step short depthwise causal conv1d over B independent sequence slots.
// Grid (threads): (D, B, 1), TG: (256, 1, 1)
kernel void block_short_conv_batch(
    const device float*            bcx        [[buffer(0)]],
    const device ushort*           conv_w     [[buffer(1)]],
    const device ushort*           conv_bias  [[buffer(2)]],
    device float*                  conv_state [[buffer(3)]],
    const device uint*             seq_slots  [[buffer(4)]],
    device half*                   out_f16    [[buffer(5)]],
    constant BlockBatchConvParams& p          [[buffer(6)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint b = gid.y;
    const uint D = p.D;
    if (d >= D || b >= p.B || p.L == 0u) return;

    const uint slot = seq_slots[b];
    device float* cs = conv_state + (ulong)slot * p.state_stride_f32;
    const ulong row = (ulong)b * ((ulong)D * 3ul) + d;
    const float bv = bcx[row], cv = bcx[row + D], xv = bcx[row + 2ul * D];
    const float uv = bv * xv;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(conv_bias[d]) : 0.0f;

    if (p.L == 7u) {
        const device ushort* wp = conv_w + (ulong)d * 7ul;
        const float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]), w2 = bf16_to_f32(wp[2]);
        const float w3 = bf16_to_f32(wp[3]), w4 = bf16_to_f32(wp[4]), w5 = bf16_to_f32(wp[5]), w6 = bf16_to_f32(wp[6]);
        const float s0 = cs[0ul * D + d], s1 = cs[1ul * D + d], s2 = cs[2ul * D + d];
        const float s3 = cs[3ul * D + d], s4 = cs[4ul * D + d], s5 = cs[5ul * D + d];
        float acc = fma(s0, w0, bias);
        acc = fma(s1, w1, acc); acc = fma(s2, w2, acc); acc = fma(s3, w3, acc);
        acc = fma(s4, w4, acc); acc = fma(s5, w5, acc); acc = fma(uv, w6, acc);
        out_f16[(ulong)b * D + d] = clamp_f16(cv * acc);
        cs[0ul * D + d] = s1; cs[1ul * D + d] = s2; cs[2ul * D + d] = s3;
        cs[3ul * D + d] = s4; cs[4ul * D + d] = s5; cs[5ul * D + d] = uv;
    } else {
        const uint L = min(p.L, 16u);
        const uint K = L - 1u;
        const device ushort* wp = conv_w + (ulong)d * L;
        float acc = bias;
        for (uint k = 0u; k < K; ++k) {
            const float sk = cs[(ulong)k * D + d];
            acc = fma(sk, bf16_to_f32(wp[k]), acc);
        }
        acc = fma(uv, bf16_to_f32(wp[K]), acc);
        out_f16[(ulong)b * D + d] = clamp_f16(cv * acc);
        for (uint k = 0u; k + 1u < K; ++k) {
            cs[(ulong)k * D + d] = cs[(ulong)(k + 1u) * D + d];
        }
        if (K > 0u) cs[(ulong)(K - 1u) * D + d] = uv;
    }
}

// Compile-time Dh-specialized FlashDecoding inner implementation for ragged multi-seq paged KV.
template<uint DH>
inline void block_attn_batch_decode_impl(
    const device float*            q_buf,
    constant KvSlabTableRO&        slabs,
    const device uint*             phys_page_table,
    const device uint*             seq_kv_lens,
    device half*                   out_buf,
    device float*                  split_lse,
    constant BlockBatchAttnParams& p,
    threadgroup float*             s_m,
    threadgroup float*             s_l,
    threadgroup float*             s_o,
    uint3                          tgid,
    uint                           lane,
    uint                           sg
) {
    constexpr uint NV    = DH >> 5u; // 2, 4, or 8 floats per lane
    constexpr uint N_GRP = DH >> 6u; // 1, 2, or 4 groups of 64
    const uint gqa       = p.Hq / p.Hkv;
    const uint n_qchunks = (gqa + 3u) >> 2u;
    const uint hkv       = tgid.x / n_qchunks;
    const uint q_chunk   = tgid.x - hkv * n_qchunks;
    const uint b         = tgid.y;
    const uint split_id  = tgid.z;
    if (hkv >= p.Hkv || b >= p.B || split_id >= p.num_splits) return;

    const uint hq_start = hkv * gqa + q_chunk * 4u;
    const uint n_q      = min(4u, gqa - q_chunk * 4u);

    float q_reg[4][NV];
    float o_acc[4][NV];
    float m_i[4];
    float l_i[4];

    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 4u; ++qi) {
        m_i[qi] = -INFINITY;
        l_i[qi] = 0.0f;
        const device float* qptr = (qi < n_q) ? (q_buf + ((ulong)b * p.Hq + (hq_start + qi)) * DH) : nullptr;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NV; ++i) {
            q_reg[qi][i] = (qi < n_q) ? (qptr[i * 32u + lane] * p.scale_log2) : 0.0f;
            o_acc[qi][i] = 0.0f;
        }
    }

    const uint kv_len  = seq_kv_lens[b];
    const uint k_start = (p.window_size > 0u && kv_len > p.window_size) ? (kv_len - p.window_size) : 0u;
    const uint eff_len = (kv_len > k_start) ? (kv_len - k_start) : 0u;
    // Defect #19a: each lane derives its own split count strictly from its own eff_len,
    // independent of batch size B or other lanes' KV lengths.
    const uint lane_splits = min(p.num_splits, max(1u, eff_len >> 7u));
    if (split_id >= lane_splits) {
        if (p.num_splits > 1u && sg == 0u) {
            for (uint qi = 0u; qi < n_q; ++qi) {
                const uint hq = hq_start + qi;
                const ulong slot = ((ulong)b * p.Hq + hq) * p.num_splits + split_id;
                device half* dst = out_buf + slot * DH;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < NV; ++i) dst[i * 32u + lane] = half(0.0h);
                if (lane == 0u) split_lse[slot] = -INFINITY;
            }
        }
        return;
    }
    const uint chunk   = (eff_len + lane_splits - 1u) / lane_splits;
    const uint t_begin = k_start + split_id * chunk;
    const uint t_end   = min(kv_len, t_begin + chunk);

    const uint kv_bits = is_function_constant_defined(FC_BLOCK_KV_BITS) ? FC_BLOCK_KV_BITS : 16u;
    constexpr ulong elem_bytes_16 = (ulong)DH * 2ul;
    constexpr ulong elem_bytes_8  = (ulong)DH;
    constexpr ulong elem_bytes_4  = (ulong)(DH >> 1u);
    const ulong elem_bytes = (kv_bits == 16u) ? elem_bytes_16 : ((kv_bits == 8u) ? elem_bytes_8 : elem_bytes_4);

    const device uint* pt_row = phys_page_table + (ulong)b * p.pt_stride;

    for (uint t = t_begin + sg; t < t_end; t += 4u) {
        const uint entry  = pt_row[t >> MOMETAL_KV_PAGE_SHIFT];
        const uint sidx   = kv_slab_idx(entry);
        const uint pg_s   = kv_slot_idx(entry);
        const uint tok_pg = t & MOMETAL_KV_PAGE_MASK;
        const ulong row   = ((ulong)pg_s * p.Hkv + hkv) * 32ul + tok_pg;

        const device uchar* k_raw = slabs.k_slab[sidx] + row * elem_bytes;
        const device uchar* v_raw = slabs.v_slab[sidx] + row * elem_bytes;

        float kv[NV];
        float vv[NV];

        if (kv_bits == 16u) {
            const device half* kh = (const device half*)k_raw;
            const device half* vh = (const device half*)v_raw;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NV; ++i) {
                kv[i] = float(kh[i * 32u + lane]);
                vv[i] = float(vh[i * 32u + lane]);
            }
        } else if (kv_bits == 8u) {
            const device half2* ksb = slabs.ks_slab[sidx] + row * N_GRP;
            const device half2* vsb = slabs.vs_slab[sidx] + row * N_GRP;
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < N_GRP; ++g) {
                const half2 ks = ksb[g];
                const half2 vs = vsb[g];
                const float k_sc = float(ks.x), k_bi = float(ks.y);
                const float v_sc = float(vs.x), v_bi = float(vs.y);
                kv[2u * g]      = fma(float(k_raw[(2u * g) * 32u + lane]),      k_sc, k_bi);
                kv[2u * g + 1u] = fma(float(k_raw[(2u * g + 1u) * 32u + lane]), k_sc, k_bi);
                vv[2u * g]      = fma(float(v_raw[(2u * g) * 32u + lane]),      v_sc, v_bi);
                vv[2u * g + 1u] = fma(float(v_raw[(2u * g + 1u) * 32u + lane]), v_sc, v_bi);
            }
        } else {
            const device half2* ksb = slabs.ks_slab[sidx] + row * N_GRP;
            const device half2* vsb = slabs.vs_slab[sidx] + row * N_GRP;
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < N_GRP; ++g) {
                const half2 ks = ksb[g];
                const half2 vs = vsb[g];
                const float k_sc = float(ks.x), k_bi = float(ks.y);
                const float v_sc = float(vs.x), v_bi = float(vs.y);
                const uchar pk = k_raw[g * 32u + lane];
                const uchar pv = v_raw[g * 32u + lane];
                kv[2u * g]      = fma(float(pk & 0x0Fu), k_sc, k_bi);
                kv[2u * g + 1u] = fma(float(pk >> 4u),   k_sc, k_bi);
                vv[2u * g]      = fma(float(pv & 0x0Fu), v_sc, v_bi);
                vv[2u * g + 1u] = fma(float(pv >> 4u),   v_sc, v_bi);
            }
        }

        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < 4u; ++qi) {
            if (qi < n_q) {
                float dot_q = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < NV; ++i) {
                    dot_q = fma(q_reg[qi][i], kv[i], dot_q);
                }
                const float score = simd_sum(dot_q);
                const float m_new = max(m_i[qi], score);
                const float alpha = (m_i[qi] > -1e30f) ? exp2(m_i[qi] - m_new) : 0.0f;
                const float p_w   = exp2(score - m_new);
                l_i[qi] = fma(l_i[qi], alpha, p_w);
                m_i[qi] = m_new;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < NV; ++i) {
                    o_acc[qi][i] = fma(o_acc[qi][i], alpha, p_w * vv[i]);
                }
            }
        }
    }

    // Cross-simdgroup reduction (one query head at a time -> only 4 KiB threadgroup memory).
    for (uint qi = 0u; qi < n_q; ++qi) {
        if (lane == 0u) {
            s_m[sg] = m_i[qi];
            s_l[sg] = l_i[qi];
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NV; ++i) {
            s_o[sg * DH + i * 32u + lane] = o_acc[qi][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float m_tot = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
            const float w0 = (s_m[0] > -1e30f) ? exp2(s_m[0] - m_tot) : 0.0f;
            const float w1 = (s_m[1] > -1e30f) ? exp2(s_m[1] - m_tot) : 0.0f;
            const float w2 = (s_m[2] > -1e30f) ? exp2(s_m[2] - m_tot) : 0.0f;
            const float w3 = (s_m[3] > -1e30f) ? exp2(s_m[3] - m_tot) : 0.0f;
            const float l_tot = (w0 * s_l[0] + w1 * s_l[1]) + (w2 * s_l[2] + w3 * s_l[3]);
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

            const uint hq = hq_start + qi;
            if (p.num_splits == 1u) {
                device half* dst = out_buf + ((ulong)b * p.Hq + hq) * DH;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < NV; ++i) {
                    const uint d = i * 32u + lane;
                    const float acc = fma(w0, s_o[0u * DH + d],
                                      fma(w1, s_o[1u * DH + d],
                                      fma(w2, s_o[2u * DH + d], w3 * s_o[3u * DH + d])));
                    dst[d] = clamp_f16(acc * inv_l);
                }
            } else {
                const ulong slot = ((ulong)b * p.Hq + hq) * p.num_splits + split_id;
                device half* dst = out_buf + slot * DH;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < NV; ++i) {
                    const uint d = i * 32u + lane;
                    const float acc = fma(w0, s_o[0u * DH + d],
                                      fma(w1, s_o[1u * DH + d],
                                      fma(w2, s_o[2u * DH + d], w3 * s_o[3u * DH + d])));
                    dst[d] = clamp_f16(acc * inv_l);
                }
                if (lane == 0u) {
                    split_lse[slot] = (l_tot > 0.0f) ? (m_tot + log2(l_tot)) : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Ragged multi-sequence FlashDecoding over 32-slab paged KV (KV16 / KV8 / KV4, full + sliding window).
// Compatible with mometal_unified_attn_combine_p2 when p.num_splits > 1.
// Grid: (Hkv * ceil_div(Hq/Hkv, 4), B, num_splits), TG: (128, 1, 1)
kernel void block_attn_batch_decode(
    const device float*            q_buf           [[buffer(0)]],
    constant KvSlabTableRO&        slabs           [[buffer(1)]],
    const device uint*             phys_page_table [[buffer(2)]],
    const device uint*             seq_kv_lens     [[buffer(3)]],
    device half*                   out_buf         [[buffer(4)]],
    device float*                  split_lse       [[buffer(5)]],
    constant BlockBatchAttnParams& p               [[buffer(6)]],
    uint3                          tgid            [[threadgroup_position_in_grid]],
    uint                           lane            [[thread_index_in_simdgroup]],
    uint                           sg              [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_o[4 * 256];
    const uint dh = (is_function_constant_defined(FC_BLOCK_HEAD_DIM) && FC_BLOCK_HEAD_DIM != 0u)
        ? FC_BLOCK_HEAD_DIM : p.Dh;
    if (dh == 64u) {
        block_attn_batch_decode_impl<64u>(q_buf, slabs, phys_page_table, seq_kv_lens, out_buf, split_lse, p, s_m, s_l, s_o, tgid, lane, sg);
    } else if (dh == 128u) {
        block_attn_batch_decode_impl<128u>(q_buf, slabs, phys_page_table, seq_kv_lens, out_buf, split_lse, p, s_m, s_l, s_o, tgid, lane, sg);
    } else if (dh == 256u) {
        block_attn_batch_decode_impl<256u>(q_buf, slabs, phys_page_table, seq_kv_lens, out_buf, split_lse, p, s_m, s_l, s_o, tgid, lane, sg);
    } else if (dh == 192u) {
        block_attn_batch_decode_impl<192u>(q_buf, slabs, phys_page_table, seq_kv_lens, out_buf, split_lse, p, s_m, s_l, s_o, tgid, lane, sg);
    }
}

// Multi-row Tile288 LM Head (simdgroup_half8x8 MMA) + optional softcap + optional skip-store + fused per-row argmax.
// Reads each Tile288 weight once across up to 8 rows in a batch!
// Grid: (ceil_div(N, 32), ceil_div(M, 8), 1), TG: (256, 1, 1)
kernel void block_head_t288_batch_argmax(
    const device BlockTile288* TILES [[buffer(0)]],
    const device half*         X     [[buffer(1)]],
    device float*              Y     [[buffer(2)]],
    device ArgmaxOut*          parts [[buffer(3)]],
    constant BlockHeadParams&  p     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    const uint N = (is_function_constant_defined(FC_BLOCK_DIM_N) && FC_BLOCK_DIM_N > 0u) ? FC_BLOCK_DIM_N : p.N;
    const uint K = (is_function_constant_defined(FC_BLOCK_DIM_K) && FC_BLOCK_DIM_K > 0u) ? FC_BLOCK_DIM_K : p.K;
    const uint G = K >> 6u;
    constexpr uint TN = 4u, KS = 8u;
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 8u;
    if (m0 >= p.M) return;

    threadgroup float red[KS][TN][64];
    const uint qid = lane >> 2u;
    const uint fm  = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb  = fm >> 1u;
    const uint se  = fm & 1u;

    float acc0[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        acc0[t][0] = 0.0f;
        acc0[t][1] = 0.0f;
    }

    const uint gm0 = m0 + fn;
    const uint gm1 = gm0 + 1u;
    const bool mok0 = gm0 < p.M;
    const bool mok1 = gm1 < p.M;
    const device half* xr0 = X + (ulong)(mok0 ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(mok1 ? gm1 : 0u) * K;
    const device BlockTile288* tg_base = TILES + (ulong)tgid.x * G * TN;

    for (uint g = sg; g < G; g += KS) {
        const device BlockTile288* gp = tg_base + (ulong)g * TN;
        uint2 wq0[TN];
        float sc0[TN], bi0[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            wq0[t] = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            sc0[t] = tfc_bf16f(u.x);
            bi0[t] = tfc_bf16f(u.y);
        }

        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = ((float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w)))
                 + ((float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w)));
        float s1 = ((float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w)))
                 + ((float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w)));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wq0[t];
            const float sc = sc0[t];
            const float bi = bi0[t];
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x;
                    A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, acc0[t][0]));
            acc0[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, acc0[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 8 simdgroups owns one batch row (gm = m0 + sg) across all 32 output columns.
    const uint gm = m0 + sg;
    if (gm < p.M) {
        const uint t  = lane >> 3u;
        const uint r  = lane & 7u;
        const uint gn = n0 + lane;
        float v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) v += red[k][t][r * 8u + sg];
        if (p.softcap > 0.0f && is_finite_f32(v)) {
            v = p.softcap * tanh(clamp(v / p.softcap, -15.0f, 15.0f));
        }
        if (gn < N && p.skip_store == 0u) {
            Y[(ulong)gm * N + gn] = v;
        }
        float best_v = -INFINITY;
        uint  best_i = 0u;
        if (gn < N && is_finite_f32(v)) {
            best_v = v;
            best_i = gn;
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(best_v, off);
            const uint  oi = simd_shuffle_down(best_i, off);
            if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            const uint n_parts = (N + 31u) >> 5u;
            const ulong pidx = (ulong)gm * n_parts + tgid.x;
            parts[pidx].idx = best_i;
            parts[pidx].val = best_v;
        }
    }
}

// Per-row Stage-2 Argmax reduction over B rows: parts[b * n_parts .. (b+1)*n_parts) -> out_idx[b].
// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void block_argmax2_batch(
    const device ArgmaxOut*         parts   [[buffer(0)]],
    device uint*                    out_idx [[buffer(1)]],
    constant BlockArgmaxBatchParams& p      [[buffer(2)]],
    uint  b                                 [[threadgroup_position_in_grid]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sg                                [[simdgroup_index_in_threadgroup]]
) {
    if (b >= p.B) return;
    const device ArgmaxOut* row = parts + (ulong)b * p.n_parts;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.n_parts; i += 256u) {
        const float v = row[i].val;
        const uint  idx = row[i].idx;
        if (is_finite_f32(v) && (v > best_v || (v == best_v && idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    if (lane == 0u) {
        s_v[sg] = best_v;
        s_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float fv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  fi = (lane < 8u) ? s_i[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(fv, off);
            const uint  oi = simd_shuffle_down(fi, off);
            if (is_finite_f32(ov) && (ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0u) out_idx[b] = fi;
    }
}

// Per-row optional softcap + argmax over [B, V] logits (used for raw non-Tile288 batched LM head fallback).
// Grid: (B, 1, 1), TG: (256, 1, 1)
kernel void block_row_argmax_f32(
    device float*             logits  [[buffer(0)]],
    device uint*              out_idx [[buffer(1)]],
    constant BlockHeadParams& p       [[buffer(2)]],
    uint  b                           [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sg                          [[simdgroup_index_in_threadgroup]]
) {
    if (b >= p.M) return;
    device float* row = logits + (ulong)b * p.N;
    const bool do_cap = (p.softcap > 0.0f);
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.N; i += 256u) {
        float v = row[i];
        if (do_cap && is_finite_f32(v)) {
            v = p.softcap * tanh(clamp(v / p.softcap, -15.0f, 15.0f));
            row[i] = v;
        }
        if (is_finite_f32(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (is_finite_f32(ov) && (ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    if (lane == 0u) {
        s_v[sg] = best_v;
        s_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float fv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  fi = (lane < 8u) ? s_i[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(fv, off);
            const uint  oi = simd_shuffle_down(fi, off);
            if (is_finite_f32(ov) && (ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0u) out_idx[b] = fi;
    }
}
