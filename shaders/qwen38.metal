#include <metal_stdlib>
#include "mometal_math.h"
#include "mometal_abi.h"
#include "core/kv_codec.h"
using namespace metal;

// ============================================================================
// Function constants and structs shared by the live attention/KV kernels
// ============================================================================
constant uint FC_QWEN_KV_BITS     [[function_constant(0)]]; // 16, 8, or 4
constant uint FC_QWEN_POS_MODE    [[function_constant(1)]]; // 0=seq, 1=mrope, 2=tree(<=16)

constant bool FC_QWEN_POS_MROPE   = (FC_QWEN_POS_MODE == 1u);
constant bool FC_QWEN_POS_TREE    = (FC_QWEN_POS_MODE == 2u);

struct TreeParams {
    uint is_tree;
    uint n_nodes;
    uint mask_base_pos;
    uint pad0;
    uint mask[16];
    uint depth[16];
    int  parent[16];
    int  gdn_load[16];
    int  gdn_save[16];
};

struct PathReplayParams {
    uint len;
    uint pre_pos;
    uint Hkv;
    uint D;
    uint kv_bits;
    uint pad0;
    uint pad1;
    uint pad2;
    uint path[16];
};

// ============================================================================
// NeoX split-half RoPE over the register array v[0..7] (32 lanes x up to 8 = 256 dims).
// Handles any even rotary_dim <= D <= 256. A rotary_dim that is a multiple of 64 needs no simd_shuffle.
// ============================================================================
inline void qwen_apply_rope_regs(
    thread float (&v)[8],
    uint D,
    uint rotary_dim,
    float rope_theta,
    int pos_val,
    const device int* pos3d_row,
    bool use_mrope,
    uint lane
) {
    const uint rot = min(rotary_dim, min(D, 256u)) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    if ((half_rot & 31u) == 0u) {
        const uint hr_blocks = min(half_rot >> 5, 4u);
        for (uint b = 0u; b < hr_blocks; ++b) {
            uint j = b * 32u + lane;
            float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
            float pos_f = use_mrope ? float(pos3d_row[j % 3u]) : float(pos_val);
            float c;
            float s = sincos(pos_f * freq, c);
            float x0 = v[b];
            float x1 = v[b + hr_blocks];
            v[b]             = fma(x0, c, -x1 * s);
            v[b + hr_blocks] = fma(x1, c,  x0 * s);
        }
    } else {
        const uint n_blk = (half_rot + 31u) >> 5;
        const uint off = half_rot & 31u;
        const uint max_blk = (min(D, 256u) > 0u) ? ((min(D, 256u) - 1u) >> 5) : 0u;
        for (uint b = 0u; b < n_blk; ++b) {
            const uint base_k = b * 32u + half_rot;
            const uint blk0 = min(base_k >> 5, max_blk);
            const uint blk1 = min(blk0 + 1u, max_blk);
            const uint src_l0 = min(lane + off, 31u);
            const uint src_l1 = (lane + off >= 32u) ? (lane + off - 32u) : 0u;
            const float sh0 = simd_shuffle(v[blk0], src_l0);
            const float sh1 = simd_shuffle(v[blk1], src_l1);
            const float x1 = (lane + off < 32u) ? sh0 : sh1;
            const uint j = b * 32u + lane;
            float r0 = v[b];
            float r1 = 0.0f;
            if (j < half_rot) {
                float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
                float pos_f = use_mrope ? float(pos3d_row[j % 3u]) : float(pos_val);
                float c;
                float s = sincos(pos_f * freq, c);
                float x0 = v[b];
                r0 = fma(x0, c, -x1 * s);
                r1 = fma(x1, c,  x0 * s);
            }
            const uint dst_l0 = (lane >= off) ? (lane - off) : 0u;
            const uint dst_l1 = min(lane + (32u - off), 31u);
            const float p_r1_0 = simd_shuffle(r1, dst_l0);
            const float p_r1_1 = simd_shuffle(r1, dst_l1);
            const uint hi_end = min((b + 1u) * 32u, half_rot) + half_rot;
            if (j < half_rot) {
                v[b] = r0;
            }
            const uint d0 = blk0 * 32u + lane;
            if (d0 >= base_k && d0 < hi_end) {
                v[blk0] = p_r1_0;
            }
            const uint d1 = blk1 * 32u + lane;
            if (blk1 != blk0 && d1 >= base_k && d1 < hi_end) {
                v[blk1] = p_r1_1;
            }
        }
    }
}

// ============================================================================
// Q-prep for sequential, M-RoPE, and tree (<= 16) positions, selected by FC_QWEN_POS_MODE.
// ============================================================================
kernel void qwen_full_attn_q_prep_unified(
    const device float*      q_proj   [[buffer(0)]],
    const device ushort*     q_norm   [[buffer(1)]],
    device float*            q_out    [[buffer(2)]],
    device float*            gate_out [[buffer(3)]],
    constant FullAttnParams& p        [[buffer(4)]],
    const device int*        pos3d    [[buffer(5), function_constant(FC_QWEN_POS_MROPE)]],
    constant TreeParams&     tp       [[buffer(6), function_constant(FC_QWEN_POS_TREE)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint n_vec = min((p.D + 31u) >> 5, 8u);

    if (h >= p.Hq || t >= p.M) return;
    if (FC_QWEN_POS_TREE) {
        if (t >= 16u) return;
    }

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    int rope_pos = int(p.pos + t) + p.rope_offset;
    const device int* pos3d_row = nullptr;
    if (FC_QWEN_POS_MROPE) {
        pos3d_row = pos3d + (ulong)t * 3ul;
    } else if (FC_QWEN_POS_TREE) {
        rope_pos = int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset;
    }
    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, rope_pos, pos3d_row, FC_QWEN_POS_MROPE, lane);

    device float* qdst = q_out + ((ulong)t * p.Hq + h) * p.D;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qdst[idx] = v[i];
    }
}

// ============================================================================
// Paged KV-prep for KV16/KV8/KV4 with seq/mrope/tree positions.
// Specialized by FC_QWEN_KV_BITS and FC_QWEN_POS_MODE.
// ============================================================================
kernel void qwen_full_attn_kv_prep_unified(
    const device float*      k_proj          [[buffer(0)]],
    const device float*      v_proj          [[buffer(1)]],
    const device ushort*     k_norm          [[buffer(2)]],
    constant FullAttnParams& p               [[buffer(3)]],
    constant KvSlabTableRW&  slabs           [[buffer(8)]],
    const device uint*       phys_page_table [[buffer(9)]],
    const device int*        pos3d           [[buffer(10), function_constant(FC_QWEN_POS_MROPE)]],
    constant TreeParams&     tp              [[buffer(11), function_constant(FC_QWEN_POS_TREE)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint  lane                               [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M) return;
    if (FC_QWEN_POS_TREE) {
        if (t >= 16u) return;
    }

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = (idx < p.D) ? vsrc[idx] : 0.0f;
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    int rope_pos = int(p.pos + t) + p.rope_offset;
    const device int* pos3d_row = nullptr;
    if (FC_QWEN_POS_MROPE) {
        pos3d_row = pos3d + (ulong)t * 3ul;
    } else if (FC_QWEN_POS_TREE) {
        rope_pos = int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset;
    }
    qwen_apply_rope_regs(kv, p.D, p.rotary_dim, p.rope_theta, rope_pos, pos3d_row, FC_QWEN_POS_MROPE, lane);

    const ulong elem_bytes = (FC_QWEN_KV_BITS == 16u) ? ((ulong)p.D * 2ul)
                           : ((FC_QWEN_KV_BITS == 8u) ? (ulong)p.D : (ulong)(p.D >> 1));
    const ulong n_sb = (ulong)(p.D >> 6);
    const uint log_tok = p.pos + t;
    const uint entry   = phys_page_table[log_tok >> 5];
    const uint sidx    = kv_slab_idx(entry);
    const uint pg_s    = entry & 0xFFFFu;
    const uint tok_pg  = log_tok & 31u;
    const ulong row    = ((ulong)pg_s * p.Hkv + h) * 32ul + tok_pg;
    device uchar* kdst_raw = slabs.k_slab[sidx] + row * elem_bytes;
    device uchar* vdst_raw = slabs.v_slab[sidx] + row * elem_bytes;
    device half2* ksbd     = (FC_QWEN_KV_BITS != 16u) ? (slabs.ks_slab[sidx] + row * n_sb) : nullptr;
    device half2* vsbd     = (FC_QWEN_KV_BITS != 16u) ? (slabs.vs_slab[sidx] + row * n_sb) : nullptr;

    if (FC_QWEN_KV_BITS == 16u) {
        device half* kdst = (device half*)kdst_raw;
        device half* vdst = (device half*)vdst_raw;
        for (uint i = 0; i < n_vec; i++) {
            uint idx = i * 32u + lane;
            if (idx < p.D) {
                kdst[idx] = f32_to_f16_clamped(kv[i]);
                vdst[idx] = f32_to_f16_clamped(vv[i]);
            }
        }
    } else {
        const uint n_grp = min(p.D >> 6, 4u);
        const float QMAX = (FC_QWEN_KV_BITS == 8u) ? 255.0f : 15.0f;
        for (uint g = 0; g < n_grp; g++) {
            // Quantize K group g (64 elements) against the half2(scale, min) values as stored.
            float ka = clamp_f16_f32(kv[2u * g]);
            float kb = clamp_f16_f32(kv[2u * g + 1u]);
            float kmn = simd_min(min(ka, kb));
            float kmx = simd_max(max(ka, kb));
            half kmn_h = f32_to_f16_clamped(kmn);
            float kmn_q = float(kmn_h);
            float krng = max(0.0f, kmx - kmn_q);
            half fs_kh = f32_to_f16_clamped((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
            float fs_kq = float(fs_kh);
            float inv_k = (fs_kq > 0.0f && is_finite_f32(fs_kq)) ? (1.0f / fs_kq) : 0.0f;
            if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
            uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
            uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
            if (FC_QWEN_KV_BITS == 8u) {
                kdst_raw[(2u * g) * 32u + lane]      = uchar(qk0);
                kdst_raw[(2u * g + 1u) * 32u + lane] = uchar(qk1);
            } else {
                kdst_raw[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
            }

            // Quantize V group g
            float va = clamp_f16_f32(vv[2u * g]);
            float vb = clamp_f16_f32(vv[2u * g + 1u]);
            float vmn = simd_min(min(va, vb));
            float vmx = simd_max(max(va, vb));
            half vmn_h = f32_to_f16_clamped(vmn);
            float vmn_q = float(vmn_h);
            float vrng = max(0.0f, vmx - vmn_q);
            half fs_vh = f32_to_f16_clamped((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
            float fs_vq = float(fs_vh);
            float inv_v = (fs_vq > 0.0f && is_finite_f32(fs_vq)) ? (1.0f / fs_vq) : 0.0f;
            if (lane == 0u) vsbd[g] = half2(fs_vh, vmn_h);
            uint qv0 = uint(clamp(rint((va - vmn_q) * inv_v), 0.0f, QMAX));
            uint qv1 = uint(clamp(rint((vb - vmn_q) * inv_v), 0.0f, QMAX));
            if (FC_QWEN_KV_BITS == 8u) {
                vdst_raw[(2u * g) * 32u + lane]      = uchar(qv0);
                vdst_raw[(2u * g + 1u) * 32u + lane] = uchar(qv1);
            } else {
                vdst_raw[g * 32u + lane] = uchar(qv0 | (qv1 << 4u));
            }
        }
    }
}

// ============================================================================
// Paged winning-path KV compaction (KV16/KV8/KV4; <= 16)
// Grid: (Hkv, 1, 1), TG: (32, 1, 1) (any TG width works)
// In-place copy is safe because path[] is strictly increasing with path[j] >= j.
// ============================================================================
kernel void qwen_kv_compact_paged_unified(
    constant KvSlabTableRW&    slabs           [[buffer(0)]],
    const device uint*         phys_page_table [[buffer(1)]],
    constant PathReplayParams& pr              [[buffer(2)]],
    uint  hkv                                  [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  tg_size                              [[threads_per_threadgroup]]
) {
    const uint Hkv     = pr.Hkv;
    const uint D       = pr.D;
    const uint kv_bits = pr.kv_bits;
    const uint pre_pos = pr.pre_pos;
    const uint n_len   = min(pr.len, 16u);
    if (hkv >= Hkv) return;

    const uint bytes_per_row = (kv_bits == 16u) ? (D * 2u)
                             : ((kv_bits == 8u) ? D : (D >> 1));
    const uint n_u4 = bytes_per_row >> 4;
    const uint n_sb = D >> 6;

    for (uint j = 0u; j < n_len; ++j) {
        const uint src = pr.path[j];
        if (src == j) continue;

        const uint d_tok   = pre_pos + j;
        const uint s_tok   = pre_pos + src;
        const uint d_entry = phys_page_table[d_tok >> 5];
        const uint s_entry = phys_page_table[s_tok >> 5];
        const uint d_sidx  = kv_slab_idx(d_entry);
        const uint s_sidx  = kv_slab_idx(s_entry);
        const ulong d_row  = ((ulong)(d_entry & 0xFFFFu) * Hkv + hkv) * 32ul + (d_tok & 31u);
        const ulong s_row  = ((ulong)(s_entry & 0xFFFFu) * Hkv + hkv) * 32ul + (s_tok & 31u);

        const device uint4* sk = (const device uint4*)(slabs.k_slab[s_sidx] + s_row * bytes_per_row);
        const device uint4* sv = (const device uint4*)(slabs.v_slab[s_sidx] + s_row * bytes_per_row);
        device uint4*       dk = (device uint4*)(slabs.k_slab[d_sidx] + d_row * bytes_per_row);
        device uint4*       dv = (device uint4*)(slabs.v_slab[d_sidx] + d_row * bytes_per_row);
        for (uint i = tid; i < n_u4; i += tg_size) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        if (kv_bits != 16u) {
            const device half2* sks = slabs.ks_slab[s_sidx] + s_row * n_sb;
            const device half2* svs = slabs.vs_slab[s_sidx] + s_row * n_sb;
            device half2*       dks = slabs.ks_slab[d_sidx] + d_row * n_sb;
            device half2*       dvs = slabs.vs_slab[d_sidx] + d_row * n_sb;
            for (uint i = tid; i < n_sb; i += tg_size) {
                dks[i] = sks[i];
                dvs[i] = svs[i];
            }
        }
    }
}
