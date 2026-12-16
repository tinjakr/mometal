// Companion precompiled Metal 3.0 shader library for BlockGraphModel Gate 2 features:
//   1. Universal Quest Query-Aware Block-Sparse Decode (arbitrary Dh <= 256, GQA <= 32, KV16/KV8/KV4)
//   2. Universal Speculative Decoding Helpers:
//      - Tree-position K/V RoPE + paged KV store (block_kv_prep_tree)
//      - Paged KV winning-branch path compaction (block_kv_compact_path)
//      - Hybrid ShortConv speculative verify with exact O(1) rollback (block_short_conv_spec / rollback)
//   3. Zero-Wire Dynamic-INT8 ANE-Split row-major FP16 -> FP32 branch accumulation
//
// Compiled as non-embedded companion block_gate2_m30.metallib (zero embedded __DATA,__const growth).

#include <metal_stdlib>
#include "mometal_fc.h"
#include "mometal_abi.h"
#include "mometal_math.h"
#include "core/kv_codec.h"

using namespace metal;

constant uint FC_G2_KV_BITS [[function_constant(FC_KV_BITS)]];
constant bool FC_G2_PLUS1   [[function_constant(FC_NORM_PLUS_ONE)]];

// ============================================================================
// Parameter Structs (16-byte aligned, matched identically in block_graph_model.mm)
// ============================================================================

struct BlockQuestParams {
    uint kv_len;
    uint Hq;
    uint Hkv;
    uint Dh;
    uint M;
    uint start_page;
    uint end_page;
    uint total_pages;
    uint sink_pages;
    uint recent_start_page;
    uint budget_pages;
    uint max_active_pages;
    uint score_stride;
    uint gqa;
    uint pad0;
    uint pad1;
};

struct BlockTreePrepParams {
    uint  M;
    uint  H;
    uint  Dh;
    uint  rope_angles;
    uint  start_pos;
    uint  rope_kind;
    uint  flags; // bit 0: QK-norm; bit 1: bias
    float eps;
    float neg_log2_theta;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct BlockKvCompactParams {
    uint Hkv;
    uint Dh;
    uint dst_start;
    uint count;
    uint src_pos[16];
};

struct BlockConvSpecParams {
    uint M;
    uint D;
    uint L;
    uint has_bias;
    uint acc_tokens;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct BlockAneAddParams {
    uint M;
    uint H;
    uint stride_half;
    uint add_mode; // 0 = overwrite dst, 1 = dst += float(src)
};

inline float g2_norm_w(const device ushort* w, uint idx) {
    const float v = bf16_to_f32(w[idx]);
    return (is_function_constant_defined(FC_G2_PLUS1) && FC_G2_PLUS1) ? (1.0f + v) : v;
}

inline uint g2_float_to_desc_key(float x) {
    if (!is_finite_f32(x)) return 0xFFFFFFFFu;
    const uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x7FFFFFFFu;
    return ((u & 0x80000000u) != 0u) ? u : (u ^ 0x7FFFFFFFu);
}

// ============================================================================
// 1. Universal Quest Block-Sparse Decode (arbitrary Dh <= 256, GQA <= 32, KV16/8/4)
// ============================================================================

// Build per-page per-dimension (min, max) bounds for logical pages [start_page, end_page).
// Grid: (Hkv, end_page - start_page, 1), TG: (256, 1, 1)
kernel void block_quest_build_bounds(
    device half2*               k_bounds        [[buffer(0)]],
    constant BlockQuestParams&  p               [[buffer(1)]],
    constant KvSlabTableRO&     slabs           [[buffer(2)]],
    const device uint*          phys_page_table [[buffer(3)]],
    uint2 tgid                                  [[threadgroup_position_in_grid]],
    uint  tid                                   [[thread_index_in_threadgroup]]
) {
    const uint hkv = tgid.x;
    const uint pg  = p.start_page + tgid.y;
    const uint d   = tid;
    if (hkv >= p.Hkv || pg >= p.end_page || d >= p.Dh) return;

    const uint kb = pg * 32u;
    const uint k_lim = (p.kv_len > kb) ? min(32u, p.kv_len - kb) : 0u;
    const ulong out_idx = ((ulong)pg * p.Hkv + hkv) * (ulong)p.Dh + d;
    if (k_lim == 0u) {
        k_bounds[out_idx] = half2(0.0h, 0.0h);
        return;
    }

    const uint entry = phys_page_table[pg];
    const uint sidx  = kv_slab_idx(entry);
    const uint pg_s  = kv_slot_idx(entry);
    const uint kv_bits = is_function_constant_defined(FC_G2_KV_BITS) ? FC_G2_KV_BITS : 16u;
    const ulong elem_bytes = (ulong)kv_row_bytes(p.Dh, kv_bits);
    const ulong n_grp = (ulong)(p.Dh >> 6u);
    const device uchar* kc  = slabs.k_slab[sidx];
    const device half2* ksb = (kv_bits != 16u) ? slabs.ks_slab[sidx] : nullptr;
    const ulong row_base = ((ulong)pg_s * p.Hkv + hkv) * 32ul;

    float mn = INFINITY;
    float mx = -INFINITY;
    #pragma clang loop unroll_count(4)
    for (uint k = 0u; k < k_lim; ++k) {
        const ulong row = row_base + (ulong)k;
        float v;
        if (kv_bits == 16u) {
            v = float(((const device half*)(kc + row * elem_bytes))[d]);
        } else if (kv_bits == 8u) {
            const float2 sb = float2(ksb[row * n_grp + (d >> 6u)]);
            v = fma(float(kc[row * elem_bytes + d]), sb.x, sb.y);
        } else {
            const float2 sb = float2(ksb[row * n_grp + (d >> 6u)]);
            const uint grp = d >> 6u;
            const uint off = d & 63u;
            const uchar b = kc[row * elem_bytes + grp * 32u + (off & 31u)];
            const uint qv = (off < 32u) ? (b & 0x0Fu) : (b >> 4u);
            v = fma(float(qv), sb.x, sb.y);
        }
        mn = min(mn, v);
        mx = max(mx, v);
    }
    k_bounds[out_idx] = half2(clamp_f16(mn), clamp_f16(mx));
}

// Score middle pages [sink_pages, recent_start_page) across arbitrary Dh <= 256 and GQA <= 32.
// page_scores layout: [Hkv * (gqa + 1), score_stride]
// Grid: (Hkv, min(ceil_div(n_mid, 8), 16), 1), TG: (256, 1, 1)
kernel void block_quest_score_pages(
    const device float*        q_in        [[buffer(0)]],
    const device half2*        k_bounds    [[buffer(1)]],
    device float*              page_scores [[buffer(2)]],
    constant BlockQuestParams& p           [[buffer(3)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint2 n_tg                             [[threadgroups_per_grid]],
    uint  tid                              [[thread_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sg                               [[simdgroup_index_in_threadgroup]]
) {
    const uint hkv = tgid.x;
    if (p.Hkv == 0u || hkv >= p.Hkv || p.Dh == 0u) return;

    const uint gqa = min(32u, max(1u, p.gqa));
    const uint n_mid = (p.recent_start_page > p.sink_pages) ? (p.recent_start_page - p.sink_pages) : 0u;
    if (n_mid == 0u) return;

    const uint y_stride = max(1u, n_tg.y) * 8u;
    const uint score_rows = gqa + 1u;
    threadgroup half2 sQ[8][256]; // 8 KiB

    for (uint hl0 = 0u; hl0 < gqa; hl0 += 8u) {
        const uint chunk_h = min(8u, gqa - hl0);
        if (tid < p.Dh) {
            for (uint hi_loc = 0u; hi_loc < chunk_h; ++hi_loc) {
                const uint qh = hkv * p.gqa + hl0 + hi_loc;
                float lo = INFINITY;
                float hi = -INFINITY;
                for (uint t = 0u; t < p.M; ++t) {
                    const float qv = q_in[((ulong)t * p.Hq + qh) * p.Dh + tid];
                    lo = min(lo, qv);
                    hi = max(hi, qv);
                }
                sQ[hi_loc][tid] = half2(clamp_f16(lo), clamp_f16(hi));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tgid.y * 8u + sg; idx < n_mid; idx += y_stride) {
            const uint pg = p.sink_pages + idx;
            const device half2* kbp = k_bounds + ((ulong)pg * p.Hkv + hkv) * p.Dh;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint d = lane; d < p.Dh; d += 32u) {
                const half2 kb = kbp[d];
                const float kmn = float(kb.x);
                const float kmx = float(kb.y);
                for (uint hi_loc = 0u; hi_loc < chunk_h; ++hi_loc) {
                    const half2 qb = sQ[hi_loc][d];
                    const float ql = float(qb.x);
                    const float qh = float(qb.y);
                    acc[hi_loc] += max(max(qh * kmx, qh * kmn), max(ql * kmx, ql * kmn));
                }
            }
            for (uint hi_loc = 0u; hi_loc < chunk_h; ++hi_loc) {
                const float s_hl = simd_sum(acc[hi_loc]);
                if (lane == 0u && pg < p.score_stride) {
                    page_scores[((ulong)hkv * score_rows + (hl0 + hi_loc)) * p.score_stride + pg] = s_hl;
                }
            }
        }
        if (hl0 + 8u < gqa) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 4-pass 256-bin radix top-K selector per KV head -> sorted ascending active_pages[hkv, 0..cnt-1].
// Grid: (Hkv, 1, 1), TG: (256, 1, 1)
kernel void block_quest_select_topk(
    device float*              page_scores   [[buffer(0)]],
    device uint*               active_pages  [[buffer(1)]],
    device uint*               active_counts [[buffer(2)]],
    constant BlockQuestParams& p             [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint hkv = tgid;
    if (p.Hkv == 0u || hkv >= p.Hkv) return;

    const uint gqa = min(32u, max(1u, p.gqa));
    const uint score_rows = gqa + 1u;
    const uint pg_lo = p.sink_pages;
    const uint pg_hi = min(p.recent_start_page, min(p.total_pages, min(p.score_stride, 8192u)));
    const uint n_rec = (p.total_pages > p.recent_start_page) ? (p.total_pages - p.recent_start_page) : 0u;
    uint K_mid = (p.budget_pages > p.sink_pages + n_rec) ? (p.budget_pages - p.sink_pages - n_rec) : 0u;
    const uint n_mid = (pg_hi > pg_lo) ? (pg_hi - pg_lo) : 0u;
    if (K_mid > n_mid) K_mid = n_mid;

    threadgroup float       sMaxH[32];
    threadgroup float       sRedF[8];
    threadgroup uint        sRedU[8];
    threadgroup uint        sCut[3];
    threadgroup atomic_uint sBits[256];
    threadgroup atomic_uint sTaken;

    // 1. Per-head max over middle pages.
    for (uint hl = 0u; hl < gqa; ++hl) {
        float mx = -INFINITY;
        const ulong row_base = ((ulong)hkv * score_rows + hl) * p.score_stride;
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            const float sc = page_scores[row_base + pg];
            if (is_finite_f32(sc)) mx = max(mx, sc);
        }
        const float sm = simd_max(mx);
        if (lane == 0u) sRedF[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = simd_max((lane < 8u) ? sRedF[lane] : -INFINITY);
            if (lane == 0u) sMaxH[hl] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Combined score = max_hl (score_hl - max_hl) converted to descending uint key.
    const bool use_reg = (n_mid <= 4096u);
    uint k_reg[16];
    uint n_own = 0u;
    device uint* comb_u = (device uint*)(page_scores + ((ulong)hkv * score_rows + gqa) * p.score_stride);
    if (use_reg) {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            for (uint hl = 0u; hl < gqa; ++hl) {
                const float sc = page_scores[((ulong)hkv * score_rows + hl) * p.score_stride + pg];
                const float mh = sMaxH[hl];
                if (is_finite_f32(sc) && is_finite_f32(mh)) c = max(c, sc - mh);
            }
            k_reg[n_own++] = g2_float_to_desc_key(c);
        }
    } else {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            for (uint hl = 0u; hl < gqa; ++hl) {
                const float sc = page_scores[((ulong)hkv * score_rows + hl) * p.score_stride + pg];
                const float mh = sMaxH[hl];
                if (is_finite_f32(sc) && is_finite_f32(mh)) c = max(c, sc - mh);
            }
            comb_u[pg] = g2_float_to_desc_key(c);
        }
    }

    // 3. 256-bin radix histogram selection (1 to 4 passes, MSB first).
    uint strict_lt    = 0u;
    uint tie_hi       = 0xFFFFFFFFu;
    bool exact_no_tie = false;
    if (K_mid > 0u && K_mid < n_mid) {
        uint prefix     = 0u;
        uint match_mask = 0u;
        uint rem_k      = K_mid;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    const uint kv = k_reg[j];
                    if ((kv & match_mask) == prefix) {
                        atomic_fetch_add_explicit(&sBits[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    const uint kv = comb_u[pg];
                    if ((kv & match_mask) == prefix) {
                        atomic_fetch_add_explicit(&sBits[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint h  = atomic_load_explicit(&sBits[tid], memory_order_relaxed);
            const uint ex = simd_prefix_exclusive_sum(h);
            const uint st = simd_sum(h);
            if (lane == 0u) sRedU[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) sg_off += sRedU[s];
            const uint excl = sg_off + ex;
            const uint incl = excl + h;
            if (excl < rem_k && incl >= rem_k) {
                sCut[0] = prefix | (tid << shift);
                sCut[1] = rem_k - excl;
                sCut[2] = (incl == rem_k) ? 2u : ((pass == 3u) ? 1u : 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint next_prefix = sCut[0];
            const uint next_rem    = sCut[1];
            const uint done_mode   = sCut[2];
            if (done_mode == 2u) {
                const uint low_mask = (shift == 0u) ? 0u : ((1u << shift) - 1u);
                strict_lt    = next_prefix;
                tie_hi       = next_prefix | low_mask;
                exact_no_tie = true;
                break;
            } else if (done_mode == 1u) {
                strict_lt    = next_prefix;
                tie_hi       = next_prefix;
                exact_no_tie = false;
                break;
            } else {
                prefix     = next_prefix;
                rem_k      = next_rem;
                match_mask |= (0xFFu << shift);
            }
        }
    }

    // 4. Mark sink, recent, and top-K_mid middle pages in 8192-bit bitmask.
    atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sTaken, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sink_lim = min(p.sink_pages, min(p.total_pages, 8192u));
    for (uint pg = tid; pg < sink_lim; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
    }
    const uint rec_lim = min(p.total_pages, 8192u);
    for (uint pg = p.recent_start_page + tid; pg < rec_lim; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
    }
    if (K_mid > 0u) {
        if (K_mid == n_mid) {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
            }
        } else if (exact_no_tie) {
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    if (k_reg[j] <= tie_hi) {
                        const uint pg = pg_lo + tid + j * 256u;
                        if (pg < 8192u) atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    if (comb_u[pg] <= tie_hi && pg < 8192u) {
                        atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
        } else {
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    if (k_reg[j] < strict_lt) {
                        const uint pg = pg_lo + tid + j * 256u;
                        const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                        if (taken_slot < K_mid && pg < 8192u) {
                            atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    if (comb_u[pg] < strict_lt) {
                        const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                        if (taken_slot < K_mid && pg < 8192u) {
                            atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&sTaken, memory_order_relaxed) < K_mid) {
                if (use_reg) {
                    for (uint j = 0u; j < n_own; ++j) {
                        if (k_reg[j] == strict_lt) {
                            if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                            const uint pg = pg_lo + tid + j * 256u;
                            const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                            if (taken_slot < K_mid && pg < 8192u) {
                                atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
                            }
                        }
                    }
                } else {
                    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                        if (comb_u[pg] == strict_lt) {
                            if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                            const uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                            if (taken_slot < K_mid && pg < 8192u) {
                                atomic_fetch_or_explicit(&sBits[pg >> 5u], 1u << (pg & 31u), memory_order_relaxed);
                            }
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Compact bitmask into ascending active_pages[hkv, 0..cnt-1].
    const uint w = atomic_load_explicit(&sBits[tid], memory_order_relaxed);
    const uint c = popcount(w);
    const uint sg_ex  = simd_prefix_exclusive_sum(c);
    const uint sg_tot = simd_sum(c);
    if (lane == 0u) sRedU[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint s = 0u; s < sg; ++s) sg_off += sRedU[s];
    uint out_pos = sg_off + sg_ex;
    const ulong out_base = (ulong)hkv * p.max_active_pages;
    uint cur_w = w;
    while (cur_w != 0u) {
        const uint b = ctz(cur_w);
        if (out_pos < p.max_active_pages) active_pages[out_base + out_pos] = tid * 32u + b;
        ++out_pos;
        cur_w &= (cur_w - 1u);
    }
    if (tid == 255u) {
        active_counts[hkv] = min(out_pos, p.max_active_pages);
    }
}

// ============================================================================
// 2. Speculative Tree K/V RoPE Prep & Winning-Branch KV Path Compaction
// ============================================================================

inline void g2_apply_rope(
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
        const float inv_rot_2 = 1.0f / float(angles);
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

inline void g2_quant_kv_group(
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

// K/V prep for Wide-DAG tree nodes: applies RoPE at tree_pos[row] while writing KV to logical slot start_pos + row.
// Grid: (Hkv, M, 1), TG: (32, 1, 1)
kernel void block_kv_prep_tree(
    const device float*           k_in            [[buffer(0)]],
    const device float*           v_in            [[buffer(1)]],
    const device ushort*          k_norm          [[buffer(2)]],
    const device ushort*          k_bias          [[buffer(3)]],
    const device ushort*          v_bias          [[buffer(4)]],
    constant KvSlabTableRW&       slabs           [[buffer(5)]],
    const device uint*            phys_page_table [[buffer(6)]],
    const device uint*            tree_pos        [[buffer(7)]],
    constant BlockTreePrepParams& p               [[buffer(8)]],
    uint2 tgid                                    [[threadgroup_position_in_grid]],
    uint  lane                                    [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint row_idx = tgid.y;
    if (h >= p.H || row_idx >= p.M) return;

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
            if (idx < p.Dh) kv[i] = kv[i] * inv_rms * g2_norm_w(k_norm, idx);
        }
    }

    threadgroup float tg_v[256];
    g2_apply_rope(kv, p.Dh, p.rope_angles, p.rope_kind, p.neg_log2_theta, tree_pos[row_idx], lane, tg_v);

    const uint log_tok = p.start_pos + row_idx;
    const uint entry  = phys_page_table[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx   = kv_slab_idx(entry);
    const uint pg_s   = kv_slot_idx(entry);
    const uint tok_pg = log_tok & MOMETAL_KV_PAGE_MASK;
    const ulong row   = ((ulong)pg_s * p.H + h) * 32ul + tok_pg;

    const uint kv_bits = is_function_constant_defined(FC_G2_KV_BITS) ? FC_G2_KV_BITS : 16u;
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
            g2_quant_kv_group(kv[2u * g], kv[2u * g + 1u], QMAX, kv_bits, g, lane, kdst_raw, ksbd);
            g2_quant_kv_group(vv[2u * g], vv[2u * g + 1u], QMAX, kv_bits, g, lane, vdst_raw, vsbd);
        }
    }
}

// Compact winning Wide-DAG tree path slots src_pos[i] -> dst_start + i (monotonic: dst_start + i <= src_pos[i]).
// Grid: (Hkv, 1, 1), TG: (256, 1, 1)
kernel void block_kv_compact_path(
    constant KvSlabTableRW&        slabs           [[buffer(0)]],
    const device uint*             phys_page_table [[buffer(1)]],
    constant BlockKvCompactParams& p               [[buffer(2)]],
    uint hkv [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (hkv >= p.Hkv || p.count == 0u) return;
    const uint kv_bits = is_function_constant_defined(FC_G2_KV_BITS) ? FC_G2_KV_BITS : 16u;
    const ulong elem_bytes = (ulong)kv_row_bytes(p.Dh, kv_bits);
    const ulong n_grp = (ulong)(p.Dh >> 6u);
    const uint lim = min(p.count, 16u);

    for (uint i = 0u; i < lim; ++i) {
        const uint dst_tok = p.dst_start + i;
        const uint src_tok = p.src_pos[i];
        if (src_tok != dst_tok) {
            const uint se = phys_page_table[src_tok >> MOMETAL_KV_PAGE_SHIFT];
            const uint de = phys_page_table[dst_tok >> MOMETAL_KV_PAGE_SHIFT];
            const uint ss = kv_slab_idx(se);
            const uint ds = kv_slab_idx(de);
            const ulong srow = ((ulong)kv_slot_idx(se) * p.Hkv + hkv) * 32ul + (src_tok & MOMETAL_KV_PAGE_MASK);
            const ulong drow = ((ulong)kv_slot_idx(de) * p.Hkv + hkv) * 32ul + (dst_tok & MOMETAL_KV_PAGE_MASK);

            if (kv_bits == 16u) {
                if (tid < p.Dh) {
                    ((device half*)(slabs.k_slab[ds] + drow * elem_bytes))[tid] =
                        ((const device half*)(slabs.k_slab[ss] + srow * elem_bytes))[tid];
                    ((device half*)(slabs.v_slab[ds] + drow * elem_bytes))[tid] =
                        ((const device half*)(slabs.v_slab[ss] + srow * elem_bytes))[tid];
                }
            } else {
                const uint b_lim = (kv_bits == 8u) ? p.Dh : (p.Dh >> 1u);
                if (tid < b_lim) {
                    slabs.k_slab[ds][drow * elem_bytes + tid] = slabs.k_slab[ss][srow * elem_bytes + tid];
                    slabs.v_slab[ds][drow * elem_bytes + tid] = slabs.v_slab[ss][srow * elem_bytes + tid];
                }
                if (tid < n_grp) {
                    slabs.ks_slab[ds][drow * n_grp + tid] = slabs.ks_slab[ss][srow * n_grp + tid];
                    slabs.vs_slab[ds][drow * n_grp + tid] = slabs.vs_slab[ss][srow * n_grp + tid];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ============================================================================
// 3. Hybrid ShortConv Speculative Verify + Exact O(1) State Rollback (LFM3)
// ============================================================================

// Saves pre-spec conv_state -> saved_state, runs causal ShortConv for M tokens,
// records uv_tape[t, d] = b * x, and updates conv_state to post-M.
// Grid (threads): (D, 1, 1), TG: (256, 1, 1)
kernel void block_short_conv_spec(
    const device float*           bcx         [[buffer(0)]],
    const device ushort*          conv_w      [[buffer(1)]],
    const device ushort*          conv_bias   [[buffer(2)]],
    device float*                 conv_state  [[buffer(3)]],
    device float*                 saved_state [[buffer(4)]],
    device float*                 uv_tape     [[buffer(5)]],
    device half*                  out_f16     [[buffer(6)]],
    constant BlockConvSpecParams& p           [[buffer(7)]],
    uint d                                    [[thread_position_in_grid]]
) {
    const uint D = p.D;
    if (d >= D || p.M == 0u || p.L == 0u) return;
    const ulong stride_bcx = (ulong)D * 3ul;
    const float bias = (p.has_bias != 0u) ? bf16_to_f32(conv_bias[d]) : 0.0f;
    const uint L = min(p.L, 16u);
    const uint K = L - 1u;

    float w[16], s[16];
    const device ushort* wp = conv_w + (ulong)d * L;
    for (uint k = 0u; k < L; ++k) w[k] = bf16_to_f32(wp[k]);
    for (uint k = 0u; k < K; ++k) {
        const float sv = conv_state[(ulong)k * D + d];
        s[k] = sv;
        saved_state[(ulong)k * D + d] = sv;
    }

    for (uint t = 0u; t < p.M; ++t) {
        const ulong row = (ulong)t * stride_bcx + d;
        const float bv = bcx[row], cv = bcx[row + D], xv = bcx[row + 2ul * D];
        const float uv = bv * xv;
        uv_tape[(ulong)t * D + d] = uv;
        float acc = bias;
        for (uint k = 0u; k < K; ++k) acc = fma(s[k], w[k], acc);
        acc = fma(uv, w[K], acc);
        out_f16[(ulong)t * D + d] = clamp_f16(cv * acc);
        for (uint k = 0u; k + 1u < K; ++k) s[k] = s[k + 1u];
        if (K > 0u) s[K - 1u] = uv;
    }

    for (uint k = 0u; k < K; ++k) {
        conv_state[(ulong)k * D + d] = s[k];
    }
}

// Reconstruct exact conv_state after p.acc_tokens accepted tokens from (saved_state, uv_tape).
// Grid (threads): (D, 1, 1), TG: (256, 1, 1)
kernel void block_short_conv_rollback(
    const device float*           saved_state [[buffer(0)]],
    const device float*           uv_tape     [[buffer(1)]],
    device float*                 conv_state  [[buffer(2)]],
    constant BlockConvSpecParams& p           [[buffer(3)]],
    uint d                                    [[thread_position_in_grid]]
) {
    const uint D = p.D;
    if (d >= D || p.L <= 1u) return;
    const uint K = min(p.L, 16u) - 1u;
    const int acc = int(p.acc_tokens);
    for (uint k = 0u; k < K; ++k) {
        const int idx = acc - int(K) + int(k);
        float val;
        if (idx < 0) {
            val = saved_state[(ulong)uint(idx + int(K)) * D + d];
        } else {
            val = uv_tape[(ulong)uint(idx) * D + d];
        }
        conv_state[(ulong)k * D + d] = val;
    }
}

// ============================================================================
// 4. ANE-Split Row-Major FP16 -> FP32 Branch Accumulator
// ============================================================================

// Grid (threads): (H, M, 1), TG: (min(256, H), 1, 1)
kernel void block_add_rowmajor_f16_to_f32(
    const device half*          ane_out [[buffer(0)]],
    device float*               dst_f32 [[buffer(1)]],
    constant BlockAneAddParams& p       [[buffer(2)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    if (gid.x >= p.H || gid.y >= p.M) return;
    const float v = float(ane_out[(ulong)gid.y * p.stride_half + gid.x]);
    const ulong di = (ulong)gid.y * p.H + gid.x;
    dst_f32[di] = (p.add_mode != 0u) ? (dst_f32[di] + v) : v;
}

// ============================================================================
// 5. Gate 3 Companion Kernels:
//    - Attention Output Gate Q-prep (de-interleave [Q, Z] + Q-norm + RoPE/MRoPE)
//    - Extended K/V prep (3D MRoPE + signed rope_offset + paged KV16/8/4)
//    - Batched Attention Output Gate apply (FP16 *= sigmoid(Z))
//    - Vision embedding scatter (FP32)
//    - Batched GDN prework & recurrence (slot-indexed conv_state + BF16-SR/FP32 ssm_state)
// ============================================================================

struct BlockQGatePrepParams {
    uint  M;
    uint  H;                 // Hq for Q-prep, Hkv for KV-prep
    uint  Dh;
    uint  rope_angles;
    uint  start_pos;
    uint  rope_kind;         // 0=NEOX_FULL, 1=NEOX_PARTIAL, 2=ZERO_TAIL_PARTIAL, 3=INTERLEAVED
    uint  flags;             // bit 0: has_qk_norm, bit 1: has_bias, bit 2: mrope_interleaved
    uint  pos_mode;          // 0=start_pos+t+rope_offset, 1=3D MRoPE pos3d[t*3], 2=row_pos[t]+rope_offset
    float eps;
    float neg_log2_theta;
    int   rope_offset;       // signed MRoPE rope_delta for post-vision decode
    uint  mrope_sec0;
    uint  mrope_sec1;
    uint  mrope_sec2;
    uint  pad1;
    uint  pad2;
};

struct BlockApplyGateParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct BlockScatterEmbedParams {
    uint count;
    uint D;
    uint pad0;
    uint pad1;
};

struct BlockGdnBatchParams {
    uint  B;
    uint  Hk;
    uint  Hv;
    uint  Dk;
    uint  Dv;
    uint  C;
    uint  conv_slot_stride;  // elements (float) per slot = 3 * C
    uint  ssm_slot_stride;   // elements (ushort or float) per slot = Hv * Dv * Dk
    float eps;
    uint  state_f32;         // 0 = BF16-SR state, 1 = FP32 state
    uint  pad0;
    uint  pad1;
};

inline float g3_rope_pos_for_angle(
    uint j,
    int  pos_scalar,
    const device int* pos3d_row,
    bool use_mrope,
    bool mrope_interleaved,
    uint sec0,
    uint sec1,
    uint sec2
) {
    if (!use_mrope) return float(pos_scalar);
    if (mrope_interleaved) {
        if (sec0 == 0u && sec1 == 0u && sec2 == 0u) {
            return float(pos3d_row[j % 3u]);
        }
        const uint rem = j % 3u;
        if (rem == 1u && j < sec1 * 3u) return float(pos3d_row[1]);
        if (rem == 2u && j < sec2 * 3u) return float(pos3d_row[2]);
        return float(pos3d_row[0]);
    }
    if (j < sec0) return float(pos3d_row[0]);
    if (j < sec0 + sec1) return float(pos3d_row[1]);
    return float(pos3d_row[2]);
}

inline void g3_apply_rope_ex(
    thread float (&v)[8],
    uint  Dh,
    uint  rope_angles,
    uint  rope_kind,
    float neg_log2_theta,
    int   pos_scalar,
    const device int* pos3d_row,
    bool  use_mrope,
    bool  mrope_interleaved,
    uint  sec0,
    uint  sec1,
    uint  sec2,
    uint  lane,
    threadgroup float* tg_v
) {
    const uint half_d = Dh >> 1u;
    const uint angles = (rope_angles == 0u || rope_angles > half_d) ? half_d : rope_angles;
    const uint n_vec  = min((Dh + 31u) >> 5u, 8u);

    if (rope_kind == 3u) {
        const float inv_rot_2 = 1.0f / float(angles);
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            const uint j   = idx >> 1u;
            const float x  = v[i];
            const float partner = simd_shuffle_xor(x, 1);
            if (j < angles && idx < Dh) {
                const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_rot_2));
                const float pf = g3_rope_pos_for_angle(j, pos_scalar, pos3d_row, use_mrope, mrope_interleaved, sec0, sec1, sec2);
                float c;
                const float s = sincos(pf * inv_freq, c);
                const float x0 = ((lane & 1u) == 0u) ? x : partner;
                const float x1 = ((lane & 1u) == 0u) ? partner : x;
                v[i] = ((lane & 1u) == 0u) ? fma(x0, c, -x1 * s) : fma(x1, c, x0 * s);
            }
        }
        return;
    }

    const bool full_stride = (rope_kind == 0u || rope_kind == 2u || angles == half_d);
    if (full_stride && (half_d & 31u) == 0u) {
        const uint half_vecs = half_d >> 5u;
        const float inv_dh_2 = 2.0f / float(Dh);
        for (uint b = 0u; b < half_vecs; ++b) {
            const uint j = b * 32u + lane;
            if (j < angles) {
                const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_dh_2));
                const float pf = g3_rope_pos_for_angle(j, pos_scalar, pos3d_row, use_mrope, mrope_interleaved, sec0, sec1, sec2);
                float c;
                const float s = sincos(pf * inv_freq, c);
                const float x0 = v[b];
                const float x1 = v[b + half_vecs];
                v[b]             = fma(x0, c, -x1 * s);
                v[b + half_vecs] = fma(x1, c,  x0 * s);
            }
        }
        return;
    }

    if (!full_stride && (angles & 31u) == 0u) {
        const uint rot_vecs = angles >> 5u;
        const float inv_rot_2 = 1.0f / float(angles);
        for (uint b = 0u; b < rot_vecs; ++b) {
            const uint j = b * 32u + lane;
            const float inv_freq = exp2(neg_log2_theta * (float(j) * inv_rot_2));
            const float pf = g3_rope_pos_for_angle(j, pos_scalar, pos3d_row, use_mrope, mrope_interleaved, sec0, sec1, sec2);
            float c;
            const float s = sincos(pf * inv_freq, c);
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
            const float pf = g3_rope_pos_for_angle(j, pos_scalar, pos3d_row, use_mrope, mrope_interleaved, sec0, sec1, sec2);
            float c;
            const float s = sincos(pf * inv_freq, c);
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

// De-interleaves q_gate_raw [M, Hq, 2*Dh] -> q_out [M, Hq, Dh] (Q-norm + RoPE/MRoPE) + z_gate_out [M, Hq, Dh].
// Grid: (Hq, M, 1), TG: (32, 1, 1)
kernel void block_q_gate_prep(
    const device float*            q_gate_raw [[buffer(0)]],
    const device ushort*           q_norm     [[buffer(1)]],
    device float*                  q_out      [[buffer(2)]],
    device float*                  z_gate_out [[buffer(3)]],
    const device int*              pos_aux    [[buffer(4)]], // pos3d [M, 3] if pos_mode==1, row_pos [M] if pos_mode==2, dummy if 0
    constant BlockQGatePrepParams& p          [[buffer(5)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint  lane                                [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.H || t >= p.M) return;

    const device float* src = q_gate_raw + ((ulong)t * p.H + h) * (2ul * p.Dh);
    device float* qdst      = q_out      + ((ulong)t * p.H + h) * p.Dh;
    device float* gdst      = z_gate_out + ((ulong)t * p.H + h) * p.Dh;
    const bool has_norm     = (p.flags & 1u) != 0u;
    const bool mrope_inter  = (p.flags & 4u) != 0u;
    const uint n_vec        = min((p.Dh + 31u) >> 5u, 8u);

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        const float x = (idx < p.Dh) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.Dh) gdst[idx] = src[p.Dh + idx];
    }
    if (has_norm) {
        const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dh) + p.eps);
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < p.Dh) v[i] = v[i] * inv_rms * g2_norm_w(q_norm, idx);
        }
    }

    const bool use_mrope = (p.pos_mode == 1u);
    const device int* pos3d_row = use_mrope ? (pos_aux + (ulong)t * 3ul) : nullptr;
    const int pos_scalar = (p.pos_mode == 2u)
        ? (pos_aux[t] + p.rope_offset)
        : (int(p.start_pos + t) + p.rope_offset);

    threadgroup float tg_v[256];
    g3_apply_rope_ex(v, p.Dh, p.rope_angles, p.rope_kind, p.neg_log2_theta,
                     pos_scalar, pos3d_row, use_mrope, mrope_inter,
                     p.mrope_sec0, p.mrope_sec1, p.mrope_sec2, lane, tg_v);

    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        if (idx < p.Dh) qdst[idx] = v[i];
    }
}

// In-place non-gated Q prep with optional Q-bias, optional Q-norm, and 3D MRoPE / signed rope_offset / tree pos.
// Grid: (Hq, M, 1), TG: (32, 1, 1)
kernel void block_q_prep_ex(
    device float*                  q_buf   [[buffer(0)]],
    const device ushort*           q_norm  [[buffer(1)]],
    const device ushort*           q_bias  [[buffer(2)]],
    const device int*              pos_aux [[buffer(3)]], // pos3d [M, 3] if pos_mode==1, row_pos [M] if pos_mode==2, dummy if 0
    constant BlockQGatePrepParams& p       [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.H || t >= p.M) return;

    device float* qdst     = q_buf + ((ulong)t * p.H + h) * p.Dh;
    const bool has_norm    = (p.flags & 1u) != 0u;
    const bool has_bias    = (p.flags & 2u) != 0u;
    const bool mrope_inter = (p.flags & 4u) != 0u;
    const uint bias_off    = h * p.Dh;
    const uint n_vec       = min((p.Dh + 31u) >> 5u, 8u);

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        float x = (idx < p.Dh) ? qdst[idx] : 0.0f;
        if (has_bias && idx < p.Dh) {
            x += bf16_to_f32(q_bias[bias_off + idx]);
        }
        v[i] = x;
        sq = fma(x, x, sq);
    }
    if (has_norm) {
        const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dh) + p.eps);
        for (uint i = 0u; i < n_vec; ++i) {
            const uint idx = i * 32u + lane;
            if (idx < p.Dh) v[i] = v[i] * inv_rms * g2_norm_w(q_norm, idx);
        }
    }

    const bool use_mrope = (p.pos_mode == 1u);
    const device int* pos3d_row = use_mrope ? (pos_aux + (ulong)t * 3ul) : nullptr;
    const int pos_scalar = (p.pos_mode == 2u)
        ? (pos_aux[t] + p.rope_offset)
        : (int(p.start_pos + t) + p.rope_offset);

    threadgroup float tg_v[256];
    g3_apply_rope_ex(v, p.Dh, p.rope_angles, p.rope_kind, p.neg_log2_theta,
                     pos_scalar, pos3d_row, use_mrope, mrope_inter,
                     p.mrope_sec0, p.mrope_sec1, p.mrope_sec2, lane, tg_v);

    for (uint i = 0u; i < n_vec; ++i) {
        const uint idx = i * 32u + lane;
        if (idx < p.Dh) qdst[idx] = v[i];
    }
}

// Extended K/V prep with 3D MRoPE (pos_mode==1) or signed rope_offset + paged KV16/KV8/KV4 store.
// Grid: (Hkv, M, 1), TG: (32, 1, 1)
kernel void block_kv_prep_ex(
    const device float*            k_in            [[buffer(0)]],
    const device float*            v_in            [[buffer(1)]],
    const device ushort*           k_norm          [[buffer(2)]],
    const device ushort*           k_bias          [[buffer(3)]],
    const device ushort*           v_bias          [[buffer(4)]],
    constant KvSlabTableRW&        slabs           [[buffer(5)]],
    const device uint*             phys_page_table [[buffer(6)]],
    const device int*              pos_aux         [[buffer(7)]],
    constant BlockQGatePrepParams& p               [[buffer(8)]],
    uint2 tgid                                     [[threadgroup_position_in_grid]],
    uint  lane                                     [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.H || t >= p.M) return;

    const device float* ksrc = k_in + ((ulong)t * p.H + h) * p.Dh;
    const device float* vsrc = v_in + ((ulong)t * p.H + h) * p.Dh;
    const bool has_norm    = (p.flags & 1u) != 0u;
    const bool has_bias    = (p.flags & 2u) != 0u;
    const bool mrope_inter = (p.flags & 4u) != 0u;
    const uint bias_off    = h * p.Dh;
    const uint n_vec       = min((p.Dh + 31u) >> 5u, 8u);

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
            if (idx < p.Dh) kv[i] = kv[i] * inv_rms * g2_norm_w(k_norm, idx);
        }
    }

    const bool use_mrope = (p.pos_mode == 1u);
    const device int* pos3d_row = use_mrope ? (pos_aux + (ulong)t * 3ul) : nullptr;
    const int pos_scalar = (p.pos_mode == 2u)
        ? (pos_aux[t] + p.rope_offset)
        : (int(p.start_pos + t) + p.rope_offset);

    threadgroup float tg_v[256];
    g3_apply_rope_ex(kv, p.Dh, p.rope_angles, p.rope_kind, p.neg_log2_theta,
                     pos_scalar, pos3d_row, use_mrope, mrope_inter,
                     p.mrope_sec0, p.mrope_sec1, p.mrope_sec2, lane, tg_v);

    const uint log_tok = p.start_pos + t;
    const uint entry   = phys_page_table[log_tok >> MOMETAL_KV_PAGE_SHIFT];
    const uint sidx    = kv_slab_idx(entry);
    const uint pg_s    = kv_slot_idx(entry);
    const uint tok_pg  = log_tok & MOMETAL_KV_PAGE_MASK;
    const ulong row    = ((ulong)pg_s * p.H + h) * 32ul + tok_pg;

    const uint kv_bits = is_function_constant_defined(FC_G2_KV_BITS) ? FC_G2_KV_BITS : 16u;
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
            g2_quant_kv_group(kv[2u * g], kv[2u * g + 1u], QMAX, kv_bits, g, lane, kdst_raw, ksbd);
            g2_quant_kv_group(vv[2u * g], vv[2u * g + 1u], QMAX, kv_bits, g, lane, vdst_raw, vsbd);
        }
    }
}

// Elementwise sigmoid output gate for batched attention decode: out[i] *= sigmoid(z_gate[i]).
// Grid (threads): (count, 1, 1), TG: (256, 1, 1)
kernel void block_apply_gate_f16(
    device half*                    attn_out [[buffer(0)]],
    const device float*             z_gate   [[buffer(1)]],
    constant BlockApplyGateParams&  p        [[buffer(2)]],
    uint gid                                 [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float g = sigmoid_f32(z_gate[gid]);
    attn_out[gid] = clamp_f16(float(attn_out[gid]) * g);
}

// Scatter encoded vision embeddings onto <|image_pad|> rows of hid [M, D].
// Grid: (ceil(D / 256), count, 1), TG: (256, 1, 1)
kernel void block_scatter_embeds_f32(
    const device float*             vis_emb [[buffer(0)]],
    const device uint*              row_ids [[buffer(1)]],
    device float*                   hid     [[buffer(2)]],
    constant BlockScatterEmbedParams& p     [[buffer(3)]],
    uint2 gid                               [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.count) return;
    hid[(ulong)row_ids[gid.y] * p.D + gid.x] = vis_emb[(ulong)gid.y * p.D + gid.x];
}

// Exact BF16 stochastic rounding helpers matching tfc_gdn.metal bit-for-bit.
inline uint g3_gdn_hash(uint x) {
    x ^= x >> 16u; x *= 0x85EBCA6Bu;
    x ^= x >> 13u; x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return x;
}

inline uint g3_gdn_sr_seed(float g, float beta, float4 kv, float4 vv) {
    const uint kh = as_type<uint>(kv.x) ^ (as_type<uint>(kv.y) * 0x85EBCA6Bu) ^
                    (as_type<uint>(kv.z) * 0xC2B2AE35u) ^ (as_type<uint>(kv.w) * 0x27D4EB2Du);
    const uint vh = as_type<uint>(vv.x) ^ (as_type<uint>(vv.y) * 0x85EBCA6Bu) ^
                    (as_type<uint>(vv.z) * 0xC2B2AE35u) ^ (as_type<uint>(vv.w) * 0x27D4EB2Du);
    return as_type<uint>(g) ^ (as_type<uint>(beta) * 0x9E3779B9u) ^ (kh * 0x165667B1u) ^ (vh * 0x9E3779B1u);
}

inline ushort4 g3_gdn_bf16x4_sr(float4 v, uint seed) {
    const uint4 u = as_type<uint4>(v), abs_u = u & 0x7FFFFFFFu;
    const bool4 is_nan = abs_u > 0x7F800000u, is_high = abs_u >= 0x7F7F0000u;
    const uint h0 = g3_gdn_hash(seed), h1 = g3_gdn_hash(seed ^ 0x9E3779B9u);
    const uint4 r = uint4(h0 & 0xFFFFu, h0 >> 16u, h1 & 0xFFFFu, h1 >> 16u);
    const uint4 sr = u + r;
    const uint4 clamped_hi = select((u & 0x80000000u) | 0x7F7F0000u, u, abs_u >= 0x7F800000u);
    const uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    return ushort4(select(sr, select(clamped_hi, nan_bits, is_nan), is_high) >> 16u);
}

inline float g3_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Batched GDN prework (1 token per sequence across B slots, in-place conv_state update).
// Grid: (2*Hk + Hv, B, 1), TG: (128, 1, 1)
kernel void block_gdn_batch_prework(
    const device float*           qkv_in     [[buffer(0)]],
    const device ushort*          conv_w     [[buffer(1)]],
    device float*                 conv_state [[buffer(2)]], // [num_slots, 3 * C]
    const device uint*            slot_ids   [[buffer(3)]], // [B]
    device float*                 v_out      [[buffer(4)]], // [B, C]
    device float*                 q_out      [[buffer(5)]], // [B, Hk, Dk]
    device float*                 k_out      [[buffer(6)]], // [B, Hk, Dk]
    const device float*           a_in       [[buffer(7)]],
    const device float*           b_in       [[buffer(8)]],
    const device ushort*          A_log      [[buffer(9)]],
    const device ushort*          dt_bias    [[buffer(10)]],
    device float*                 g_out      [[buffer(11)]],
    device float*                 beta_out   [[buffer(12)]],
    constant BlockGdnBatchParams& p          [[buffer(13)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]]
) {
    const uint b = tgid.y;
    if (b >= p.B) return;

    const uint slot = slot_ids[b];
    device float* cs = conv_state + (ulong)slot * (ulong)p.conv_slot_stride;
    const uint key_dim = p.Hk * p.Dk;

    if (tgid.x < 2u * p.Hk) {
        const bool is_k = (tgid.x >= p.Hk);
        const uint hk   = is_k ? (tgid.x - p.Hk) : tgid.x;
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_buf = is_k ? k_out : q_out;
        threadgroup float smem[4];

        const bool active = (tid < p.Dk);
        const uint c = (is_k ? key_dim : 0u) + hk * p.Dk + tid;
        float sv = 0.0f;
        if (active) {
            const float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
            const float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
            const float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
            const float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
            const float s0 = cs[0u * p.C + c];
            const float s1 = cs[1u * p.C + c];
            const float s2 = cs[2u * p.C + c];
            const float x  = qkv_in[(ulong)b * p.C + c];
            const float cv = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
            sv = silu_f32(cv);
            cs[0u * p.C + c] = s1;
            cs[1u * p.C + c] = s2;
            cs[2u * p.C + c] = x;
        }
        const float sq = simd_sum(sv * sv);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
        const float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
        if (active) {
            out_buf[((ulong)b * p.Hk + hk) * p.Dk + tid] = sv * mul;
        }
        return;
    }

    const uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv) return;

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }
    for (uint d = tid; d < p.Dv; d += 128u) {
        const uint c = 2u * key_dim + hv * p.Dv + d;
        const float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
        const float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
        const float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
        const float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
        const float s0 = cs[0u * p.C + c];
        const float s1 = cs[1u * p.C + c];
        const float s2 = cs[2u * p.C + c];
        const float x  = qkv_in[(ulong)b * p.C + c];
        const float cv = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        const float sv = silu_f32(cv);
        cs[0u * p.C + c] = s1;
        cs[1u * p.C + c] = s2;
        cs[2u * p.C + c] = x;
        v_out[(ulong)b * p.C + c] = sv;
        if (d == 0u) {
            const ulong gi = (ulong)b * p.Hv + hv;
            g_out[gi]    = exp(neg_ea * g3_softplus(a_in[gi] + dtb));
            beta_out[gi] = sigmoid_f32(b_in[gi]);
        }
    }
}

// Batched GDN recurrence (1 token per sequence across B slots; supports BF16-SR and FP32 state).
// Threads: (32, Dv/4, Hv * B), TG: (32, 4, 1)
kernel void block_gdn_batch_recurrence(
    const device float*           q_in      [[buffer(0)]],
    const device float*           k_in      [[buffer(1)]],
    const device float*           v_in      [[buffer(2)]],
    const device float*           g_in      [[buffer(3)]],
    const device float*           beta_in   [[buffer(4)]],
    device uchar*                 ssm_state [[buffer(5)]], // [num_slots, Hv * Dv * Dk] (ushort or float)
    const device uint*            slot_ids  [[buffer(6)]], // [B]
    device float*                 y_out     [[buffer(7)]], // [B, Hv, Dv]
    constant BlockGdnBatchParams& p         [[buffer(8)]],
    uint3 gid                               [[thread_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]]
) {
    const uint dv0 = gid.y * 4u;
    const uint b   = gid.z / p.Hv;
    const uint hv  = gid.z - b * p.Hv;
    if (dv0 >= p.Dv || b >= p.B || hv >= p.Hv) return;

    const uint slot   = slot_ids[b];
    const uint gq     = p.Hv / p.Hk;
    const uint hk     = hv / gq;
    const uint base_k = lane * 4u;
    const ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;

    float4 s0, s1, s2, s3;
    if (p.state_f32 != 0u) {
        device float* st = ((device float*)ssm_state) + (ulong)slot * (ulong)p.ssm_slot_stride;
        s0 = *(const device float4*)(st + st_base);
        s1 = *(const device float4*)(st + st_base + p.Dk);
        s2 = *(const device float4*)(st + st_base + 2u * p.Dk);
        s3 = *(const device float4*)(st + st_base + 3u * p.Dk);
    } else {
        device ushort* st = ((device ushort*)ssm_state) + (ulong)slot * (ulong)p.ssm_slot_stride;
        s0 = as_type<float4>(uint4(*(const device ushort4*)(st + st_base))             << 16u);
        s1 = as_type<float4>(uint4(*(const device ushort4*)(st + st_base + p.Dk))      << 16u);
        s2 = as_type<float4>(uint4(*(const device ushort4*)(st + st_base + 2u * p.Dk)) << 16u);
        s3 = as_type<float4>(uint4(*(const device ushort4*)(st + st_base + 3u * p.Dk)) << 16u);
    }

    const float g    = g_in[(ulong)b * p.Hv + hv];
    const float beta = beta_in[(ulong)b * p.Hv + hv];
    const ulong kidx = ((ulong)b * p.Hk + hk) * p.Dk + base_k;
    const ulong vidx = (ulong)b * p.C + (2u * p.Hk * p.Dk + hv * p.Dv + dv0);

    const float4 kv = *(const device float4*)(k_in + kidx);
    const float4 vv = *(const device float4*)(v_in + vidx);
    const float4 qv = *(const device float4*)(q_in + kidx);

    const uint sr_seed = (p.state_f32 == 0u) ? g3_gdn_sr_seed(g, beta, kv, vv) : 0u;
    s0 *= g; s1 *= g; s2 *= g; s3 *= g;
    const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv));
    const float d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
    const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta;
    const float del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
    s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1);
    s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);

    const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv));
    const float o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
    if (lane == 0u) {
        const ulong yidx = ((ulong)b * p.Hv + hv) * p.Dv + dv0;
        *(device float4*)(y_out + yidx) = float4(o0, o1, o2, o3);
    }

    if (p.state_f32 != 0u) {
        device float* st = ((device float*)ssm_state) + (ulong)slot * (ulong)p.ssm_slot_stride;
        *(device float4*)(st + st_base)             = s0;
        *(device float4*)(st + st_base + p.Dk)      = s1;
        *(device float4*)(st + st_base + 2u * p.Dk) = s2;
        *(device float4*)(st + st_base + 3u * p.Dk) = s3;
    } else {
        device ushort* st = ((device ushort*)ssm_state) + (ulong)slot * (ulong)p.ssm_slot_stride;
        const uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
        *(device ushort4*)(st + st_base)             = g3_gdn_bf16x4_sr(s0, row_seed ^ 0u);
        *(device ushort4*)(st + st_base + p.Dk)      = g3_gdn_bf16x4_sr(s1, row_seed ^ 1u);
        *(device ushort4*)(st + st_base + 2u * p.Dk) = g3_gdn_bf16x4_sr(s2, row_seed ^ 2u);
        *(device ushort4*)(st + st_base + 3u * p.Dk) = g3_gdn_bf16x4_sr(s3, row_seed ^ 3u);
    }
}
