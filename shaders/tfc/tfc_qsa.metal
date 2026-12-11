// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 QSA indexer & sparse attention.
// Preserves FP32 QSA scores, 32-slab paged KV table, and 1024-thread radix top-k occupancy.
// Retires runtime string generation in src/kgen/kgen_qsa.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/kv_codec.h"
#include "../core/mometal_load.h"

using namespace metal;

constant uint FC_QSA_IH        [[function_constant(FC_DIM_N)]];         // indexer_n_heads (divides 8)
constant uint FC_QSA_CR        [[function_constant(FC_DIM_K)]];         // compress_ratio (divides 16)
constant uint FC_QSA_HQ        [[function_constant(FC_NUM_Q_HEADS)]];
constant uint FC_QSA_HKV       [[function_constant(FC_NUM_KV_HEADS)]];
constant uint FC_QSA_KV_BITS   [[function_constant(FC_KV_BITS)]];
constant bool FC_QSA_PAGED     [[function_constant(FC_KV_PAGED)]];
constant bool FC_QSA_BKEYS_F16 [[function_constant(FC_BKEYS_F16)]];
constant bool FC_QSA_MROPE     [[function_constant(FC_M_ROPE)]];

struct TfcQsaParams {
    uint M; uint pos; uint row0; uint n_blocks; uint stride; uint ring_mask; uint topk; uint sel_stride;
    uint num_splits; uint proj_stride; uint k_off; uint do_q; uint rotary_dim; float rope_theta; float eps;
    float score_div; float scale_log2; uint slice; uint cand_stride; int rope_offset;
    int partial_pos3d[3]; uint has_partial_pos3d;
};

inline half2 tfc_qsa_clamp_h2(float2 x) { return half2(clamp(x, float2(-65504.0f), float2(65504.0f))); }
inline float tfc_qsa_sigmoid(float x) { if (x <= -80.0f) return 0.0f; if (x >= 80.0f) return 1.0f; return 1.0f / (1.0f + exp(-x)); }
inline uint tfc_qsa_key(float s) { return s > 0.0f ? as_type<uint>(s) : 0u; }

template <uint NSG>
inline uint tfc_qsa_excl_scan(uint v, threadgroup uint* sW, uint lane, uint sg) {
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
inline uint2 tfc_qsa_threshold(const device float* v, uint n, uint K, threadgroup atomic_uint* hist,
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
            const uint key = tfc_qsa_key(v[j]);
            if ((key & pmask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & (nbins - 1u)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c[MAX_PER];
        uint tot = 0u;
        for (uint k = 0u; k < per; ++k) {
            c[k] = atomic_load_explicit(&hist[nbins - 1u - (tid * per + k)], memory_order_relaxed);
            tot += c[k];
        }
        uint run = tfc_qsa_excl_scan<NSG>(tot, sW, lane, sg);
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

inline void tfc_qsa_rope(thread float (&v)[4], uint rotary_dim, float rope_theta, int pos_val, int3 pos3d_val,
                         bool use_mrope, uint lane) {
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

// ============================================================================
// 1. QSA Indexer Prep (Flat & Paged)
// ============================================================================
inline void tfc_qsa_prep_body(
    const device float*  proj,
    const device ushort* q_ln,
    const device ushort* k_ln,
    device uchar*        q_out_raw,
    device float*        ring,
    device uchar*        bdst_raw,
    const device int*    pos3d,
    constant TfcQsaParams& p,
    uint2 tgid,
    uint  lane,
    bool  do_store_k
) {
    const uint IH = FC_QSA_IH, ID = 128u, CR = FC_QSA_CR;
    const uint h = tgid.x, t = tgid.y;
    const uint tok = p.pos + t;
    float v[4];
    float sq = 0.0f;
    if (h < IH) {
        if (p.do_q == 0u) return;
        const device float* src = proj + ulong(t) * p.proj_stride + h * ID;
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = src[i * 32u + lane];
            sq = fma(v[i], v[i], sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
        for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(q_ln[i * 32u + lane]);
        int3 q_pos3d = int3(0);
        if (FC_QSA_MROPE) {
            const device int* pr = pos3d + ulong(t) * 3ul;
            q_pos3d = int3(pr[0], pr[1], pr[2]);
        }
        tfc_qsa_rope(v, p.rotary_dim, p.rope_theta, int(tok) + p.rope_offset, q_pos3d, FC_QSA_MROPE, lane);
        if (FC_QSA_BKEYS_F16) {
            device half* dst = (device half*)q_out_raw + (ulong(t) * IH + h) * ID;
            for (uint i = 0u; i < 4u; ++i) dst[i * 32u + lane] = tfc_clamp_h(v[i]);
        } else {
            device float* dst = (device float*)q_out_raw + (ulong(t) * IH + h) * ID;
            for (uint i = 0u; i < 4u; ++i) dst[i * 32u + lane] = v[i];
        }
        return;
    }
    const device float* ksrc = proj + ulong(t) * p.proj_stride + p.k_off;
    device float* rdst = ring + ulong(tok & p.ring_mask) * ID;
    for (uint i = 0u; i < 4u; ++i) rdst[i * 32u + lane] = ksrc[i * 32u + lane];
    if (!do_store_k) return;
    const uint first = tok + 1u - CR;
    for (uint i = 0u; i < 4u; ++i) {
        float acc = 0.0f;
        for (uint r = 0u; r < CR; ++r) {
            const uint row = first + r;
            const float x = (row >= p.pos) ? proj[ulong(row - p.pos) * p.proj_stride + p.k_off + i * 32u + lane]
                                           : ring[ulong(row & p.ring_mask) * ID + i * 32u + lane];
            acc = (r == 0u) ? x : acc + x;
        }
        v[i] = acc / float(CR);
        sq = fma(v[i], v[i], sq);
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(ID) + p.eps);
    for (uint i = 0u; i < 4u; ++i) v[i] = v[i] * inv_rms * tfc_bf16f(k_ln[i * 32u + lane]);
    int3 k_pos3d = int3(0);
    bool k_use_mrope = FC_QSA_MROPE;
    if (FC_QSA_MROPE) {
        if (first >= p.pos) {
            const device int* pr = pos3d + ulong(first - p.pos) * 3ul;
            k_pos3d = int3(pr[0], pr[1], pr[2]);
        } else {
            k_pos3d = int3(p.partial_pos3d[0], p.partial_pos3d[1], p.partial_pos3d[2]);
        }
    } else if (first < p.pos && p.has_partial_pos3d != 0u) {
        k_pos3d = int3(p.partial_pos3d[0], p.partial_pos3d[1], p.partial_pos3d[2]);
        k_use_mrope = true;
    }
    tfc_qsa_rope(v, p.rotary_dim, p.rope_theta, int(first) + p.rope_offset, k_pos3d, k_use_mrope, lane);
    if (FC_QSA_BKEYS_F16) {
        device half* bdst = (device half*)bdst_raw;
        for (uint i = 0u; i < 4u; ++i) bdst[i * 32u + lane] = tfc_clamp_h(v[i]);
    } else {
        device float* bdst = (device float*)bdst_raw;
        for (uint i = 0u; i < 4u; ++i) bdst[i * 32u + lane] = v[i];
    }
}

kernel void tfc_qsa_prep_flat(
    const device float*  proj      [[buffer(0)]],
    const device ushort* q_ln      [[buffer(1)]],
    const device ushort* k_ln      [[buffer(2)]],
    device uchar*        q_out_raw [[buffer(3)]],
    device float*        ring      [[buffer(4)]],
    device uchar*        bkeys_raw [[buffer(5)]],
    constant TfcQsaParams& p       [[buffer(6)]],
    const device int*    pos3d     [[buffer(7), function_constant(FC_QSA_MROPE)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint IH = FC_QSA_IH, ID = 128u, CR = FC_QSA_CR;
    if (tgid.y >= p.M || tgid.x > IH) return;
    const uint tok = p.pos + tgid.y;
    const bool do_k = (tgid.x == IH) && ((tok % CR) == CR - 1u);
    const ulong elem_b = FC_QSA_BKEYS_F16 ? 2ul : 4ul;
    device uchar* bdst = do_k ? (bkeys_raw + ulong(tok / CR) * ID * elem_b) : nullptr;
    tfc_qsa_prep_body(proj, q_ln, k_ln, q_out_raw, ring, bdst, FC_QSA_MROPE ? pos3d : nullptr, p, tgid, lane, do_k);
}

kernel void tfc_qsa_prep_paged(
    const device float*  proj      [[buffer(0)]],
    const device ushort* q_ln      [[buffer(1)]],
    const device ushort* k_ln      [[buffer(2)]],
    device uchar*        q_out_raw [[buffer(3)]],
    device float*        ring      [[buffer(4)]],
    constant TfcQ4KvSlabTableRW& slabs [[buffer(5)]],
    constant TfcQsaParams& p       [[buffer(6)]],
    const device uint*   phys_pt   [[buffer(7)]],
    const device int*    pos3d     [[buffer(8), function_constant(FC_QSA_MROPE)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint IH = FC_QSA_IH, ID = 128u, CR = FC_QSA_CR;
    if (tgid.y >= p.M || tgid.x > IH) return;
    const uint tok = p.pos + tgid.y;
    const bool do_k = (tgid.x == IH) && ((tok % CR) == CR - 1u);
    device uchar* bdst = nullptr;
    if (do_k) {
        const uint blk = tok / CR;
        const uint entry = phys_pt[blk >> 3u];
        const uint sidx = kv_slab_idx(entry), pg_s = kv_slot_idx(entry), bk_in_pg = blk & 7u;
        const ulong elem_b = FC_QSA_BKEYS_F16 ? 2ul : 4ul;
        bdst = slabs.bk_slab[sidx] + (ulong(pg_s) * 8ul + bk_in_pg) * ID * elem_b;
    }
    tfc_qsa_prep_body(proj, q_ln, k_ln, q_out_raw, ring, bdst, FC_QSA_MROPE ? pos3d : nullptr, p, tgid, lane, do_k);
}

// ============================================================================
// 2. QSA Indexer Scores (FP32 score accumulation, Flat & Paged)
// ============================================================================
template <typename ElemT, typename MatT, uint TQ, uint NQ8>
inline void tfc_qsa_score_core(
    const device ElemT* q,
    const device ElemT* kb,
    device float*       scores,
    constant TfcQsaParams& p,
    threadgroup float*  sS_base,
    uint m0, uint j0, uint lane, uint sg
) {
    const uint IH = FC_QSA_IH, ID = 128u, CR = FC_QSA_CR;
    const uint TPF = 8u / IH;
    threadgroup float* my_sS = sS_base + sg * (NQ8 * 64u);
    simdgroup_float8x8 acc[NQ8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) acc[qi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device ElemT* qb = q + ulong(p.row0 + m0) * IH * ID;
    for (uint d = 0u; d < ID; d += 8u) {
        MatT kf;
        simdgroup_load(kf, kb + d, ID, ulong2(0, 0), true);
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < NQ8; ++qi) {
            MatT qf;
            simdgroup_load(qf, qb + qi * 8u * ID + d, ID);
            simdgroup_multiply_accumulate(acc[qi], qf, kf, acc[qi]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_store(acc[qi], my_sS + qi * 64u, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint tk = lane >> 3u, b = lane & 7u, j = j0 + b;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint m = m0 + qi * TPF + tk;
        if (tk < TPF && m < p.M && j < (p.pos + p.row0 + m + 1u) / CR) {
            float sum = 0.0f;
            for (uint hh = 0u; hh < IH; ++hh) sum += max(my_sS[qi * 64u + (tk * IH + hh) * 8u + b], 0.0f);
            scores[ulong(m) * p.stride + j] = sum / p.score_div;
        }
    }
}

template <typename ElemT, typename MatT, uint TQ, uint NQ8>
kernel void tfc_qsa_score_flat_impl(
    const device ElemT* q      [[buffer(0)]],
    const device ElemT* bkeys  [[buffer(1)]],
    device float*       scores [[buffer(2)]],
    constant TfcQsaParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sS[4u * NQ8 * 64u];
    const uint CR = FC_QSA_CR, ID = 128u;
    const uint m0 = tgid.y * TQ;
    if (m0 >= p.M) return;
    const uint j0 = tgid.x * 32u + sg * 8u;
    const uint m_last = min(m0 + TQ, p.M) - 1u;
    if (j0 >= (p.pos + p.row0 + m_last + 1u) / CR) return;
    const device ElemT* kb = bkeys + ulong(j0) * ID;
    tfc_qsa_score_core<ElemT, MatT, TQ, NQ8>(q, kb, scores, p, sS, m0, j0, lane, sg);
}

template <typename ElemT, typename MatT, uint TQ, uint NQ8>
kernel void tfc_qsa_score_paged_impl(
    const device ElemT* q      [[buffer(0)]],
    const device TfcQ4KvSlabTableRO* slabs [[buffer(1)]],
    device float*       scores [[buffer(2)]],
    constant TfcQsaParams& p   [[buffer(3)]],
    const device uint*  phys_pt [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sS[4u * NQ8 * 64u];
    const uint CR = FC_QSA_CR, ID = 128u;
    const uint m0 = tgid.y * TQ;
    if (m0 >= p.M) return;
    const uint j0 = tgid.x * 32u + sg * 8u;
    const uint m_last = min(m0 + TQ, p.M) - 1u;
    if (j0 >= (p.pos + p.row0 + m_last + 1u) / CR) return;
    const uint entry = phys_pt[j0 >> 3u];
    const uint sidx = kv_slab_idx(entry), pg_s = kv_slot_idx(entry);
    const device ElemT* kb = (const device ElemT*)(slabs->bk_slab[sidx]) + ulong(pg_s) * 8ul * ID;
    tfc_qsa_score_core<ElemT, MatT, TQ, NQ8>(q, kb, scores, p, sS, m0, j0, lane, sg);
}

#define INST_QSA_SCORE(TAG, ET, MT, TQ, NQ8) \
    template [[host_name("tfc_qsa_score_flat_" TAG "_tq" #TQ "_nq" #NQ8)]] \
    kernel void tfc_qsa_score_flat_impl<ET, MT, TQ##u, NQ8##u>(const device ET*, const device ET*, device float*, constant TfcQsaParams&, uint2, uint, uint); \
    template [[host_name("tfc_qsa_score_paged_" TAG "_tq" #TQ "_nq" #NQ8)]] \
    kernel void tfc_qsa_score_paged_impl<ET, MT, TQ##u, NQ8##u>(const device ET*, const device TfcQ4KvSlabTableRO*, device float*, constant TfcQsaParams&, const device uint*, uint2, uint, uint)

#define INST_QSA_SCORE_BOTH(TQ, NQ8) \
    INST_QSA_SCORE("f32", float, simdgroup_float8x8, TQ, NQ8); \
    INST_QSA_SCORE("f16", half,  simdgroup_half8x8,  TQ, NQ8)

INST_QSA_SCORE_BOTH(2, 1);
INST_QSA_SCORE_BOTH(2, 2);
INST_QSA_SCORE_BOTH(8, 1);
INST_QSA_SCORE_BOTH(8, 2);
INST_QSA_SCORE_BOTH(8, 4);
INST_QSA_SCORE_BOTH(8, 8);

#undef INST_QSA_SCORE_BOTH
#undef INST_QSA_SCORE

// ============================================================================
// 3. QSA Radix Top-K Selection (Whole / Part / Merge, 1024-thread + 512-thread fallback)
// ============================================================================
template <uint NT>
kernel void tfc_qsa_topk_whole_impl(
    const device float* scores [[buffer(0)]],
    device uint*        sel    [[buffer(1)]],
    device uint*        cnt    [[buffer(2)]],
    constant TfcQsaParams& p   [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint CR = FC_QSA_CR;
    constexpr uint NSG = NT / 32u;
    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[NSG], sD[2];
    if (tg >= p.M) return;
    const uint row = p.row0 + tg;
    const uint tok = p.pos + row;
    const uint nc = (tok + 1u) / CR;
    const uint own = ((tok + 1u) % CR) != 0u ? 1u : 0u;
    device uint* out = sel + ulong(row) * p.sel_stride;
    const uint K = p.topk;
    if (nc <= K) {
        for (uint j = tid; j < nc; j += NT) out[j] = j;
        if (tid == 0u) {
            if (own != 0u) out[nc] = nc;
            cnt[row] = nc + own;
        }
        return;
    }
    const device float* sc = scores + ulong(tg) * p.stride;
    const uint n = nc;
    const uint2 thr = tfc_qsa_threshold<NT>(sc, n, K, hist, sW, sD, tid, lane, sg);
    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (n + NT - 1u) / NT;
    const uint j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = tfc_qsa_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = tfc_qsa_excl_scan<NSG>(gt, sW, lane, sg);
    uint eq_b = tfc_qsa_excl_scan<NSG>(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = tfc_qsa_key(sc[j]);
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
        cnt[row] = K + own;
    }
}

template <uint NT>
kernel void tfc_qsa_topk_part_impl(
    const device float* scores [[buffer(0)]],
    device float*       cand_s [[buffer(1)]],
    device uint*        cand_i [[buffer(2)]],
    constant TfcQsaParams& p   [[buffer(3)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint CR = FC_QSA_CR;
    constexpr uint NSG = NT / 32u;
    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[NSG], sD[2];
    const uint part = tgp.x, tg = tgp.y;
    if (tg >= p.M) return;
    const uint nc = (p.pos + p.row0 + tg + 1u) / CR;
    const uint lo = part * p.slice;
    if (lo >= nc) return;
    const uint n = min(nc - lo, p.slice), K = p.topk;
    const device float* sc = scores + ulong(tg) * p.stride + lo;
    device float* os = cand_s + ulong(tg) * p.cand_stride + part * K;
    device uint*  oi = cand_i + ulong(tg) * p.cand_stride + part * K;
    if (n <= K) {
        for (uint j = tid; j < n; j += NT) {
            os[j] = sc[j];
            oi[j] = lo + j;
        }
        return;
    }
    const uint2 thr = tfc_qsa_threshold<NT>(sc, n, K, hist, sW, sD, tid, lane, sg);
    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (n + NT - 1u) / NT;
    const uint j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = tfc_qsa_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = tfc_qsa_excl_scan<NSG>(gt, sW, lane, sg);
    uint eq_b = tfc_qsa_excl_scan<NSG>(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = tfc_qsa_key(sc[j]);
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
kernel void tfc_qsa_topk_merge_impl(
    const device float* cand_s [[buffer(0)]],
    const device uint*  cand_i [[buffer(1)]],
    device uint*        sel    [[buffer(2)]],
    device uint*        cnt    [[buffer(3)]],
    constant TfcQsaParams& p   [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint CR = FC_QSA_CR;
    constexpr uint NSG = NT / 32u;
    threadgroup atomic_uint hist[4096];
    threadgroup uint sW[NSG], sD[2];
    if (tg >= p.M) return;
    const uint row = p.row0 + tg;
    const uint tok = p.pos + row;
    const uint nc = (tok + 1u) / CR;
    const uint own = ((tok + 1u) % CR) != 0u ? 1u : 0u;
    device uint* out = sel + ulong(row) * p.sel_stride;
    const uint K = p.topk;
    if (nc <= K) {
        for (uint j = tid; j < nc; j += NT) out[j] = j;
        if (tid == 0u) {
            if (own != 0u) out[nc] = nc;
            cnt[row] = nc + own;
        }
        return;
    }
    const uint last = (nc - 1u) / p.slice;
    const uint n = last * K + min(K, nc - last * p.slice);
    const device float* sc = cand_s + ulong(tg) * p.cand_stride;
    const device uint*  ci = cand_i + ulong(tg) * p.cand_stride;
    const uint2 thr = tfc_qsa_threshold<NT>(sc, n, K, hist, sW, sD, tid, lane, sg);
    const uint T = thr.x, need_eq = thr.y;
    const uint chunk = (n + NT - 1u) / NT;
    const uint j0 = min(n, tid * chunk), j1 = min(n, j0 + chunk);
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint key = tfc_qsa_key(sc[j]);
        gt += key > T ? 1u : 0u;
        eq += key == T ? 1u : 0u;
    }
    uint gt_b = tfc_qsa_excl_scan<NSG>(gt, sW, lane, sg);
    uint eq_b = tfc_qsa_excl_scan<NSG>(eq, sW, lane, sg);
    for (uint j = j0; j < j1; ++j) {
        const uint key = tfc_qsa_key(sc[j]);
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
        cnt[row] = K + own;
    }
}

template [[host_name("tfc_qsa_topk_whole")]]       kernel void tfc_qsa_topk_whole_impl<1024u>(const device float*, device uint*, device uint*, constant TfcQsaParams&, uint, uint, uint, uint);
template [[host_name("tfc_qsa_topk_whole_tg512")]] kernel void tfc_qsa_topk_whole_impl<512u> (const device float*, device uint*, device uint*, constant TfcQsaParams&, uint, uint, uint, uint);
template [[host_name("tfc_qsa_topk_part")]]        kernel void tfc_qsa_topk_part_impl<1024u> (const device float*, device float*, device uint*, constant TfcQsaParams&, uint2, uint, uint, uint);
template [[host_name("tfc_qsa_topk_part_tg512")]]  kernel void tfc_qsa_topk_part_impl<512u>  (const device float*, device float*, device uint*, constant TfcQsaParams&, uint2, uint, uint, uint);
template [[host_name("tfc_qsa_topk_merge")]]       kernel void tfc_qsa_topk_merge_impl<1024u>(const device float*, const device uint*, device uint*, device uint*, constant TfcQsaParams&, uint, uint, uint, uint);
template [[host_name("tfc_qsa_topk_merge_tg512")]] kernel void tfc_qsa_topk_merge_impl<512u> (const device float*, const device uint*, device uint*, device uint*, constant TfcQsaParams&, uint, uint, uint, uint);

// ============================================================================
// 4. QSA Register-Direct Sparse Attention (BK=16 / BK=32, Flat/Paged, 16/8/4b)
// ============================================================================
inline void tfc_qsa_unpack_kv(
    bool is_k,
    const device uchar* K_cache,
    const device uchar* V_cache,
    const device TfcQ4KvSlabTableRO* slabs,
    bool ok, uint tok, uint sidx, ulong kv_row,
    uint kv_h, uint g, uint b,
    thread half2 (&dst)[8]
) {
    if (!ok) {
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) dst[d] = half2(0.0h);
        return;
    }
    if (!FC_QSA_PAGED) {
        const device uchar* buf = is_k ? K_cache : V_cache;
        const device uint4* hp = (const device uint4*)(buf + (ulong(tok) * FC_QSA_HKV + kv_h) * 512ul + g * 128u + b * 32u);
        const uint4 u0 = hp[0], u1 = hp[1];
        dst[0] = as_type<half2>(u0.x); dst[1] = as_type<half2>(u0.y);
        dst[2] = as_type<half2>(u0.z); dst[3] = as_type<half2>(u0.w);
        dst[4] = as_type<half2>(u1.x); dst[5] = as_type<half2>(u1.y);
        dst[6] = as_type<half2>(u1.z); dst[7] = as_type<half2>(u1.w);
    } else if (FC_QSA_KV_BITS == 16u) {
        const device uchar* slab = is_k ? slabs->k_slab[sidx] : slabs->v_slab[sidx];
        const device uint4* hp = (const device uint4*)(slab + kv_row * 512ul + g * 128u + b * 32u);
        const uint4 u0 = hp[0], u1 = hp[1];
        dst[0] = as_type<half2>(u0.x); dst[1] = as_type<half2>(u0.y);
        dst[2] = as_type<half2>(u0.z); dst[3] = as_type<half2>(u0.w);
        dst[4] = as_type<half2>(u1.x); dst[5] = as_type<half2>(u1.y);
        dst[6] = as_type<half2>(u1.z); dst[7] = as_type<half2>(u1.w);
    } else if (FC_QSA_KV_BITS == 8u) {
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
kernel void tfc_qsa_attn_impl(
    const device float* Q [[buffer(0)]],
    const device uchar* K_cache [[buffer(1)]],
    const device uchar* V_cache [[buffer(2)]],
    const device uint*  sel [[buffer(3)]],
    const device uint*  cnt [[buffer(4)]],
    const device float* Z_gate [[buffer(5)]],
    device half*  Out_or_PartO [[buffer(6)]],
    device float* Part_LSE     [[buffer(7)]],
    constant TfcQsaParams& p   [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 256u, NK8 = BK / 8u, RSTR = BK + 4u, PSTR = BK + 4u, KPL = BK / 16u;
    const uint HQ = FC_QSA_HQ, HKV = FC_QSA_HKV, GQA = HQ / HKV, CR = FC_QSA_CR, BPT = BK / CR;
    threadgroup float sRed[4u * 8u * RSTR];
    threadgroup half  sP[8u * PSTR];
    threadgroup float sAlpha[8u];
    threadgroup uchar sValid[BK];

    const uint qt = tgid.x, kv_h = tgid.y, split_idx = tgid.z;
    if (qt >= p.M) return;
    const uint q_pos = p.pos + qt;
    const uint n_list = cnt[qt];
    const device uint* list = sel + ulong(qt) * p.sel_stride;
    const uint n_tiles = (n_list + BPT - 1u) / BPT;
    const uint per_split = (n_tiles + p.num_splits - 1u) / p.num_splits;
    const uint v_start = min(n_tiles, split_idx * per_split), v_end = min(n_tiles, v_start + per_split);
    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            if (tid < GQA) Part_LSE[(ulong(qt) * HQ + kv_h * GQA + tid) * p.num_splits + split_idx] = -INFINITY;
        } else {
            for (uint r = 0u; r < GQA; ++r) {
                const ulong row_off = (ulong(qt) * HQ + kv_h * GQA + r) * D;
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
        const ulong off0 = ok0 ? ((ulong(qt) * HQ + kv_h * GQA + fn) * D) : 0ul;
        const ulong off1 = ok1 ? ((ulong(qt) * HQ + kv_h * GQA + fn + 1u) * D) : 0ul;
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < 8u; ++di) {
            const uint dim = q_dim_base + di * 2u;
            Q_perm[di].thread_elements()[0] = ok0 ? half(Q[off0 + dim] * p.scale_log2) : half(0.0h);
            Q_perm[di].thread_elements()[1] = ok1 ? half(Q[off1 + dim] * p.scale_log2) : half(0.0h);
        }
    }

    simdgroup_float8x8 O_f[8];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 8u; ++d) O_f[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device TfcQ4KvSlabTableRO* slabs = FC_QSA_PAGED ? (const device TfcQ4KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt = FC_QSA_PAGED ? (const device uint*)V_cache : nullptr;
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
        uint  tok_k[NK8], sidx_k[NK8];
        ulong kv_row_k[NK8];
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < NK8; ++ki) {
            const uint kr = ki * 8u + fm;
            const uint li = vt * BPT + (kr / CR);
            bool ok = false;
            uint tokv = 0u, sidx = 0u;
            ulong kv_row = 0ul;
            if (li < n_list) {
                const uint t = list[li] * CR + (kr % CR);
                if (t <= q_pos) {
                    ok = true;
                    if (FC_QSA_PAGED) {
                        const uint entry = phys_pt[t >> 5u];
                        sidx = kv_slab_idx(entry);
                        kv_row = (ulong(entry & 0xFFFFu) * HKV + kv_h) * 32ul + (t & 31u);
                    } else {
                        tokv = t;
                    }
                }
            }
            ok_k[ki] = ok;
            tok_k[ki] = tokv;
            sidx_k[ki] = sidx;
            kv_row_k[ki] = kv_row;
            if (sg == 0u && b == 0u) sValid[kr] = ok ? uchar(1u) : uchar(0u);
        }

        if (BK == 16u) {
            half2 kf0[8], kf1[8];
            tfc_qsa_unpack_kv(true, K_cache, V_cache, slabs, ok_k[0], tok_k[0], sidx_k[0], kv_row_k[0], kv_h, g, b, kf0);
            tfc_qsa_unpack_kv(true, K_cache, V_cache, slabs, ok_k[1], tok_k[1], sidx_k[1], kv_row_k[1], kv_h, g, b, kf1);
            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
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
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < NK8; ++ki) {
                half2 kf[8];
                tfc_qsa_unpack_kv(true, K_cache, V_cache, slabs, ok_k[ki], tok_k[ki], sidx_k[ki], kv_row_k[ki], kv_h, g, b, kf);
                simdgroup_float8x8 S_T = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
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
        #pragma clang loop unroll(full)
        for (uint kp = 0u; kp < KPL; ++kp) {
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
            #pragma clang loop unroll(full)
            for (uint kp = 0u; kp < KPL; ++kp) {
                const uint kk = kp * 16u + sm_k;
                const float pv = (sc_v[kp] > -INFINITY) ? exp2(sc_v[kp] - m_ref) : 0.0f;
                tl += pv;
                sP[sm_r * PSTR + kk] = half(pv);
            }
            tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
            tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
            row_sum = fma(row_sum, al, tl);
        } else {
            #pragma clang loop unroll(full)
            for (uint kp = 0u; kp < KPL; ++kp) sP[sm_r * PSTR + kp * 16u + sm_k] = half(0.0h);
        }
        if (sm_k == 0u) sAlpha[sm_r] = al;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float al_r = sAlpha[fm];
            if (simd_any(al_r != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    O_f[di].thread_elements()[0] = (al_r == 0.0f) ? 0.0f : (O_f[di].thread_elements()[0] * al_r);
                    O_f[di].thread_elements()[1] = (al_r == 0.0f) ? 0.0f : (O_f[di].thread_elements()[1] * al_r);
                }
            }
        }

        if (BK == 16u) {
            half2 vf0[8], vf1[8];
            tfc_qsa_unpack_kv(false, K_cache, V_cache, slabs, ok_k[0], tok_k[0], sidx_k[0], kv_row_k[0], kv_h, g, b, vf0);
            tfc_qsa_unpack_kv(false, K_cache, V_cache, slabs, ok_k[1], tok_k[1], sidx_k[1], kv_row_k[1], kv_h, g, b, vf1);
            simdgroup_half8x8 P0, P1;
            simdgroup_load(P0, sP + 0u, PSTR);
            simdgroup_load(P1, sP + 8u, PSTR);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 V0, V1;
                V0.thread_elements()[0] = vf0[di].x; V0.thread_elements()[1] = vf0[di].y;
                V1.thread_elements()[0] = vf1[di].x; V1.thread_elements()[1] = vf1[di].y;
                simdgroup_multiply_accumulate(O_f[di], P0, V0, O_f[di]);
                simdgroup_multiply_accumulate(O_f[di], P1, V1, O_f[di]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < NK8; ++ki) {
                half2 vf[8];
                tfc_qsa_unpack_kv(false, K_cache, V_cache, slabs, ok_k[ki], tok_k[ki], sidx_k[ki], kv_row_k[ki], kv_h, g, b, vf);
                simdgroup_half8x8 P_mat;
                simdgroup_load(P_mat, sP + ki * 8u, PSTR);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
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
            Part_LSE[(ulong(qt) * HQ + kv_h * GQA + sm_r) * p.num_splits + split_idx] = valid ? (m_ref + log2(row_sum)) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = fm;
    if (r < GQA) {
        const uint qh = kv_h * GQA + r;
        const float inv_l = sAlpha[r];
        if (p.num_splits == 1u) {
            const ulong row_off = (ulong(qt) * HQ + qh) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                const uint col = g * 64u + b * 16u + di * 2u;
                float v0 = O_f[di].thread_elements()[0] * inv_l;
                float v1 = O_f[di].thread_elements()[1] * inv_l;
                const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                v0 *= tfc_qsa_sigmoid(zv.x);
                v1 *= tfc_qsa_sigmoid(zv.y);
                *(device half2*)(Out_or_PartO + row_off + col) = tfc_qsa_clamp_h2(float2(v0, v1));
            }
        } else {
            device half* po_dst = Out_or_PartO + ((ulong(qt) * HQ + qh) * p.num_splits + split_idx) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                const uint col = g * 64u + b * 16u + di * 2u;
                *(device half2*)(po_dst + col) = tfc_qsa_clamp_h2(float2(O_f[di].thread_elements()[0] * inv_l,
                                                                         O_f[di].thread_elements()[1] * inv_l));
            }
        }
    }
}

template [[host_name("tfc_qsa_attn_bk16")]] kernel void tfc_qsa_attn_impl<16u>(const device float*, const device uchar*, const device uchar*, const device uint*, const device uint*, const device float*, device half*, device float*, constant TfcQsaParams&, uint3, uint, uint, uint);
template [[host_name("tfc_qsa_attn_bk32")]] kernel void tfc_qsa_attn_impl<32u>(const device float*, const device uchar*, const device uchar*, const device uint*, const device uint*, const device float*, device half*, device float*, constant TfcQsaParams&, uint3, uint, uint, uint);
