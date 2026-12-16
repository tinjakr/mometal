// ============================================================================
// universal_moe.metal — Universal Multi-Quant Sparse MoE Metal 3.0 Kernels
//
// Works across ALL 20 native QuantKinds (via universal_quant_loaders.h and
// FC_QUANT_KIND [[function_constant(0)]]) and BOTH stacked 3D (switch_mlp /
// GGUF ffn_*_exps) and unstacked per-expert 2D (experts.{e}.*) weight layouts
// via a zero-copy GPU address table MoeExpertAddr[E].
//
// Paths:
//   - univ_moe_topk            : SoftmaxTopK / SigmoidTopK (E <= 1024, K <= 32)
//   - M <= 8  (decode/verify)  : univ_moe_swiglu_m1 + univ_moe_down_combine_m1
//   - M >  8  (grouped prefill): univ_moe_bucket_sort + univ_moe_swiglu_grouped
//                                + univ_moe_down_grouped + univ_moe_weighted_reduce
//   - Shared expert merge      : univ_moe_add_shared (optional sigmoid gate)
// ============================================================================
#include <metal_stdlib>
#include "mometal_math.h"
#include "universal_quant_loaders.h"
using namespace metal;

struct MoeExpertAddr {
    const device uchar* w;
    const device uchar* s;
    const device uchar* b;
    ulong               pad;
};

struct UnivMoeTopKParams {
    uint M;
    uint E;
    uint K;
    uint router_kind;    // 0 = SoftmaxTopK, 1 = SigmoidTopK
    uint norm_topk_prob; // 1 = renormalize selected top-K weights to sum to 1
    uint pad0;
    uint pad1;
    uint pad2;
};

struct UnivMoeSortParams {
    uint M;
    uint E;
    uint K;
    uint pad0;
};

struct UnivMoeExecParams {
    UnivLinParams lin;
    uint E;
    uint K_topk;
    uint pad0;
    uint pad1;
};

struct UnivMoeReduceParams {
    uint M;
    uint D;
    uint K_topk;
    uint add_residual;
};

struct UnivMoeSharedParams {
    uint M;
    uint D;
    uint has_gate;
    uint pad0;
};

inline float moe_silu(float x) {
    return silu_f32(x);
}

inline float moe_dot8(thread const float a[8], thread const float b[8]) {
    float s = a[0] * b[0];
    s = fma(a[1], b[1], s);
    s = fma(a[2], b[2], s);
    s = fma(a[3], b[3], s);
    s = fma(a[4], b[4], s);
    s = fma(a[5], b[5], s);
    s = fma(a[6], b[6], s);
    s = fma(a[7], b[7], s);
    return s;
}

// ============================================================================
// 1. Router Top-K Selection (SoftmaxTopK / SigmoidTopK, E <= 1024, K <= 32)
// Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void univ_moe_topk(
    const device float* logits       [[buffer(0)]],
    device uint*        topk_ids     [[buffer(1)]],
    device float*       topk_wts     [[buffer(2)]],
    constant UnivMoeTopKParams& p    [[buffer(3)]],
    uint m                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    if (m >= p.M || p.E == 0u || p.K == 0u) return;

    const uint E = min(p.E, 1024u);
    const uint K = min(p.K, 32u);
    const device float* row = logits + (ulong)m * (ulong)p.E;

    threadgroup float tg_p[1024];
    threadgroup float tg_v[256];
    threadgroup uint  tg_i[256];
    threadgroup uint  tg_used[32];
    threadgroup uint  tg_chosen_id[32];
    threadgroup float tg_chosen_w[32];

    if (tid < 32u) tg_used[tid] = 0u;

    if (p.router_kind == 0u) {
        // SoftmaxTopK: numerically stable softmax in FP32
        float local_max = -INFINITY;
        for (uint e = tid; e < E; e += 256u) {
            const float rv = row[e];
            if (is_finite_f32(rv)) local_max = max(local_max, rv);
        }
        tg_v[tid] = local_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) tg_v[tid] = max(tg_v[tid], tg_v[tid + st]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float max_v = tg_v[0];

        float local_sum = 0.0f;
        for (uint e = tid; e < E; e += 256u) {
            const float rv = row[e];
            const float ex = (is_finite_f32(rv) && is_finite_f32(max_v)) ? exp(rv - max_v) : 0.0f;
            tg_p[e] = ex;
            local_sum += ex;
        }
        tg_v[tid] = local_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) tg_v[tid] += tg_v[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_sum = (is_finite_f32(tg_v[0]) && tg_v[0] > 0.0f) ? (1.0f / tg_v[0]) : 0.0f;
        for (uint e = tid; e < E; e += 256u) {
            tg_p[e] *= inv_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // SigmoidTopK: independent sigmoid scores in FP32
        for (uint e = tid; e < E; e += 256u) {
            const float rv = row[e];
            tg_p[e] = is_finite_f32(rv) ? sigmoid_f32(rv) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Iterative deterministic argmax (lower expert index breaks ties; bitmask guarantees K distinct experts)
    for (uint k = 0u; k < K; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = tid; e < E; e += 256u) {
            if ((tg_used[e >> 5u] & (1u << (e & 31u))) != 0u) continue;
            const float v = tg_p[e];
            if (is_finite_f32(v) && (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_i))) {
                best_v = v;
                best_i = e;
            }
        }
        tg_v[tid] = best_v;
        tg_i[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) {
                const float va = tg_v[tid];
                const uint  ia = tg_i[tid];
                const float vb = tg_v[tid + st];
                const uint  ib = tg_i[tid + st];
                if (ib != 0xFFFFFFFFu && (ia == 0xFFFFFFFFu || vb > va || (vb == va && ib < ia))) {
                    tg_v[tid] = vb;
                    tg_i[tid] = ib;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            uint  win   = tg_i[0];
            float win_w = tg_v[0];
            if (win >= E || !is_finite_f32(win_w)) {
                win = 0u;
                win_w = 0.0f;
                for (uint e = 0u; e < E; ++e) {
                    if ((tg_used[e >> 5u] & (1u << (e & 31u))) == 0u) {
                        win = e;
                        break;
                    }
                }
            }
            tg_used[win >> 5u] |= (1u << (win & 31u));
            tg_chosen_id[k] = win;
            tg_chosen_w[k]  = win_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        if (p.norm_topk_prob != 0u) {
            for (uint k = 0u; k < K; ++k) wsum += tg_chosen_w[k];
        }
        const float inv_w = (p.norm_topk_prob != 0u && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        const ulong base = (ulong)m * (ulong)p.K;
        for (uint k = 0u; k < K; ++k) {
            topk_ids[base + k] = tg_chosen_id[k];
            topk_wts[base + k] = tg_chosen_w[k] * inv_w;
        }
    }
}

// ============================================================================
// 2. Decode / Small-Batch Path (M <= 8)
// ============================================================================

// Grid: (ceil(I / 8), M * K_topk, 1), TG: (32, 4, 1)
kernel void univ_moe_swiglu_m1(
    const device half*          X           [[buffer(0)]],
    const device MoeExpertAddr* gate_addrs  [[buffer(1)]],
    const device MoeExpertAddr* up_addrs    [[buffer(2)]],
    const device uint*          topk_ids    [[buffer(3)]],
    device half*                mid_out     [[buffer(4)]],
    constant UnivMoeExecParams& p           [[buffer(5)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint3 tid                               [[thread_position_in_threadgroup]])
{
    const uint slot = tgid.y;
    const uint total_slots = p.lin.M * p.K_topk;
    if (slot >= total_slots) return;

    const uint row0 = tgid.x * 8u + tid.y * 2u;
    const uint row1 = row0 + 1u;
    const uint I = p.lin.N;
    const uint D = p.lin.K;
    if (row0 >= I) return;
    const bool has_r1 = (row1 < I);

    const uint m = slot / p.K_topk;
    const uint e = topk_ids[slot];
    if (e >= p.E) return;

    const MoeExpertAddr ga = gate_addrs[e];
    const MoeExpertAddr ua = up_addrs[e];
    const device uchar* gw0 = ga.w + (ulong)row0 * (ulong)p.lin.row_bytes;
    const device uchar* gw1 = ga.w + (ulong)row1 * (ulong)p.lin.row_bytes;
    const device uchar* uw0 = ua.w + (ulong)row0 * (ulong)p.lin.row_bytes;
    const device uchar* uw1 = ua.w + (ulong)row1 * (ulong)p.lin.row_bytes;
    const device half*  xm  = X + (ulong)m * (ulong)D;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint k = tid.x * 8u; k < D; k += 256u) {
        float xv[8], wv[8];
        u_load_x8(xm, k, D, xv);

        univ_load8(gw0, ga.s, ga.b, row0, k, p.lin, wv);
        g0 += moe_dot8(xv, wv);
        univ_load8(uw0, ua.s, ua.b, row0, k, p.lin, wv);
        u0 += moe_dot8(xv, wv);

        if (has_r1) {
            univ_load8(gw1, ga.s, ga.b, row1, k, p.lin, wv);
            g1 += moe_dot8(xv, wv);
            univ_load8(uw1, ua.s, ua.b, row1, k, p.lin, wv);
            u1 += moe_dot8(xv, wv);
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has_r1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (tid.x == 0u) {
        device half* dst = mid_out + (ulong)slot * (ulong)I;
        dst[row0] = clamp_f16(moe_silu(g0) * u0);
        if (has_r1) dst[row1] = clamp_f16(moe_silu(g1) * u1);
    }
}

// Grid: (ceil(D / 8), M, 1), TG: (32, 4, 1)
kernel void univ_moe_down_combine_m1(
    const device half*          mid_in      [[buffer(0)]],
    const device MoeExpertAddr* down_addrs  [[buffer(1)]],
    const device uint*          topk_ids    [[buffer(2)]],
    const device float*         topk_wts    [[buffer(3)]],
    device float*               Y           [[buffer(4)]],
    constant UnivMoeExecParams& p           [[buffer(5)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint3 tid                               [[thread_position_in_threadgroup]])
{
    const uint m = tgid.y;
    if (m >= p.lin.M) return;

    const uint row0 = tgid.x * 8u + tid.y * 2u;
    const uint row1 = row0 + 1u;
    const uint D = p.lin.N;
    const uint I = p.lin.K;
    if (row0 >= D) return;
    const bool has_r1 = (row1 < D);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    const ulong slot_base = (ulong)m * (ulong)p.K_topk;

    for (uint ks = 0u; ks < p.K_topk; ++ks) {
        const ulong slot = slot_base + ks;
        const uint  e    = topk_ids[slot];
        const float wt   = topk_wts[slot];
        if (e >= p.E || wt == 0.0f) continue;

        const MoeExpertAddr da = down_addrs[e];
        const device uchar* dw0 = da.w + (ulong)row0 * (ulong)p.lin.row_bytes;
        const device uchar* dw1 = da.w + (ulong)row1 * (ulong)p.lin.row_bytes;
        const device half*  xm  = mid_in + slot * (ulong)I;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint k = tid.x * 8u; k < I; k += 256u) {
            float xv[8], wv[8];
            u_load_x8(xm, k, I, xv);
            univ_load8(dw0, da.s, da.b, row0, k, p.lin, wv);
            acc0 += moe_dot8(xv, wv);
            if (has_r1) {
                univ_load8(dw1, da.s, da.b, row1, k, p.lin, wv);
                acc1 += moe_dot8(xv, wv);
            }
        }
        tot0 = fma(wt, simd_sum(acc0), tot0);
        if (has_r1) tot1 = fma(wt, simd_sum(acc1), tot1);
    }

    if (tid.x == 0u) {
        device float* yrow = Y + (ulong)m * (ulong)D;
        if (p.lin.add_residual != 0u) {
            yrow[row0] += tot0;
            if (has_r1) yrow[row1] += tot1;
        } else {
            yrow[row0] = tot0;
            if (has_r1) yrow[row1] = tot1;
        }
    }
}

// ============================================================================
// 3. Prefill / Large-Batch Expert-Grouped Path (M > 8)
// ============================================================================

// Single-TG deterministic GPU counting sort + 8-token tile work-item generator.
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void univ_moe_bucket_sort(
    const device uint*          topk_ids       [[buffer(0)]],
    device uint*                sorted_slots   [[buffer(1)]],
    device uint*                slot_to_sorted [[buffer(2)]],
    device uint4*               work_items     [[buffer(3)]],
    device uint*                item_count     [[buffer(4)]],
    constant UnivMoeSortParams& p              [[buffer(5)]],
    uint tid                                   [[thread_index_in_threadgroup]])
{
    const uint E = min(p.E, 1024u);
    const uint S = p.M * p.K;

    threadgroup atomic_uint counts[1024];
    threadgroup atomic_uint cursors[1024];

    for (uint e = tid; e < E; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < S; s += 256u) {
        const uint e = topk_ids[s];
        if (e < E) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint n_items = 0u;
        for (uint e = 0u; e < E; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 8u) {
                const uint cnt = min(8u, c - off);
                work_items[n_items++] = uint4(e, acc + off, cnt, 0u);
            }
            acc += c;
        }
        item_count[0] = n_items;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < S; s += 256u) {
        const uint e = topk_ids[s];
        if (e < E) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
            slot_to_sorted[s] = pos;
        } else {
            slot_to_sorted[s] = 0u;
        }
    }
}

// Streams W_gate[e] and W_up[e] ONCE across up to 8 tokens assigned to expert e.
// Grid: (ceil(I / 8), max_items, 1), TG: (32, 4, 1)
kernel void univ_moe_swiglu_grouped(
    const device half*          X             [[buffer(0)]],
    const device MoeExpertAddr* gate_addrs    [[buffer(1)]],
    const device MoeExpertAddr* up_addrs      [[buffer(2)]],
    const device uint*          sorted_slots  [[buffer(3)]],
    const device uint4*         work_items    [[buffer(4)]],
    const device uint*          item_count    [[buffer(5)]],
    device half*                mid_out       [[buffer(6)]],
    constant UnivMoeExecParams& p             [[buffer(7)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint3 tid                                 [[thread_position_in_threadgroup]])
{
    if (tgid.y >= item_count[0]) return;

    const uint row0 = tgid.x * 8u + tid.y * 2u;
    const uint row1 = row0 + 1u;
    const uint I = p.lin.N;
    const uint D = p.lin.K;
    if (row0 >= I) return;
    const bool has_r1 = (row1 < I);

    const uint4 item  = work_items[tgid.y];
    const uint  e     = item.x;
    const uint  start = item.y;
    const uint  cnt   = min(item.z, 8u);
    if (e >= p.E || cnt == 0u) return;

    uint tok_id[8];
    for (uint t = 0u; t < cnt; ++t) {
        tok_id[t] = sorted_slots[start + t] / p.K_topk;
    }

    const MoeExpertAddr ga = gate_addrs[e];
    const MoeExpertAddr ua = up_addrs[e];
    const device uchar* gw0 = ga.w + (ulong)row0 * (ulong)p.lin.row_bytes;
    const device uchar* gw1 = ga.w + (ulong)row1 * (ulong)p.lin.row_bytes;
    const device uchar* uw0 = ua.w + (ulong)row0 * (ulong)p.lin.row_bytes;
    const device uchar* uw1 = ua.w + (ulong)row1 * (ulong)p.lin.row_bytes;

    float g0[8], u0[8], g1[8], u1[8];
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        g0[t] = 0.0f; u0[t] = 0.0f;
        g1[t] = 0.0f; u1[t] = 0.0f;
    }

    for (uint k = tid.x * 8u; k < D; k += 256u) {
        float wg0[8], wu0[8], wg1[8], wu1[8];
        univ_load8(gw0, ga.s, ga.b, row0, k, p.lin, wg0);
        univ_load8(uw0, ua.s, ua.b, row0, k, p.lin, wu0);
        if (has_r1) {
            univ_load8(gw1, ga.s, ga.b, row1, k, p.lin, wg1);
            univ_load8(uw1, ua.s, ua.b, row1, k, p.lin, wu1);
        }
        for (uint t = 0u; t < cnt; ++t) {
            float xv[8];
            u_load_x8(X + (ulong)tok_id[t] * (ulong)D, k, D, xv);
            g0[t] += moe_dot8(xv, wg0);
            u0[t] += moe_dot8(xv, wu0);
            if (has_r1) {
                g1[t] += moe_dot8(xv, wg1);
                u1[t] += moe_dot8(xv, wu1);
            }
        }
    }

    for (uint t = 0u; t < cnt; ++t) {
        const float gs0 = simd_sum(g0[t]);
        const float us0 = simd_sum(u0[t]);
        const float gs1 = has_r1 ? simd_sum(g1[t]) : 0.0f;
        const float us1 = has_r1 ? simd_sum(u1[t]) : 0.0f;
        if (tid.x == 0u) {
            device half* dst = mid_out + (ulong)(start + t) * (ulong)I;
            dst[row0] = clamp_f16(moe_silu(gs0) * us0);
            if (has_r1) dst[row1] = clamp_f16(moe_silu(gs1) * us1);
        }
    }
}

// Streams W_down[e] ONCE across up to 8 tokens assigned to expert e.
// Grid: (ceil(D / 8), max_items, 1), TG: (32, 4, 1)
kernel void univ_moe_down_grouped(
    const device half*          mid_in      [[buffer(0)]],
    const device MoeExpertAddr* down_addrs  [[buffer(1)]],
    const device uint4*         work_items  [[buffer(2)]],
    const device uint*          item_count  [[buffer(3)]],
    device float*               slots_out   [[buffer(4)]],
    constant UnivMoeExecParams& p           [[buffer(5)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint3 tid                               [[thread_position_in_threadgroup]])
{
    if (tgid.y >= item_count[0]) return;

    const uint row0 = tgid.x * 8u + tid.y * 2u;
    const uint row1 = row0 + 1u;
    const uint D = p.lin.N;
    const uint I = p.lin.K;
    if (row0 >= D) return;
    const bool has_r1 = (row1 < D);

    const uint4 item  = work_items[tgid.y];
    const uint  e     = item.x;
    const uint  start = item.y;
    const uint  cnt   = min(item.z, 8u);
    if (e >= p.E || cnt == 0u) return;

    const MoeExpertAddr da = down_addrs[e];
    const device uchar* dw0 = da.w + (ulong)row0 * (ulong)p.lin.row_bytes;
    const device uchar* dw1 = da.w + (ulong)row1 * (ulong)p.lin.row_bytes;

    float a0[8], a1[8];
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
        a0[t] = 0.0f;
        a1[t] = 0.0f;
    }

    for (uint k = tid.x * 8u; k < I; k += 256u) {
        float wd0[8], wd1[8];
        univ_load8(dw0, da.s, da.b, row0, k, p.lin, wd0);
        if (has_r1) {
            univ_load8(dw1, da.s, da.b, row1, k, p.lin, wd1);
        }
        for (uint t = 0u; t < cnt; ++t) {
            float xv[8];
            u_load_x8(mid_in + (ulong)(start + t) * (ulong)I, k, I, xv);
            a0[t] += moe_dot8(xv, wd0);
            if (has_r1) a1[t] += moe_dot8(xv, wd1);
        }
    }

    for (uint t = 0u; t < cnt; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = has_r1 ? simd_sum(a1[t]) : 0.0f;
        if (tid.x == 0u) {
            device float* dst = slots_out + (ulong)(start + t) * (ulong)D;
            dst[row0] = s0;
            if (has_r1) dst[row1] = s1;
        }
    }
}

// Deterministic k=0..K-1 weighted reduce of sorted expert outputs into Y [M, D].
// Grid: (ceil(D / 256), M, 1), TG: (256, 1, 1)
kernel void univ_moe_weighted_reduce(
    const device float*           slots_out      [[buffer(0)]],
    const device uint*            slot_to_sorted [[buffer(1)]],
    const device float*           topk_wts       [[buffer(2)]],
    device float*                 Y              [[buffer(3)]],
    constant UnivMoeReduceParams& p              [[buffer(4)]],
    uint2 gid                                    [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= p.D || m >= p.M) return;

    const ulong y_idx = (ulong)m * (ulong)p.D + (ulong)d;
    float sum = (p.add_residual != 0u) ? Y[y_idx] : 0.0f;
    const ulong sbase = (ulong)m * (ulong)p.K_topk;
    for (uint ks = 0u; ks < p.K_topk; ++ks) {
        const uint  pos = slot_to_sorted[sbase + ks];
        const float wt  = topk_wts[sbase + ks];
        sum = fma(wt, slots_out[(ulong)pos * (ulong)p.D + (ulong)d], sum);
    }
    Y[y_idx] = sum;
}

// ============================================================================
// 4. Shared Expert Residual Add (with optional sigmoid shared gate)
// Grid: (ceil(D / 256), M, 1), TG: (256, 1, 1)
// ============================================================================
kernel void univ_moe_add_shared(
    const device float*           sh_out        [[buffer(0)]],
    const device float*           sh_gate_logit [[buffer(1)]],
    device float*                 Y             [[buffer(2)]],
    constant UnivMoeSharedParams& p             [[buffer(3)]],
    uint2 gid                                   [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint m = gid.y;
    if (d >= p.D || m >= p.M) return;

    const ulong idx = (ulong)m * (ulong)p.D + (ulong)d;
    const float v = sh_out[idx];
    if (p.has_gate != 0u) {
        const float g = sigmoid_f32(sh_gate_logit[m]);
        Y[idx] = fma(g, v, Y[idx]);
    } else {
        Y[idx] += v;
    }
}
