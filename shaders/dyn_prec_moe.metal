// Offline-compiled Metal 3.0 kernels for Dynamic-Precision Cubic-246 + H_32 Sparse MoE (M=1..16).
// Zero-atomic, 100% bit-exact deterministic, designed for Qwen4-35B-A3B (E=256, D=2048, I=512, K=8, HC=4):
//   1. `dyn_moe_route_gu`:     1-pass per-token deterministic ascending router over D=2048 (shared by W_G, W_U & all K experts!)
//   2. `dyn_moe_gu_p1`:        Zero-SMEM 1-sg/TG L2-Split-K Cubic-246 Gate+Up GEMV (4-col prefetch, 128B coalesced)
//   3. `dyn_moe_gu_p2_swiglu`: L2 reduce + 5-op in-register H_32 inverse + Rms + fused SwiGLU -> MID[slot, I]
//   4. `dyn_moe_gu_fused`:     Single-dispatch 8-sg/TG TG-internal Split-K fused Gate+Up+H_32+SwiGLU (for M >= 4)
//   5. `dyn_moe_route_dn`:     1-pass per-slot deterministic ascending router over I=512 (exploits ~50% SwiGLU sparsity!)
//   6. `dyn_moe_dn_p1`:        Zero-SMEM 1-sg/TG L2-Split-K Cubic-246 Down GEMV
//   7. `dyn_moe_dn_p2_inject`: L2 reduce + H_32 inverse + slot-order weighted sum + exact Q4_G64 shared Down + Y & HC inject
#include <metal_stdlib>
using namespace metal;

struct DynMoeRouteState {
    uint n_b2;
    uint n_b4;
    uint n_b6;
    uint pad0;
};

struct DynMoeParams {
    uint  M;
    uint  D;
    uint  I;
    uint  K_top;
    uint  HC;
    uint  sk;
    uint  lam_mode; // 0=relative, 1=absolute, 2=force2b, 3=force4b, 4=force6b
    float lam;
};

// ============================================================================
// 1. BIT-EXACT CUBIC-246 UNPACK & H_32 INVERSE HELPERS
// ============================================================================
inline half2 cubic_unpack_2b(uint u0, uint j) {
    uint s_j = (j < 4u) ? j : (j + 4u);
    return as_type<half2>(((u0 << s_j) & 0x88008800u) | 0x34003400u);
}

inline half2 cubic_unpack_4b(uint u0, uint u1, uint j) {
    uint s_j = (j < 4u) ? j : (j + 4u);
    uint w2s = u0 << s_j;
    uint b4  = (w2s >> 2u) & 0x02000200u;
    uint b32 = (j <= 3u) ? ((u1 << (7u - 2u * j)) & 0x01800180u)
                         : ((u1 >> (2u * j - 7u)) & 0x01800180u);
    half2 z = as_type<half2>(b4 | b32 | 0x3C403C40u) - half2(1.0h);
    half2 mag = z * fma(half2(1.7637h), z * z, half2(1.6331h));
    return as_type<half2>(as_type<uint>(mag) | (w2s & 0x80008000u));
}

inline half2 cubic_unpack_6b(uint u0, uint u1, uint u2, uint j) {
    uint s_j = (j < 4u) ? j : (j + 4u);
    uint w2s = u0 << s_j;
    uint b4  = (w2s >> 2u) & 0x02000200u;
    uint b32 = (j <= 3u) ? ((u1 << (7u - 2u * j)) & 0x01800180u)
                         : ((u1 >> (2u * j - 7u)) & 0x01800180u);
    uint b10 = (j <= 2u) ? ((u2 << (5u - 2u * j)) & 0x00600060u)
                         : ((u2 >> (2u * j - 5u)) & 0x00600060u);
    half2 z = as_type<half2>(b4 | b32 | b10 | 0x3C103C10u) - half2(1.0h);
    half2 mag = z * fma(half2(1.9212h), z * z, half2(1.5988h));
    return as_type<half2>(as_type<uint>(mag) | (w2s & 0x80008000u));
}

// Exact 5-op in-register unnormalized H_32 butterfly (caller scales by 1/sqrt(32) = 0.176776695f).
inline float fwht32_reg(float v, uint lane) {
    v = simd_shuffle_xor(v, 1u)  + ((lane & 1u)  ? -1.0f : 1.0f) * v;
    v = simd_shuffle_xor(v, 2u)  + ((lane & 2u)  ? -1.0f : 1.0f) * v;
    v = simd_shuffle_xor(v, 4u)  + ((lane & 4u)  ? -1.0f : 1.0f) * v;
    v = simd_shuffle_xor(v, 8u)  + ((lane & 8u)  ? -1.0f : 1.0f) * v;
    v = simd_shuffle_xor(v, 16u) + ((lane & 16u) ? -1.0f : 1.0f) * v;
    return v;
}

inline float dyn_moe_silu(float x) {
    return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

inline uint4 dyn_moe_ld16u(const device uchar* p) {
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline float dyn_moe_bf16(const device uchar* p) {
    return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u);
}

inline float dyn_moe_dot32_tg(uint4 uq, const threadgroup half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        acc0 = fma(float4(h0.x, h1.x, h2.x, h3.x), float4(xv[2u * t]),      acc0);
        acc1 = fma(float4(h0.y, h1.y, h2.y, h3.y), float4(xv[2u * t + 1u]), acc1);
    }
    const float4 s = acc0 + acc1;
    return (s.x + s.y) + (s.z + s.w);
}

// ============================================================================
// 2. SHARED 1-PASS ZERO-ATOMIC DETERMINISTIC COLUMN ROUTER (256 threads / TG)
//    Produces strictly ascending L2/L4/L6 column lists with optional
//    scale-invariant RMS-relative lambda (`lam_mode == 0`).
// ============================================================================
inline void dyn_moe_route_row(
    const device half*     Xrow,
    const device float*    ColSens,
    device DynMoeRouteState* StOut,
    device ushort*         L2Out,
    device ushort*         L4Out,
    device ushort*         L6Out,
    uint K,
    uint lam_mode,
    float lam,
    threadgroup float* sg_sum,
    threadgroup float& tg_mean_imp,
    threadgroup uint*  sg_c2,
    threadgroup uint*  sg_c4,
    threadgroup uint*  sg_c6,
    uint tid,
    uint sg,
    uint lane
) {
    uint forced_t = 0u;
    if      (lam_mode == 2u) forced_t = 1u;
    else if (lam_mode == 3u) forced_t = 2u;
    else if (lam_mode >= 4u || lam <= 0.0f) forced_t = 3u;

    bool skip_all = false;
    float t2 = 0.0f, t4 = 0.0f, t6 = 0.0f;

    if (forced_t == 0u) {
        float lam_eff = lam;
        if (lam_mode == 0u) {
            float local_s = 0.0f;
            for (uint c = tid; c < K; c += 256u) {
                float v = float(Xrow[c]);
                local_s = fma(v * v, ColSens[c], local_s);
            }
            float ss = simd_sum(local_s);
            if (lane == 0u) sg_sum[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) tot += sg_sum[s];
                tg_mean_imp = tot / float(K);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_mean_imp <= 0.0f) {
                skip_all = true;
            } else {
                lam_eff = lam * tg_mean_imp;
            }
        }
        t2 = 2.31576f * lam_eff;
        t4 = 17.81578f * lam_eff;
        t6 = 203.0457f * lam_eff;
    }

    uint base2 = 0u, base4 = 0u, base6 = 0u;
    for (uint c0 = 0u; c0 < K; c0 += 256u) {
        uint c = c0 + tid;
        uint tier = 0u;
        if (c < K && !skip_all) {
            if (forced_t != 0u) {
                tier = forced_t;
            } else {
                float v = float(Xrow[c]);
                float imp = (v * v) * ColSens[c];
                if      (imp >= t6) tier = 3u;
                else if (imp >= t4) tier = 2u;
                else if (imp >= t2) tier = 1u;
            }
        }

        uint is2 = (tier == 1u) ? 1u : 0u;
        uint is4 = (tier == 2u) ? 1u : 0u;
        uint is6 = (tier == 3u) ? 1u : 0u;
        uint p2 = simd_prefix_exclusive_sum(is2);
        uint p4 = simd_prefix_exclusive_sum(is4);
        uint p6 = simd_prefix_exclusive_sum(is6);
        if (lane == 31u) {
            sg_c2[sg] = p2 + is2;
            sg_c4[sg] = p4 + is4;
            sg_c6[sg] = p6 + is6;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint off2 = 0u, off4 = 0u, off6 = 0u;
        uint tot2 = 0u, tot4 = 0u, tot6 = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint v2 = sg_c2[s], v4 = sg_c4[s], v6 = sg_c6[s];
            if (s < sg) { off2 += v2; off4 += v4; off6 += v6; }
            tot2 += v2; tot4 += v4; tot6 += v6;
        }
        if (is2) L2Out[base2 + off2 + p2] = ushort(c);
        if (is4) L4Out[base4 + off4 + p4] = ushort(c);
        if (is6) L6Out[base6 + off6 + p6] = ushort(c);
        base2 += tot2;
        base4 += tot4;
        base6 += tot6;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        StOut->n_b2 = base2;
        StOut->n_b4 = base4;
        StOut->n_b6 = base6;
        StOut->pad0 = 0u;
    }
}

// Per-token GU router: Grid (M, 1, 1), TG (256, 1, 1). Shared across W_G, W_U and all K_top experts of token m!
kernel void dyn_moe_route_gu(
    const device half*       X       [[buffer(0)]],
    const device float*      ColSens [[buffer(1)]],
    device DynMoeRouteState* St      [[buffer(2)]],
    device ushort*           L2      [[buffer(3)]],
    device ushort*           L4      [[buffer(4)]],
    device ushort*           L6      [[buffer(5)]],
    constant DynMoeParams&   p       [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[8];
    threadgroup float tg_mean_imp;
    threadgroup uint  sg_c2[8], sg_c4[8], sg_c6[8];

    uint m = tgid;
    if (m >= p.M) return;
    ulong base = (ulong)m * p.D;
    dyn_moe_route_row(X + base, ColSens, St + m, L2 + base, L4 + base, L6 + base,
                      p.D, p.lam_mode, p.lam,
                      sg_sum, tg_mean_imp, sg_c2, sg_c4, sg_c6, tid, sg, lane);
}

// Per-slot Down router: Grid (M * K_top, 1, 1), TG (256, 1, 1). Exploits per-slot SwiGLU sparsity!
kernel void dyn_moe_route_dn(
    const device half*       MID     [[buffer(0)]],
    const device float*      ColSens [[buffer(1)]],
    device DynMoeRouteState* St      [[buffer(2)]],
    device ushort*           L2      [[buffer(3)]],
    device ushort*           L4      [[buffer(4)]],
    device ushort*           L6      [[buffer(5)]],
    constant DynMoeParams&   p       [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[8];
    threadgroup float tg_mean_imp;
    threadgroup uint  sg_c2[8], sg_c4[8], sg_c6[8];

    uint slot = tgid;
    if (slot >= p.M * p.K_top) return;
    ulong base = (ulong)slot * p.I;
    dyn_moe_route_row(MID + base, ColSens, St + slot, L2 + base, L4 + base, L6 + base,
                      p.I, p.lam_mode, p.lam,
                      sg_sum, tg_mean_imp, sg_c2, sg_c4, sg_c6, tid, sg, lane);
}

// ============================================================================
// 3. SHARED ZERO-SMEM 4-COL PREFETCH CUBIC-246 GEMV SLICE (1 simdgroup = 512 rows)
// ============================================================================
inline void dyn_moe_cubic_gemv_slice(
    const device uint*   w2b,
    const device uint*   w4b,
    const device uint*   w6b,
    const device half*   scb,
    const device half*   xrow,
    const device ushort* l2,
    const device ushort* l4,
    const device ushort* l6,
    uint n_b2,
    uint n_b4,
    uint n_b6,
    uint sid,
    uint sk,
    thread float2 (&acc)[8]
) {
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) acc[j] = float2(0.0f);

    // 2-bit columns
    {
        const uint MS = 0x88008800u, B0 = 0x34003400u;
        uint per = (n_b2 + sk - 1u) / sk;
        uint i0 = sid * per, i1 = min(n_b2, i0 + per), i = i0;
        for (; i + 3u < i1; i += 4u) {
            uint wv[4]; float xv[4];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint c = l2[i + k];
                wv[k] = w2b[(ulong)c * 32ul];
                xv[k] = float(xrow[c]) * float(scb[c]) * 1.6015f;
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint u = wv[k]; float xs = xv[k];
                acc[0] = fma(float2(as_type<half2>(( u         & MS) | B0)), xs, acc[0]);
                acc[1] = fma(float2(as_type<half2>(((u <<  1u) & MS) | B0)), xs, acc[1]);
                acc[2] = fma(float2(as_type<half2>(((u <<  2u) & MS) | B0)), xs, acc[2]);
                acc[3] = fma(float2(as_type<half2>(((u <<  3u) & MS) | B0)), xs, acc[3]);
                acc[4] = fma(float2(as_type<half2>(((u <<  8u) & MS) | B0)), xs, acc[4]);
                acc[5] = fma(float2(as_type<half2>(((u <<  9u) & MS) | B0)), xs, acc[5]);
                acc[6] = fma(float2(as_type<half2>(((u << 10u) & MS) | B0)), xs, acc[6]);
                acc[7] = fma(float2(as_type<half2>(((u << 11u) & MS) | B0)), xs, acc[7]);
            }
        }
        for (; i < i1; ++i) {
            uint c = l2[i]; uint u = w2b[(ulong)c * 32ul];
            float xs = float(xrow[c]) * float(scb[c]) * 1.6015f;
            acc[0] = fma(float2(as_type<half2>(( u         & MS) | B0)), xs, acc[0]);
            acc[1] = fma(float2(as_type<half2>(((u <<  1u) & MS) | B0)), xs, acc[1]);
            acc[2] = fma(float2(as_type<half2>(((u <<  2u) & MS) | B0)), xs, acc[2]);
            acc[3] = fma(float2(as_type<half2>(((u <<  3u) & MS) | B0)), xs, acc[3]);
            acc[4] = fma(float2(as_type<half2>(((u <<  8u) & MS) | B0)), xs, acc[4]);
            acc[5] = fma(float2(as_type<half2>(((u <<  9u) & MS) | B0)), xs, acc[5]);
            acc[6] = fma(float2(as_type<half2>(((u << 10u) & MS) | B0)), xs, acc[6]);
            acc[7] = fma(float2(as_type<half2>(((u << 11u) & MS) | B0)), xs, acc[7]);
        }
    }

    // 4-bit columns
    {
        uint per = (n_b4 + sk - 1u) / sk;
        uint i0 = sid * per, i1 = min(n_b4, i0 + per), i = i0;
        for (; i + 3u < i1; i += 4u) {
            uint w0v[4], w1v[4]; float xv[4];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint c = l4[i + k]; ulong o = (ulong)c * 32ul;
                w0v[k] = w2b[o]; w1v[k] = w4b[o];
                xv[k] = float(xrow[c]) * float(scb[c]);
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint u0 = w0v[k], u1 = w1v[k]; float xs = xv[k];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) acc[j] = fma(float2(cubic_unpack_4b(u0, u1, j)), xs, acc[j]);
            }
        }
        for (; i < i1; ++i) {
            uint c = l4[i]; ulong o = (ulong)c * 32ul;
            uint u0 = w2b[o], u1 = w4b[o];
            float xs = float(xrow[c]) * float(scb[c]);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc[j] = fma(float2(cubic_unpack_4b(u0, u1, j)), xs, acc[j]);
        }
    }

    // 6-bit columns
    {
        uint per = (n_b6 + sk - 1u) / sk;
        uint i0 = sid * per, i1 = min(n_b6, i0 + per), i = i0;
        for (; i + 3u < i1; i += 4u) {
            uint w0v[4], w1v[4], w2v[4]; float xv[4];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint c = l6[i + k]; ulong o = (ulong)c * 32ul;
                w0v[k] = w2b[o]; w1v[k] = w4b[o]; w2v[k] = w6b[o];
                xv[k] = float(xrow[c]) * float(scb[c]);
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint u0 = w0v[k], u1 = w1v[k], u2 = w2v[k]; float xs = xv[k];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) acc[j] = fma(float2(cubic_unpack_6b(u0, u1, u2, j)), xs, acc[j]);
            }
        }
        for (; i < i1; ++i) {
            uint c = l6[i]; ulong o = (ulong)c * 32ul;
            uint u0 = w2b[o], u1 = w4b[o], u2 = w6b[o];
            float xs = float(xrow[c]) * float(scb[c]);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) acc[j] = fma(float2(cubic_unpack_6b(u0, u1, u2, j)), xs, acc[j]);
        }
    }
}

// ============================================================================
// 4. ROUTED GATE + UP: L2-SPLIT-K PASS 1 + SWIGLU PASS 2, AND FUSED SINGLE-DISPATCH
// ============================================================================
// Grid: ((2*I)/512, M * K_top, sk), TG: (32, 1, 1) — Zero SMEM, 128B coalesced!
kernel void dyn_moe_gu_p1(
    const device uint*             W2  [[buffer(0)]],
    const device uint*             W4  [[buffer(1)]],
    const device uint*             W6  [[buffer(2)]],
    const device half*             Sc  [[buffer(3)]],
    const device half*             X   [[buffer(4)]],
    const device uint*             IDX [[buffer(5)]],
    const device ushort*           L2  [[buffer(6)]],
    const device ushort*           L4  [[buffer(7)]],
    const device ushort*           L6  [[buffer(8)]],
    const device DynMoeRouteState* St  [[buffer(9)]],
    device float*                  Yp  [[buffer(10)]],
    constant DynMoeParams&         p   [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint rb = tgid.x, slot = tgid.y, sid = tgid.z;
    uint n_rb_gu = (2u * p.I) >> 9u;
    uint slots = p.M * p.K_top;
    if (rb >= n_rb_gu || slot >= slots || sid >= p.sk) return;

    uint m = slot / p.K_top;
    uint e = IDX[slot];
    ulong exp_rb = (ulong)e * n_rb_gu + rb;
    ulong bo = exp_rb * p.D * 32ul + lane;
    ulong m_off = (ulong)m * p.D;

    float2 acc[8];
    dyn_moe_cubic_gemv_slice(
        W2 + bo, W4 + bo, W6 + bo, Sc + exp_rb * p.D,
        X + m_off, L2 + m_off, L4 + m_off, L6 + m_off,
        St[m].n_b2, St[m].n_b4, St[m].n_b6, sid, p.sk, acc);

    device float* yd = Yp + ((ulong)sid * slots + slot) * (2ul * p.I) + (ulong)rb * 512ul;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        yd[(j * 2u + 0u) * 32u + lane] = acc[j].x;
        yd[(j * 2u + 1u) * 32u + lane] = acc[j].y;
    }
}

// Grid: (I / 32, M * K_top, 1), TG: (32, 1, 1) — L2 reduce + H_32 inverse + Rms + SwiGLU -> MID[slot, r].
kernel void dyn_moe_gu_p2_swiglu(
    const device float*    Yp  [[buffer(0)]],
    const device half*     Rms [[buffer(1)]],
    const device uint*     IDX [[buffer(2)]],
    device half*           MID [[buffer(3)]],
    constant DynMoeParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.x * 32u + lane;
    uint slot = tgid.y;
    uint slots = p.M * p.K_top;
    if (r >= p.I || slot >= slots) return;

    uint e = IDX[slot];
    ulong n_gu = 2ul * p.I;
    ulong sk_stride = (ulong)slots * n_gu;
    ulong base_g = (ulong)slot * n_gu + r;
    ulong base_u = base_g + p.I;

    float gv = 0.0f, uv = 0.0f;
    for (uint s = 0u; s < p.sk; ++s) {
        ulong so = (ulong)s * sk_stride;
        gv += Yp[so + base_g];
        uv += Yp[so + base_u];
    }

    const device half* rms_e = Rms + (ulong)e * n_gu;
    gv = fwht32_reg(gv, lane) * float(rms_e[r])       * 0.176776695f;
    uv = fwht32_reg(uv, lane) * float(rms_e[p.I + r]) * 0.176776695f;

    MID[(ulong)slot * p.I + r] = half(clamp(dyn_moe_silu(gv) * uv, -65504.0f, 65504.0f));
}

// Single-dispatch fused Gate+Up+H_32+SwiGLU for M >= 4 (zero Yp traffic, 8 sg/TG = 4-way split-K for G + 4-way for U!).
// Grid: (I / 512, M * K_top, 1), TG: (256, 1, 1).
kernel void dyn_moe_gu_fused(
    const device uint*             W2  [[buffer(0)]],
    const device uint*             W4  [[buffer(1)]],
    const device uint*             W6  [[buffer(2)]],
    const device half*             Sc  [[buffer(3)]],
    const device half*             Rms [[buffer(4)]],
    const device half*             X   [[buffer(5)]],
    const device uint*             IDX [[buffer(6)]],
    const device ushort*           L2  [[buffer(7)]],
    const device ushort*           L4  [[buffer(8)]],
    const device ushort*           L6  [[buffer(9)]],
    const device DynMoeRouteState* St  [[buffer(10)]],
    device half*                   MID [[buffer(11)]],
    constant DynMoeParams&         p   [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[8u * 512u]; // 16 KiB: sg 0..3 = Gate partials, sg 4..7 = Up partials

    uint rb_i = tgid.x;
    uint slot = tgid.y;
    uint n_rb_i = p.I >> 9u;
    uint slots = p.M * p.K_top;
    if (rb_i >= n_rb_i || slot >= slots) return;

    uint m = slot / p.K_top;
    uint e = IDX[slot];
    uint n_rb_gu = n_rb_i << 1u;
    bool is_up = (sg >= 4u);
    uint sub_sg = sg & 3u;
    uint rb = is_up ? (n_rb_i + rb_i) : rb_i;

    ulong exp_rb = (ulong)e * n_rb_gu + rb;
    ulong bo = exp_rb * p.D * 32ul + lane;
    ulong m_off = (ulong)m * p.D;

    float2 acc[8];
    dyn_moe_cubic_gemv_slice(
        W2 + bo, W4 + bo, W6 + bo, Sc + exp_rb * p.D,
        X + m_off, L2 + m_off, L4 + m_off, L6 + m_off,
        St[m].n_b2, St[m].n_b4, St[m].n_b6, sub_sg, 4u, acc);

    threadgroup float* sd = smem + sg * 512u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        sd[(j * 2u + 0u) * 32u + lane] = acc[j].x;
        sd[(j * 2u + 1u) * 32u + lane] = acc[j].y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half* rms_e = Rms + (ulong)e * (2ul * p.I);
    for (uint t_tile = sg; t_tile < 16u; t_tile += 8u) {
        uint loc_r = t_tile * 32u + lane;
        float gv = (smem[0u * 512u + loc_r] + smem[1u * 512u + loc_r])
                 + (smem[2u * 512u + loc_r] + smem[3u * 512u + loc_r]);
        float uv = (smem[4u * 512u + loc_r] + smem[5u * 512u + loc_r])
                 + (smem[6u * 512u + loc_r] + smem[7u * 512u + loc_r]);
        uint r = rb_i * 512u + loc_r;
        gv = fwht32_reg(gv, lane) * float(rms_e[r])       * 0.176776695f;
        uv = fwht32_reg(uv, lane) * float(rms_e[p.I + r]) * 0.176776695f;
        MID[(ulong)slot * p.I + r] = half(clamp(dyn_moe_silu(gv) * uv, -65504.0f, 65504.0f));
    }
}

// ============================================================================
// 5. ROUTED DOWN: L2-SPLIT-K PASS 1 + PASS 2 (H_32 + SLOT-ORDER SUM + Q4 SHARED + HC INJECT)
// ============================================================================
// Grid: (D / 512, M * K_top, sk), TG: (32, 1, 1) — Zero SMEM, 128B coalesced!
kernel void dyn_moe_dn_p1(
    const device uint*             W2  [[buffer(0)]],
    const device uint*             W4  [[buffer(1)]],
    const device uint*             W6  [[buffer(2)]],
    const device half*             Sc  [[buffer(3)]],
    const device half*             MID [[buffer(4)]],
    const device uint*             IDX [[buffer(5)]],
    const device ushort*           L2  [[buffer(6)]],
    const device ushort*           L4  [[buffer(7)]],
    const device ushort*           L6  [[buffer(8)]],
    const device DynMoeRouteState* St  [[buffer(9)]],
    device float*                  YpD [[buffer(10)]],
    constant DynMoeParams&         p   [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint rb = tgid.x, slot = tgid.y, sid = tgid.z;
    uint n_rb_dn = p.D >> 9u;
    uint slots = p.M * p.K_top;
    if (rb >= n_rb_dn || slot >= slots || sid >= p.sk) return;

    uint e = IDX[slot];
    ulong exp_rb = (ulong)e * n_rb_dn + rb;
    ulong bo = exp_rb * p.I * 32ul + lane;
    ulong s_off = (ulong)slot * p.I;

    float2 acc[8];
    dyn_moe_cubic_gemv_slice(
        W2 + bo, W4 + bo, W6 + bo, Sc + exp_rb * p.I,
        MID + s_off, L2 + s_off, L4 + s_off, L6 + s_off,
        St[slot].n_b2, St[slot].n_b4, St[slot].n_b6, sid, p.sk, acc);

    device float* yd = YpD + ((ulong)sid * slots + slot) * p.D + (ulong)rb * 512ul;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        yd[(j * 2u + 0u) * 32u + lane] = acc[j].x;
        yd[(j * 2u + 1u) * 32u + lane] = acc[j].y;
    }
}

// Grid: (D / 32, M, 1), TG: (32, 1, 1)
// Reduces L2-Split-K Down partials, runs 5-op in-register H_32 inverse + per-expert Rms,
// accumulates routed experts in strictly deterministic slot order j=0..K_top-1, adds exact
// Q4_G64 shared expert down_proj * SGT[m], writes Y[m, row], and fuses H[m, s, row] += Y * INJ[m, s]!
kernel void dyn_moe_dn_p2_inject(
    const device float*    YpD  [[buffer(0)]],
    const device half*     RmsD [[buffer(1)]],
    const device uchar*    WSD  [[buffer(2)]],
    const device uchar*    SSD  [[buffer(3)]],
    const device uchar*    BSD  [[buffer(4)]],
    const device half*     MID  [[buffer(5)]],
    const device uint*     IDX  [[buffer(6)]],
    const device float*    WT   [[buffer(7)]],
    const device float*    SGT  [[buffer(8)]],
    device float*          Y    [[buffer(9)]],
    device float*          H    [[buffer(10)]],
    const device float*    INJ  [[buffer(11)]],
    constant DynMoeParams& p    [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_mid[64]; // 128 B cooperative Q4_G64 shared-expert input cache

    uint row = tgid.x * 32u + lane;
    uint m   = tgid.y;
    if (m >= p.M || row >= p.D) return;

    const ulong mk = (ulong)p.M * p.K_top;
    const ulong sk_stride = mk * p.D;

    // 1. Routed experts in strictly deterministic ascending slot order j = 0 .. K_top - 1
    float y_acc = 0.0f;
    for (uint j = 0u; j < p.K_top; ++j) {
        const ulong slot = (ulong)m * p.K_top + j;
        const uint e = IDX[slot];
        float v = 0.0f;
        for (uint s = 0u; s < p.sk; ++s) {
            v += YpD[(ulong)s * sk_stride + slot * p.D + row];
        }
        v = fwht32_reg(v, lane) * float(RmsD[(ulong)e * p.D + row]) * 0.176776695f;
        y_acc = fma(WT[slot], v, y_acc);
    }

    // 2. Exact Q4_G64 shared expert down_proj (uniform branch across all 32 lanes of token m)
    const float sg_w = SGT[m];
    if (sg_w != 0.0f) {
        const uint KW = p.I >> 3u;
        const uint G  = p.I >> 6u;
        const device half* sh_mid = MID + (mk + m) * p.I;
        const device uchar* wp = WSD + (ulong)row * KW * 4u;
        const device uchar* sp = SSD + (ulong)row * G  * 2u;
        const device uchar* bp = BSD + (ulong)row * G  * 2u;

        float sh_acc = 0.0f;
        for (uint g = 0u; g < G; ++g) {
            const half2 h2 = *(const device half2*)(sh_mid + g * 64u + lane * 2u);
            ((threadgroup half2*)s_mid)[lane] = h2;
            const float xs = simd_sum(float(h2.x) + float(h2.y));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint4 q0 = dyn_moe_ld16u(wp + (g * 8u + 0u) * 4u);
            const uint4 q1 = dyn_moe_ld16u(wp + (g * 8u + 4u) * 4u);
            const float sc = dyn_moe_bf16(sp + g * 2u);
            const float bi = dyn_moe_bf16(bp + g * 2u);
            const float d0 = dyn_moe_dot32_tg(q0, (const threadgroup half4*)s_mid);
            const float d1 = dyn_moe_dot32_tg(q1, (const threadgroup half4*)(s_mid + 32u));
            sh_acc = fma(sc, d0 + d1, fma(bi, xs, sh_acc));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        y_acc = fma(sg_w, sh_acc, y_acc);
    }

    // 3. Write Y[m, row] and fuse Hyper-Connection residual inject H[m, s, row] += y_acc * INJ[m, s]
    Y[(ulong)m * p.D + row] = y_acc;
    for (uint s = 0u; s < p.HC; ++s) {
        const ulong hi = ((ulong)m * p.HC + s) * p.D + row;
        H[hi] = fma(y_acc, INJ[(ulong)m * p.HC + s], H[hi]);
    }
}
