// Offline Two-Tier Template + Function Constant (TFC) shader library for Qwen4 Sparse MoE.
// Preserves deterministic ascending expert-ID ordering, precise::exp softmax/sigmoid, and FP32 accumulation.
// Retires runtime string generation in src/kgen/kgen_moe.cpp.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"
#include "../core/mometal_quant.h"

using namespace metal;

#define MOE_UNROLL _Pragma("clang loop unroll(full)")

constant bool FC_MOE_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_MOE_D         [[function_constant(FC_DIM_D)]];
constant uint FC_MOE_E         [[function_constant(FC_NUM_EXPERTS)]];
constant uint FC_MOE_K         [[function_constant(FC_TOP_K)]];
constant uint FC_MOE_I         [[function_constant(FC_DIM_INTER)]];
constant uint FC_MOE_HC        [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_MOE_QS_RAW    [[function_constant(FC_QUANT_SCHEME)]];
constant bool HAS_FC_MOE_QS    = is_function_constant_defined(FC_MOE_QS_RAW);
constant uint FC_MOE_QS        = HAS_FC_MOE_QS ? FC_MOE_QS_RAW : 0u;
constant uint FC_MOE_QS0       = qscheme_lane(FC_MOE_QS, 0u);
constant uint FC_MOE_QS1       = qscheme_lane(FC_MOE_QS, 1u);
constant uint FC_MOE_QS2       = qscheme_lane(FC_MOE_QS, 2u);
constant uint FC_MOE_QS3       = qscheme_lane(FC_MOE_QS, 3u);

struct TfcMoeRt { uint M; };

inline uint4 moe_ld16(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline uint2 moe_ld8(const device uchar* p, bool a16) {
    if (a16) return *(const device uint2*)p;
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline float moe_bf(const device uchar* p) {
    return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u);
}

inline float4 moe_bf4(uint2 w) {
    return float4(as_type<float>(w.x << 16u), as_type<float>(w.x & 0xFFFF0000u),
                  as_type<float>(w.y << 16u), as_type<float>(w.y & 0xFFFF0000u));
}

inline float moe_dot8bf(uint4 w, uint4 xu) {
    const float4 p = fma(moe_bf4(w.xy), float4(as_type<half4>(xu.xy)),
                         moe_bf4(w.zw) * float4(as_type<half4>(xu.zw)));
    return (p.x + p.y) + (p.z + p.w);
}

inline float moe_silu(float x) { return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f; }

inline float moe_dot32(uint4 uq, const thread half4* xv) {
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    MOE_UNROLL for (uint t = 0u; t < 4u; ++t) {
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

// ============================================================================
// 1. Router GEMV (1..8 rows) & Router Tiled GEMM (any M)
// ============================================================================
kernel void tfc_moe_router1(
    const device uchar* WR [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       L  [[buffer(2)]],
    constant TfcMoeRt&  rt [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint RT = 2u, MR = 8u;
    const uint D = FC_MOE_D, E = FC_MOE_E, KQ = D >> 2u;
    const uint M = rt.M, e0 = tgid * RT;
    float acc[RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r)
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[r][m] = 0.0f;

    for (uint st = 0u; st < KQ / 256u; ++st) {
        const uint k = sg * KQ + st * 256u + lane * 8u;
        uint4 wv[RT];
        MOE_UNROLL for (uint r = 0u; r < RT; ++r) wv[r] = moe_ld16(WR + (ulong(e0 + r) * D + k) * 2u, FC_MOE_ALIGNED16);
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const uint4 xu = *(const device uint4*)(X + ulong(m) * D + k);
                MOE_UNROLL for (uint r = 0u; r < RT; ++r) acc[r][m] += moe_dot8bf(wv[r], xu);
            }
        }
    }
    threadgroup float red[4][RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r) {
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float v = simd_sum(acc[r][m]);
                if (lane == 0u) red[sg][r][m] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RT * MR) {
        const uint r = tid / MR, m = tid % MR;
        if (m < M) L[ulong(m) * E + e0 + r] = (red[0][r][m] + red[1][r][m]) + (red[2][r][m] + red[3][r][m]);
    }
}

kernel void tfc_moe_routert(
    const device uchar* WR [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       L  [[buffer(2)]],
    constant TfcMoeRt&  rt [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BK = 32u;
    const uint D = FC_MOE_D, E = FC_MOE_E;
    const uint M = rt.M, m0 = tgid.y * 32u, e0 = tgid.x * 64u;
    threadgroup float sA[32][BK];
    threadgroup float sB[64][BK];
    const uint sg_m = (sg >> 1u) * 16u, sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    MOE_UNROLL for (uint i = 0u; i < 2u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = (m0 + ar) < M;
    const device half* xr = X + ulong(aok ? (m0 + ar) : 0u) * D + ac;
    const uint br = tid >> 1u, bc = (tid & 1u) * 16u;
    const device uchar* wr = WR + (ulong(e0 + br) * D + bc) * 2u;
    for (uint k0 = 0u; k0 < D; k0 += BK) {
        const uint4 xu = aok ? *(const device uint4*)(xr + k0) : uint4(0u);
        *(threadgroup float4*)(&sA[ar][ac])      = float4(as_type<half4>(xu.xy));
        *(threadgroup float4*)(&sA[ar][ac + 4u]) = float4(as_type<half4>(xu.zw));
        const uint4 w0 = moe_ld16(wr + k0 * 2u, FC_MOE_ALIGNED16);
        const uint4 w1 = moe_ld16(wr + k0 * 2u + 16u, FC_MOE_ALIGNED16);
        *(threadgroup float4*)(&sB[br][bc])       = moe_bf4(w0.xy);
        *(threadgroup float4*)(&sB[br][bc + 4u])  = moe_bf4(w0.zw);
        *(threadgroup float4*)(&sB[br][bc + 8u])  = moe_bf4(w1.xy);
        *(threadgroup float4*)(&sB[br][bc + 12u]) = moe_bf4(w1.zw);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a[2], b[4];
            MOE_UNROLL for (uint i = 0u; i < 2u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], BK);
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[sg_n + 8u * j][kk], BK, ulong2(0, 0), true);
            MOE_UNROLL for (uint i = 0u; i < 2u; ++i)
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < M) {
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j)
                *(device float2*)(L + ulong(gm) * E + e0 + sg_n + 8u * j + fn) =
                    float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
        }
    }
}

// ============================================================================
// 2. Top-K Router Selection + Shared Gate Sigmoid (deterministic ascending IDs)
// ============================================================================
template <uint EPL_CAP, uint K_CAP>
kernel void tfc_moe_topk_impl(
    const device float* L  [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    const device uchar* SW [[buffer(2)]],
    const device uchar* SS [[buffer(3)]],
    const device uchar* SB [[buffer(4)]],
    device uint*  IDX [[buffer(5)]],
    device float* WT  [[buffer(6)]],
    device float* SG  [[buffer(7)]],
    constant TfcMoeRt& rt [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_MOE_D, E = FC_MOE_E, K = FC_MOE_K, EPL = E >> 5u, G = D >> 6u;
    const uint m = tgid * 4u + sg;
    if (m >= rt.M) return;
    float v[EPL_CAP];
    MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j)
        v[j] = (j < EPL) ? L[ulong(m) * E + j * 32u + lane] : -INFINITY;

    uint  sel_i[K_CAP];
    float sel_v[K_CAP];
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < K) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j)
                if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint  oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            sel_i[t] = bi;
            sel_v[t] = bv;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j)
                if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
        } else {
            sel_i[t] = 0xFFFFFFFFu;
            sel_v[t] = -INFINITY;
        }
    }
    uint  my_i = 0u;
    float my_v = 0.0f;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) if (t < K && lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
    uint rank = 0u;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) if (t < K) rank += (sel_i[t] < my_i) ? 1u : 0u;
    const float ex = (lane < K) ? precise::exp(my_v - sel_v[0]) : 0.0f;
    const float tot = simd_sum(ex);
    if (lane < K) {
        IDX[ulong(m) * K + rank] = my_i;
        WT[ulong(m) * K + rank] = ex / tot;
    }
    float acc = 0.0f;
    if (FC_MOE_QS0 == 0u) {
        for (uint g = lane; g < G; g += 32u) {
            const uint4 q0 = moe_ld16(SW + g * 32u, FC_MOE_ALIGNED16);
            const uint4 q1 = moe_ld16(SW + g * 32u + 16u, FC_MOE_ALIGNED16);
            const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
            const device half4* xp = (const device half4*)(X + ulong(m) * D + g * 64u);
            half4 xv[16];
            float xs = 0.0f;
            MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                const half4 h = xp[j];
                xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            acc += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
        }
    } else {
        for (uint g = lane; g < G; g += 32u) {
            acc += tfc_dot64_scheme_h4(SW, SS, SB, g, FC_MOE_QS0, FC_MOE_ALIGNED16, X + ulong(m) * D + g * 64u);
        }
    }
    const float z = simd_sum(acc);
    if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
}

#define INST_MOE_TOPK(EPL, K) \
    template [[host_name("tfc_moe_topk_epl" #EPL "_k" #K)]] \
    kernel void tfc_moe_topk_impl<EPL##u, K##u>(const device float*, const device half*, const device uchar*, const device uchar*, const device uchar*, device uint*, device float*, device float*, constant TfcMoeRt&, uint, uint, uint)

INST_MOE_TOPK(2, 4); INST_MOE_TOPK(2, 8); INST_MOE_TOPK(2, 16);
INST_MOE_TOPK(4, 4); INST_MOE_TOPK(4, 8); INST_MOE_TOPK(4, 16);
INST_MOE_TOPK(8, 4); INST_MOE_TOPK(8, 8); INST_MOE_TOPK(8, 16);
#undef INST_MOE_TOPK

// ============================================================================
// 3. Bucket Sort (1024-thread primary + 512-thread Apple7/8 fallback, BM=8/32/64)
// ============================================================================
template <uint BM, uint TG>
kernel void tfc_moe_sort_impl(
    const device uint* IDX [[buffer(0)]],
    device uint*  SORTED   [[buffer(1)]],
    device uint4* ITEMS    [[buffer(2)]],
    device uint*  NIT      [[buffer(3)]],
    device uint*  CNT      [[buffer(4)]],
    constant TfcMoeRt& rt  [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NSG = TG / 32u;
    const uint E = FC_MOE_E, K = FC_MOE_K, Q = TG / E;
    threadgroup uint s_idx[4096];
    threadgroup uint s_cq[TG];
    threadgroup uint s_t[NSG], s_c[NSG];
    threadgroup uint s_off[256];
    const uint M = rt.M, S = M * K, SW = S >> 2u;
    for (uint i = tid; i < SW; i += TG) {
        const uint4 v = ((const device uint4*)IDX)[i];
        s_idx[i] = v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tid % E, q = tid / E;
    const uint qw = (SW + Q - 1u) / Q, lo = min(SW, q * qw), hi = min(SW, lo + qw);
    const uint pat = e * 0x01010101u;
    uint c = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        c += popcount(~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu));
    }
    s_cq[q * E + e] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0u, ch = 0u;
    if (tid < E) {
        for (uint qq = 0u; qq < Q; ++qq) tot += s_cq[qq * E + tid];
    } else if (tid == E) {
        tot = M;
    }
    if (tid <= E) ch = (tot + BM - 1u) / BM;
    const uint pt = simd_prefix_exclusive_sum(tot), pc = simd_prefix_exclusive_sum(ch);
    if (lane == 31u) { s_t[sg] = pt + tot; s_c[sg] = pc + ch; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint a = (lane < NSG) ? s_t[lane] : 0u, b = (lane < NSG) ? s_c[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a), eb = simd_prefix_exclusive_sum(b);
        if (lane < NSG) { s_t[lane] = ea; s_c[lane] = eb; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off = s_t[sg] + pt, ioff = s_c[sg] + pc;
    if (tid <= E) {
        CNT[tid] = tot;
        CNT[E + 1u + tid] = off;
        for (uint j = 0u; j < ch; ++j) ITEMS[ioff + j] = uint4(tid, off + j * BM, min(BM, tot - j * BM), 0u);
        if (tid < E) s_off[tid] = off;
        else NIT[0] = ioff + ch;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = s_off[e];
    for (uint qq = 0u; qq < q; ++qq) pos += s_cq[qq * E + e];
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        uint z = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
        while (z != 0u) {
            SORTED[pos++] = i * 4u + (ctz(z) >> 3u);
            z &= z - 1u;
        }
    }
    for (uint i = tid; i < M; i += TG) SORTED[S + i] = S + i;
}

template [[host_name("tfc_moe_sort_bm8")]]        kernel void tfc_moe_sort_impl<8u,  1024u>(const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm32")]]       kernel void tfc_moe_sort_impl<32u, 1024u>(const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm8_tg512")]]  kernel void tfc_moe_sort_impl<8u,  512u> (const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm32_tg512")]] kernel void tfc_moe_sort_impl<32u, 512u> (const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, uint, uint, uint);

template <uint TG>
kernel void tfc_moe_sort_bm64_impl(
    const device uint* IDX [[buffer(0)]],
    device uint*  SORTED   [[buffer(1)]],
    device uint4* ITEMS    [[buffer(2)]],
    device uint*  NIT      [[buffer(3)]],
    device uint*  CNT      [[buffer(4)]],
    constant TfcMoeRt& rt  [[buffer(5)]],
    device uint4* ITEMS_S  [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NSG = TG / 32u, BM = 64u, SMALL = 32u;
    const uint E = FC_MOE_E, K = FC_MOE_K, Q = TG / E;
    threadgroup uint s_idx[4096];
    threadgroup uint s_cq[TG];
    threadgroup uint s_t[NSG], s_c[NSG], s_s[NSG];
    threadgroup uint s_off[256];
    const uint M = rt.M, S = M * K, SW = S >> 2u;
    for (uint i = tid; i < SW; i += TG) {
        const uint4 v = ((const device uint4*)IDX)[i];
        s_idx[i] = v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tid % E, q = tid / E;
    const uint qw = (SW + Q - 1u) / Q, lo = min(SW, q * qw), hi = min(SW, lo + qw);
    const uint pat = e * 0x01010101u;
    uint c = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        c += popcount(~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu));
    }
    s_cq[q * E + e] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0u, ch = 0u, chs = 0u;
    if (tid < E) {
        for (uint qq = 0u; qq < Q; ++qq) tot += s_cq[qq * E + tid];
    }
    if (tid <= E) {
        const uint r = tot % BM;
        ch = tot / BM + (r > SMALL ? 1u : 0u);
        chs = (r != 0u && r <= SMALL) ? 1u : 0u;
    }
    const uint pt = simd_prefix_exclusive_sum(tot), pc = simd_prefix_exclusive_sum(ch), ps = simd_prefix_exclusive_sum(chs);
    if (lane == 31u) { s_t[sg] = pt + tot; s_c[sg] = pc + ch; s_s[sg] = ps + chs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint a = (lane < NSG) ? s_t[lane] : 0u, b = (lane < NSG) ? s_c[lane] : 0u;
        const uint ea = simd_prefix_exclusive_sum(a), eb = simd_prefix_exclusive_sum(b);
        if (lane < NSG) { s_t[lane] = ea; s_c[lane] = eb; }
        const uint cs = (lane < NSG) ? s_s[lane] : 0u, ecs = simd_prefix_exclusive_sum(cs);
        if (lane < NSG) s_s[lane] = ecs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off = s_t[sg] + pt, ioff = s_c[sg] + pc;
    if (tid <= E) {
        CNT[tid] = tot;
        CNT[E + 1u + tid] = off;
        for (uint j = 0u; j < ch; ++j) ITEMS[ioff + j] = uint4(tid, off + j * BM, min(BM, tot - j * BM), 0u);
        const uint ioffs = s_s[sg] + ps;
        if (chs != 0u) ITEMS_S[ioffs] = uint4(tid, off + (tot / BM) * BM, tot % BM, 0u);
        if (tid == E) NIT[1] = ioffs + chs;
        if (tid < E) s_off[tid] = off;
        else NIT[0] = ioff + ch;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = s_off[e];
    for (uint qq = 0u; qq < q; ++qq) pos += s_cq[qq * E + e];
    for (uint i = lo; i < hi; ++i) {
        const uint x = s_idx[i] ^ pat;
        uint z = ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu);
        while (z != 0u) {
            SORTED[pos++] = i * 4u + (ctz(z) >> 3u);
            z &= z - 1u;
        }
    }
    for (uint i = tid; i < M; i += TG) SORTED[S + i] = S + i;
}

template [[host_name("tfc_moe_sort_bm64")]]       kernel void tfc_moe_sort_bm64_impl<1024u>(const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, device uint4*, uint, uint, uint);
template [[host_name("tfc_moe_sort_bm64_tg512")]] kernel void tfc_moe_sort_bm64_impl<512u> (const device uint*, device uint*, device uint4*, device uint*, device uint*, constant TfcMoeRt&, device uint4*, uint, uint, uint);

// ============================================================================
// 4. Decode Path (GU1 & DN1)
// ============================================================================
kernel void tfc_moe_gu1(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* IDX [[buffer(13)]], device half* MID [[buffer(14)]],
    constant TfcMoeRt& rt [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u;
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, KW = D >> 3u, G = D >> 6u;
    const ulong rb_g  = qscheme_row_bytes(D, FC_MOE_QS0), sb_g  = qscheme_scale_row_bytes(D, FC_MOE_QS0);
    const ulong rb_u  = qscheme_row_bytes(D, FC_MOE_QS1), sb_u  = qscheme_scale_row_bytes(D, FC_MOE_QS1);
    const ulong rb_sg = qscheme_row_bytes(D, FC_MOE_QS2), sb_sg = qscheme_scale_row_bytes(D, FC_MOE_QS2);
    const ulong rb_su = qscheme_row_bytes(D, FC_MOE_QS3), sb_su = qscheme_scale_row_bytes(D, FC_MOE_QS3);
    const ulong EW_g = ulong(I) * rb_g, ES_g = ulong(I) * sb_g;
    const ulong EW_u = ulong(I) * rb_u, ES_u = ulong(I) * sb_u;
    const uint slot = tgid.y, S = rt.M * KT;
    const bool sh = slot >= S;
    const uint m = sh ? (slot - S) : (slot / KT), e = sh ? 0u : IDX[slot];
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW_g;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES_g;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES_g;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW_u;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES_u;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES_u;

    const uint o0 = (tgid.x * 4u + sg) * R;
    const device half* xr = X + ulong(m) * D;
    float ag[R] = {0.0f, 0.0f}, au[R] = {0.0f, 0.0f};
    if (FC_MOE_QS == 0u) {
        for (uint it = 0u; it < KW / 128u; ++it) {
            const uint wi = it * 128u + lane * 4u, g = wi >> 3u;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + wi * 8u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const ulong o = o0 + r;
                const uint4 qg = moe_ld16(W_G + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
                const uint4 qu = moe_ld16(W_U + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
                const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
                const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
                ag[r] = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag[r]));
                au[r] = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au[r]));
            }
        }
    } else {
        for (uint it = 0u; it < KW / 128u; ++it) {
            const uint wi = it * 128u + lane * 4u, k_elem = wi * 8u;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + k_elem);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const ulong o = o0 + r;
                if (sh) {
                    ag[r] += tfc_dot32_scheme_h4(W_G + o * rb_sg, S_G + o * sb_sg, B_G + o * sb_sg, k_elem, FC_MOE_QS2, FC_MOE_ALIGNED16, xv, xs);
                    au[r] += tfc_dot32_scheme_h4(W_U + o * rb_su, S_U + o * sb_su, B_U + o * sb_su, k_elem, FC_MOE_QS3, FC_MOE_ALIGNED16, xv, xs);
                } else {
                    ag[r] += tfc_dot32_scheme_h4(W_G + o * rb_g, S_G + o * sb_g, B_G + o * sb_g, k_elem, FC_MOE_QS0, FC_MOE_ALIGNED16, xv, xs);
                    au[r] += tfc_dot32_scheme_h4(W_U + o * rb_u, S_U + o * sb_u, B_U + o * sb_u, k_elem, FC_MOE_QS1, FC_MOE_ALIGNED16, xv, xs);
                }
            }
        }
    }
    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[ulong(slot) * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
    }
}

template <uint NP_CAP, uint SMID_CAP>
kernel void tfc_moe_dn1_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, KW = I >> 3u, G = I >> 6u;
    const uint LPR = I >> 5u, RPP = 32u / LPR, R_EFF = max(2u, RPP), NP = R_EFF / RPP;
    const ulong rb_d  = qscheme_row_bytes(I, FC_MOE_QS0), sb_d  = qscheme_scale_row_bytes(I, FC_MOE_QS0);
    const ulong rb_sd = qscheme_row_bytes(I, FC_MOE_QS1), sb_sd = qscheme_scale_row_bytes(I, FC_MOE_QS1);
    const ulong EW = ulong(D) * rb_d, ES = ulong(D) * sb_d;
    const uint m = tgid.y, S = rt.M * KT;
    threadgroup half smid[SMID_CAP];
    const uint i8 = I >> 3u;
    for (uint i = tid; i < (KT + 1u) * i8; i += 128u) {
        const uint j = i / i8, c = i % i8;
        const uint slot = (j < KT) ? (m * KT + j) : (S + m);
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + ulong(slot) * I + c * 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R_EFF;
    float acc[NP_CAP];
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) acc[p] = 0.0f;
    for (uint j = 0u; j <= KT; ++j) {
        const bool sh = (j == KT);
        const uint e = sh ? 0u : IDX[ulong(m) * KT + j];
        const float wj = sh ? SGT[m] : WT[ulong(m) * KT + j];
        const device uchar* W_D = sh ? WSD : WD + ulong(e) * EW;
        const device uchar* S_D = sh ? SSD : SD + ulong(e) * ES;
        const device uchar* B_D = sh ? BSD : BD + ulong(e) * ES;
        half4 xv[8];
        float xs = 0.0f;
        const threadgroup half4* xp = (const threadgroup half4*)(smid + j * I + hl * 32u);
        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
            if (p < NP) {
                const ulong o = ob + p * RPP + sub;
                if (FC_MOE_QS0 == 0u && FC_MOE_QS1 == 0u) {
                    const uint4 uq = moe_ld16(W_D + (o * KW + hl * 4u) * 4u, FC_MOE_ALIGNED16);
                    const float sc = moe_bf(S_D + (o * G + (hl >> 1u)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1u)) * 2u);
                    acc[p] = fma(wj, fma(sc, moe_dot32(uq, xv), bi * xs), acc[p]);
                } else {
                    const float dv = sh
                        ? tfc_dot32_scheme_h4(W_D + o * rb_sd, S_D + o * sb_sd, B_D + o * sb_sd, hl * 32u, FC_MOE_QS1, FC_MOE_ALIGNED16, xv, xs)
                        : tfc_dot32_scheme_h4(W_D + o * rb_d,  S_D + o * sb_d,  B_D + o * sb_d,  hl * 32u, FC_MOE_QS0, FC_MOE_ALIGNED16, xv, xs);
                    acc[p] = fma(wj, dv, acc[p]);
                }
            }
        }
    }
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
        if (p < NP) {
            float v = acc[p];
            for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
            if (hl == 0u) Y[ulong(m) * D + ob + p * RPP + sub] = v;
        }
    }
}

template [[host_name("tfc_moe_dn1_np1_s4608")]] kernel void tfc_moe_dn1_impl<1u, 4608u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dn1_np1")]] kernel void tfc_moe_dn1_impl<1u, 12288u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dn1_np2")]] kernel void tfc_moe_dn1_impl<2u, 12288u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, uint2, uint, uint, uint);

// ============================================================================
// 5. Grouped 32-Row Tiled GEMM (GUT & DNT)
// ============================================================================
#define MOE_DEQUANT32(WQ, DST) do { \
    const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
    const uint _ws[4] = {(WQ).x, (WQ).y, (WQ).z, (WQ).w}; \
    MOE_UNROLL for (uint _w = 0u; _w < 4u; ++_w) { \
        const uint _u = _ws[_w]; \
        const half2 _h0 = fma(as_type<half2>(( _u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h1 = fma(as_type<half2>(((_u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h2 = fma(as_type<half2>(((_u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 _h3 = fma(as_type<half2>(((_u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        (DST)[2u * _w]      = half4(_h0.x, _h1.x, _h2.x, _h3.x); \
        (DST)[2u * _w + 1u] = half4(_h0.y, _h1.y, _h2.y, _h3.y); \
    } \
} while (0)

kernel void tfc_moe_gut(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant TfcMoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BK = 32u, BNW = 64u;
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, KW = KD >> 3u, G = KD >> 6u;
    const ulong rb_g  = qscheme_row_bytes(KD, FC_MOE_QS0), sb_g  = qscheme_scale_row_bytes(KD, FC_MOE_QS0);
    const ulong rb_u  = qscheme_row_bytes(KD, FC_MOE_QS1), sb_u  = qscheme_scale_row_bytes(KD, FC_MOE_QS1);
    const ulong rb_sg = qscheme_row_bytes(KD, FC_MOE_QS2), sb_sg = qscheme_scale_row_bytes(KD, FC_MOE_QS2);
    const ulong rb_su = qscheme_row_bytes(KD, FC_MOE_QS3), sb_su = qscheme_scale_row_bytes(KD, FC_MOE_QS3);
    const ulong EW_g = ulong(N) * rb_g, ES_g = ulong(N) * sb_g;
    const ulong EW_u = ulong(N) * rb_u, ES_u = ulong(N) * sb_u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW_g;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES_g;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES_g;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW_u;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES_u;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES_u;
    const bool is_u = tid >= BNW;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
    const ulong wrow = n0 + (tid % BNW);
    const ulong row_rb = sh ? (is_u ? rb_su : rb_sg) : (is_u ? rb_u : rb_g);
    const ulong row_sb = sh ? (is_u ? sb_su : sb_sg) : (is_u ? sb_u : sb_g);
    const device uchar* wp = W_ + wrow * row_rb;
    const device uchar* sp = S_ + wrow * row_sb;
    const device uchar* bp = B_ + wrow * row_sb;
    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
    const uint S = rt.M * KT;
    uint arow = 0u;
    if (aok) { const uint sl = SORTED[p0 + ar]; arow = (sl < S) ? (sl / KT) : (sl - S); }
    const device half* ap = X + ulong(arow) * KD + ac;

    threadgroup half sA[BM][BK];
    threadgroup half sB[128][BK];
    const uint nrb = (cnt + 7u) >> 3u;
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_MOE_QS == 0u) {
        uint4 wq = moe_ld16(wp, FC_MOE_ALIGNED16);
        float sc = moe_bf(sp), bi = moe_bf(bp);
        uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
        { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < KD; k0 += 64u) {
            const uint k1 = k0 + 32u;
            wq = moe_ld16(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
            xa = aok ? *(const device uint4*)(ap + k1) : uint4(0u);
            MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                simdgroup_load(bm[0], &sB[sg * 16u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[1], &sB[sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[2], &sB[BNW + sg * 16u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[3], &sB[BNW + sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
                MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                    if (rb < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[rb * 8u][kk], BK);
                        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k2 = k0 + 64u;
            const bool nxt = k2 < KD;
            if (nxt) {
                wq = moe_ld16(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
                sc = moe_bf(sp + (k2 >> 6u) * 2u);
                bi = moe_bf(bp + (k2 >> 6u) * 2u);
                xa = aok ? *(const device uint4*)(ap + k2) : uint4(0u);
            }
            MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                simdgroup_load(bm[0], &sB[sg * 16u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[1], &sB[sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[2], &sB[BNW + sg * 16u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[3], &sB[BNW + sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
                MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                    if (rb < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[rb * 8u][kk], BK);
                        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                    }
                }
            }
            if (nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        (void)KW; (void)G;
        for (uint k0 = 0u; k0 < KD; k0 += 32u) {
            threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]);
            if (sh) {
                if (is_u) {
                    tfc_dequant16_to_tg(wp, sp, bp, k0,       FC_MOE_QS3, FC_MOE_ALIGNED16, d);
                    tfc_dequant16_to_tg(wp, sp, bp, k0 + 16u, FC_MOE_QS3, FC_MOE_ALIGNED16, d + 4u);
                } else {
                    tfc_dequant16_to_tg(wp, sp, bp, k0,       FC_MOE_QS2, FC_MOE_ALIGNED16, d);
                    tfc_dequant16_to_tg(wp, sp, bp, k0 + 16u, FC_MOE_QS2, FC_MOE_ALIGNED16, d + 4u);
                }
            } else {
                if (is_u) {
                    tfc_dequant16_to_tg(wp, sp, bp, k0,       FC_MOE_QS1, FC_MOE_ALIGNED16, d);
                    tfc_dequant16_to_tg(wp, sp, bp, k0 + 16u, FC_MOE_QS1, FC_MOE_ALIGNED16, d + 4u);
                } else {
                    tfc_dequant16_to_tg(wp, sp, bp, k0,       FC_MOE_QS0, FC_MOE_ALIGNED16, d);
                    tfc_dequant16_to_tg(wp, sp, bp, k0 + 16u, FC_MOE_QS0, FC_MOE_ALIGNED16, d + 4u);
                }
            }
            *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                simdgroup_load(bm[0], &sB[sg * 16u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[1], &sB[sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[2], &sB[BNW + sg * 16u][kk], BK, ulong2(0, 0), true);
                simdgroup_load(bm[3], &sB[BNW + sg * 16u + 8u][kk], BK, ulong2(0, 0), true);
                MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                    if (rb < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[rb * 8u][kk], BK);
                        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
        const uint r = rb * 8u + fm;
        if (rb < nrb && r < cnt) {
            device half* yr = MID + ulong(p0 + r) * N;
            MOE_UNROLL for (uint c = 0u; c < 2u; ++c) {
                const uint col = n0 + sg * 16u + 8u * c + fn;
                const float g0 = acc[rb][c].thread_elements()[0], g1 = acc[rb][c].thread_elements()[1];
                const float u0 = acc[rb][2u + c].thread_elements()[0], u1 = acc[rb][2u + c].thread_elements()[1];
                *(device half2*)(yr + col) = half2(tfc_clamp_h(moe_silu(g0) * u0), tfc_clamp_h(moe_silu(g1) * u1));
            }
        }
    }
}

kernel void tfc_moe_dnt(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    constexpr uint BM = 32u, BK = 32u, BNW = 128u;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, KW = KD >> 3u, G = KD >> 6u;
    const ulong rb_d  = qscheme_row_bytes(KD, FC_MOE_QS0), sb_d  = qscheme_scale_row_bytes(KD, FC_MOE_QS0);
    const ulong rb_sd = qscheme_row_bytes(KD, FC_MOE_QS1), sb_sd = qscheme_scale_row_bytes(KD, FC_MOE_QS1);
    const ulong EW = ulong(N) * rb_d, ES = ulong(N) * sb_d;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, n0 = tgid.x * BNW;
    const bool sh = e >= E;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const ulong wrow = n0 + tid;
    const ulong row_rb = sh ? rb_sd : rb_d;
    const ulong row_sb = sh ? sb_sd : sb_d;
    const device uchar* wp = W_ + wrow * row_rb;
    const device uchar* sp = S_ + wrow * row_sb;
    const device uchar* bp = B_ + wrow * row_sb;
    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
    const device half* ap = MID + ulong(aok ? (p0 + ar) : p0) * KD + ac;

    threadgroup half sA[BM][BK];
    threadgroup half sB[128][BK];
    const uint nrb = (cnt + 7u) >> 3u;
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_MOE_QS0 == 0u && FC_MOE_QS1 == 0u) {
        uint4 wq = moe_ld16(wp, FC_MOE_ALIGNED16);
        float sc = moe_bf(sp), bi = moe_bf(bp);
        uint4 xa = aok ? *(const device uint4*)ap : uint4(0u);
        { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < KD; k0 += 64u) {
            const uint k1 = k0 + 32u;
            wq = moe_ld16(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
            xa = aok ? *(const device uint4*)(ap + k1) : uint4(0u);
            MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg * 32u + 8u * j][kk], BK, ulong2(0, 0), true);
                MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                    if (rb < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[rb * 8u][kk], BK);
                        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k2 = k0 + 64u;
            const bool nxt = k2 < KD;
            if (nxt) {
                wq = moe_ld16(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
                sc = moe_bf(sp + (k2 >> 6u) * 2u);
                bi = moe_bf(bp + (k2 >> 6u) * 2u);
                xa = aok ? *(const device uint4*)(ap + k2) : uint4(0u);
            }
            MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg * 32u + 8u * j][kk], BK, ulong2(0, 0), true);
                MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                    if (rb < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[rb * 8u][kk], BK);
                        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                    }
                }
            }
            if (nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                { threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]); MOE_DEQUANT32(wq, d); *(threadgroup uint4*)(&sA[ar][ac]) = xa; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        (void)KW; (void)G;
        for (uint k0 = 0u; k0 < KD; k0 += 32u) {
            threadgroup half4* d = (threadgroup half4*)(&sB[tid][0]);
            if (sh) {
                tfc_dequant16_to_tg(wp, sp, bp, k0,       FC_MOE_QS1, FC_MOE_ALIGNED16, d);
                tfc_dequant16_to_tg(wp, sp, bp, k0 + 16u, FC_MOE_QS1, FC_MOE_ALIGNED16, d + 4u);
            } else {
                tfc_dequant16_to_tg(wp, sp, bp, k0,       FC_MOE_QS0, FC_MOE_ALIGNED16, d);
                tfc_dequant16_to_tg(wp, sp, bp, k0 + 16u, FC_MOE_QS0, FC_MOE_ALIGNED16, d + 4u);
            }
            *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MOE_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 bm[4];
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg * 32u + 8u * j][kk], BK, ulong2(0, 0), true);
                MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
                    if (rb < nrb) {
                        simdgroup_half8x8 a;
                        simdgroup_load(a, &sA[rb * 8u][kk], BK);
                        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[rb][j], a, bm[j], acc[rb][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
        const uint r = rb * 8u + fm;
        if (rb < nrb && r < cnt) {
            device half* yr = SO + ulong(SORTED[p0 + r]) * N;
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j)
                *(device half2*)(yr + n0 + sg * 32u + 8u * j + fn) =
                    half2(tfc_clamp_h(acc[rb][j].thread_elements()[0]), tfc_clamp_h(acc[rb][j].thread_elements()[1]));
        }
    }
}
#undef MOE_DEQUANT32

// ============================================================================
// 6. Grouped 64-Row Double-Buffered Tiled GEMM (GUT64 & DNT64)
// ============================================================================
#define MOE_T64_STORE(ST) do { \
    const half2 sc2 = half2(half(sc)), bi2 = half2(half(bi)); \
    threadgroup half4* d = (threadgroup half4*)(&sB[(ST)][lr][lc]); \
    MOE_UNROLL for (uint w = 0u; w < 2u; ++w) { \
        const uint u = (w == 0u) ? wq.x : wq.y; \
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2); \
        d[2u * w]      = half4(h0.x, h1.x, h2.x, h3.x); \
        d[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y); \
    } \
    threadgroup uint4* a4 = (threadgroup uint4*)(&sA[(ST)][lr][lc]); \
    a4[0] = xa0; a4[1] = xa1; \
} while (0)

#define MOE_T64_COMPUTE(ST, BROW_EXPR) do { \
    if (nrb == 4u) { \
        MOE_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 a[4], bm[4]; \
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[(ST)][(BROW_EXPR)][kk], 32u, ulong2(0, 0), true); \
            MOE_UNROLL for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i],  &sA[(ST)][sg_m + 8u * i][kk], 32u); \
            MOE_UNROLL for (uint i = 0u; i < 4u; ++i) \
                MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]); \
        } \
    } else if (nrb != 0u) { \
        MOE_UNROLL for (uint kk = 0u; kk < 32u; kk += 8u) { \
            simdgroup_half8x8 bm[4]; \
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[(ST)][(BROW_EXPR)][kk], 32u, ulong2(0, 0), true); \
            MOE_UNROLL for (uint i = 0u; i < 4u; ++i) { \
                if (i < nrb) { \
                    simdgroup_half8x8 a; \
                    simdgroup_load(a, &sA[(ST)][sg_m + 8u * i][kk], 32u); \
                    MOE_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a, bm[j], acc[i][j]); \
                } \
            } \
        } \
    } \
} while (0)

kernel void tfc_moe_gut64(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant TfcMoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint KD = FC_MOE_D, N = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, KW = KD >> 3u, G = KD >> 6u;
    const ulong rb_g  = qscheme_row_bytes(KD, FC_MOE_QS0), sb_g  = qscheme_scale_row_bytes(KD, FC_MOE_QS0);
    const ulong rb_u  = qscheme_row_bytes(KD, FC_MOE_QS1), sb_u  = qscheme_scale_row_bytes(KD, FC_MOE_QS1);
    const ulong rb_sg = qscheme_row_bytes(KD, FC_MOE_QS2), sb_sg = qscheme_scale_row_bytes(KD, FC_MOE_QS2);
    const ulong rb_su = qscheme_row_bytes(KD, FC_MOE_QS3), sb_su = qscheme_scale_row_bytes(KD, FC_MOE_QS3);
    const ulong EW_g = ulong(N) * rb_g, ES_g = ulong(N) * sb_g;
    const ulong EW_u = ulong(N) * rb_u, ES_u = ulong(N) * sb_u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW_g;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES_g;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES_g;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW_u;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES_u;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES_u;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const bool is_u = lr >= 32u;
    const device uchar* W_ = is_u ? W_U : W_G;
    const device uchar* S_ = is_u ? S_U : S_G;
    const device uchar* B_ = is_u ? B_U : B_G;
    const ulong wrow = tgid.x * 32u + (lr & 31u);
    const bool aok = lr < cnt;
    const uint S = rt.M * KT;
    uint arow = 0u;
    if (aok) { const uint sl = sh ? (p0 + lr) : SORTED[p0 + lr]; arow = (sl < S) ? (sl / KT) : (sl - S); }
    const device half* ap = X + ulong(arow) * KD + lc;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 16u;
    const ulong row_rb = sh ? (is_u ? rb_su : rb_sg) : (is_u ? rb_u : rb_g);
    const ulong row_sb = sh ? (is_u ? sb_su : sb_sg) : (is_u ? sb_u : sb_g);
    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) >> 3u) : 0u;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_MOE_QS == 0u) {
        const device uchar* wp = W_ + wrow * (KW * 4u) + (lc >> 1u);
        const device uchar* sp = S_ + wrow * (G * 2u);
        const device uchar* bp = B_ + wrow * (G * 2u);
        uint2 wq = moe_ld8(wp, FC_MOE_ALIGNED16);
        float sc = moe_bf(sp), bi = moe_bf(bp);
        uint4 xa0 = uint4(0u), xa1 = uint4(0u);
        if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
        MOE_T64_STORE(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u; k0 < KD; k0 += 64u) {
            const uint k1 = k0 + 32u;
            wq = moe_ld8(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
            MOE_T64_COMPUTE(0u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
            MOE_T64_STORE(1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k2 = k0 + 64u;
            const bool nxt = k2 < KD;
            if (nxt) {
                wq = moe_ld8(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
                sc = moe_bf(sp + (k2 >> 6u) * 2u);
                bi = moe_bf(bp + (k2 >> 6u) * 2u);
                if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
            }
            MOE_T64_COMPUTE(1u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
            if (nxt) {
                MOE_T64_STORE(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        (void)KW; (void)G;
        const device uchar* wp = W_ + wrow * row_rb;
        const device uchar* sp = S_ + wrow * row_sb;
        const device uchar* bp = B_ + wrow * row_sb;
        for (uint k0 = 0u; k0 < KD; k0 += 32u) {
            threadgroup half4* d = (threadgroup half4*)(&sB[0][lr][lc]);
            if (sh) {
                if (is_u) tfc_dequant16_to_tg(wp, sp, bp, k0 + lc, FC_MOE_QS3, FC_MOE_ALIGNED16, d);
                else      tfc_dequant16_to_tg(wp, sp, bp, k0 + lc, FC_MOE_QS2, FC_MOE_ALIGNED16, d);
            } else {
                if (is_u) tfc_dequant16_to_tg(wp, sp, bp, k0 + lc, FC_MOE_QS1, FC_MOE_ALIGNED16, d);
                else      tfc_dequant16_to_tg(wp, sp, bp, k0 + lc, FC_MOE_QS0, FC_MOE_ALIGNED16, d);
            }
            threadgroup uint4* a4 = (threadgroup uint4*)(&sA[0][lr][lc]);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k0); a4[0] = xp[0]; a4[1] = xp[1]; }
            else     { a4[0] = uint4(0u); a4[1] = uint4(0u); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MOE_T64_COMPUTE(0u, sg_n + (j & 1u) * 8u + (j >> 1u) * 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg_m + 8u * i + fm;
        if (i < nrb && r < cnt) {
            device half* yr = MID + ulong(p0 + r) * N;
            MOE_UNROLL for (uint c = 0u; c < 2u; ++c) {
                const uint col = tgid.x * 32u + sg_n + 8u * c + fn;
                const float g0 = acc[i][c].thread_elements()[0], g1 = acc[i][c].thread_elements()[1];
                const float u0 = acc[i][2u + c].thread_elements()[0], u1 = acc[i][2u + c].thread_elements()[1];
                *(device half2*)(yr + col) = half2(tfc_clamp_h(moe_silu(g0) * u0), tfc_clamp_h(moe_silu(g1) * u1));
            }
        }
    }
}

kernel void tfc_moe_dnt64(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_MOE_I, N = FC_MOE_D, E = FC_MOE_E, KW = KD >> 3u, G = KD >> 6u;
    const ulong rb_d  = qscheme_row_bytes(KD, FC_MOE_QS0), sb_d  = qscheme_scale_row_bytes(KD, FC_MOE_QS0);
    const ulong rb_sd = qscheme_row_bytes(KD, FC_MOE_QS1), sb_sd = qscheme_scale_row_bytes(KD, FC_MOE_QS1);
    const ulong EW = ulong(N) * rb_d, ES = ulong(N) * sb_d;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const uint lr = tid >> 1u, lc = (tid & 1u) * 16u;
    const ulong wrow = tgid.x * 64u + lr;
    const bool aok = lr < cnt;
    const device half* ap = MID + ulong(aok ? (p0 + lr) : p0) * KD + lc;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const ulong row_rb = sh ? rb_sd : rb_d;
    const ulong row_sb = sh ? sb_sd : sb_d;
    const uint nrb = (cnt > sg_m) ? min(4u, (cnt - sg_m + 7u) >> 3u) : 0u;
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i)
        MOE_UNROLL for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_MOE_QS0 == 0u && FC_MOE_QS1 == 0u) {
        const device uchar* wp = W_ + wrow * (KW * 4u) + (lc >> 1u);
        const device uchar* sp = S_ + wrow * (G * 2u);
        const device uchar* bp = B_ + wrow * (G * 2u);
        uint2 wq = moe_ld8(wp, FC_MOE_ALIGNED16);
        float sc = moe_bf(sp), bi = moe_bf(bp);
        uint4 xa0 = uint4(0u), xa1 = uint4(0u);
        if (aok) { const device uint4* xp = (const device uint4*)ap; xa0 = xp[0]; xa1 = xp[1]; }
        MOE_T64_STORE(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u; k0 < KD; k0 += 64u) {
            const uint k1 = k0 + 32u;
            wq = moe_ld8(wp + (k1 >> 1u), FC_MOE_ALIGNED16);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k1); xa0 = xp[0]; xa1 = xp[1]; }
            MOE_T64_COMPUTE(0u, sg_n + 8u * j);
            MOE_T64_STORE(1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k2 = k0 + 64u;
            const bool nxt = k2 < KD;
            if (nxt) {
                wq = moe_ld8(wp + (k2 >> 1u), FC_MOE_ALIGNED16);
                sc = moe_bf(sp + (k2 >> 6u) * 2u);
                bi = moe_bf(bp + (k2 >> 6u) * 2u);
                if (aok) { const device uint4* xp = (const device uint4*)(ap + k2); xa0 = xp[0]; xa1 = xp[1]; }
            }
            MOE_T64_COMPUTE(1u, sg_n + 8u * j);
            if (nxt) {
                MOE_T64_STORE(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        (void)KW; (void)G;
        const device uchar* wp = W_ + wrow * row_rb;
        const device uchar* sp = S_ + wrow * row_sb;
        const device uchar* bp = B_ + wrow * row_sb;
        for (uint k0 = 0u; k0 < KD; k0 += 32u) {
            threadgroup half4* d = (threadgroup half4*)(&sB[0][lr][lc]);
            if (sh) tfc_dequant16_to_tg(wp, sp, bp, k0 + lc, FC_MOE_QS1, FC_MOE_ALIGNED16, d);
            else    tfc_dequant16_to_tg(wp, sp, bp, k0 + lc, FC_MOE_QS0, FC_MOE_ALIGNED16, d);
            threadgroup uint4* a4 = (threadgroup uint4*)(&sA[0][lr][lc]);
            if (aok) { const device uint4* xp = (const device uint4*)(ap + k0); a4[0] = xp[0]; a4[1] = xp[1]; }
            else     { a4[0] = uint4(0u); a4[1] = uint4(0u); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MOE_T64_COMPUTE(0u, sg_n + 8u * j);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    MOE_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg_m + 8u * i + fm;
        if (i < nrb && r < cnt) {
            device half* yr = SO + ulong(sh ? (p0 + r) : SORTED[p0 + r]) * N + tgid.x * 64u + sg_n;
            MOE_UNROLL for (uint j = 0u; j < 4u; ++j)
                *(device half2*)(yr + 8u * j + fn) =
                    half2(tfc_clamp_h(acc[i][j].thread_elements()[0]), tfc_clamp_h(acc[i][j].thread_elements()[1]));
        }
    }
}
#undef MOE_T64_STORE
#undef MOE_T64_COMPUTE

// ============================================================================
// 7. Grouped GEMV Path (GUV & DNV, 9..96 rows) & Deterministic Reduce
// ============================================================================
kernel void tfc_moe_guv(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant TfcMoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u, MR = 8u;
    const uint D = FC_MOE_D, I = FC_MOE_I, E = FC_MOE_E, KT = FC_MOE_K, KW = D >> 3u, G = D >> 6u;
    const ulong rb_g  = qscheme_row_bytes(D, FC_MOE_QS0), sb_g  = qscheme_scale_row_bytes(D, FC_MOE_QS0);
    const ulong rb_u  = qscheme_row_bytes(D, FC_MOE_QS1), sb_u  = qscheme_scale_row_bytes(D, FC_MOE_QS1);
    const ulong rb_sg = qscheme_row_bytes(D, FC_MOE_QS2), sb_sg = qscheme_scale_row_bytes(D, FC_MOE_QS2);
    const ulong rb_su = qscheme_row_bytes(D, FC_MOE_QS3), sb_su = qscheme_scale_row_bytes(D, FC_MOE_QS3);
    const ulong EW_g = ulong(I) * rb_g, ES_g = ulong(I) * sb_g;
    const ulong EW_u = ulong(I) * rb_u, ES_u = ulong(I) * sb_u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z, S = rt.M * KT;
    const bool sh = e >= E;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW_g;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES_g;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES_g;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW_u;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES_u;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES_u;

    const device half* xr[MR];
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        uint tok = 0u;
        if (m < cnt) { const uint sl = SORTED[p0 + m]; tok = (sl < S) ? (sl / KT) : (sl - S); }
        xr[m] = X + ulong(tok) * D;
    }
    const uint o0 = (tgid.x * 4u + sg) * R;
    float ag[R][MR], au[R][MR];
    MOE_UNROLL for (uint r = 0u; r < R; ++r)
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; }

    if (FC_MOE_QS == 0u) {
        for (uint it = 0u; it < KW / 128u; ++it) {
            const uint wi = it * 128u + lane * 4u, g = wi >> 3u;
            uint4 qg[R], qu[R];
            float scg[R], big[R], scu[R], biu[R];
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const ulong o = o0 + r;
                qg[r] = moe_ld16(W_G + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
                qu[r] = moe_ld16(W_U + (o * KW + wi) * 4u, FC_MOE_ALIGNED16);
                scg[r] = moe_bf(S_G + (o * G + g) * 2u); big[r] = moe_bf(B_G + (o * G + g) * 2u);
                scu[r] = moe_bf(S_U + (o * G + g) * 2u); biu[r] = moe_bf(B_U + (o * G + g) * 2u);
            }
            MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                if (m < cnt) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const device half4* xp = (const device half4*)(xr[m] + wi * 8u);
                    MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                        ag[r][m] = fma(scg[r], moe_dot32(qg[r], xv), fma(big[r], xs, ag[r][m]));
                        au[r][m] = fma(scu[r], moe_dot32(qu[r], xv), fma(biu[r], xs, au[r][m]));
                    }
                }
            }
        }
    } else {
        (void)G;
        for (uint it = 0u; it < KW / 128u; ++it) {
            const uint k_elem = (it * 128u + lane * 4u) * 8u;
            MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                if (m < cnt) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const device half4* xp = (const device half4*)(xr[m] + k_elem);
                    MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                        const ulong o = o0 + r;
                        if (sh) {
                            ag[r][m] += tfc_dot32_scheme_h4(W_G + o * rb_sg, S_G + o * sb_sg, B_G + o * sb_sg, k_elem, FC_MOE_QS2, FC_MOE_ALIGNED16, xv, xs);
                            au[r][m] += tfc_dot32_scheme_h4(W_U + o * rb_su, S_U + o * sb_su, B_U + o * sb_su, k_elem, FC_MOE_QS3, FC_MOE_ALIGNED16, xv, xs);
                        } else {
                            ag[r][m] += tfc_dot32_scheme_h4(W_G + o * rb_g, S_G + o * sb_g, B_G + o * sb_g, k_elem, FC_MOE_QS0, FC_MOE_ALIGNED16, xv, xs);
                            au[r][m] += tfc_dot32_scheme_h4(W_U + o * rb_u, S_U + o * sb_u, B_U + o * sb_u, k_elem, FC_MOE_QS1, FC_MOE_ALIGNED16, xv, xs);
                        }
                    }
                }
            }
        }
    }
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            MOE_UNROLL for (uint r = 0u; r < R; ++r) {
                const float gv = simd_sum(ag[r][m]), uv = simd_sum(au[r][m]);
                if (lane == 0u) MID[ulong(p0 + m) * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
            }
        }
    }
}

template <uint NP_CAP, uint SMID_CAP>
kernel void tfc_moe_dnv_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    constexpr uint MR = 8u;
    const uint D = FC_MOE_D, I = FC_MOE_I, E = FC_MOE_E, KW = I >> 3u, G = I >> 6u;
    const uint LPR = I >> 5u, RPP = 32u / LPR, R_EFF = max(4u, RPP), NP = R_EFF / RPP;
    const ulong rb_d  = qscheme_row_bytes(I, FC_MOE_QS0), sb_d  = qscheme_scale_row_bytes(I, FC_MOE_QS0);
    const ulong rb_sd = qscheme_row_bytes(I, FC_MOE_QS1), sb_sd = qscheme_scale_row_bytes(I, FC_MOE_QS1);
    const ulong EW = ulong(D) * rb_d, ES = ulong(D) * sb_d;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;
    const device uchar* W_D = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_D = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_D = sh ? BSD : BD + ulong(e) * ES;

    threadgroup half smid[SMID_CAP];
    for (uint i = tid; i < cnt * (I >> 3u); i += 128u)
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + ulong(p0) * I + i * 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * 4u + sg) * R_EFF;
    float acc[NP_CAP][MR];
    MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
        if (p < NP) {
            const ulong o = ob + p * RPP + sub;
            if (FC_MOE_QS0 == 0u && FC_MOE_QS1 == 0u) {
                const uint4 uq = moe_ld16(W_D + (o * KW + hl * 4u) * 4u, FC_MOE_ALIGNED16);
                const float sc = moe_bf(S_D + (o * G + (hl >> 1u)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1u)) * 2u);
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    acc[p][m] = 0.0f;
                    if (m < cnt) {
                        half4 xv[8];
                        float xs = 0.0f;
                        const threadgroup half4* xp = (const threadgroup half4*)(smid + m * I + hl * 32u);
                        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
                            const half4 h = xp[t]; xv[t] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        acc[p][m] = fma(sc, moe_dot32(uq, xv), bi * xs);
                    }
                }
            } else {
                (void)KW; (void)G;
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    acc[p][m] = 0.0f;
                    if (m < cnt) {
                        half4 xv[8];
                        float xs = 0.0f;
                        const threadgroup half4* xp = (const threadgroup half4*)(smid + m * I + hl * 32u);
                        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
                            const half4 h = xp[t]; xv[t] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        acc[p][m] = sh
                            ? tfc_dot32_scheme_h4(W_D + o * rb_sd, S_D + o * sb_sd, B_D + o * sb_sd, hl * 32u, FC_MOE_QS1, FC_MOE_ALIGNED16, xv, xs)
                            : tfc_dot32_scheme_h4(W_D + o * rb_d,  S_D + o * sb_d,  B_D + o * sb_d,  hl * 32u, FC_MOE_QS0, FC_MOE_ALIGNED16, xv, xs);
                    }
                }
            }
        }
    }
    MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
        if (m < cnt) {
            device half* yr = SO + ulong(SORTED[p0 + m]) * D;
            MOE_UNROLL for (uint p = 0u; p < NP_CAP; ++p) {
                if (p < NP) {
                    float v = acc[p][m];
                    for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
                    if (hl == 0u) yr[ob + p * RPP + sub] = tfc_clamp_h(v);
                }
            }
        }
    }
}

template [[host_name("tfc_moe_dnv_np1_s4096")]] kernel void tfc_moe_dnv_impl<1u, 4096u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np2_s4096")]] kernel void tfc_moe_dnv_impl<2u, 4096u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np1")]] kernel void tfc_moe_dnv_impl<1u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np2")]] kernel void tfc_moe_dnv_impl<2u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_moe_dnv_np4")]] kernel void tfc_moe_dnv_impl<4u, 8192u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint, uint);

kernel void tfc_moe_reduce(
    const device half4* SO  [[buffer(0)]],
    const device float* WT  [[buffer(1)]],
    const device float* SGT [[buffer(2)]],
    device float4*      Y   [[buffer(3)]],
    constant TfcMoeRt&  rt  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D4 = FC_MOE_D >> 2u, KT = FC_MOE_K;
    const uint i = gid.x, m = gid.y;
    if (i >= D4 || m >= rt.M) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < KT; ++k) acc = fma(float4(WT[ulong(m) * KT + k]), float4(SO[(ulong(m) * KT + k) * D4 + i]), acc);
    acc = fma(float4(SGT[m]), float4(SO[(ulong(rt.M) * KT + m) * D4 + i]), acc);
    Y[ulong(m) * D4 + i] = acc;
}

// ============================================================================
// 8. Qwen4 Decode Fused MoE (M = 1..8) with HyperConnections Inject Epilogue
// ============================================================================
inline uint4 moe_ld16u(const device uchar* p) {
    return moe_ld16(p, false);
}

kernel void tfc_q4d_moe_router1(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint D = FC_MOE_D, E = FC_MOE_E, G = D >> 6u, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 2u;
    if (tgid > R_TGS) {
        const ulong o = (tgid - R_TGS - 1u) * 4u + sg;
        const ulong rb_sg = qscheme_row_bytes(D, FC_MOE_QS1), sb_sg = qscheme_scale_row_bytes(D, FC_MOE_QS1);
        const ulong rb_su = qscheme_row_bytes(D, FC_MOE_QS2), sb_su = qscheme_scale_row_bytes(D, FC_MOE_QS2);
        float ag = 0.0f, au = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = wi >> 3u;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + wi * 8u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h = xp[j]; xv[j] = h;
                xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            if (FC_MOE_QS1 == 0u && FC_MOE_QS2 == 0u) {
                const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
                const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
                const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
                ag = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag));
                au = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au));
            } else {
                (void)g;
                ag += tfc_dot32_scheme_h4(W_G + o * rb_sg, S_G + o * sb_sg, B_G + o * sb_sg, wi * 8u, FC_MOE_QS1, false, xv, xs);
                au += tfc_dot32_scheme_h4(W_U + o * rb_su, S_U + o * sb_su, B_U + o * sb_su, wi * 8u, FC_MOE_QS2, false, xv, xs);
            }
        }
        const float gv = simd_sum(ag), uv = simd_sum(au);
        if (lane == 0u) MID[(ulong)KT * I + o] = tfc_clamp_h(moe_silu(gv) * uv);
        return;
    }
    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc = 0.0f;
        if (FC_MOE_QS0 == 0u) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                const device half4* xp = (const device half4*)(X + g * 64u);
                half4 xv[16];
                float xs = 0.0f;
                MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                    const half4 h = xp[j]; xv[j] = h;
                    xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                }
                acc += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                acc += tfc_dot64_scheme_h4(SW, SS, SB, g, FC_MOE_QS0, false, X + g * 64u);
            }
        }
        const float z = simd_sum(acc);
        if (lane == 0u) SG[0] = 1.0f / (1.0f + precise::exp(-z));
        return;
    }
    const uint e = tgid * 4u + sg;
    const device uchar* wr = WR + (ulong)e * D * 2u;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 wv = moe_ld16u(wr + k * 2u);
        const uint4 xu = *(const device uint4*)(X + k);
        acc += moe_dot8bf(wv, xu);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) L[e] = v;
}

kernel void tfc_q4d_moe_router_m2(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rt;
    const uint D = FC_MOE_D, E = FC_MOE_E, G = D >> 6u, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 2u;
    if (tgid > R_TGS) {
        const ulong o = (tgid - R_TGS - 1u) * 4u + sg;
        const ulong rb_sg = qscheme_row_bytes(D, FC_MOE_QS1), sb_sg = qscheme_scale_row_bytes(D, FC_MOE_QS1);
        const ulong rb_su = qscheme_row_bytes(D, FC_MOE_QS2), sb_su = qscheme_scale_row_bytes(D, FC_MOE_QS2);
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            const uint g = wi >> 3u;
            half4 xv0[8], xv1[8];
            float xs0 = 0.0f, xs1 = 0.0f;
            const device half4* xp0 = (const device half4*)(X + wi * 8u);
            const device half4* xp1 = (const device half4*)(X + D + wi * 8u);
            MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
            }
            if (FC_MOE_QS1 == 0u && FC_MOE_QS2 == 0u) {
                const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
                const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
                const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
                float dg0, dg1, du0, du1;
                tfc_dot32_q4_f16_m2(qg, xv0, xv1, dg0, dg1);
                tfc_dot32_q4_f16_m2(qu, xv0, xv1, du0, du1);
                ag0 = fma(scg, dg0, fma(big, xs0, ag0));
                ag1 = fma(scg, dg1, fma(big, xs1, ag1));
                au0 = fma(scu, du0, fma(biu, xs0, au0));
                au1 = fma(scu, du1, fma(biu, xs1, au1));
            } else {
                (void)g;
                const uint k_elem = wi * 8u;
                ag0 += tfc_dot32_scheme_h4(W_G + o * rb_sg, S_G + o * sb_sg, B_G + o * sb_sg, k_elem, FC_MOE_QS1, false, xv0, xs0);
                ag1 += tfc_dot32_scheme_h4(W_G + o * rb_sg, S_G + o * sb_sg, B_G + o * sb_sg, k_elem, FC_MOE_QS1, false, xv1, xs1);
                au0 += tfc_dot32_scheme_h4(W_U + o * rb_su, S_U + o * sb_su, B_U + o * sb_su, k_elem, FC_MOE_QS2, false, xv0, xs0);
                au1 += tfc_dot32_scheme_h4(W_U + o * rb_su, S_U + o * sb_su, B_U + o * sb_su, k_elem, FC_MOE_QS2, false, xv1, xs1);
            }
        }
        const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        const float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            MID[(ulong)(2u * KT) * I + o] = tfc_clamp_h(moe_silu(gv0) * uv0);
            MID[(ulong)(2u * KT + 1u) * I + o] = tfc_clamp_h(moe_silu(gv1) * uv1);
        }
        return;
    }
    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (FC_MOE_QS0 == 0u) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                half4 xv0[16], xv1[16];
                float xs0 = 0.0f, xs1 = 0.0f;
                const device half4* xp0 = (const device half4*)(X + g * 64u);
                const device half4* xp1 = (const device half4*)(X + D + g * 64u);
                MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                    const half4 h0 = xp0[j]; xv0[j] = h0; xs0 += (float(h0.x) + float(h0.y)) + (float(h0.z) + float(h0.w));
                    const half4 h1 = xp1[j]; xv1[j] = h1; xs1 += (float(h1.x) + float(h1.y)) + (float(h1.z) + float(h1.w));
                }
                float a0, a1, b0, b1;
                tfc_dot32_q4_f16_m2(q0, xv0, xv1, a0, a1);
                tfc_dot32_q4_f16_m2(q1, xv0 + 8, xv1 + 8, b0, b1);
                acc0 += sc * (a0 + b0) + bi * xs0;
                acc1 += sc * (a1 + b1) + bi * xs1;
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                acc0 += tfc_dot64_scheme_h4(SW, SS, SB, g, FC_MOE_QS0, false, X + g * 64u);
                acc1 += tfc_dot64_scheme_h4(SW, SS, SB, g, FC_MOE_QS0, false, X + D + g * 64u);
            }
        }
        const float z0 = simd_sum(acc0), z1 = simd_sum(acc1);
        if (lane == 0u) {
            SG[0] = 1.0f / (1.0f + precise::exp(-z0));
            SG[1] = 1.0f / (1.0f + precise::exp(-z1));
        }
        return;
    }
    const uint e = tgid * 4u + sg;
    const device uchar* wr = WR + (ulong)e * D * 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 wv = moe_ld16u(wr + k * 2u);
        acc0 += moe_dot8bf(wv, *(const device uint4*)(X + k));
        acc1 += moe_dot8bf(wv, *(const device uint4*)(X + D + k));
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    if (lane == 0u) { L[e] = v0; L[E + e] = v1; }
}

template <uint MR>
kernel void tfc_q4d_moe_router_m_impl(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint RT = 2u;
    const uint D = FC_MOE_D, E = FC_MOE_E, KQ = D >> 2u, G = D >> 6u, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u;
    const uint M = rt.M;
    if (tgid > E / RT) {
        const ulong o = (tgid - E / RT - 1u) * 4u + sg;
        const ulong rb_sg = qscheme_row_bytes(D, FC_MOE_QS1), sb_sg = qscheme_scale_row_bytes(D, FC_MOE_QS1);
        const ulong rb_su = qscheme_row_bytes(D, FC_MOE_QS2), sb_su = qscheme_scale_row_bytes(D, FC_MOE_QS2);
        float ag[MR], au[MR];
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        if (FC_MOE_QS1 == 0u && FC_MOE_QS2 == 0u) {
            for (uint wi = lane * 4u; wi < KW; wi += 128u) {
                const uint g = wi >> 3u;
                const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
                const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
                const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    if (m < M) {
                        half4 xv[8];
                        float xs = 0.0f;
                        const device half4* xp = (const device half4*)(X + (ulong)m * D + wi * 8u);
                        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                            const half4 h = xp[j]; xv[j] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        ag[m] = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag[m]));
                        au[m] = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au[m]));
                    }
                }
            }
        } else {
            for (uint wi = lane * 4u; wi < KW; wi += 128u) {
                const uint k_elem = wi * 8u;
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    if (m < M) {
                        half4 xv[8];
                        float xs = 0.0f;
                        const device half4* xp = (const device half4*)(X + (ulong)m * D + k_elem);
                        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
                            const half4 h = xp[j]; xv[j] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        ag[m] += tfc_dot32_scheme_h4(W_G + o * rb_sg, S_G + o * sb_sg, B_G + o * sb_sg, k_elem, FC_MOE_QS1, false, xv, xs);
                        au[m] += tfc_dot32_scheme_h4(W_U + o * rb_su, S_U + o * sb_su, B_U + o * sb_su, k_elem, FC_MOE_QS2, false, xv, xs);
                    }
                }
            }
        }
        const ulong sh_base = (ulong)M * KT;
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float gv = simd_sum(ag[m]), uv = simd_sum(au[m]);
                if (lane == 0u) MID[(sh_base + m) * I + o] = tfc_clamp_h(moe_silu(gv) * uv);
            }
        }
        return;
    }
    if (tgid == E / RT) {
        if (sg != 0u) return;
        float acc[MR];
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[m] = 0.0f;
        if (FC_MOE_QS0 == 0u) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    if (m < M) {
                        const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                        half4 xv[16];
                        float xs = 0.0f;
                        MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                            const half4 h = xp[j]; xv[j] = h;
                            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                        }
                        acc[m] += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
                    }
                }
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
                    if (m < M) {
                        acc[m] += tfc_dot64_scheme_h4(SW, SS, SB, g, FC_MOE_QS0, false, X + (ulong)m * D + g * 64u);
                    }
                }
            }
        }
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float z = simd_sum(acc[m]);
                if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
            }
        }
        return;
    }
    const uint e0 = tgid * RT;
    float acc[RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r) { MOE_UNROLL for (uint m = 0u; m < MR; ++m) acc[r][m] = 0.0f; }
    for (uint st = 0u; st < KQ / 256u; ++st) {
        const uint k = sg * KQ + st * 256u + lane * 8u;
        uint4 wv[RT];
        MOE_UNROLL for (uint r = 0u; r < RT; ++r) wv[r] = moe_ld16u(WR + ((ulong)(e0 + r) * D + k) * 2u);
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const uint4 xu = *(const device uint4*)(X + (ulong)m * D + k);
                MOE_UNROLL for (uint r = 0u; r < RT; ++r) acc[r][m] += moe_dot8bf(wv[r], xu);
            }
        }
    }
    threadgroup float red[4][RT][MR];
    MOE_UNROLL for (uint r = 0u; r < RT; ++r) {
        MOE_UNROLL for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                const float v = simd_sum(acc[r][m]);
                if (lane == 0u) red[sg][r][m] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RT * MR) {
        const uint r = tid / MR, m = tid % MR;
        if (m < M) L[(ulong)m * E + e0 + r] = (red[0][r][m] + red[1][r][m]) + (red[2][r][m] + red[3][r][m]);
    }
}

template [[host_name("tfc_q4d_moe_router_m3")]] kernel void tfc_q4d_moe_router_m_impl<3u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_m4")]] kernel void tfc_q4d_moe_router_m_impl<4u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);
template [[host_name("tfc_q4d_moe_router_m8")]] kernel void tfc_q4d_moe_router_m_impl<8u>(const device uchar*, const device half*, device float*, const device uchar*, const device uchar*, const device uchar*, device float*, constant TfcMoeRt&, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, device half*, uint, uint, uint, uint);

kernel void tfc_q4d_moe_router_nb(
    const device uchar* WR [[buffer(0)]], const device half* X [[buffer(1)]], device float* L [[buffer(2)]],
    const device uchar* SW [[buffer(3)]], const device uchar* SS [[buffer(4)]], const device uchar* SB [[buffer(5)]],
    device float* SG [[buffer(6)]], constant TfcMoeRt& rt [[buffer(7)]],
    const device uchar* W_G [[buffer(8)]], const device uchar* S_G [[buffer(9)]], const device uchar* B_G [[buffer(10)]],
    const device uchar* W_U [[buffer(11)]], const device uchar* S_U [[buffer(12)]], const device uchar* B_U [[buffer(13)]],
    device half* MID [[buffer(14)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint D = FC_MOE_D, E = FC_MOE_E, G = D >> 6u, KT = FC_MOE_K, I = FC_MOE_I, KW = D >> 3u, R_TGS = E >> 3u;
    constexpr uint KS = 8u;
    const uint M = rt.M;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    threadgroup float red[2u * KS * 64u];

    if (tgid > R_TGS) {
        const uint n0 = (tgid - R_TGS - 1u) * 8u;
        const ulong rb_sg = qscheme_row_bytes(D, FC_MOE_QS1), sb_sg = qscheme_scale_row_bytes(D, FC_MOE_QS1);
        const ulong rb_su = qscheme_row_bytes(D, FC_MOE_QS2), sb_su = qscheme_scale_row_bytes(D, FC_MOE_QS2);
        float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
        const bool mok0 = (fn < M), mok1 = (fn + 1u < M);
        const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * D;
        const device half* xr1 = X + (ulong)(mok1 ? fn + 1u : 0u) * D;
        const uint n = n0 + fm;
        for (uint g = sg; g < G; g += KS) {
            const uint kx = 64u * g + 16u * sb + 4u * se;
            const half4 a0 = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
            const half4 a1 = mok0 ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
            const half4 c0 = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
            const half4 c1 = mok1 ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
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
            if (FC_MOE_QS1 == 0u && FC_MOE_QS2 == 0u) {
                const ulong woff = ((ulong)n * KW + 8u * g + 2u * b) * 4u;
                const ulong soff = ((ulong)n * G + g) * 2u;
                const uint2 wq0 = moe_ld8(W_G + woff, false);
                const uint2 wq1 = moe_ld8(W_U + woff, false);
                const float sc0 = moe_bf(S_G + soff), bi0 = moe_bf(B_G + soff);
                const float sc1 = moe_bf(S_U + soff), bi1 = moe_bf(B_U + soff);
                {
                    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                        const uint wv = (i == 0u) ? wq0.x : wq0.y;
                        MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                            simdgroup_half8x8 A;
                            const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                            A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                            simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                        }
                    }
                    acc0[0] = fma(sc0, C.thread_elements()[0], fma(bi0, s0, acc0[0]));
                    acc0[1] = fma(sc0, C.thread_elements()[1], fma(bi0, s1, acc0[1]));
                }
                {
                    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    MOE_UNROLL for (uint i = 0u; i < 2u; ++i) {
                        const uint wv = (i == 0u) ? wq1.x : wq1.y;
                        MOE_UNROLL for (uint tt = 0u; tt < 4u; ++tt) {
                            simdgroup_half8x8 A;
                            const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                            A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                            simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                        }
                    }
                    acc1[0] = fma(sc1, C.thread_elements()[0], fma(bi1, s0, acc1[0]));
                    acc1[1] = fma(sc1, C.thread_elements()[1], fma(bi1, s1, acc1[1]));
                }
            } else {
                (void)KW;
                tfc_mma64_scheme_m8(W_G + ulong(n) * rb_sg, S_G + ulong(n) * sb_sg, B_G + ulong(n) * sb_sg,
                                    g, b, FC_MOE_QS1, false, Bm, s0, s1, acc0[0], acc0[1]);
                tfc_mma64_scheme_m8(W_U + ulong(n) * rb_su, S_U + ulong(n) * sb_su, B_U + ulong(n) * sb_su,
                                    g, b, FC_MOE_QS2, false, Bm, s0, s1, acc1[0], acc1[1]);
            }
        }
        const uint off = fm * 8u + fn;
        red[(0u * KS + sg) * 64u + off + 0u] = acc0[0];
        red[(0u * KS + sg) * 64u + off + 1u] = acc0[1];
        red[(1u * KS + sg) * 64u + off + 0u] = acc1[0];
        red[(1u * KS + sg) * 64u + off + 1u] = acc1[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint e = lane + 32u * sg;
        if (e < 64u) {
            const uint n_l = e >> 3u, m = e & 7u;
            if (m < M) {
                float gv = 0.0f, uv = 0.0f;
                MOE_UNROLL for (uint k = 0u; k < KS; ++k) {
                    gv += red[(0u * KS + k) * 64u + e];
                    uv += red[(1u * KS + k) * 64u + e];
                }
                MID[((ulong)M * KT + m) * I + n0 + n_l] = tfc_clamp_h(moe_silu(gv) * uv);
            }
        }
        return;
    }

    if (tgid == R_TGS) {
        if (sg != 0u) return;
        float acc[8];
        MOE_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        if (FC_MOE_QS0 == 0u) {
            for (uint g = lane; g < G; g += 32u) {
                const uint4 q0 = moe_ld16u(SW + g * 32u), q1 = moe_ld16u(SW + g * 32u + 16u);
                const float sc = moe_bf(SS + g * 2u), bi = moe_bf(SB + g * 2u);
                for (uint m = 0u; m < M; ++m) {
                    const device half4* xp = (const device half4*)(X + (ulong)m * D + g * 64u);
                    half4 xv[16];
                    float xs = 0.0f;
                    MOE_UNROLL for (uint j = 0u; j < 16u; ++j) {
                        const half4 h = xp[j]; xv[j] = h;
                        xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
                    }
                    acc[m] += sc * (moe_dot32(q0, xv) + moe_dot32(q1, xv + 8)) + bi * xs;
                }
            }
        } else {
            for (uint g = lane; g < G; g += 32u) {
                for (uint m = 0u; m < M; ++m) {
                    acc[m] += tfc_dot64_scheme_h4(SW, SS, SB, g, FC_MOE_QS0, false, X + (ulong)m * D + g * 64u);
                }
            }
        }
        for (uint m = 0u; m < M; ++m) {
            const float z = simd_sum(acc[m]);
            if (lane == 0u) SG[m] = 1.0f / (1.0f + precise::exp(-z));
        }
        return;
    }

    const uint e0 = tgid * 8u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const bool mok0 = (fn < M), mok1 = (fn + 1u < M);
    const device half* xr0 = X + (ulong)(mok0 ? fn : 0u) * D;
    const device half* xr1 = X + (ulong)(mok1 ? fn + 1u : 0u) * D;
    const uint e = e0 + fm;
    for (uint k0 = sg * 32u; k0 < D; k0 += KS * 32u) {
        const uint kx = k0 + 8u * sb;
        const half4 x0a = mok0 ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 x0b = mok0 ? *(const device half4*)(xr0 + kx + 4u) : half4(0.0h);
        const half4 x1a = mok1 ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 x1b = mok1 ? *(const device half4*)(xr1 + kx + 4u) : half4(0.0h);
        simdgroup_float8x8 Bm[4];
        Bm[0].thread_elements()[0] = float(se ? x0a.y : x0a.x); Bm[0].thread_elements()[1] = float(se ? x1a.y : x1a.x);
        Bm[1].thread_elements()[0] = float(se ? x0a.w : x0a.z); Bm[1].thread_elements()[1] = float(se ? x1a.w : x1a.z);
        Bm[2].thread_elements()[0] = float(se ? x0b.y : x0b.x); Bm[2].thread_elements()[1] = float(se ? x1b.y : x1b.x);
        Bm[3].thread_elements()[0] = float(se ? x0b.w : x0b.z); Bm[3].thread_elements()[1] = float(se ? x1b.w : x1b.z);
        const uint4 wv = moe_ld16u(WR + ((ulong)e * D + k0 + 8u * b) * 2u);
        const float4 w0 = moe_bf4(wv.xy), w1 = moe_bf4(wv.zw);
        simdgroup_float8x8 A;
        A.thread_elements()[0] = w0.x; A.thread_elements()[1] = w0.y; simdgroup_multiply_accumulate(C, A, Bm[0], C);
        A.thread_elements()[0] = w0.z; A.thread_elements()[1] = w0.w; simdgroup_multiply_accumulate(C, A, Bm[1], C);
        A.thread_elements()[0] = w1.x; A.thread_elements()[1] = w1.y; simdgroup_multiply_accumulate(C, A, Bm[2], C);
        A.thread_elements()[0] = w1.z; A.thread_elements()[1] = w1.w; simdgroup_multiply_accumulate(C, A, Bm[3], C);
    }
    const uint off = fm * 8u + fn;
    red[sg * 64u + off + 0u] = C.thread_elements()[0];
    red[sg * 64u + off + 1u] = C.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint idx = lane + 32u * sg;
    if (idx < 64u) {
        const uint el = idx >> 3u, m = idx & 7u;
        if (m < M) {
            float v = 0.0f;
            MOE_UNROLL for (uint k = 0u; k < KS; ++k) v += red[k * 64u + idx];
            L[(ulong)m * E + e0 + el] = v;
        }
    }
}

template <uint EPL_CAP, uint K_CAP>
kernel void tfc_q4d_moe_topk_impl(
    const device float* L [[buffer(0)]], device uint* IDX [[buffer(1)]], device float* WT [[buffer(2)]],
    uint m [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    const uint KT = FC_MOE_K, E = FC_MOE_E, EPL = E >> 5u;
    float v[EPL_CAP];
    MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j) {
        if (j < EPL) {
            const float lv = L[(ulong)m * E + j * 32u + lane];
            v[j] = isfinite(lv) ? lv : -INFINITY;
        } else {
            v[j] = -INFINITY;
        }
    }
    uint sel_i[K_CAP];
    float sel_v[K_CAP];
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < KT) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j) {
                if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
            sel_i[t] = bi;
            sel_v[t] = bv;
            MOE_UNROLL for (uint j = 0u; j < EPL_CAP; ++j) {
                if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
            }
        } else {
            sel_i[t] = 0xFFFFFFFFu;
            sel_v[t] = -INFINITY;
        }
    }
    uint my_i = 0u;
    float my_v = 0.0f;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < KT && lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
    }
    uint rank = 0u;
    MOE_UNROLL for (uint t = 0u; t < K_CAP; ++t) {
        if (t < KT) rank += (sel_i[t] < my_i) ? 1u : 0u;
    }
    const float ex = (lane < KT) ? precise::exp(my_v - sel_v[0]) : 0.0f;
    const float tot = simd_sum(ex);
    if (lane < KT) {
        IDX[(ulong)m * KT + rank] = my_i;
        WT[(ulong)m * KT + rank] = ex / tot;
    }
}

template [[host_name("tfc_q4d_moe_topk_epl2_k4")]]  kernel void tfc_q4d_moe_topk_impl<2u, 4u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl2_k8")]]  kernel void tfc_q4d_moe_topk_impl<2u, 8u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl2_k16")]] kernel void tfc_q4d_moe_topk_impl<2u, 16u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl4_k4")]]  kernel void tfc_q4d_moe_topk_impl<4u, 4u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl4_k8")]]  kernel void tfc_q4d_moe_topk_impl<4u, 8u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl4_k16")]] kernel void tfc_q4d_moe_topk_impl<4u, 16u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl8_k4")]]  kernel void tfc_q4d_moe_topk_impl<8u, 4u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl8_k8")]]  kernel void tfc_q4d_moe_topk_impl<8u, 8u>(const device float*, device uint*, device float*, uint, uint);
template [[host_name("tfc_q4d_moe_topk_epl8_k16")]] kernel void tfc_q4d_moe_topk_impl<8u, 16u>(const device float*, device uint*, device float*, uint, uint);

template <uint R, uint NSG>
kernel void tfc_q4d_moe_gu_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X [[buffer(6)]], const device uint* IDX [[buffer(7)]],
    device half* MID [[buffer(8)]], constant TfcMoeRt& rt [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rt;
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, KW = D >> 3u, G = D >> 6u;
    const ulong rb_g = qscheme_row_bytes(D, FC_MOE_QS0), sb_g = qscheme_scale_row_bytes(D, FC_MOE_QS0);
    const ulong rb_u = qscheme_row_bytes(D, FC_MOE_QS1), sb_u = qscheme_scale_row_bytes(D, FC_MOE_QS1);
    const ulong EW_g = (ulong)I * rb_g, ES_g = (ulong)I * sb_g;
    const ulong EW_u = (ulong)I * rb_u, ES_u = (ulong)I * sb_u;
    const uint slot = tgid.y, m = slot / KT;
    const uint e = IDX[slot];
    const device uchar* W_G = WG + (ulong)e * EW_g;
    const device uchar* S_G = SG + (ulong)e * ES_g;
    const device uchar* B_G = BG + (ulong)e * ES_g;
    const device uchar* W_U = WU + (ulong)e * EW_u;
    const device uchar* S_U = SU + (ulong)e * ES_u;
    const device uchar* B_U = BU + (ulong)e * ES_u;
    const uint o0 = (tgid.x * NSG + sg) * R;
    const device half* xr = X + (ulong)m * D;
    float ag[R], au[R];
    MOE_UNROLL for (uint r = 0u; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint g = wi >> 3u;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(xr + wi * 8u);
        MOE_UNROLL for (uint j = 0u; j < 8u; ++j) {
            const half4 h = xp[j]; xv[j] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            if (FC_MOE_QS0 == 0u && FC_MOE_QS1 == 0u) {
                const uint4 qg = moe_ld16u(W_G + (o * KW + wi) * 4u), qu = moe_ld16u(W_U + (o * KW + wi) * 4u);
                const float scg = moe_bf(S_G + (o * G + g) * 2u), big = moe_bf(B_G + (o * G + g) * 2u);
                const float scu = moe_bf(S_U + (o * G + g) * 2u), biu = moe_bf(B_U + (o * G + g) * 2u);
                ag[r] = fma(scg, moe_dot32(qg, xv), fma(big, xs, ag[r]));
                au[r] = fma(scu, moe_dot32(qu, xv), fma(biu, xs, au[r]));
            } else {
                (void)g; (void)G;
                ag[r] += tfc_dot32_scheme_h4(W_G + o * rb_g, S_G + o * sb_g, B_G + o * sb_g, wi * 8u, FC_MOE_QS0, false, xv, xs);
                au[r] += tfc_dot32_scheme_h4(W_U + o * rb_u, S_U + o * sb_u, B_U + o * sb_u, wi * 8u, FC_MOE_QS1, false, xv, xs);
            }
        }
    }
    MOE_UNROLL for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[(ulong)slot * I + o0 + r] = tfc_clamp_h(moe_silu(gv) * uv);
    }
}

template [[host_name("tfc_q4d_moe_gu_r1_nsg4")]] kernel void tfc_q4d_moe_gu_impl<1u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_gu_r1_nsg8")]] kernel void tfc_q4d_moe_gu_impl<1u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, device half*, constant TfcMoeRt&, uint2, uint, uint);

template <uint NP, uint NSG>
kernel void tfc_q4d_moe_dn_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* IDX [[buffer(7)]], const device float* WT [[buffer(8)]],
    const device float* SGT [[buffer(9)]], device float* Y [[buffer(10)]], constant TfcMoeRt& rt [[buffer(11)]],
    device float* H [[buffer(12)]], const device float* INJ [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint D = FC_MOE_D, I = FC_MOE_I, KT = FC_MOE_K, HC = FC_MOE_HC;
    const uint KW = I >> 3u, G = I >> 6u, LPR = I >> 5u, RPP = 32u / LPR, R = NP * RPP;
    const ulong rb_d  = qscheme_row_bytes(I, FC_MOE_QS0), sb_d  = qscheme_scale_row_bytes(I, FC_MOE_QS0);
    const ulong rb_sd = qscheme_row_bytes(I, FC_MOE_QS1), sb_sd = qscheme_scale_row_bytes(I, FC_MOE_QS1);
    const ulong EW = (ulong)D * rb_d, ES = (ulong)D * sb_d;
    const uint m = tgid.y, S = rt.M * KT;
    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * NSG + sg) * R;
    float acc[NP];
    MOE_UNROLL for (uint p = 0u; p < NP; ++p) acc[p] = 0.0f;
    for (uint j = 0u; j <= KT; ++j) {
        const bool sh = (j == KT);
        const ulong e = sh ? 0ul : (ulong)IDX[(ulong)m * KT + j];
        const float wj = sh ? SGT[m] : WT[(ulong)m * KT + j];
        const device uchar* W_D = sh ? WSD : WD + e * EW;
        const device uchar* S_D = sh ? SSD : SD + e * ES;
        const device uchar* B_D = sh ? BSD : BD + e * ES;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + (ulong)(sh ? S + m : m * KT + j) * I + hl * 32u);
        MOE_UNROLL for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        MOE_UNROLL for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            if (FC_MOE_QS0 == 0u && FC_MOE_QS1 == 0u) {
                const uint4 q = moe_ld16u(W_D + (o * KW + hl * 4u) * 4u);
                const float sc = moe_bf(S_D + (o * G + (hl >> 1u)) * 2u), bi = moe_bf(B_D + (o * G + (hl >> 1u)) * 2u);
                acc[p] = fma(wj, fma(sc, moe_dot32(q, xv), bi * xs), acc[p]);
            } else {
                (void)KW; (void)G;
                const float dv = sh
                    ? tfc_dot32_scheme_h4(W_D + o * rb_sd, S_D + o * sb_sd, B_D + o * sb_sd, hl * 32u, FC_MOE_QS1, false, xv, xs)
                    : tfc_dot32_scheme_h4(W_D + o * rb_d,  S_D + o * sb_d,  B_D + o * sb_d,  hl * 32u, FC_MOE_QS0, false, xv, xs);
                acc[p] = fma(wj, dv, acc[p]);
            }
        }
    }
    MOE_UNROLL for (uint p = 0u; p < NP; ++p) {
        float v = acc[p];
        for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
        if (hl == 0u) {
            const uint o = ob + p * RPP + sub;
            Y[(ulong)m * D + o] = v;
            for (uint s = 0u; s < HC; ++s) {
                const ulong hi = ((ulong)m * HC + s) * D + o;
                H[hi] = H[hi] + v * INJ[m * HC + s];
            }
        }
    }
}

template [[host_name("tfc_q4d_moe_dn_np1_nsg2")]] kernel void tfc_q4d_moe_dn_impl<1u, 2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np2_nsg2")]] kernel void tfc_q4d_moe_dn_impl<2u, 2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, uint2, uint, uint);
template [[host_name("tfc_q4d_moe_dn_np4_nsg2")]] kernel void tfc_q4d_moe_dn_impl<4u, 2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant TfcMoeRt&, device float*, const device float*, uint2, uint, uint);
