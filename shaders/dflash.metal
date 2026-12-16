#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_fc.h"
#include "mometal_math.h"
#include "core/mometal_load.h"
using namespace metal;

// ============================================================================
// Unified Offline DFlash 2 Drafter Kernels (Two-Tier TFC / Metal 3.0)
//   Compiled once into embedded dflash_m30.metallib and AIR-specialized via
//   global [[function_constant(...)]] IDs from shaders/mometal_fc.h.
//   Serves both Qwen4 and Qwen3.8 DFlash 2 drafters with zero runtime kgen.
// ============================================================================

constant bool FC_DF_ALIGNED [[function_constant(FC_ALIGNED16)]];
constant uint FC_DF_D       [[function_constant(FC_DIM_D)]];
constant uint FC_DF_N       [[function_constant(FC_DIM_N)]];       // N_q (0 for KV-only) or selector rank R
constant uint FC_DF_KIN     [[function_constant(FC_DIM_K)]];       // Q4 K_in
constant uint FC_DF_NKV     [[function_constant(FC_DIM_INTER)]];   // N_k = N_v for fused QKV
constant uint FC_DF_TOPK    [[function_constant(FC_TOP_K)]];       // selector top_k (1..32)
constant uint FC_DF_HQ      [[function_constant(FC_NUM_Q_HEADS)]];
constant uint FC_DF_HKV     [[function_constant(FC_NUM_KV_HEADS)]];
constant uint FC_DF_DH      [[function_constant(FC_HEAD_DIM)]];
constant uint FC_DF_CAUSAL  [[function_constant(FC_MASK_MODE)]];   // 0 = bidir, 1 = causal within draft block
constant uint FC_DF_GS      [[function_constant(FC_CONV_WIDTH)]];  // conv_group_size
constant uint FC_DF_SK      [[function_constant(FC_SPLIT_K)]];     // split-K factor
constant uint FC_DF_WIN     [[function_constant(FC_RING_WINDOW)]]; // sliding_window ring capacity
constant uint FC_DF_NTGT    [[function_constant(FC_DF_TARGETS)]];  // target capture count
constant bool FC_DF_TILE288 [[function_constant(FC_ACT_F16)]];     // true: Tile288 weight layout
constant bool FC_DF_RAW_Q4 = !FC_DF_TILE288;
constant bool FC_DF_SK_CONV [[function_constant(FC_ADD_RESIDUAL)]]; // true: conv_fin_add_p1, false: sk_reduce_sq_p1
constant uint FC_DF_QUANT   [[function_constant(FC_QUANT_SCHEME)]]; // 0 = Q4_g64, 2 = MLX_Q8_G64
constant bool FC_DF_HAS_Q = (FC_DF_HQ > 0u);

// ============================================================================
// ABI Parameter Structs (match src/models/dflash.mm, qwen4.mm, qwen38.mm)
// ============================================================================
struct DFlashSkNormParams { uint M; uint D; uint sk; float eps; };
struct DFlashSkConvNormParams { uint M; uint D; uint group_size; uint stage; uint norm_row_start; uint sk; float eps; uint n_seq; uint norm_row_end; uint _pad; };
struct DFlashConvBatchParams { uint N_seq; uint B_blk; uint D; uint group_size; uint norm_row_start; uint norm_row_end; float eps; uint pad0; };
struct DFlashQkvPrepBatchParams {
    uint N_seq; uint B_blk; uint Hq; uint Hkv; uint D; float rope_theta; float eps; uint _pad;
    uint pos_start[8]; int rope_offset[8];
};
struct DFlashTopKParams { uint M; uint V; uint K; uint num_chunks; };
struct DFlashCaptureParams { uint M; uint D; uint num_targets; uint slot_idx; uint src_row_off; uint dst_row_off; };
struct DFlashHiddenProjParams { uint M; uint R; uint D; };
struct DFlashLogitCand { float val; uint id; };
struct DFlashLmHeadTopKParams { uint M; uint N; uint K_in; uint top_k; uint num_tgs; uint use_row_map; uint vocab_size; uint _pad; };
struct DFlashKernelProjConvParams { uint M; uint D; uint group_size; uint G; uint aligned_q4; uint _pad; };
struct DFlashQkvFusedParams { uint M; uint K_in; uint N_q; uint N_k; uint N_v; uint tiles_q; uint tiles_k; uint tiles_v; uint aligned_mask; uint _pad; };
struct DFlashOProjConvParams { uint M; uint D; uint K_in; uint group_size; uint stage; uint num_tiles; uint aligned_q4; uint _pad; };
struct DFlashSkConvAddParams { uint M; uint D; uint group_size; uint stage; uint sk; uint num_tiles; };
struct DFlashRmsNormApplyParams { uint M; uint D; uint num_tiles; uint norm_row_start; float eps; uint _pad; };
struct DFlashLmHeadQ4Params { uint M; uint N; uint K_in; uint use_row_map; uint vocab_size; uint _pad; };
struct DFlashTopKIndexedParams { uint M; uint V; uint K; uint num_chunks; uint use_row_map; uint vocab_size; };
struct DFlashDraftDist { uint count; uint sampled_id; float sampled_q; float q_top1; uint alt_id[3]; uint alt_count; DFlashLogitCand cands[256]; };
struct DFlashSelectorParams {
    uint P; uint K; uint R; uint V; int anchor_token; uint flags;
    float temperature; uint top_k; float top_p; float repeat_penalty; float presence_penalty;
    uint seen_mask_len; uint seed_lo; uint seed_hi;
};
struct DFlashUnifiedAttnParams {
    uint Q_batch; uint kv_len; uint q_start_pos; uint num_splits; float scale_log2; uint window_size;
    uint sink_tokens; uint ring_capacity; uint mask_mode; uint mask_base_pos; uint min_q_pos; uint max_q_pos;
    uint use_page_table; uint num_active_pages; uint page_table_stride; uint num_q_heads; uint num_kv_heads;
    uint head_dim; uint flags; uint pad0;
};

// ============================================================================
// Shared Inline Helpers
// ============================================================================
inline ushort df_ld_u16_opt(const device uchar* base, ulong idx, bool aligned) {
    if (aligned) return ((const device ushort*)base)[idx];
    return tfc_ld_u16(base, idx);
}

inline ushort2 df_ld_bf16x2(const device uchar* base, ulong idx) {
    return as_type<ushort2>(uchar4(*(const device packed_uchar4*)(base + (idx << 1))));
}

inline float df_tg_inv_rms_any(float sq, uint tid, uint tg_size, uint D_runtime, float eps, threadgroup float* smem) {
    sq = simd_sum(sq);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg = (tg_size + 31u) >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < nsg) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(D_runtime) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

// Per-head RMSNorm (direct weight, no +1) + full-dim rotate-half RoPE for Dh = 128.
inline void df_norm_rope_d128(
    const device float* src, const device half* nw, device half* dst,
    int rope_pos, float eps, float neg_log2_theta, uint lane
) {
    float v0 = src[0u + lane];
    float v1 = src[32u + lane];
    float v2 = src[64u + lane];
    float v3 = src[96u + lane];
    const float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
    v0 *= inv_rms * float(nw[0u + lane]);
    v1 *= inv_rms * float(nw[32u + lane]);
    v2 *= inv_rms * float(nw[64u + lane]);
    v3 *= inv_rms * float(nw[96u + lane]);
    const float fpos = float(rope_pos);
    const float freq0 = exp2(neg_log2_theta * (float(2u * lane) * (1.0f / 128.0f)));
    const float ang0 = fpos * freq0;
    float c0;
    const float s0 = sincos(ang0, c0);
    const float r0 = fma(v0, c0, -v2 * s0);
    const float r2 = fma(v2, c0,  v0 * s0);
    const float freq1 = exp2(neg_log2_theta * (float(2u * (32u + lane)) * (1.0f / 128.0f)));
    const float ang1 = fpos * freq1;
    float c1;
    const float s1 = sincos(ang1, c1);
    const float r1 = fma(v1, c1, -v3 * s1);
    const float r3 = fma(v3, c1,  v1 * s1);
    dst[0u + lane]  = half(r0);
    dst[32u + lane] = half(r1);
    dst[64u + lane] = half(r2);
    dst[96u + lane] = half(r3);
}

inline ulong df_splitmix64_u52(thread ulong& state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    return z >> 12u;
}

inline ulong df_prob_to_q52(float p) {
    if (!(p > 0.0f) || (as_type<uint>(p) & 0x7F800000u) == 0x7F800000u) return 0ul;
    if (p >= 1.0f) return (1ul << 52u);
    uint bits = as_type<uint>(p);
    int exp2_val = int((bits >> 23u) & 0xFFu) - 127;
    if (exp2_val < -52) return 0ul;
    ulong mant = ulong((bits & 0x007FFFFFu) | 0x00800000u);
    int sh = exp2_val + 29;
    return (sh >= 0) ? (mant << uint(sh)) : (mant >> uint(-sh));
}

inline bool df_cand_better(float av, uint aid, float bv, uint bid) {
    const bool a_ok = (aid != 0xFFFFFFFFu), b_ok = (bid != 0xFFFFFFFFu);
    if (a_ok != b_ok) return a_ok;
    if (!a_ok) return false;
    return (av > bv) || (av == bv && aid < bid);
}

inline void df_bitonic_cas(thread float& v, thread uint& id, uint lane, uint stride, bool want_best_at_low) {
    const float pv = simd_shuffle_xor(v, ushort(stride));
    const uint pid = simd_shuffle_xor(id, ushort(stride));
    const bool is_low = ((lane & stride) == 0u);
    const bool take = (is_low == want_best_at_low) ? df_cand_better(pv, pid, v, id) : df_cand_better(v, id, pv, pid);
    if (take) { v = pv; id = pid; }
}

inline void df_warp_bitonic_sort16_desc(thread float& v, thread uint& id, uint lane) {
    df_bitonic_cas(v, id, lane, 1u, (lane & 2u) == 0u);
    const bool dir4 = ((lane & 4u) == 0u);
    df_bitonic_cas(v, id, lane, 2u, dir4); df_bitonic_cas(v, id, lane, 1u, dir4);
    const bool dir8 = ((lane & 8u) == 0u);
    df_bitonic_cas(v, id, lane, 4u, dir8); df_bitonic_cas(v, id, lane, 2u, dir8); df_bitonic_cas(v, id, lane, 1u, dir8);
    const bool dir16 = ((lane & 16u) == 0u);
    df_bitonic_cas(v, id, lane, 8u, dir16); df_bitonic_cas(v, id, lane, 4u, dir16);
    df_bitonic_cas(v, id, lane, 2u, dir16); df_bitonic_cas(v, id, lane, 1u, dir16);
}

inline void df_warp_bitonic_sort32(thread float& v, thread uint& id, uint lane, bool descending) {
    df_bitonic_cas(v, id, lane, 1u, descending ? ((lane & 2u) == 0u) : ((lane & 2u) != 0u));
    const bool dir4 = descending ? ((lane & 4u) == 0u) : ((lane & 4u) != 0u);
    df_bitonic_cas(v, id, lane, 2u, dir4); df_bitonic_cas(v, id, lane, 1u, dir4);
    const bool dir8 = descending ? ((lane & 8u) == 0u) : ((lane & 8u) != 0u);
    df_bitonic_cas(v, id, lane, 4u, dir8); df_bitonic_cas(v, id, lane, 2u, dir8); df_bitonic_cas(v, id, lane, 1u, dir8);
    const bool dir16 = descending ? ((lane & 16u) == 0u) : ((lane & 16u) != 0u);
    df_bitonic_cas(v, id, lane, 8u, dir16); df_bitonic_cas(v, id, lane, 4u, dir16);
    df_bitonic_cas(v, id, lane, 2u, dir16); df_bitonic_cas(v, id, lane, 1u, dir16);
    df_bitonic_cas(v, id, lane, 16u, descending); df_bitonic_cas(v, id, lane, 8u, descending);
    df_bitonic_cas(v, id, lane, 4u, descending); df_bitonic_cas(v, id, lane, 2u, descending); df_bitonic_cas(v, id, lane, 1u, descending);
}

inline void df_warp_bitonic_merge32_desc(thread float& v, thread uint& id, uint lane) {
    df_bitonic_cas(v, id, lane, 16u, true); df_bitonic_cas(v, id, lane, 8u, true); df_bitonic_cas(v, id, lane, 4u, true);
    df_bitonic_cas(v, id, lane, 2u, true); df_bitonic_cas(v, id, lane, 1u, true);
}

inline void df_mma_q8_tile(uint4 q8, thread const simdgroup_half8x8 (&Bm)[8], thread simdgroup_float8x8& C) {
    const half4 h0 = half4(as_type<uchar4>(q8.x));
    const half4 h1 = half4(as_type<uchar4>(q8.y));
    const half4 h2 = half4(as_type<uchar4>(q8.z));
    const half4 h3 = half4(as_type<uchar4>(q8.w));
    simdgroup_half8x8 A;
    A.thread_elements()[0] = h0.x; A.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(C, A, Bm[0], C);
    A.thread_elements()[0] = h0.y; A.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(C, A, Bm[1], C);
    A.thread_elements()[0] = h0.z; A.thread_elements()[1] = h1.z; simdgroup_multiply_accumulate(C, A, Bm[2], C);
    A.thread_elements()[0] = h0.w; A.thread_elements()[1] = h1.w; simdgroup_multiply_accumulate(C, A, Bm[3], C);
    A.thread_elements()[0] = h2.x; A.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(C, A, Bm[4], C);
    A.thread_elements()[0] = h2.y; A.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(C, A, Bm[5], C);
    A.thread_elements()[0] = h2.z; A.thread_elements()[1] = h3.z; simdgroup_multiply_accumulate(C, A, Bm[6], C);
    A.thread_elements()[0] = h2.w; A.thread_elements()[1] = h3.w; simdgroup_multiply_accumulate(C, A, Bm[7], C);
}

// Reusable 8-row Q4_AFFINE_G64 / MLX_Q8_G64 MMA K-loop (TN tiles of 8 weight rows vs up to 8 X rows).
template <uint TN>
inline void df_q4_kloop(
    const device uchar* W, const device uchar* S, const device uchar* B,
    const device half* xr0, const device half* xr1,
    bool m0ok, bool m1ok, bool aligned,
    uint KIN, uint sg, uint b, uint sb, uint se,
    thread const uint (&orig_n)[TN],
    thread float (&ct)[TN][2],
    bool is_q8 = false
) {
    const uint KW = KIN >> 3;
    const uint KG = KIN >> 6;
    const bool a16_q8 = is_q8 && aligned && ((ulong(W) & 15ul) == 0ul);
    for (uint g = sg; g < KG; g += 8u) {
        uint2 wqs[TN];
        uint4 wq8s[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint n = orig_n[t];
            if (is_q8) wq8s[t] = tfc_ld_u32x4(W, ((ulong)n * KIN + 64u * g + 16u * b) >> 2u, a16_q8);
            else       wqs[t]  = tfc_ld_u32x2(W, (ulong)n * KW + 8u * g + 2u * b, aligned);
            scs[t] = bf16_to_f32(df_ld_u16_opt(S, (ulong)n * KG + g, aligned));
            bis[t] = bf16_to_f32(df_ld_u16_opt(B, (ulong)n * KG + g, aligned));
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const float sc = scs[t];
            const float bi = bis[t];
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (is_q8) {
                df_mma_q8_tile(wq8s[t], Bm, C);
            } else {
                const uint2 wq = wqs[t];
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
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }
}

// Canonical lane-order Q4_g64 Tile288 block (matches TfcTile288 / TileQ4Cache::repack_tile288 bit-for-bit).
struct DFlashTile288 {
    uint2   w[32];
    ushort2 sb[8];
};

// Reusable 8-row Tile288 Q4_AFFINE_G64 MMA K-loop (TN tiles of 8 weight rows vs up to 8 X rows).
template <uint TN>
inline void df_t288_kloop(
    const device DFlashTile288* tg_base,
    const device half* xr0, const device half* xr1,
    bool m0ok, bool m1ok,
    uint KIN, uint sg, uint lane, uint fm, uint sb, uint se,
    thread float (&ct)[TN][2]
) {
    const uint KG = KIN >> 6;
    for (uint g = sg; g < KG; g += 8u) {
        const device DFlashTile288* gp = tg_base + (ulong)g * 4u;
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            wqs[t] = gp[t].w[lane];
            const ushort2 u = gp[t].sb[fm];
            scs[t] = bf16_to_f32(u.x);
            bis[t] = bf16_to_f32(u.y);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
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

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wqs[t];
            const float sc = scs[t];
            const float bi = bis[t];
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
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }
}

// ============================================================================
// 1. Norms and Split-K Reducers (SK == 1 handles plain RMSNorm with zero overhead)
// ============================================================================
kernel void dflash_sk_reduce_rmsnorm_f16(
    const device float* partY [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device half* Y [[buffer(2)]],
    constant DFlashSkNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint D  = is_function_constant_defined(FC_DF_D)  ? FC_DF_D  : p.D;
    const uint SK = is_function_constant_defined(FC_DF_SK) ? FC_DF_SK : p.sk;
    const uint D4 = D >> 2;
    if (row >= p.M) return;
    const ulong total4 = ((ulong)p.M * D) >> 2;
    const ulong row_off4 = ((ulong)row * D) >> 2;
    const device float4* p4 = (const device float4*)partY;
    threadgroup float smem[32];
    const device half4* w4 = (const device half4*)W;
    device half4* yr4 = (device half4*)(Y + (ulong)row * D);
    if (D4 <= tg_size * 8u) {
        float4 xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = tid + tg_size * j;
            if (i < D4) {
                float4 s = float4(0.0f);
                for (uint k = 0u; k < SK; ++k) s += p4[(ulong)k * total4 + row_off4 + i];
                xv[j] = s;
                sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
            }
        }
        const float inv_rms = df_tg_inv_rms_any(sq, tid, tg_size, p.D, p.eps, smem);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = tid + tg_size * j;
            if (i < D4) yr4[i] = half4(xv[j] * inv_rms * float4(w4[i]));
        }
    } else {
        float sq = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            float4 s = float4(0.0f);
            for (uint k = 0u; k < SK; ++k) s += p4[(ulong)k * total4 + row_off4 + i];
            sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
        }
        const float inv_rms = df_tg_inv_rms_any(sq, tid, tg_size, p.D, p.eps, smem);
        for (uint i = tid; i < D4; i += tg_size) {
            float4 s = float4(0.0f);
            for (uint k = 0u; k < SK; ++k) s += p4[(ulong)k * total4 + row_off4 + i];
            yr4[i] = half4(s * inv_rms * float4(w4[i]));
        }
    }
}

kernel void dflash_rmsnorm_apply_f16(
    const device float* H [[buffer(0)]],
    const device float* part_sq [[buffer(1)]],
    const device half* W [[buffer(2)]],
    device half* Y [[buffer(3)]],
    constant DFlashRmsNormApplyParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint D  = is_function_constant_defined(FC_DF_D) ? FC_DF_D : p.D;
    const uint NT = (D + 31u) >> 5;
    const uint dst_row = tgid.y;
    const uint src_row = p.norm_row_start + dst_row;
    if (src_row >= p.M) return;
    const device float* psq = part_sq + (ulong)src_row * NT;
    float sq = 0.0f;
    for (uint i = tid; i < NT; i += 256u) sq += psq[i];
    threadgroup float smem[32];
    const float inv_rms = df_tg_inv_rms_any(sq, tid, 256u, p.D, p.eps, smem);
    const uint c = tgid.x * 256u + tid;
    if (c < D) Y[(ulong)dst_row * D + c] = half(H[(ulong)src_row * D + c] * inv_rms * float(W[c]));
}

kernel void dflash_sk_reduce_conv_fin_add_p1(
    const device float* partY [[buffer(0)]],
    device float* h [[buffer(1)]],
    device float* part_sq [[buffer(2)]],
    const device float* dyn [[buffer(3), function_constant(FC_DF_SK_CONV)]],
    const device half* base_k [[buffer(4), function_constant(FC_DF_SK_CONV)]],
    constant DFlashSkConvAddParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint D  = is_function_constant_defined(FC_DF_D)  ? FC_DF_D  : p.D;
    const uint SK = is_function_constant_defined(FC_DF_SK) ? FC_DF_SK : p.sk;
    const uint NT = (D + 31u) >> 5;
    if (!FC_DF_SK_CONV) {
        const uint m = tgid.y * 8u + sg;
        if (m >= p.M || tgid.x >= NT) return;
        const ulong total = (ulong)p.M * D;
        const uint c = tgid.x * 32u + lane;
        float sq_lane = 0.0f;
        if (c < D) {
            const ulong row_c = (ulong)m * D + c;
            float acc = 0.0f;
            for (uint k = 0u; k < SK; ++k) acc += partY[(ulong)k * total + row_c];
            h[row_c] = acc;
            sq_lane = acc * acc;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) part_sq[(ulong)m * NT + tgid.x] = tile_sq;
        return;
    }
    const uint GS = is_function_constant_defined(FC_DF_GS) ? FC_DF_GS : p.group_size;
    const uint G  = D / GS;
    const uint n0 = tgid.x * 32u;
    if (n0 >= D || p.M == 0u || p.M > 8u) return;

    threadgroup float s_o[8][33];
    const ulong total = (ulong)p.M * D;
    const uint c = n0 + lane;
    if (sg < p.M) {
        float cur = 0.0f;
        if (c < D) {
            const ulong row_c = (ulong)sg * D + c;
            for (uint k = 0u; k < SK; ++k) cur += partY[(ulong)k * total + row_c];
        }
        s_o[sg][lane] = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        float sq_lane = 0.0f;
        if (c < D) {
            const uint g = c / GS;
            const ulong dyn_base = ((ulong)sg * 4ul + 2ul) * G;
            const float k0 = float(base_k[2ul * D + c]) + dyn[dyn_base + g];
            const float k1 = float(base_k[3ul * D + c]) + dyn[dyn_base + G + g];
            const float cur = s_o[sg][lane];
            const float prev = (sg > 0u) ? s_o[sg - 1u][lane] : 0.0f;
            const ulong hoff = (ulong)sg * D + c;
            const float hnew = h[hoff] + fma(cur, k0, prev * k1);
            h[hoff] = hnew;
            sq_lane = hnew * hnew;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) part_sq[(ulong)sg * NT + tgid.x] = tile_sq;
    }
}

// ============================================================================
// 2. Dynamic Causal Conv Prep/Finish + Norm (SK == 1 handles unfused conv finish)
// ============================================================================
// Multi-stream batched stage-0 dynamic causal conv prepare (strictly isolated per stream s = tgid.y).
kernel void dflash_conv_prep_batch_f16(
    const device half* X [[buffer(0)]],
    const device float* dyn [[buffer(1)]],
    const device half* base_k [[buffer(2)]],
    device half* Y [[buffer(3)]],
    constant DFlashConvBatchParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint D   = is_function_constant_defined(FC_DF_D)  ? FC_DF_D  : p.D;
    const uint GS  = is_function_constant_defined(FC_DF_GS) ? FC_DF_GS : p.group_size;
    const uint D4  = D >> 2;
    const uint G   = D / GS;
    const uint GS4 = GS >> 2;
    const uint r = tgid.x;
    const uint s = tgid.y;
    if (r >= p.B_blk || s >= p.N_seq) return;
    const uint row = s * p.B_blk + r;
    const ulong dyn_base = (ulong)row * (4ul * G);
    const device half4* xr4 = (const device half4*)(X + (ulong)row * D);
    const device half4* xp4 = (const device half4*)((r > 0u) ? (X + (ulong)(row - 1u) * D) : X);
    const device half4* bk04 = (const device half4*)(base_k);
    const device half4* bk14 = (const device half4*)(base_k + D);
    device half4* yr4 = (device half4*)(Y + (ulong)row * D);
    for (uint i = tid; i < D4; i += 256u) {
        const uint g = i / GS4;
        const float d0 = dyn[dyn_base + g];
        const float d1 = dyn[dyn_base + G + g];
        const float4 k0 = float4(bk04[i]) + d0;
        const float4 k1 = float4(bk14[i]) + d1;
        const float4 cur = float4(xr4[i]);
        const float4 prev = (r > 0u) ? float4(xp4[i]) : float4(0.0f);
        yr4[i] = half4(fma(cur, k0, prev * k1));
    }
}

// Unified 1-pass split-K (SK>=1) + single/multi-stream stage-1 dynamic causal conv finish + residual add + RMSNorm.
kernel void dflash_sk_reduce_conv_fin_norm_f16(
    const device float* partY [[buffer(0)]],
    const device float* dyn [[buffer(1)]],
    const device half* base_k [[buffer(2)]],
    device float* h [[buffer(3)]],
    const device half* norm_w [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant DFlashSkConvNormParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    const uint tg_size = tg_size2.x;
    const uint D   = is_function_constant_defined(FC_DF_D)  ? FC_DF_D  : p.D;
    const uint GS  = is_function_constant_defined(FC_DF_GS) ? FC_DF_GS : p.group_size;
    const uint SK  = is_function_constant_defined(FC_DF_SK) ? FC_DF_SK : p.sk;
    const uint D4  = D >> 2;
    const uint G   = D / GS;
    const uint GS4 = GS >> 2;
    const uint r = tgid.x;
    const uint s = tgid.y;
    const uint n_seq = max(1u, p.n_seq);
    if (r >= p.M || s >= n_seq) return;
    const uint row = s * p.M + r;
    const ulong dyn_base = ((ulong)row * 4ul + 2ul) * G;
    const ulong total4 = ((ulong)p.M * n_seq * D) >> 2;
    const ulong row_off4 = ((ulong)row * D) >> 2;
    const ulong prev_off4 = (r > 0u) ? (((ulong)(row - 1u) * D) >> 2) : 0ul;
    const device float4* p4 = (const device float4*)partY;
    const device half4* bk04 = (const device half4*)(base_k + 2ul * D);
    const device half4* bk14 = (const device half4*)(base_k + 3ul * D);
    device float4* hr4 = (device float4*)(h + (ulong)row * D);
    const uint norm_end = (p.norm_row_end > 0u) ? min(p.norm_row_end, p.M) : p.M;
    const bool do_norm = (r >= p.norm_row_start && r < norm_end);
    threadgroup float smem[32];
    if (D4 <= tg_size * 8u) {
        float4 hv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = tid + tg_size * j;
            if (i < D4) {
                const uint g = i / GS4;
                const float d0 = dyn[dyn_base + g];
                const float d1 = dyn[dyn_base + G + g];
                const float4 k0 = float4(bk04[i]) + d0;
                const float4 k1 = float4(bk14[i]) + d1;
                float4 cur = float4(0.0f), prev = float4(0.0f);
                for (uint k = 0u; k < SK; ++k) {
                    const ulong kbase = (ulong)k * total4;
                    cur += p4[kbase + row_off4 + i];
                    if (r > 0u) prev += p4[kbase + prev_off4 + i];
                }
                const float4 hnew = hr4[i] + fma(cur, k0, prev * k1);
                hr4[i] = hnew;
                if (do_norm) {
                    hv[j] = hnew;
                    sq = fma(hnew.x, hnew.x, fma(hnew.y, hnew.y, fma(hnew.z, hnew.z, fma(hnew.w, hnew.w, sq))));
                }
            }
        }
        if (!do_norm) return;
        const float inv_rms = df_tg_inv_rms_any(sq, tid, tg_size, p.D, p.eps, smem);
        const device half4* w4 = (const device half4*)norm_w;
        const uint out_stride = norm_end - p.norm_row_start;
        const uint out_row = s * out_stride + (r - p.norm_row_start);
        device half4* yr4 = (device half4*)(y + (ulong)out_row * D);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint i = tid + tg_size * j;
            if (i < D4) yr4[i] = half4(hv[j] * inv_rms * float4(w4[i]));
        }
    } else {
        float sq = 0.0f;
        for (uint i = tid; i < D4; i += tg_size) {
            const uint g = i / GS4;
            const float d0 = dyn[dyn_base + g];
            const float d1 = dyn[dyn_base + G + g];
            const float4 k0 = float4(bk04[i]) + d0;
            const float4 k1 = float4(bk14[i]) + d1;
            float4 cur = float4(0.0f), prev = float4(0.0f);
            for (uint k = 0u; k < SK; ++k) {
                const ulong kbase = (ulong)k * total4;
                cur += p4[kbase + row_off4 + i];
                if (r > 0u) prev += p4[kbase + prev_off4 + i];
            }
            const float4 hnew = hr4[i] + fma(cur, k0, prev * k1);
            hr4[i] = hnew;
            if (do_norm) {
                sq = fma(hnew.x, hnew.x, fma(hnew.y, hnew.y, fma(hnew.z, hnew.z, fma(hnew.w, hnew.w, sq))));
            }
        }
        if (!do_norm) return;
        const float inv_rms = df_tg_inv_rms_any(sq, tid, tg_size, p.D, p.eps, smem);
        const device half4* w4 = (const device half4*)norm_w;
        const uint out_stride = norm_end - p.norm_row_start;
        const uint out_row = s * out_stride + (r - p.norm_row_start);
        device half4* yr4 = (device half4*)(y + (ulong)out_row * D);
        for (uint i = tid; i < D4; i += tg_size) {
            yr4[i] = half4(hr4[i] * inv_rms * float4(w4[i]));
        }
    }
}

// ============================================================================
// 3. Unified Q/K/V Prep (single + batched) & Sliding-Window KV Ring Write (Dh = 128)
//    FC_DF_HQ > 0 & FC_DF_WIN == 0: Q/K/V prep (single or batched, N_seq streams)
//    FC_DF_HQ == 0 & FC_DF_WIN > 0: context KV ring write (K norm+RoPE + V -> ring)
// ============================================================================
kernel void dflash_qkv_prep_batch(
    const device float* k_proj [[buffer(0)]],
    const device float* v_proj [[buffer(1)]],
    const device half* k_norm [[buffer(2)]],
    device half* k_dst [[buffer(3)]],
    device half* v_dst [[buffer(4)]],
    const device float* q_proj [[buffer(5), function_constant(FC_DF_HAS_Q)]],
    const device half* q_norm [[buffer(6), function_constant(FC_DF_HAS_Q)]],
    device half* q_out [[buffer(7), function_constant(FC_DF_HAS_Q)]],
    constant DFlashQkvPrepBatchParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint HQ  = is_function_constant_defined(FC_DF_HQ)  ? FC_DF_HQ  : p.Hq;
    const uint HKV = is_function_constant_defined(FC_DF_HKV) ? FC_DF_HKV : p.Hkv;
    const uint WIN = is_function_constant_defined(FC_DF_WIN) ? FC_DF_WIN : 0u;
    constexpr uint D = 128u;
    const uint r = tgid.y;
    const uint s = tgid.z;
    if (s >= p.N_seq) return;
    const uint row = s * p.B_blk + r;
    const float neg_log2_theta = -log2(p.rope_theta);
    const uint pos0 = p.pos_start[s];
    const int roff = p.rope_offset[s];
    if (FC_DF_HAS_Q && tgid.x < HQ) {
        const uint h = tgid.x;
        if (r >= 8u) return;
        device half* qdst = q_out + (((ulong)s * HQ + h) * 8ul + r) * D;
        if (r >= p.B_blk) {
            for (uint i = lane; i < D; i += 32u) qdst[i] = 0.0h;
            return;
        }
        const device float* qsrc = q_proj + ((ulong)row * HQ + h) * D;
        const int rope_pos = int(pos0 + r) + roff;
        df_norm_rope_d128(qsrc, q_norm, qdst, rope_pos, p.eps, neg_log2_theta, lane);
    } else {
        const uint hkv = tgid.x - HQ;
        if (hkv >= HKV || r >= p.B_blk) return;
        const ulong src_off = ((ulong)row * HKV + hkv) * D;
        ulong dst_off;
        if (WIN > 0u) {
            const uint pos = pos0 + r;
            const uint slot = ((WIN & (WIN - 1u)) == 0u) ? (pos & (WIN - 1u)) : (pos % WIN);
            dst_off = ((ulong)hkv * WIN + slot) * D;
        } else {
            dst_off = (((ulong)s * HKV + hkv) * p.B_blk + r) * D;
        }
        const int rope_pos = int(pos0 + r) + roff;
        df_norm_rope_d128(k_proj + src_off, k_norm, k_dst + dst_off, rope_pos, p.eps, neg_log2_theta, lane);
        const device float* vsrc = v_proj + src_off;
        device half* vdst = v_dst + dst_off;
        vdst[0u + lane]  = half(vsrc[0u + lane]);
        vdst[32u + lane] = half(vsrc[32u + lane]);
        vdst[64u + lane] = half(vsrc[64u + lane]);
        vdst[96u + lane] = half(vsrc[96u + lane]);
    }
}

// ============================================================================
// 4. Hidden Capture (FP32 -> FP16 & FP16 -> FP16) and Selector Hidden Proj
// ============================================================================
kernel void dflash_capture_hidden(
    const device float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DFlashCaptureParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D    = is_function_constant_defined(FC_DF_D)    ? FC_DF_D    : p.D;
    const uint NTGT = is_function_constant_defined(FC_DF_NTGT) ? FC_DF_NTGT : p.num_targets;
    const ulong ROW = (ulong)NTGT * D;
    const uint r = gid.y, c = gid.x << 2;
    if (c >= D || r >= p.M) return;
    const ulong src_off = (ulong)(p.src_row_off + r) * D + c;
    const ulong dst_off = (ulong)(p.dst_row_off + r) * ROW + (ulong)p.slot_idx * D + c;
    const float4 raw = *(const device float4*)(src + src_off);
    const float4 clamped = clamp(raw, -65504.0f, 65504.0f);
    const float4 v = select(clamped, float4(0.0f),
                            bool4(is_nan_f32(raw.x), is_nan_f32(raw.y), is_nan_f32(raw.z), is_nan_f32(raw.w)));
    *(device half4*)(dst + dst_off) = half4(v);
}

kernel void dflash_capture_hidden_f16(
    const device half4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    constant DFlashCaptureParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D    = is_function_constant_defined(FC_DF_D)    ? FC_DF_D    : p.D;
    const uint NTGT = is_function_constant_defined(FC_DF_NTGT) ? FC_DF_NTGT : p.num_targets;
    const uint d4 = D >> 2;
    if (gid.x >= d4 || gid.y >= p.M) return;
    const ulong src_off = (ulong)(p.src_row_off + gid.y) * d4 + gid.x;
    const ulong dst_off = ((ulong)(p.dst_row_off + gid.y) * NTGT + p.slot_idx) * d4 + gid.x;
    dst[dst_off] = src[src_off];
}

kernel void dflash_hidden_proj_f16(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device half* Y [[buffer(2)]],
    constant DFlashHiddenProjParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint R  = is_function_constant_defined(FC_DF_N) ? FC_DF_N : p.R;
    const uint D  = is_function_constant_defined(FC_DF_D) ? FC_DF_D : p.D;
    const uint D8 = D >> 3;
    const uint r_out = tgid.x * 4u + sg, m0 = tgid.y * 8u;
    if (r_out >= R || m0 >= p.M) return;
    const uint tm = min(8u, p.M - m0);
    const device half* wr = W + (ulong)r_out * D;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < D8; i += 32u) {
        const uint k = i << 3;
        const float4 fw0 = float4(*(const device half4*)(wr + k));
        const float4 fw1 = float4(*(const device half4*)(wr + k + 4u));
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) {
            if (m < tm) {
                const device half* xr = X + (ulong)(m0 + m) * D + k;
                const float4 fx0 = float4(*(const device half4*)(xr));
                const float4 fx1 = float4(*(const device half4*)(xr + 4u));
                acc[m] = fma(fw0.x, fx0.x, fma(fw0.y, fx0.y, fma(fw0.z, fx0.z, fma(fw0.w, fx0.w, acc[m]))));
                acc[m] = fma(fw1.x, fx1.x, fma(fw1.y, fx1.y, fma(fw1.z, fx1.z, fma(fw1.w, fx1.w, acc[m]))));
            }
        }
    }
    for (uint m = 0u; m < tm; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) Y[(ulong)(m0 + m) * R + r_out] = half(sum);
    }
}

// ============================================================================
// 5. Fused Q4 GEMMs (kernel_proj+conv, QKV, o_proj+conv+add, lm_head, lm_head+topK)
// ============================================================================
kernel void dflash_kernel_proj_conv_prep_f16(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half* base_k [[buffer(3)]],
    const device half* X [[buffer(4)]],
    device float* dyn_out [[buffer(5)]],
    device half* Y [[buffer(6)]],
    constant DFlashKernelProjConvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint D  = is_function_constant_defined(FC_DF_D)       ? FC_DF_D       : p.D;
    const uint GS = is_function_constant_defined(FC_DF_GS)      ? FC_DF_GS      : p.group_size;
    const bool al = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : (p.aligned_q4 != 0u);
    const uint G  = D / GS;
    const uint g0 = tgid * 2u;
    if (g0 >= G || p.M == 0u || p.M > 8u) return;

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * D;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * D;

    const uint fm_grp = g0 + (fm >> 2), fm_st = fm & 3u;
    uint orig_n[1];
    orig_n[0] = (fm_grp < G) ? (fm_st * G + fm_grp) : 0u;
    float ct[1][2] = {{0.0f, 0.0f}};
    df_q4_kloop<1u>(W, S, B, xr0, xr1, m0ok, m1ok, al, D, sg, b, sb, se, orig_n, ct);

    threadgroup float red[8][8][9];
    threadgroup float s_dyn[2][2][8];
    red[sg][fm][fn] = ct[0][0];
    red[sg][fm][fn + 1u] = ct[0][1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint row_slot = tid >> 3, m = tid & 7u, grp_loc = row_slot >> 2, st_tap = row_slot & 3u, grp = g0 + grp_loc;
        if (m < p.M && grp < G) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][row_slot][m];
            dyn_out[(ulong)m * (4ul * G) + (ulong)st_tap * G + grp] = acc;
            if (st_tap < 2u) s_dyn[grp_loc][st_tap][m] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c_start = g0 * GS;
    if (GS == 16u) {
        const uint m = sg;
        if (m < p.M) {
            const uint grp_loc = lane >> 4;
            const uint c = c_start + lane;
            const float k0 = float(base_k[c]) + s_dyn[grp_loc][0][m];
            const float k1 = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur = float(X[(ulong)m * D + c]);
            const float prev = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        }
    } else {
        const uint c_end = min(D, (g0 + 2u) * GS);
        const uint n_ch = c_end - c_start;
        const uint total_el = p.M * n_ch;
        for (uint idx = tid; idx < total_el; idx += 256u) {
            const uint m = idx / n_ch;
            const uint c = c_start + (idx - m * n_ch);
            const uint grp_loc = (c / GS) - g0;
            const float k0 = float(base_k[c]) + s_dyn[grp_loc][0][m];
            const float k1 = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur = float(X[(ulong)m * D + c]);
            const float prev = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        }
    }
}

kernel void dflash_qkv_fused_q4_f16x(
    const device uchar* Wq [[buffer(0)]], const device uchar* Sq [[buffer(1)]], const device uchar* Bq [[buffer(2)]],
    const device uchar* Wk [[buffer(3)]], const device uchar* Sk [[buffer(4)]], const device uchar* Bk [[buffer(5)]],
    const device uchar* Wv [[buffer(6)]], const device uchar* Sv [[buffer(7)]], const device uchar* Bv [[buffer(8)]],
    const device half* X [[buffer(9)]],
    device float* Yq [[buffer(10)]], device float* Yk [[buffer(11)]], device float* Yv [[buffer(12)]],
    constant DFlashQkvFusedParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint KIN = is_function_constant_defined(FC_DF_KIN) ? FC_DF_KIN : p.K_in;
    const uint NQ  = is_function_constant_defined(FC_DF_N)   ? FC_DF_N   : p.N_q;
    const uint NK  = is_function_constant_defined(FC_DF_NKV) ? FC_DF_NKV : p.N_k;
    const uint NV  = is_function_constant_defined(FC_DF_NKV) ? FC_DF_NKV : p.N_v;
    const uint TQ  = (NQ + 31u) >> 5;
    const uint TK  = (NK + 31u) >> 5;
    const uint TV  = (NV + 31u) >> 5;
    if (p.M == 0u || p.M > 8u) return;

    const device uchar* W;
    const device uchar* S;
    const device uchar* B;
    device float* Y;
    uint n0, N_cur;
    bool al;
    if (NQ > 0u && tgid < TQ) {
        W = Wq; S = Sq; B = Bq; Y = Yq; n0 = tgid * 32u; N_cur = NQ;
        al = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : ((p.aligned_mask & 1u) != 0u);
    } else if (tgid < TQ + TK) {
        W = Wk; S = Sk; B = Bk; Y = Yk; n0 = (tgid - TQ) * 32u; N_cur = NK;
        al = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : ((p.aligned_mask & 2u) != 0u);
    } else {
        const uint tv = tgid - TQ - TK;
        if (tv >= TV) return;
        W = Wv; S = Sv; B = Bv; Y = Yv; n0 = tv * 32u; N_cur = NV;
        al = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : ((p.aligned_mask & 4u) != 0u);
    }
    if (n0 >= N_cur) return;

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;

    uint orig_n[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { const uint gn = n0 + 8u * t + fm; orig_n[t] = (gn < N_cur) ? gn : 0u; }
    float ct[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    df_q4_kloop<4u>(W, S, B, xr0, xr1, m0ok, m1ok, al, KIN, sg, b, sb, se, orig_n, ct);

    threadgroup float red[8][4][8][9];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        const uint gn = n0 + lane;
        if (gn < N_cur) {
            const uint t_col = lane >> 3, r_col = lane & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
            Y[(ulong)sg * N_cur + gn] = acc;
        }
    }
}

kernel void dflash_o_proj_conv_fin_add_f16x(
    const device uchar* W [[buffer(0), function_constant(FC_DF_RAW_Q4)]],
    const device uchar* S [[buffer(1), function_constant(FC_DF_RAW_Q4)]],
    const device uchar* B [[buffer(2), function_constant(FC_DF_RAW_Q4)]],
    const device DFlashTile288* To [[buffer(0), function_constant(FC_DF_TILE288)]],
    const device half* X [[buffer(3)]],
    const device float* dyn [[buffer(4)]],
    const device half* base_k [[buffer(5)]],
    device float* h [[buffer(6)]],
    device float* part_sq [[buffer(7)]],
    constant DFlashOProjConvParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint D   = is_function_constant_defined(FC_DF_D)       ? FC_DF_D       : p.D;
    const uint KIN = is_function_constant_defined(FC_DF_KIN)     ? FC_DF_KIN     : p.K_in;
    const uint GS  = is_function_constant_defined(FC_DF_GS)      ? FC_DF_GS      : p.group_size;
    const bool al  = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : (p.aligned_q4 != 0u);
    const uint G   = D / GS;
    const uint NT  = (D + 31u) >> 5;
    const uint n0  = tgid * 32u;
    if (n0 >= D || p.M == 0u || p.M > 8u) return;

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;

    float ct[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    if (FC_DF_TILE288) {
        const device DFlashTile288* tg_base = To + (ulong)tgid * (KIN >> 6) * 4u;
        df_t288_kloop<4u>(tg_base, xr0, xr1, m0ok, m1ok, KIN, sg, lane, fm, sb, se, ct);
    } else {
        uint orig_n[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) { const uint gn = n0 + 8u * t + fm; orig_n[t] = (gn < D) ? gn : 0u; }
        df_q4_kloop<4u>(W, S, B, xr0, xr1, m0ok, m1ok, al, KIN, sg, b, sb, se, orig_n, ct);
    }

    threadgroup float red[8][4][8][9];
    threadgroup float s_o[8][33];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = n0 + lane;
    if (sg < p.M) {
        float o_val = 0.0f;
        if (c < D) {
            const uint t_col = lane >> 3, r_col = lane & 7u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) o_val += red[k][t_col][r_col][sg];
        }
        s_o[sg][lane] = o_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        float sq_lane = 0.0f;
        if (c < D) {
            const uint g = c / GS;
            const ulong dyn_base = ((ulong)sg * 4ul + 2ul) * G;
            const float k0 = float(base_k[2ul * D + c]) + dyn[dyn_base + g];
            const float k1 = float(base_k[3ul * D + c]) + dyn[dyn_base + G + g];
            const float cur = s_o[sg][lane];
            const float prev = (sg > 0u) ? s_o[sg - 1u][lane] : 0.0f;
            const ulong hoff = (ulong)sg * D + c;
            const float hnew = h[hoff] + fma(cur, k0, prev * k1);
            h[hoff] = hnew;
            sq_lane = hnew * hnew;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) part_sq[(ulong)sg * NT + tgid] = tile_sq;
    }
}

// Tile288 G-major kernel_proj ([G, 4] row order packed into Tile288 slabs of 8 groups = 32 rows) + stage-0 conv prep.
kernel void dflash_kernel_proj_t288_conv_prep_f16(
    const device DFlashTile288* TILES [[buffer(0)]],
    const device half* base_k [[buffer(1)]],
    const device half* X [[buffer(2)]],
    device float* dyn_out [[buffer(3)]],
    device half* Y [[buffer(4)]],
    constant DFlashKernelProjConvParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint D  = is_function_constant_defined(FC_DF_D)  ? FC_DF_D  : p.D;
    const uint GS = is_function_constant_defined(FC_DF_GS) ? FC_DF_GS : p.group_size;
    const uint G  = D / GS;
    const uint g0 = tgid * 8u;
    if (g0 >= G || p.M == 0u || p.M > 8u) return;

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * D;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * D;

    const device DFlashTile288* tg_base = TILES + (ulong)tgid * (D >> 6) * 4u;
    float ct[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    df_t288_kloop<4u>(tg_base, xr0, xr1, m0ok, m1ok, D, sg, lane, fm, sb, se, ct);

    threadgroup float red[8][4][8][9];
    threadgroup float s_dyn[8][2][8];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads reduce 32 rows (8 groups x 4 taps) x 8 tokens 1:1.
    {
        const uint row_slot = tid >> 3;
        const uint m = tid & 7u;
        const uint grp_loc = row_slot >> 2;
        const uint st_tap = row_slot & 3u;
        const uint grp = g0 + grp_loc;
        if (m < p.M && grp < G) {
            const uint t_col = row_slot >> 3, r_col = row_slot & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][m];
            dyn_out[(ulong)m * (4ul * G) + (ulong)st_tap * G + grp] = acc;
            if (st_tap < 2u) s_dyn[grp_loc][st_tap][m] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_start = g0 * GS;
    if (GS == 16u) {
        const uint m = sg;
        const uint c = c_start + (lane << 2);
        if (m < p.M && c < D) {
            const uint grp_loc = lane >> 2;
            const float4 k0 = float4(*(const device half4*)(base_k + c)) + s_dyn[grp_loc][0][m];
            const float4 k1 = float4(*(const device half4*)(base_k + D + c)) + s_dyn[grp_loc][1][m];
            const float4 cur = float4(*(const device half4*)(X + (ulong)m * D + c));
            const float4 prev = (m > 0u) ? float4(*(const device half4*)(X + (ulong)(m - 1u) * D + c)) : float4(0.0f);
            *(device half4*)(Y + (ulong)m * D + c) = half4(fma(cur, k0, prev * k1));
        }
    } else {
        const uint c_end = min(D, (g0 + 8u) * GS);
        const uint n_ch = c_end - c_start;
        const uint total_el = p.M * n_ch;
        for (uint idx = tid; idx < total_el; idx += 256u) {
            const uint m = idx / n_ch;
            const uint c = c_start + (idx - m * n_ch);
            const uint grp_loc = (c / GS) - g0;
            const float k0 = float(base_k[c]) + s_dyn[grp_loc][0][m];
            const float k1 = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur = float(X[(ulong)m * D + c]);
            const float prev = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        }
    }
}

// Tile288 fused Q+K+V (NQ > 0) or K+V only (NQ == 0) projection for M = 1..8.
kernel void dflash_qkv_fused_t288_f16x(
    const device DFlashTile288* Tq [[buffer(0)]],
    const device DFlashTile288* Tk [[buffer(1)]],
    const device DFlashTile288* Tv [[buffer(2)]],
    const device half* X [[buffer(3)]],
    device float* Yq [[buffer(4)]],
    device float* Yk [[buffer(5)]],
    device float* Yv [[buffer(6)]],
    constant DFlashQkvFusedParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint KIN = is_function_constant_defined(FC_DF_KIN) ? FC_DF_KIN : p.K_in;
    const uint NQ  = is_function_constant_defined(FC_DF_N)   ? FC_DF_N   : p.N_q;
    const uint NK  = is_function_constant_defined(FC_DF_NKV) ? FC_DF_NKV : p.N_k;
    const uint NV  = is_function_constant_defined(FC_DF_NKV) ? FC_DF_NKV : p.N_v;
    const uint TQ  = (NQ + 31u) >> 5;
    const uint TK  = (NK + 31u) >> 5;
    const uint TV  = (NV + 31u) >> 5;
    if (p.M == 0u || p.M > 8u) return;

    const uint KG = KIN >> 6;
    const device DFlashTile288* tg_base;
    device float* Y;
    uint n0, N_cur;
    if (NQ > 0u && tgid < TQ) {
        tg_base = Tq + (ulong)tgid * KG * 4u;
        Y = Yq; n0 = tgid * 32u; N_cur = NQ;
    } else if (tgid < TQ + TK) {
        const uint tk = tgid - TQ;
        tg_base = Tk + (ulong)tk * KG * 4u;
        Y = Yk; n0 = tk * 32u; N_cur = NK;
    } else {
        const uint tv = tgid - TQ - TK;
        if (tv >= TV) return;
        tg_base = Tv + (ulong)tv * KG * 4u;
        Y = Yv; n0 = tv * 32u; N_cur = NV;
    }
    if (n0 >= N_cur) return;

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;

    float ct[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    df_t288_kloop<4u>(tg_base, xr0, xr1, m0ok, m1ok, KIN, sg, lane, fm, sb, se, ct);

    threadgroup float red[8][4][8][9];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        const uint gn = n0 + lane;
        if (gn < N_cur) {
            const uint t_col = lane >> 3, r_col = lane & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
            Y[(ulong)sg * N_cur + gn] = acc;
        }
    }
}

kernel void dflash_lmhead_q4_f16x(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half* X [[buffer(3)]],
    const device uint* row_map [[buffer(4)]],
    device float* Y [[buffer(5)]],
    constant DFlashLmHeadQ4Params& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const bool is_q8 = is_function_constant_defined(FC_DF_QUANT) && (FC_DF_QUANT == 2u);
    const uint KIN = is_function_constant_defined(FC_DF_KIN)     ? FC_DF_KIN     : p.K_in;
    const bool al  = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : ((p._pad & 1u) != 0u);
    const uint n0 = tgid * 32u;
    if (n0 >= p.N || p.M == 0u || p.M > 8u) return;

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;

    uint orig_n[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint gn_loc = n0 + 8u * t + fm;
        const uint rn = (gn_loc < p.N) ? ((p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc) : 0u;
        orig_n[t] = (gn_loc < p.N && rn < p.vocab_size) ? rn : 0u;
    }
    float ct[4][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    df_q4_kloop<4u>(W, S, B, xr0, xr1, m0ok, m1ok, al, KIN, sg, b, sb, se, orig_n, ct, is_q8);

    threadgroup float red[8][4][8][9];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.M) {
        const uint gn = n0 + lane;
        if (gn < p.N) {
            const uint t_col = lane >> 3, r_col = lane & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
            if (p.use_row_map != 0u && row_map[gn] >= p.vocab_size) acc = -INFINITY;
            Y[(ulong)sg * p.N + gn] = acc;
        }
    }
}

kernel void dflash_lmhead_q4_topk16_p1(
    const device uchar* W [[buffer(0)]],
    const device uchar* S [[buffer(1)]],
    const device uchar* B [[buffer(2)]],
    const device half* X [[buffer(3)]],
    const device uint* row_map [[buffer(4)]],
    device DFlashLogitCand* part_cands [[buffer(5)]],
    constant DFlashLmHeadTopKParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const bool is_q8 = is_function_constant_defined(FC_DF_QUANT) && (FC_DF_QUANT == 2u);
    const uint KIN  = is_function_constant_defined(FC_DF_KIN)     ? FC_DF_KIN     : p.K_in;
    const uint TOPK = is_function_constant_defined(FC_DF_TOPK)    ? min(FC_DF_TOPK, p.top_k) : p.top_k;
    const bool al   = is_function_constant_defined(FC_DF_ALIGNED) ? FC_DF_ALIGNED : ((p._pad & 1u) != 0u);
    if (tgid >= p.num_tgs || p.M == 0u || p.M > 8u || TOPK == 0u || TOPK > 32u) return;

    const uint total_tiles = (p.N + 31u) >> 5;
    const uint G_act = min(p.num_tgs, total_tiles);
    if (tgid >= G_act) {
        if (sg < p.M && lane < TOPK)
            part_cands[((ulong)sg * p.num_tgs + tgid) * TOPK + lane] = DFlashLogitCand{-INFINITY, 0xFFFFFFFFu};
        return;
    }
    const uint q_t = total_tiles / G_act, r_t = total_tiles - q_t * G_act;
    const uint t0 = tgid * q_t + min(tgid, r_t), t1 = t0 + q_t + ((tgid < r_t) ? 1u : 0u);

    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * KIN;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * KIN;

    threadgroup float red[8][4][8][9];
    threadgroup float tg_tv[8][32];
    threadgroup uint tg_ti[8][32];
    tg_tv[sg][lane] = -FLT_MAX;
    tg_ti[sg][lane] = 0xFFFFFFFFu;

    for (uint tile = t0; tile < t1; ++tile) {
        const uint n0 = tile * 32u;
        uint orig_n[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint gn_loc = n0 + 8u * t + fm;
            const uint rn = (gn_loc < p.N) ? ((p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc) : 0u;
            orig_n[t] = (gn_loc < p.N && rn < p.vocab_size) ? rn : 0u;
        }
        float ct[4][2];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

        df_q4_kloop<4u>(W, S, B, xr0, xr1, m0ok, m1ok, al, KIN, sg, b, sb, se, orig_n, ct, is_q8);

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) { red[sg][t][fm][fn] = ct[t][0]; red[sg][t][fm][fn + 1u] = ct[t][1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < p.M) {
            const uint t_col = lane >> 3, r_col = lane & 7u, gn_loc = n0 + lane;
            float new_v = -FLT_MAX;
            uint new_id = 0xFFFFFFFFu;
            if (gn_loc < p.N) {
                const uint real_id = (p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc;
                if (real_id < p.vocab_size) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 8u; ++k) acc += red[k][t_col][r_col][sg];
                    if (is_finite_f32(acc)) { new_v = acc; new_id = real_id; }
                }
            }
            const bool new_ok = (new_id != 0xFFFFFFFFu);
            const bool any_valid = simd_any(new_ok);
            const bool top_full = (tg_ti[sg][TOPK - 1u] != 0xFFFFFFFFu);
            const float thresh = tg_tv[sg][TOPK - 1u];
            const float chunk_max = any_valid ? simd_max(new_ok ? new_v : -FLT_MAX) : -FLT_MAX;
            if (any_valid && (!top_full || chunk_max >= thresh)) {
                float cur_v = tg_tv[sg][lane];
                uint cur_id = tg_ti[sg][lane];
                df_warp_bitonic_sort32(new_v, new_id, lane, false);
                if (df_cand_better(new_v, new_id, cur_v, cur_id)) { cur_v = new_v; cur_id = new_id; }
                df_warp_bitonic_merge32_desc(cur_v, cur_id, lane);
                tg_tv[sg][lane] = cur_v;
                tg_ti[sg][lane] = cur_id;
            }
        }
        if (tile + 1u < t1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg < p.M && lane < TOPK) {
        const uint oid = tg_ti[sg][lane];
        const float ov = (oid != 0xFFFFFFFFu) ? tg_tv[sg][lane] : -INFINITY;
        part_cands[((ulong)sg * p.num_tgs + tgid) * TOPK + lane] = DFlashLogitCand{ov, oid};
    }
}

// ============================================================================
// 6. Top-K Pass 1 (Indexed) and Pass 2 (Merge)
// ============================================================================
kernel void dflash_lmhead_topk16_p1_indexed(
    const device float* logits [[buffer(0)]],
    const device uint* row_map [[buffer(1)]],
    device DFlashLogitCand* part_cands [[buffer(2)]],
    constant DFlashTopKIndexedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = is_function_constant_defined(FC_DF_TOPK) ? min(FC_DF_TOPK, p.K) : p.K;
    const uint chunk = tgid.x, row = tgid.y;
    if (chunk >= p.num_chunks || row >= p.M || K == 0u || K > 32u) return;

    const device float* lrow = logits + (ulong)row * p.V;
    const uint sg_base = chunk * 2048u + sg * 256u;
    float vals[8];
    uint ids[8];
    float my_v = -INFINITY;
    uint my_slot = 0u, my_id = 0xFFFFFFFFu;
    const uint idx0 = sg_base + lane * 4u, idx1 = sg_base + 128u + lane * 4u;
    float4 f0 = float4(-INFINITY), f1 = float4(-INFINITY);
    if (idx0 + 4u <= p.V) f0 = float4(*(const device packed_float4*)(lrow + idx0));
    else { for (uint j = 0u; j < 4u; ++j) if (idx0 + j < p.V) f0[j] = lrow[idx0 + j]; }
    if (idx1 + 4u <= p.V) f1 = float4(*(const device packed_float4*)(lrow + idx1));
    else { for (uint j = 0u; j < 4u; ++j) if (idx1 + j < p.V) f1[j] = lrow[idx1 + j]; }
    const float raw_v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    const uint raw_i[8]  = {idx0, idx0 + 1u, idx0 + 2u, idx0 + 3u, idx1, idx1 + 1u, idx1 + 2u, idx1 + 3u};

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint loc = raw_i[i];
        float v = -INFINITY;
        uint id = 0xFFFFFFFFu;
        if (loc < p.V && is_finite_f32(raw_v[i])) {
            const uint rid = (p.use_row_map != 0u) ? row_map[loc] : loc;
            if (rid < p.vocab_size) { v = raw_v[i]; id = rid; }
        }
        vals[i] = v;
        ids[i] = id;
        if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) { my_v = v; my_slot = i; my_id = id; }
    }
    threadgroup float sm_v[8][32];
    threadgroup uint sm_id[8][32];
    for (uint k = 0u; k < K; ++k) {
        const float sg_v = simd_max(my_v);
        const uint sg_id = simd_min((my_v == sg_v) ? my_id : 0xFFFFFFFFu);
        const uint sg_lane = simd_min((my_v == sg_v && my_id == sg_id) ? lane : 32u);
        if (lane == 0u) { sm_v[sg][k] = sg_v; sm_id[sg][k] = sg_id; }
        if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
            vals[my_slot] = -INFINITY;
            ids[my_slot] = 0xFFFFFFFFu;
            my_v = -INFINITY; my_slot = 0u; my_id = 0xFFFFFFFFu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const float v = vals[i];
                const uint id = ids[i];
                if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) { my_v = v; my_slot = i; my_id = id; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mv_a[8];
        uint mi_a[8];
        float b_v = -INFINITY;
        uint b_s = 0u, b_i = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v = -INFINITY;
            uint id = 0xFFFFFFFFu;
            if (pos < 8u * K) {
                const uint s_idx = pos / K;
                const uint k_idx = pos - s_idx * K;
                v = sm_v[s_idx][k_idx];
                id = sm_id[s_idx][k_idx];
            }
            mv_a[i] = v;
            mi_a[i] = id;
            if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) { b_v = v; b_s = i; b_i = id; }
        }
        device DFlashLogitCand* dst = part_cands + ((ulong)row * p.num_chunks + chunk) * K;
        for (uint k = 0u; k < K; ++k) {
            const float wv = simd_max(b_v);
            const uint wid = simd_min((b_v == wv) ? b_i : 0xFFFFFFFFu);
            const uint wlane = simd_min((b_v == wv && b_i == wid) ? lane : 32u);
            if (lane == 0u) dst[k] = DFlashLogitCand{wv, wid};
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -INFINITY;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -INFINITY; b_s = 0u; b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v = mv_a[i];
                    const uint id = mi_a[i];
                    if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) { b_v = v; b_s = i; b_i = id; }
                }
            }
        }
    }
}

kernel void dflash_lmhead_topk16_p2(
    const device DFlashLogitCand* part_cands [[buffer(0)]],
    device DFlashLogitCand* out_cands [[buffer(1)]],
    constant DFlashTopKParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = is_function_constant_defined(FC_DF_TOPK) ? min(FC_DF_TOPK, p.K) : p.K;
    constexpr uint SLOTS = 16u;
    const uint row = tgid.y;
    if (row >= p.M || K == 0u || K > 32u) return;

    const uint total = p.num_chunks * K;
    const device DFlashLogitCand* src = part_cands + (ulong)row * total;
    threadgroup float sm_v[8][32];
    threadgroup uint sm_id[8][32];

    if (total <= SLOTS * 256u) {
        float vals[SLOTS];
        uint ids[SLOTS];
        float my_v = -FLT_MAX;
        uint my_slot = 0u, my_id = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < SLOTS; ++i) {
            const uint pos = i * 256u + tid;
            float v = -FLT_MAX;
            uint id = 0xFFFFFFFFu;
            if (pos < total) {
                DFlashLogitCand c = src[pos];
                if (is_finite_f32(c.val) && c.id != 0xFFFFFFFFu) { v = c.val; id = c.id; }
            }
            vals[i] = v;
            ids[i] = id;
            if (id != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || v > my_v || (v == my_v && id < my_id))) {
                my_v = v; my_slot = i; my_id = id;
            }
        }
        for (uint k = 0u; k < K; ++k) {
            const bool my_ok = (my_id != 0xFFFFFFFFu);
            const bool any_ok = simd_any(my_ok);
            const float sg_v = any_ok ? simd_max(my_ok ? my_v : -FLT_MAX) : -INFINITY;
            const uint sg_id = any_ok ? simd_min((my_ok && my_v == sg_v) ? my_id : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            const uint sg_lane = any_ok ? simd_min((my_ok && my_v == sg_v && my_id == sg_id) ? lane : 32u) : 32u;
            if (lane == 0u) { sm_v[sg][k] = sg_v; sm_id[sg][k] = sg_id; }
            if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
                vals[my_slot] = -FLT_MAX;
                ids[my_slot] = 0xFFFFFFFFu;
                my_v = -FLT_MAX; my_slot = 0u; my_id = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < SLOTS; ++i) {
                    const float v = vals[i];
                    const uint id = ids[i];
                    if (id != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || v > my_v || (v == my_v && id < my_id))) {
                        my_v = v; my_slot = i; my_id = id;
                    }
                }
            }
        }
    } else {
        float run_v = -FLT_MAX;
        uint run_id = 0xFFFFFFFFu;
        for (uint base = sg * 32u; base < total; base += 256u) {
            const uint pos = base + lane;
            float new_v = -FLT_MAX;
            uint new_id = 0xFFFFFFFFu;
            if (pos < total) {
                DFlashLogitCand c = src[pos];
                if (is_finite_f32(c.val) && c.id != 0xFFFFFFFFu) { new_v = c.val; new_id = c.id; }
            }
            const bool new_ok = (new_id != 0xFFFFFFFFu);
            const bool any_new = simd_any(new_ok);
            const uint tail_id = simd_broadcast(run_id, ushort(K - 1u));
            const float tail_v = simd_broadcast(run_v, ushort(K - 1u));
            const bool top_full = (tail_id != 0xFFFFFFFFu);
            const float cmax = any_new ? simd_max(new_ok ? new_v : -FLT_MAX) : -FLT_MAX;
            if (any_new && (!top_full || cmax >= tail_v)) {
                df_warp_bitonic_sort32(new_v, new_id, lane, false);
                if (df_cand_better(new_v, new_id, run_v, run_id)) { run_v = new_v; run_id = new_id; }
                df_warp_bitonic_merge32_desc(run_v, run_id, lane);
            }
        }
        if (lane < K) {
            sm_v[sg][lane] = (run_id != 0xFFFFFFFFu) ? run_v : -INFINITY;
            sm_id[sg][lane] = run_id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mv_a[8];
        uint mi_a[8];
        float b_v = -FLT_MAX;
        uint b_s = 0u, b_i = 0xFFFFFFFFu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v = -FLT_MAX;
            uint id = 0xFFFFFFFFu;
            if (pos < 8u * K) {
                const uint s_idx = pos / K, k_idx = pos - s_idx * K;
                const float sv = sm_v[s_idx][k_idx];
                const uint si = sm_id[s_idx][k_idx];
                if (si != 0xFFFFFFFFu && is_finite_f32(sv)) { v = sv; id = si; }
            }
            mv_a[i] = v;
            mi_a[i] = id;
            if (id != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || v > b_v || (v == b_v && id < b_i))) {
                b_v = v; b_s = i; b_i = id;
            }
        }
        device DFlashLogitCand* dst = out_cands + (ulong)row * K;
        for (uint k = 0u; k < K; ++k) {
            const bool b_ok = (b_i != 0xFFFFFFFFu);
            const bool any_ok = simd_any(b_ok);
            const float wv = any_ok ? simd_max(b_ok ? b_v : -FLT_MAX) : -INFINITY;
            const uint wid = any_ok ? simd_min((b_ok && b_v == wv) ? b_i : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            const uint wlane = any_ok ? simd_min((b_ok && b_v == wv && b_i == wid) ? lane : 32u) : 32u;
            if (lane == 0u) dst[k] = DFlashLogitCand{wv, wid};
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -FLT_MAX;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -FLT_MAX; b_s = 0u; b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v = mv_a[i];
                    const uint id = mi_a[i];
                    if (id != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || v > b_v || (v == b_v && id < b_i))) {
                        b_v = v; b_s = i; b_i = id;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 7. Draft-Step Sliding-Window + Block Attention (Pass 1 & Split Combine)
// ============================================================================
kernel void dflash_attn_p1(
    const device half* Q [[buffer(0)]],
    const device half* K_ring [[buffer(1)]],
    const device half* V_ring [[buffer(2)]],
    device half* Out_or_PartO [[buffer(6)]],
    device float* Part_LSE [[buffer(7)]],
    constant DFlashUnifiedAttnParams& p [[buffer(8)]],
    const device half* K_extra [[buffer(12)]],
    const device half* V_extra [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 128u, BQ = 16u, BK = 32u, KVS = 136u, PS = 36u, N_Q8 = 2u, N_K8 = 4u, D_SUB = 32u, N_D8 = 4u;
    const uint HQ  = is_function_constant_defined(FC_DF_HQ)     ? FC_DF_HQ     : p.num_q_heads;
    const uint HKV = is_function_constant_defined(FC_DF_HKV)    ? FC_DF_HKV    : p.num_kv_heads;
    const uint WIN = is_function_constant_defined(FC_DF_WIN)    ? FC_DF_WIN    : p.window_size;
    const bool CAUSAL = is_function_constant_defined(FC_DF_CAUSAL) ? (FC_DF_CAUSAL != 0u) : false;
    const uint GQA = HQ / HKV;
    const bool pow2 = ((WIN & (WIN - 1u)) == 0u);

    threadgroup half sKV[BK * KVS];
    threadgroup float sRed[3u * BQ * BK];
    threadgroup half sP[BQ * PS];
    threadgroup float sAlpha[BQ];

    const uint kv_h = tgid.y, split_idx = tgid.z, q_row_base = tgid.x * BQ;
    const uint total_q_rows = p.Q_batch * GQA;
    if (kv_h >= HKV || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_max = (q_row_end - 1u) / GQA;
    const uint ring_k_begin = max((p.min_q_pos + 1u > WIN) ? (p.min_q_pos + 1u - WIN) : 0u, p.sink_tokens);
    const uint n_ring = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
    const uint total_kv = n_ring + p.Q_batch;
    const uint total_v_tiles = (total_kv + BK - 1u) / BK;
    const uint q_div = total_v_tiles / p.num_splits, r_rem = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end = v_start + q_div + (split_idx < r_rem ? 1u : 0u);

    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows)
                    Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] = -INFINITY;
            }
        } else {
            for (uint idx = tid; idx < BQ * (D / 4u); idx += 128u) {
                const uint q_row = q_row_base + idx / (D / 4u);
                if (q_row < total_q_rows)
                    *(device half4*)(Out_or_PartO + ((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * D + (idx % (D / 4u)) * 4u) = half4(0.0h);
            }
        }
        return;
    }

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    simdgroup_half8x8 Q_reg[N_Q8][N_D8];
    simdgroup_float8x8 O_acc[N_Q8][N_D8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint q_row = q_row_base + qi * 8u + fm;
        const bool q_ok = q_row < total_q_rows;
        const device half* qsrc = Q + ((ulong)(kv_h * GQA + (q_row % GQA)) * 8ul + (q_ok ? q_row / GQA : 0u)) * D + sg * D_SUB + fn;
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            half2 qv = half2(0.0h);
            if (q_ok) qv = half2(float2(*(const device half2*)(qsrc + di * 8u)) * p.scale_log2);
            Q_reg[qi][di].thread_elements()[0] = qv.x;
            Q_reg[qi][di].thread_elements()[1] = qv.y;
            O_acc[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup float* sRed0 = sRed;
    threadgroup float* sRed1 = sRed + BQ * BK;
    threadgroup float* sRed2 = sRed + 2u * BQ * BK;
    float row_max[N_Q8], row_sum[N_Q8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) { row_max[qi] = -INFINITY; row_sum[qi] = 0.0f; }
    const uint q_min_max = max((p.q_start_pos + qt_max + 1u > WIN) ? (p.q_start_pos + qt_max + 1u - WIN) : 0u, p.sink_tokens);

    for (uint vt = v_start; vt < v_end; ++vt) {
        const uint kv_base_tok = vt * BK;
        const uint tile_valid_k = min(BK, total_kv - kv_base_tok);
        if (vt > v_start) threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load K tile into sKV
        #pragma clang loop unroll(full)
        for (uint it4 = 0u; it4 < 4u; ++it4) {
            const uint tk = it4 * 8u + (tid >> 4), idx = kv_base_tok + tk;
            uint4 raw = uint4(0u);
            if (idx < n_ring) {
                const uint rslot = pow2 ? ((ring_k_begin + idx) & (WIN - 1u)) : ((ring_k_begin + idx) % WIN);
                raw = *(const device uint4*)(K_ring + ((ulong)kv_h * WIN + rslot) * D + (tid & 15u) * 8u);
            } else if (idx < total_kv) {
                raw = *(const device uint4*)(K_extra + ((ulong)kv_h * p.Q_batch + (idx - n_ring)) * D + (tid & 15u) * 8u);
            }
            *(threadgroup uint4*)(sKV + tk * KVS + (tid & 15u) * 8u) = raw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_part[N_Q8][N_K8];
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) S_part[qi][ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 K_frag;
                simdgroup_load(K_frag, sKV + (ki * 8u) * KVS + sg * D_SUB + di * 8u, KVS, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_multiply_accumulate(S_part[qi][ki], Q_reg[qi][di], K_frag, S_part[qi][ki]);
            }
        }
        if (sg > 0u) {
            threadgroup float* my_red = sRed0 + (sg - 1u) * (BQ * BK);
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const uint r = qi * 8u + fm;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    my_red[r * BK + c + 0u] = S_part[qi][ki].thread_elements()[0];
                    my_red[r * BK + c + 1u] = S_part[qi][ki].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile into sKV
        #pragma clang loop unroll(full)
        for (uint it4 = 0u; it4 < 4u; ++it4) {
            const uint tk = it4 * 8u + (tid >> 4), idx = kv_base_tok + tk;
            uint4 raw = uint4(0u);
            if (idx < n_ring) {
                const uint rslot = pow2 ? ((ring_k_begin + idx) & (WIN - 1u)) : ((ring_k_begin + idx) % WIN);
                raw = *(const device uint4*)(V_ring + ((ulong)kv_h * WIN + rslot) * D + (tid & 15u) * 8u);
            } else if (idx < total_kv) {
                raw = *(const device uint4*)(V_extra + ((ulong)kv_h * p.Q_batch + (idx - n_ring)) * D + (tid & 15u) * 8u);
            }
            *(threadgroup uint4*)(sKV + tk * KVS + (tid & 15u) * 8u) = raw;
        }

        if (sg == 0u) {
            const bool interior = CAUSAL
                ? ((tile_valid_k == BK) && (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= q_min_max))
                : ((tile_valid_k == BK) && ((kv_base_tok >= n_ring) || (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= q_min_max)));
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint idx0 = r * BK + ki * 8u + fn, idx1 = idx0 + 1u;
                        sc0[ki] = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        sc1[ki] = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    const float m_new = max(m_prev, rmax);
                    const float alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const float p0 = exp2(sc0[ki] - m_new);
                        const float p1 = exp2(sc1[ki] - m_new);
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * PS + ki * 8u + fn) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max[qi] = m_new;
                    row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    const uint q_row = q_row_base + r;
                    const bool q_ok = (q_row < total_q_rows);
                    const uint qt = q_ok ? (q_row / GQA) : 0u;
                    const uint qp = p.q_start_pos + qt;
                    const uint q_min = max((qp + 1u > WIN) ? (qp + 1u - WIN) : 0u, p.sink_tokens);
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c, idx1 = idx0 + 1u;
                        const uint v0 = kv_base_tok + c, v1 = v0 + 1u;
                        const bool ok0 = q_ok && (c < tile_valid_k) &&
                            (CAUSAL ? (v0 >= n_ring ? ((v0 - n_ring) <= qt) : ((ring_k_begin + v0) >= q_min && (ring_k_begin + v0) < p.kv_len))
                                    : (v0 >= n_ring || ((ring_k_begin + v0) >= q_min && (ring_k_begin + v0) < p.kv_len)));
                        const bool ok1 = q_ok && (c + 1u < tile_valid_k) &&
                            (CAUSAL ? (v1 >= n_ring ? ((v1 - n_ring) <= qt) : ((ring_k_begin + v1) >= q_min && (ring_k_begin + v1) < p.kv_len))
                                    : (v1 >= n_ring || ((ring_k_begin + v1) >= q_min && (ring_k_begin + v1) < p.kv_len)));
                        const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        sc0[ki] = ok0 ? raw0 : -INFINITY;
                        sc1[ki] = ok1 ? raw1 : -INFINITY;
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    float alpha = 1.0f;
                    if (rmax > -INFINITY) {
                        const float m_new = max(m_prev, rmax);
                        alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                        float tile_l = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                            const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                            tile_l += p0 + p1;
                            *(threadgroup half2*)(sP + r * PS + ki * 8u + fn) = half2(half(p0), half(p1));
                        }
                        tile_l += simd_shuffle_xor(tile_l, 1u);
                        tile_l += simd_shuffle_xor(tile_l, 8u);
                        row_max[qi] = m_new;
                        row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) *(threadgroup half2*)(sP + r * PS + ki * 8u + fn) = half2(0.0h);
                    }
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const float alpha = sAlpha[qi * 8u + fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[qi][di].thread_elements()[0] *= alpha;
                    O_acc[qi][di].thread_elements()[1] *= alpha;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < N_K8; ++ki) {
            simdgroup_half8x8 P_frag[N_Q8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_load(P_frag[qi], sP + (qi * 8u) * PS + ki * 8u, PS);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 V_frag;
                simdgroup_load(V_frag, sKV + (ki * 8u) * KVS + sg * D_SUB + di * 8u, KVS, ulong2(0, 0), false);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) simdgroup_multiply_accumulate(O_acc[qi][di], P_frag[qi], V_frag, O_acc[qi][di]);
            }
        }
    }

    if (sg == 0u && fn == 0u) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r = qi * 8u + fm, q_row = q_row_base + r;
            const float m = row_max[qi], l = row_sum[qi];
            const bool valid_l = (l > 0.0f && m > -INFINITY);
            sRed0[r] = valid_l ? (1.0f / l) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows)
                Part_LSE[((ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA)) * p.num_splits + split_idx] =
                    valid_l ? (m + log2(l)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint r = qi * 8u + fm, q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const ulong head_row = (ulong)(q_row / GQA) * HQ + kv_h * GQA + (q_row % GQA);
            const float inv_l = sRed0[r];
            device half* dst = Out_or_PartO + (head_row * p.num_splits + split_idx) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                const uint col = sg * D_SUB + di * 8u + fn;
                *(device half2*)(dst + col) = clamp_f16x2(float2(
                    O_acc[qi][di].thread_elements()[0] * inv_l,
                    O_acc[qi][di].thread_elements()[1] * inv_l));
            }
        }
    }
}

kernel void dflash_attn_p2(
    const device half* Part_O [[buffer(0)]],
    const device float* Part_LSE [[buffer(1)]],
    device half* Out [[buffer(3)]],
    constant DFlashUnifiedAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint HQ = is_function_constant_defined(FC_DF_HQ) ? FC_DF_HQ : p.num_q_heads;
    const uint D  = is_function_constant_defined(FC_DF_DH) ? FC_DF_DH : p.head_dim;
    const uint qh = tgid.x, qt = tgid.y;
    if (qh >= HQ || qt >= p.Q_batch) return;
    const ulong slot_base = ((ulong)qt * HQ + qh) * p.num_splits;
    const ulong out_base  = ((ulong)qt * HQ + qh) * D;

    if (p.num_splits <= 128u) {
        threadgroup float sRed4[4], sW[128];
        const float raw_lse = (tid < p.num_splits) ? Part_LSE[slot_base + tid] : -INFINITY;
        const float lse = is_finite_f32(raw_lse) ? raw_lse : -INFINITY;
        const float sg_max = simd_max(lse);
        if (lane == 0u) sRed4[sg] = sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = max(max(sRed4[0], sRed4[1]), max(sRed4[2], sRed4[3]));
        const float w = (tid < p.num_splits && is_finite_f32(g_max) && is_finite_f32(lse)) ? exp2(lse - g_max) : 0.0f;
        const float sg_sum = simd_sum(w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sRed4[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_sum = (sRed4[0] + sRed4[1]) + (sRed4[2] + sRed4[3]);
        const float inv_s = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (tid < p.num_splits) sW[tid] = w * inv_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = tid; d < D; d += 128u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float ws = sW[s];
                if (ws == 0.0f) continue;
                acc = fma(float(Part_O[(slot_base + s) * D + d]), ws, acc);
            }
            Out[out_base + d] = clamp_f16(acc);
        }
    } else {
        for (uint d = tid; d < D; d += 128u) {
            float m_acc = -INFINITY, l_acc = 0.0f, o_acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float lse = Part_LSE[slot_base + s];
                if (is_finite_f32(lse)) {
                    const float m_new = max(m_acc, lse);
                    const float alpha = is_finite_f32(m_acc) ? exp2(m_acc - m_new) : 0.0f;
                    const float w = exp2(lse - m_new);
                    o_acc = fma(o_acc, alpha, w * float(Part_O[(slot_base + s) * D + d]));
                    l_acc = fma(l_acc, alpha, w);
                    m_acc = m_new;
                }
            }
            Out[out_base + d] = clamp_f16((l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f);
        }
    }
}

// ============================================================================
// 8. CandidateSelector on GPU (Greedy + Exact 52-bit Fixed-Point Sampled)
// ============================================================================
kernel void dflash_candidate_select(
    const device uchar* pred_cb [[buffer(0)]],
    const device uchar* succ_cb [[buffer(1)]],
    const device DFlashLogitCand* topk_cands [[buffer(2)]],
    const device half* sel_h [[buffer(3)]],
    const device uint* seen_bitset [[buffer(4)]],
    device int* out_token_ids [[buffer(5)]],
    device DFlashDraftDist* out_draft_dists [[buffer(6)]],
    constant DFlashSelectorParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint K = is_function_constant_defined(FC_DF_TOPK) ? min(FC_DF_TOPK, p.K) : min(p.K, 32u);
    const uint R = is_function_constant_defined(FC_DF_N)    ? FC_DF_N    : p.R;
    const uint RH = R >> 1;
    const bool R_odd = ((R & 1u) != 0u);
    const bool R_small = (R <= 1024u);
    const uint P = min(p.P, 32u);
    if (P == 0u || K == 0u || K > 32u || R == 0u || p.V == 0u) return;

    const bool sampled           = ((p.flags & 1u) != 0u) && is_finite_f32(p.temperature) && (p.temperature > 0.0f);
    const bool write_anchor_at_0 = ((p.flags & 2u) != 0u);
    const bool write_draft_dists = ((p.flags & 4u) != 0u);
    const bool has_seen_mask     = ((p.flags & 8u) != 0u);
    const float rp = (is_finite_f32(p.repeat_penalty) && p.repeat_penalty > 0.0f) ? p.repeat_penalty : 1.0f;
    const float pp = is_finite_f32(p.presence_penalty) ? p.presence_penalty : 0.0f;
    const bool has_pen = (pp != 0.0f || rp != 1.0f);
    const uint nsg = max(1u, tg_size >> 5);

    threadgroup float s_v_e[512];
    threadgroup float s_v_o[512];
    threadgroup float s_scores[32];
    threadgroup uint  s_ids[32];
    threadgroup uint  s_chosen[32];
    threadgroup int   s_pred;

    ulong rng_state = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32);
    if (tid == 0u) {
        s_pred = p.anchor_token;
        if (write_anchor_at_0) out_token_ids[0] = p.anchor_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < P; ++pos) {
        const int pred = s_pred;
        const uint pred_u = (pred >= 0 && uint(pred) < p.V) ? uint(pred) : 0u;
        const ulong pred_row_elem = (ulong)pred_u * R;
        const ulong sh_row_off = (ulong)pos * R;

        if (R_small) {
            for (uint r2 = tid; r2 < RH; r2 += tg_size) {
                const uint r = r2 << 1;
                const ushort2 pb = df_ld_bf16x2(pred_cb, pred_row_elem + r);
                s_v_e[r2] = bf16_to_f32(pb.x) * float(sel_h[sh_row_off + r]);
                s_v_o[r2] = bf16_to_f32(pb.y) * float(sel_h[sh_row_off + r + 1u]);
            }
            if (R_odd && tid == 0u) {
                s_v_e[RH] = bf16_to_f32(tfc_ld_u16(pred_cb, pred_row_elem + (R - 1u)))
                          * float(sel_h[sh_row_off + (R - 1u)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device DFlashLogitCand* row_cands = topk_cands + (ulong)pos * p.K;
        for (uint k = sg; k < K; k += nsg) {
            const DFlashLogitCand cand = row_cands[k];
            const uint raw_id = cand.id;
            if (raw_id >= p.V || !is_finite_f32(cand.val)) {
                if (lane == 0u) { s_scores[k] = -INFINITY; s_ids[k] = 0xFFFFFFFFu; }
                continue;
            }
            const ulong succ_row_elem = (ulong)raw_id * R;
            float acc = 0.0f;
            if (R_small) {
                for (uint r2 = lane; r2 < RH; r2 += 32u) {
                    const ushort2 sb = df_ld_bf16x2(succ_cb, succ_row_elem + (r2 << 1));
                    acc = fma(s_v_e[r2], bf16_to_f32(sb.x), fma(s_v_o[r2], bf16_to_f32(sb.y), acc));
                }
                if (R_odd && lane == 0u) {
                    acc = fma(s_v_e[RH], bf16_to_f32(tfc_ld_u16(succ_cb, succ_row_elem + (R - 1u))), acc);
                }
            } else {
                for (uint r = lane; r < R; r += 32u) {
                    const float vr = bf16_to_f32(tfc_ld_u16(pred_cb, pred_row_elem + r)) * float(sel_h[sh_row_off + r]);
                    acc = fma(vr, bf16_to_f32(tfc_ld_u16(succ_cb, succ_row_elem + r)), acc);
                }
            }
            const float dot = simd_sum(acc);
            if (lane == 0u) {
                float sc = cand.val + dot;
                if (has_pen) {
                    bool is_seen = (has_seen_mask && raw_id < p.seen_mask_len &&
                                    ((seen_bitset[raw_id >> 5u] >> (raw_id & 31u)) & 1u) != 0u) ||
                                   (p.anchor_token >= 0 && raw_id == uint(p.anchor_token));
                    for (uint prev = 0u; !is_seen && prev < pos; ++prev) {
                        if (raw_id == s_chosen[prev]) is_seen = true;
                    }
                    if (is_seen) {
                        if (pp != 0.0f) sc -= pp;
                        if (rp != 1.0f) sc = (sc > 0.0f) ? (sc / rp) : (sc * rp);
                    }
                }
                s_scores[k] = sc;
                s_ids[k] = raw_id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint dst_idx = write_anchor_at_0 ? (1u + pos) : pos;
            const bool ok_lane = (lane < K) && (s_ids[lane] < p.V) && is_finite_f32(s_scores[lane]);
            float my_v = ok_lane ? s_scores[lane] : -INFINITY;
            uint my_id = ok_lane ? s_ids[lane] : 0xFFFFFFFFu;
            const uint n_valid = simd_sum(uint(ok_lane));

            if (n_valid == 0u) {
                if (lane == 0u) {
                    s_pred = 0;
                    s_chosen[pos] = 0u;
                    out_token_ids[dst_idx] = 0;
                    if (write_draft_dists) {
                        device DFlashDraftDist& dd = out_draft_dists[pos];
                        dd.count = 1u; dd.sampled_id = 0u; dd.sampled_q = 1.0f; dd.q_top1 = 1.0f;
                        dd.alt_id[0] = 0u; dd.alt_id[1] = 0u; dd.alt_id[2] = 0u; dd.alt_count = 0u;
                        dd.cands[0] = DFlashLogitCand{1.0f, 0u};
                    }
                }
            } else if (!sampled) {
                const float wv = simd_max(ok_lane ? my_v : -FLT_MAX);
                const uint wid = simd_min((ok_lane && my_v == wv) ? my_id : 0xFFFFFFFFu);
                float ex = ok_lane ? exp(my_v - wv) : 0.0f;
                if (!is_finite_f32(ex)) ex = 0.0f;
                const float sum_ex = simd_sum(ex);
                const float q1 = (sum_ex > 0.0f && is_finite_f32(sum_ex)) ? (1.0f / sum_ex) : 1.0f;
                if (lane == 0u) {
                    s_pred = int(wid);
                    s_chosen[pos] = wid;
                    out_token_ids[dst_idx] = int(wid);
                    if (write_draft_dists) {
                        device DFlashDraftDist& dd = out_draft_dists[pos];
                        dd.count = 1u; dd.sampled_id = wid; dd.sampled_q = 1.0f; dd.q_top1 = q1;
                        dd.alt_id[0] = 0u; dd.alt_id[1] = 0u; dd.alt_id[2] = 0u; dd.alt_count = 0u;
                        dd.cands[0] = DFlashLogitCand{1.0f, wid};
                    }
                }
            } else {
                uint keep = (p.top_k > 0u && p.top_k < n_valid) ? p.top_k : n_valid;
                float sorted_v = ok_lane ? my_v : -FLT_MAX;
                uint sorted_id = ok_lane ? my_id : 0xFFFFFFFFu;
                if (K <= 16u) df_warp_bitonic_sort16_desc(sorted_v, sorted_id, lane);
                else          df_warp_bitonic_sort32(sorted_v, sorted_id, lane, true);

                const float eff_temp = max(p.temperature * 0.85f, 1e-4f);
                const float inv_t = 1.0f / eff_temp;
                const float top_s = simd_broadcast(sorted_v, 0u);
                float w = (lane < keep) ? exp((sorted_v - top_s) * inv_t) : 0.0f;
                if (!is_finite_f32(w)) w = 0.0f;
                const float sum_q = simd_sum(w);
                float prob = 0.0f;
                if (!(sum_q > 0.0f) || !is_finite_f32(sum_q)) {
                    prob = (lane == 0u) ? 1.0f : 0.0f;
                    keep = 1u;
                } else {
                    prob = (lane < keep) ? (w * (1.0f / sum_q)) : 0.0f;
                    if (p.top_p >= 0.0f && p.top_p < 1.0f && keep > 1u) {
                        const float cum = simd_prefix_inclusive_sum(prob);
                        const uint hit_p = simd_min((lane < keep && cum >= p.top_p) ? (lane + 1u) : keep);
                        keep = max(1u, hit_p);
                        if (lane >= keep) prob = 0.0f;
                        const float renorm = simd_sum(prob);
                        if (!(renorm > 0.0f) || !is_finite_f32(renorm)) {
                            prob = (lane == 0u) ? 1.0f : 0.0f;
                            keep = 1u;
                        } else {
                            prob = (lane < keep) ? (prob * (1.0f / renorm)) : 0.0f;
                        }
                    }
                }
                ulong u52_raw = (lane == 0u) ? df_splitmix64_u52(rng_state) : 0ul;
                const uint2 u52_b = simd_broadcast(uint2(uint(u52_raw & 0xFFFFFFFFul), uint(u52_raw >> 32u)), 0u);
                const ulong u52 = (ulong(u52_b.y) << 32u) | ulong(u52_b.x);
                const ulong my_w52 = (lane < keep) ? df_prob_to_q52(prob) : 0ul;
                ulong acc_q52 = my_w52;
                for (ushort off = 1u; off < 32u; off <<= 1u) {
                    const uint2 cur2 = uint2(uint(acc_q52 & 0xFFFFFFFFul), uint(acc_q52 >> 32u));
                    const uint2 sh2 = simd_shuffle_up(cur2, off);
                    if (lane >= off) acc_q52 += (ulong(sh2.y) << 32u) | ulong(sh2.x);
                }
                const uint2 tot2 = simd_broadcast(uint2(uint(acc_q52 & 0xFFFFFFFFul), uint(acc_q52 >> 32u)), 31u);
                const ulong total_q52 = (ulong(tot2.y) << 32u) | ulong(tot2.x);
                const ulong u_hi = u52 >> 26u, u_lo = u52 & 0x3FFFFFFul;
                const ulong t_hi = total_q52 >> 26u, t_lo = total_q52 & 0x3FFFFFFul;
                const ulong thresh = u_hi * t_hi + ((u_hi * t_lo + u_lo * t_hi + ((u_lo * t_lo) >> 26u)) >> 26u);
                const uint last_pos = simd_max((lane < keep && my_w52 > 0ul) ? lane : 0u);
                const uint hit_i = simd_min((lane < keep && my_w52 > 0ul && thresh < acc_q52) ? lane : 32u);
                const uint chosen_i = (hit_i < keep) ? hit_i : last_pos;
                const uint chosen_id = simd_broadcast(sorted_id, ushort(chosen_i));
                const float chosen_q = simd_broadcast(prob, ushort(chosen_i));
                const float q_top1   = simd_broadcast(prob, 0u);
                if (lane == 0u) {
                    s_pred = int(chosen_id);
                    s_chosen[pos] = chosen_id;
                    out_token_ids[dst_idx] = int(chosen_id);
                }
                if (write_draft_dists) {
                    device DFlashDraftDist& dd = out_draft_dists[pos];
                    if (lane < keep) dd.cands[lane] = DFlashLogitCand{prob, sorted_id};
                    if (lane == 0u) {
                        dd.count = keep; dd.sampled_id = chosen_id; dd.sampled_q = chosen_q; dd.q_top1 = q_top1;
                        dd.alt_id[0] = 0u; dd.alt_id[1] = 0u; dd.alt_id[2] = 0u; dd.alt_count = 0u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
