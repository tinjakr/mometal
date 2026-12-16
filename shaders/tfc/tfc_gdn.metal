// Offline Two-Tier TFC Gated DeltaNet (GDN) prefill, recurrence, chunkwise WY, and Tree-WY commit kernels.
// Replaces src/kgen/kgen_gdn.{hpp,cpp} and src/kgen/kgen_gdn_rest.{hpp,cpp}.
// Specialized via global function constants in mometal_fc.h (FC_GDN_HK, FC_GDN_HV, FC_HEAD_DIM, FC_GATE_SIGMOID).
// Requires Dk == 128, Hv % Hk == 0, Dv in {32, 64, 96, 128}, conv kernel width == 4.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"
#include "../core/mometal_wy.h"

using namespace metal;

constant uint kGdnHk          [[function_constant(FC_GDN_HK)]];
constant uint kGdnHv          [[function_constant(FC_GDN_HV)]];
constant uint kGdnDv          [[function_constant(FC_HEAD_DIM)]];
constant bool kGdnGateSigmoid [[function_constant(FC_GATE_SIGMOID)]];
constant bool kGdnFusedCommit [[function_constant(FC_ADD_RESIDUAL)]];
constant bool kGdnStateBf16   [[function_constant(FC_GDN_STATE_BF16)]];

constant constexpr uint GDN_DK  = 128u;
constant constexpr uint GDN_NJ  = GDN_DK / 8u;
constant constexpr uint GDN_NSL = GDN_DK / 32u;

struct TfcGdnPrepRt   { uint M; uint Hk; uint Dk; uint Hv; uint C; float eps; };
struct TfcGdnConvRt   { uint M; uint C; };
struct TfcGdnRecRt    { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint C; };
struct TfcGdnNormRt   { uint M; uint Hv; uint Dv; float eps; };
struct TfcGdnWyRt     { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint num_chunks; uint sr_salt; uint flags; };
struct TfcGdnCommitRt { uint len; uint Hk; uint Hv; uint Dk; uint Dv; uint k_slot_base; uint u_slot_base; uint sr_salt; ushort path[192]; };
struct TfcGdnTreeParams {
    uint is_tree; uint n_nodes; uint mask_base_pos; uint pad0;
    uint mask[16]; uint depth[16]; int parent[16]; int gdn_load[16]; int gdn_save[16];
};
struct TfcGdnTreeWyParams {
    uint M; uint Hk; uint Hv; uint Dk; uint Dv;
    uint v_stride; uint v_offset; uint slot_base; uint out_base;
    uint pad0; uint pad1; uint pad2;
    int parent[8]; uint mask[8];
};
struct TfcGdnPrevConvParams {
    uint prev_len; uint pad0; uint pad1; uint pad2;
    uint prev_path[8];
};
struct TfcGdnFusedCommitParams {
    uint prev_len; uint sr_salt; float norm_eps; uint pad0;
    uint prev_path[8];
};

// ============================================================================
// Helpers: BF16 stochastic rounding, 16x16 WY matrix math, and typed IO overloads
// ============================================================================

inline uint gdn_hash(uint x) {
    x ^= x >> 16u; x *= 0x85EBCA6Bu;
    x ^= x >> 13u; x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return x;
}

inline uint gdn_sr_seed(float g, float beta, float4 kv, float4 vv) {
    const uint kh = as_type<uint>(kv.x) ^ (as_type<uint>(kv.y) * 0x85EBCA6Bu) ^
                    (as_type<uint>(kv.z) * 0xC2B2AE35u) ^ (as_type<uint>(kv.w) * 0x27D4EB2Du);
    const uint vh = as_type<uint>(vv.x) ^ (as_type<uint>(vv.y) * 0x85EBCA6Bu) ^
                    (as_type<uint>(vv.z) * 0xC2B2AE35u) ^ (as_type<uint>(vv.w) * 0x27D4EB2Du);
    return as_type<uint>(g) ^ (as_type<uint>(beta) * 0x9E3779B9u) ^ (kh * 0x165667B1u) ^ (vh * 0x9E3779B1u);
}

inline ushort4 gdn_bf16x4_sr(float4 v, uint seed) {
    const uint4 u = as_type<uint4>(v), abs_u = u & 0x7FFFFFFFu;
    const bool4 is_nan = abs_u > 0x7F800000u, is_high = abs_u >= 0x7F7F0000u;
    const uint h0 = gdn_hash(seed), h1 = gdn_hash(seed ^ 0x9E3779B9u);
    const uint4 r = uint4(h0 & 0xFFFFu, h0 >> 16u, h1 & 0xFFFFu, h1 >> 16u);
    const uint4 sr = u + r;
    const uint4 clamped_hi = select((u & 0x80000000u) | 0x7F7F0000u, u, abs_u >= 0x7F800000u);
    const uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    return ushort4(select(sr, select(clamped_hi, nan_bits, is_nan), is_high) >> 16u);
}

inline float4 gdn_bf16x4(ushort4 b) { return as_type<float4>(uint4(b) << 16u); }

inline void gdn_tr16(threadgroup float* dst, float4 v0, float4 v1, float4 v2, float4 v3) {
    dst[ 0u * 68u] = v0.x; dst[ 1u * 68u] = v0.y; dst[ 2u * 68u] = v0.z; dst[ 3u * 68u] = v0.w;
    dst[ 4u * 68u] = v1.x; dst[ 5u * 68u] = v1.y; dst[ 6u * 68u] = v1.z; dst[ 7u * 68u] = v1.w;
    dst[ 8u * 68u] = v2.x; dst[ 9u * 68u] = v2.y; dst[10u * 68u] = v2.z; dst[11u * 68u] = v2.w;
    dst[12u * 68u] = v3.x; dst[13u * 68u] = v3.y; dst[14u * 68u] = v3.z; dst[15u * 68u] = v3.w;
}

// Recursive 64x64 unit lower-triangular WY inversion lives in core/mometal_wy.h.

inline void gdn_store_scalar(device half* dst, ulong idx, float v)  { dst[idx] = tfc_clamp_h(v); }
inline void gdn_store_scalar(device float* dst, ulong idx, float v) { dst[idx] = v; }

inline float4 gdn_load4(const device half* src, ulong idx)  { return float4(*(const device half4*)(src + idx)); }
inline float4 gdn_load4(const device float* src, ulong idx) { return *(const device float4*)(src + idx); }

inline void gdn_store4(device half* dst, ulong idx, float4 v)  { *(device half4*)(dst + idx) = tfc_clamp_h4(v); }
inline void gdn_store4(device float* dst, ulong idx, float4 v) { *(device float4*)(dst + idx) = v; }

inline float4 gdn_load_st4(const device ushort* src, ulong idx) { return gdn_bf16x4(*(const device ushort4*)(src + idx)); }
inline float4 gdn_load_st4(const device float* src, ulong idx)  { return *(const device float4*)(src + idx); }

inline void gdn_store_st4(device ushort* dst, ulong idx, float4 v, uint seed) { *(device ushort4*)(dst + idx) = gdn_bf16x4_sr(v, seed); }
inline void gdn_store_st4(device float* dst, ulong idx, float4 v, uint)       { *(device float4*)(dst + idx) = v; }

inline float2 gdn_load_st2(const device ushort* src, ulong idx) {
    const ushort2 b2 = *(const device ushort2*)(src + idx);
    return float2(tfc_bf16f(b2.x), tfc_bf16f(b2.y));
}
inline float2 gdn_load_st2(const device float* src, ulong idx) { return *(const device float2*)(src + idx); }

inline void gdn_tr16_load(threadgroup float* dst, const device half* src, ulong off) {
    const device half4* p = (const device half4*)(src + off);
    gdn_tr16(dst, float4(p[0]), float4(p[1]), float4(p[2]), float4(p[3]));
}
inline void gdn_tr16_load(threadgroup float* dst, const device float* src, ulong off) {
    const device float4* p = (const device float4*)(src + off);
    gdn_tr16(dst, p[0], p[1], p[2], p[3]);
}

inline void gdn_store_y16(device half* dst, ulong off, const threadgroup float4* sp) {
    device half4* yp = (device half4*)(dst + off);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) yp[q] = tfc_clamp_h4(sp[q]);
}
inline void gdn_store_y16(device float* dst, ulong off, const threadgroup float4* sp) {
    device float4* yp = (device float4*)(dst + off);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) yp[q] = sp[q];
}

inline void gdn_load_k16_scaled(threadgroup float4* dp, const device half* src, ulong off, float sc) {
    const device half4* k4 = (const device half4*)(src + off);
    const float4 sc4 = float4(sc);
    dp[0] = float4(k4[0]) * sc4; dp[1] = float4(k4[1]) * sc4;
    dp[2] = float4(k4[2]) * sc4; dp[3] = float4(k4[3]) * sc4;
}
inline void gdn_load_k16_scaled(threadgroup float4* dp, const device float* src, ulong off, float sc) {
    const device float4* k4 = (const device float4*)(src + off);
    const float4 sc4 = float4(sc);
    dp[0] = k4[0] * sc4; dp[1] = k4[1] * sc4;
    dp[2] = k4[2] * sc4; dp[3] = k4[3] * sc4;
}

inline void gdn_wy_accum_gk_gqk(
    const device half* q_in, const device half* k_in,
    threadgroup float* sBuf, uint t_base, uint L, uint hk, uint HK,
    uint tid, uint sg, uint max_c8,
    thread simdgroup_float8x8 (&GK)[2][8], thread simdgroup_float8x8 (&GQK)[2][8])
{
    const uint ld_row = tid >> 1, ld_h16 = (tid & 1u) * 16u;
    threadgroup half* sK = (threadgroup half*)(sBuf);
    threadgroup half* sQ = sK + 64u * 36u;
    for (uint dk0 = 0u; dk0 < GDN_DK; dk0 += 32u) {
        threadgroup uint4* sk4 = (threadgroup uint4*)(sK + ld_row * 36u + ld_h16);
        threadgroup uint4* sq4 = (threadgroup uint4*)(sQ + ld_row * 36u + ld_h16);
        if (ld_row < L) {
            const ulong row_off = ((ulong)(t_base + ld_row) * HK + hk) * GDN_DK + dk0 + ld_h16;
            const device uint4* k4 = (const device uint4*)(k_in + row_off);
            const device uint4* q4 = (const device uint4*)(q_in + row_off);
            sk4[0] = k4[0]; sk4[1] = k4[1];
            sq4[0] = q4[0]; sq4[1] = q4[1];
        } else {
            sk4[0] = uint4(0u); sk4[1] = uint4(0u);
            sq4[0] = uint4(0u); sq4[1] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ka0, ka1, qa0, qa1;
            simdgroup_load(ka0, sK + (sg * 16u + 0u) * 36u + kk, 36u);
            simdgroup_load(ka1, sK + (sg * 16u + 8u) * 36u + kk, 36u);
            simdgroup_load(qa0, sQ + (sg * 16u + 0u) * 36u + kk, 36u);
            simdgroup_load(qa1, sQ + (sg * 16u + 8u) * 36u + kk, 36u);
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                if (c8 < max_c8) {
                    simdgroup_half8x8 kb;
                    simdgroup_load(kb, sK + (c8 * 8u) * 36u + kk, 36u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(GK[0][c8], ka0, kb, GK[0][c8]);
                    simdgroup_multiply_accumulate(GK[1][c8], ka1, kb, GK[1][c8]);
                    simdgroup_multiply_accumulate(GQK[0][c8], qa0, kb, GQK[0][c8]);
                    simdgroup_multiply_accumulate(GQK[1][c8], qa1, kb, GQK[1][c8]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void gdn_wy_accum_gk_gqk(
    const device float* q_in, const device float* k_in,
    threadgroup float* sBuf, uint t_base, uint L, uint hk, uint HK,
    uint tid, uint sg, uint max_c8,
    thread simdgroup_float8x8 (&GK)[2][8], thread simdgroup_float8x8 (&GQK)[2][8])
{
    const uint ld_row = tid >> 1, ld_h8 = (tid & 1u) * 8u;
    threadgroup float* sK = sBuf;
    threadgroup float* sQ = sK + 64u * 20u;
    for (uint dk0 = 0u; dk0 < GDN_DK; dk0 += 16u) {
        threadgroup uint4* sk4 = (threadgroup uint4*)(sK + ld_row * 20u + ld_h8);
        threadgroup uint4* sq4 = (threadgroup uint4*)(sQ + ld_row * 20u + ld_h8);
        if (ld_row < L) {
            const ulong row_off = ((ulong)(t_base + ld_row) * HK + hk) * GDN_DK + dk0 + ld_h8;
            const device uint4* k4 = (const device uint4*)(k_in + row_off);
            const device uint4* q4 = (const device uint4*)(q_in + row_off);
            sk4[0] = k4[0]; sk4[1] = k4[1];
            sq4[0] = q4[0]; sq4[1] = q4[1];
        } else {
            sk4[0] = uint4(0u); sk4[1] = uint4(0u);
            sq4[0] = uint4(0u); sq4[1] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 ka0, ka1, qa0, qa1;
            simdgroup_load(ka0, sK + (sg * 16u + 0u) * 20u + kk, 20u);
            simdgroup_load(ka1, sK + (sg * 16u + 8u) * 20u + kk, 20u);
            simdgroup_load(qa0, sQ + (sg * 16u + 0u) * 20u + kk, 20u);
            simdgroup_load(qa1, sQ + (sg * 16u + 8u) * 20u + kk, 20u);
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                if (c8 < max_c8) {
                    simdgroup_float8x8 kb;
                    simdgroup_load(kb, sK + (c8 * 8u) * 20u + kk, 20u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(GK[0][c8], ka0, kb, GK[0][c8]);
                    simdgroup_multiply_accumulate(GK[1][c8], ka1, kb, GK[1][c8]);
                    simdgroup_multiply_accumulate(GQK[0][c8], qa0, kb, GQK[0][c8]);
                    simdgroup_multiply_accumulate(GQK[1][c8], qa1, kb, GQK[1][c8]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void gdn_wy_commit_state(
    device ushort* state_out, const device half* k_in, const device float* decay_in,
    constant TfcGdnWyRt& p, uint HK, uint HV, uint hk, uint hv, uint dv_r, uint fn, uint lane,
    ulong st_row, thread const simdgroup_float8x8 (&S_reg)[GDN_NJ])
{
    uint sr_seed = p.sr_salt ^ (p.M * 0x9E3779B9u) ^ (hv * 0x85EBCA6Bu);
    if (p.M > 0u) {
        const ulong last_c = (ulong)(p.num_chunks - 1u) * HV + hv;
        sr_seed ^= as_type<uint>(decay_in[last_c * 132ul + 128u]) * 0xC2B2AE35u;
        sr_seed ^= uint(as_type<ushort>(k_in[((ulong)(p.M - 1u) * HK + hk) * GDN_DK + lane])) * 0x27D4EB2Du;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < GDN_NJ; ++j) {
        const uint dk0 = j * 8u + fn;
        const uint cell_seed = sr_seed ^ (((hv * 131u + dv_r) * 257u + dk0) << 2u);
        const ushort4 b4 = gdn_bf16x4_sr(
            float4(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1], 0.0f, 0.0f), cell_seed);
        *(device ushort2*)(state_out + st_row + dk0) = ushort2(b4.x, b4.y);
    }
}

inline void gdn_wy_commit_state(
    device float* state_out, const device float*, const device float*,
    constant TfcGdnWyRt&, uint, uint, uint, uint, uint, uint fn, uint,
    ulong st_row, thread const simdgroup_float8x8 (&S_reg)[GDN_NJ])
{
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < GDN_NJ; ++j) {
        *(device float2*)(state_out + st_row + j * 8u + fn) =
            float2(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1]);
    }
}

// ============================================================================
// 1. Prefill prework: conv1d + SiLU, Q/K RMSNorm + scaling, gates g and beta
// ============================================================================
template <typename OutT, bool F16_OUT>
kernel void tfc_gdn_prework_prefill_impl(
    const device float* qkv_in        [[buffer(0)]],
    const device ushort* conv_w       [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]],
    device OutT* v_out                [[buffer(4)]],
    device OutT* q_out                [[buffer(5)]],
    device OutT* k_out                [[buffer(6)]],
    const device float* a_in          [[buffer(7)]],
    const device float* b_in          [[buffer(8)]],
    const device ushort* A_log        [[buffer(9)]],
    const device ushort* dt_bias      [[buffer(10)]],
    device float* g_out               [[buffer(11)]],
    device float* beta_out            [[buffer(12)]],
    constant TfcGdnPrepRt& p          [[buffer(13)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]])
{
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv;
    const uint KEY = HK * GDN_DK;
    const uint C = 2u * KEY + HV * DV;
    constexpr uint BT = 8u;
    const uint t0 = tgid.y * BT;
    if (t0 >= p.M) return;
    const uint t_end = min(t0 + BT, p.M);

    if (tgid.x < 2u * HK) {
        const bool is_k = (tgid.x >= HK);
        const uint hk = is_k ? (tgid.x - HK) : tgid.x;
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale = is_k ? inv_scale : (inv_scale * inv_scale);
        device OutT* out = is_k ? k_out : q_out;
        threadgroup float smem[4];
        const uint c = (is_k ? KEY : 0u) + hk * GDN_DK + tid;
        const float w0 = tfc_bf16f(conv_w[c * 4u + 0u]), w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
        const float w2 = tfc_bf16f(conv_w[c * 4u + 2u]), w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
        float s0, s1, s2;
        if (t0 == 0u) { s0 = conv_state_in[c]; s1 = conv_state_in[C + c]; s2 = conv_state_in[2u * C + c]; }
        else { s0 = qkv_in[(ulong)(t0 - 3u) * C + c]; s1 = qkv_in[(ulong)(t0 - 2u) * C + c]; s2 = qkv_in[(ulong)(t0 - 1u) * C + c]; }

        for (uint t = t0; t < t_end; ++t) {
            const float x = qkv_in[(ulong)t * C + c];
            const float sv = tfc_silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;
            const float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            const float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            gdn_store_scalar(out, ((ulong)t * HK + hk) * GDN_DK + tid, sv * mul);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint hv = tgid.x - 2u * HK;
    if (hv >= HV) return;
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) { neg_ea = -exp(tfc_bf16f(A_log[hv])); dtb = tfc_bf16f(dt_bias[hv]); }
    for (uint d = tid; d < DV; d += 128u) {
        const uint c = 2u * KEY + hv * DV + d;
        const float w0 = tfc_bf16f(conv_w[c * 4u + 0u]), w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
        const float w2 = tfc_bf16f(conv_w[c * 4u + 2u]), w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
        float s0, s1, s2;
        if (t0 == 0u) { s0 = conv_state_in[c]; s1 = conv_state_in[C + c]; s2 = conv_state_in[2u * C + c]; }
        else { s0 = qkv_in[(ulong)(t0 - 3u) * C + c]; s1 = qkv_in[(ulong)(t0 - 2u) * C + c]; s2 = qkv_in[(ulong)(t0 - 1u) * C + c]; }

        for (uint t = t0; t < t_end; ++t) {
            const float x = qkv_in[(ulong)t * C + c];
            const float sv = tfc_silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            const ulong vidx = F16_OUT ? (((ulong)t * HV + hv) * DV + d) : ((ulong)t * C + c);
            gdn_store_scalar(v_out, vidx, sv);
            s0 = s1; s1 = s2; s2 = x;
            if (d == 0u) {
                const ulong gi = (ulong)t * HV + hv;
                g_out[gi] = exp(neg_ea * tfc_softplus(a_in[gi] + dtb));
                beta_out[gi] = tfc_sigmoid(b_in[gi]);
            }
        }
    }
}

template [[host_name("tfc_gdn_prework_prefill_f16")]]
kernel void tfc_gdn_prework_prefill_impl<half, true>(
    const device float*, const device ushort*, const device float*, device half*, device half*, device half*,
    const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*,
    constant TfcGdnPrepRt&, uint2, uint, uint, uint);

template [[host_name("tfc_gdn_prework_prefill_f32")]]
kernel void tfc_gdn_prework_prefill_impl<float, false>(
    const device float*, const device ushort*, const device float*, device float*, device float*, device float*,
    const device float*, const device float*, const device ushort*, const device ushort*, device float*, device float*,
    constant TfcGdnPrepRt&, uint2, uint, uint, uint);

// ============================================================================
// 2. Conv state update after M rows
// ============================================================================
kernel void tfc_gdn_conv_update(
    const device float* qkv_in   [[buffer(0)]],
    device float* conv_state_out [[buffer(1)]],
    constant TfcGdnConvRt& p     [[buffer(2)]],
    uint c                       [[thread_position_in_grid]])
{
    const uint C = 2u * kGdnHk * GDN_DK + kGdnHv * kGdnDv;
    if (c >= C || p.M == 0u) return;
    if (p.M >= 3u) {
        conv_state_out[c] = qkv_in[(ulong)(p.M - 3u) * C + c];
        conv_state_out[C + c] = qkv_in[(ulong)(p.M - 2u) * C + c];
        conv_state_out[2u * C + c] = qkv_in[(ulong)(p.M - 1u) * C + c];
    } else if (p.M == 2u) {
        const float prev2 = conv_state_out[2u * C + c];
        conv_state_out[c] = prev2;
        conv_state_out[C + c] = qkv_in[c];
        conv_state_out[2u * C + c] = qkv_in[C + c];
    } else {
        const float prev1 = conv_state_out[C + c], prev2 = conv_state_out[2u * C + c];
        conv_state_out[c] = prev1;
        conv_state_out[C + c] = prev2;
        conv_state_out[2u * C + c] = qkv_in[c];
    }
}

// ============================================================================
// 3. Token-by-token recurrence (FP16/FP32 IO, BF16-SR or FP32 state)
// ============================================================================
template <typename IoT, typename StT, bool F16_IO, bool STATE_BF16>
kernel void tfc_gdn_recurrence_impl(
    const device IoT* q_in       [[buffer(0)]],
    const device IoT* k_in       [[buffer(1)]],
    const device IoT* v_in       [[buffer(2)]],
    const device float* g_in     [[buffer(3)]],
    const device float* beta_in  [[buffer(4)]],
    const device StT* state_in   [[buffer(5)]],
    device IoT* y_out            [[buffer(6)]],
    constant TfcGdnRecRt& p      [[buffer(7)]],
    device StT* state_out        [[buffer(8)]],
    uint3 gid                    [[thread_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv;
    const uint GQ = HV / HK;
    const uint C = 2u * HK * GDN_DK + HV * DV;
    const uint dv0 = gid.y * 4u, hv = gid.z;
    if (dv0 >= DV || hv >= HV) return;
    const uint hk = hv / GQ, base_k = lane * 4u;
    const bool skip_y = !F16_IO && ((p.C & 0x80000000u) != 0u);
    const uint v_offset = 2u * HK * GDN_DK + hv * DV + dv0;
    const ulong st_base = ((ulong)hv * DV + dv0) * GDN_DK + base_k;

    float4 s0 = gdn_load_st4(state_in, st_base);
    float4 s1 = gdn_load_st4(state_in, st_base + GDN_DK);
    float4 s2 = gdn_load_st4(state_in, st_base + 2u * GDN_DK);
    float4 s3 = gdn_load_st4(state_in, st_base + 3u * GDN_DK);
    uint sr_seed = 0u;

    for (uint t = 0u; t < p.M; ++t) {
        const float g = g_in[(ulong)t * HV + hv], beta = beta_in[(ulong)t * HV + hv];
        const float4 kv = gdn_load4(k_in, ((ulong)t * HK + hk) * GDN_DK + base_k);
        const ulong vidx = F16_IO ? (((ulong)t * HV + hv) * DV + dv0) : ((ulong)t * C + v_offset);
        const float4 vv = gdn_load4(v_in, vidx);
        if (STATE_BF16 && (t + 1u == p.M)) sr_seed = gdn_sr_seed(g, beta, kv, vv);
        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv));
        const float d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
        const float del0 = (vv.x - d0) * beta, del1 = (vv.y - d1) * beta;
        const float del2 = (vv.z - d2) * beta, del3 = (vv.w - d3) * beta;
        s0 = fma(kv, float4(del0), s0); s1 = fma(kv, float4(del1), s1);
        s2 = fma(kv, float4(del2), s2); s3 = fma(kv, float4(del3), s3);
        if (!skip_y) {
            const float4 qv = gdn_load4(q_in, ((ulong)t * HK + hk) * GDN_DK + base_k);
            const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv));
            const float o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
            if (lane == 0u) gdn_store4(y_out, ((ulong)t * HV + hv) * DV + dv0, float4(o0, o1, o2, o3));
        }
    }

    const uint row_seed = STATE_BF16 ? (sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u)) : 0u;
    gdn_store_st4(state_out, st_base,               s0, row_seed ^ 0u);
    gdn_store_st4(state_out, st_base + GDN_DK,      s1, row_seed ^ 1u);
    gdn_store_st4(state_out, st_base + 2u * GDN_DK, s2, row_seed ^ 2u);
    gdn_store_st4(state_out, st_base + 3u * GDN_DK, s3, row_seed ^ 3u);
}

template [[host_name("tfc_gdn_recurrence_f16_bf16")]]
kernel void tfc_gdn_recurrence_impl<half, ushort, true, true>(
    const device half*, const device half*, const device half*, const device float*, const device float*,
    const device ushort*, device half*, constant TfcGdnRecRt&, device ushort*, uint3, uint);

template [[host_name("tfc_gdn_recurrence_f32_bf16")]]
kernel void tfc_gdn_recurrence_impl<float, ushort, false, true>(
    const device float*, const device float*, const device float*, const device float*, const device float*,
    const device ushort*, device float*, constant TfcGdnRecRt&, device ushort*, uint3, uint);

template [[host_name("tfc_gdn_recurrence_f32_f32")]]
kernel void tfc_gdn_recurrence_impl<float, float, false, false>(
    const device float*, const device float*, const device float*, const device float*, const device float*,
    const device float*, device float*, constant TfcGdnRecRt&, device float*, uint3, uint);

// ============================================================================
// 4. Gated RMSNorm: out = RMSNorm(y) * weight * act(z) as FP16
// ============================================================================
template <typename InT>
kernel void tfc_gdn_gated_norm_impl(
    const device InT* y_in       [[buffer(0)]],
    const device float* z_in     [[buffer(1)]],
    const device ushort* weight  [[buffer(2)]],
    device half* out             [[buffer(3)]],
    constant TfcGdnNormRt& p     [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const uint HV = kGdnHv, DV = kGdnDv;
    const uint nv = DV >> 5u;
    const bool use_sigmoid = is_function_constant_defined(kGdnGateSigmoid) ? kGdnGateSigmoid : false;
    const ulong off = ((ulong)tgid.y * HV + tgid.x) * DV;

    float yv[4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        if (i < nv) {
            const float val = float(y_in[off + i * 32u + lane]);
            yv[i] = val;
            sq = fma(val, val, sq);
        }
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        if (i < nv) {
            const uint idx = i * 32u + lane;
            const float zv = z_in[off + idx];
            const float gv = use_sigmoid ? tfc_sigmoid(zv) : tfc_silu(zv);
            out[off + idx] = tfc_clamp_h(yv[i] * inv_rms * tfc_bf16f(weight[idx]) * gv);
        }
    }
}

template [[host_name("tfc_gdn_gated_norm_f16")]]
kernel void tfc_gdn_gated_norm_impl<half>(
    const device half*, const device float*, const device ushort*, device half*, constant TfcGdnNormRt&, uint2, uint);

template [[host_name("tfc_gdn_gated_norm_f32")]]
kernel void tfc_gdn_gated_norm_impl<float>(
    const device float*, const device float*, const device ushort*, device half*, constant TfcGdnNormRt&, uint2, uint);

// ============================================================================
// 5. Chunkwise extended-WY factor (64-token chunks, FP16 or FP32 IO)
// ============================================================================
template <typename IoT, bool F32_IO>
kernel void tfc_gdn_wy_factor_impl(
    const device IoT* q_in      [[buffer(0)]],
    const device IoT* k_in      [[buffer(1)]],
    const device IoT* v_in      [[buffer(2)]],
    const device float* g_in    [[buffer(3)]],
    const device float* beta_in [[buffer(4)]],
    device float* W_out         [[buffer(5)]],
    device float* U_out         [[buffer(6)]],
    device float* M_out         [[buffer(7)]],
    device float* decay_out     [[buffer(8)]],
    constant TfcGdnWyRt& p      [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv;
    const uint GQ = HV / HK;
    const uint C = 2u * HK * GDN_DK + HV * DV;
    constexpr uint BT = 64u;
    const uint hv = tgid.x, c_idx = tgid.y;
    if (hv >= HV || c_idx >= p.num_chunks) return;
    const uint t_base = c_idx * BT;
    if (t_base >= p.M) return;
    const uint L = min(BT, p.M - t_base), hk = hv / GQ;
    const ulong chunk_hv = (ulong)c_idx * HV + hv;

    threadgroup float sBuf[3584];
    threadgroup float sGamma[64];
    threadgroup float sBeta[64];
    threadgroup float sDecayInit[64];
    threadgroup uint  sEpoch[64];

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (sg == 0u) {
        const uint i0 = lane * 2u, i1 = i0 + 1u;
        const float g0 = (i0 < L) ? g_in[(ulong)(t_base + i0) * HV + hv] : 1.0f;
        const float g1 = (i1 < L) ? g_in[(ulong)(t_base + i1) * HV + hv] : 1.0f;
        sBeta[i0] = (i0 < L) ? beta_in[(ulong)(t_base + i0) * HV + hv] : 0.0f;
        sBeta[i1] = (i1 < L) ? beta_in[(ulong)(t_base + i1) * HV + hv] : 0.0f;
        const uint e0 = (g0 > 1e-30f) ? 0u : 1u, e1 = (g1 > 1e-30f) ? 0u : 1u;
        const float l0 = (g0 > 1e-30f) ? log(g0) : 0.0f, l1 = (g1 > 1e-30f) ? log(g1) : 0.0f;
        uint scan_e = e0 + e1;
        float scan_l = (e1 != 0u) ? l1 : (l0 + l1);
        #pragma clang loop unroll(full)
        for (uint off = 1u; off < 32u; off <<= 1u) {
            const uint pe = simd_shuffle_up(scan_e, off);
            const float pl = simd_shuffle_up(scan_l, off);
            if (lane >= off) { scan_l = (scan_e != 0u) ? scan_l : (pl + scan_l); scan_e = pe + scan_e; }
        }
        uint prev_e = simd_shuffle_up(scan_e, 1u);
        float prev_l = simd_shuffle_up(scan_l, 1u);
        if (lane == 0u) { prev_e = 0u; prev_l = 0.0f; }
        const uint fe0 = prev_e + e0, fe1 = scan_e;
        const float fl0 = (e0 != 0u) ? l0 : (prev_l + l0), fl1 = scan_l;
        sEpoch[i0] = fe0; sGamma[i0] = fl0;
        sEpoch[i1] = fe1; sGamma[i1] = fl1;
        const float di0 = (i0 < L && fe0 == 0u) ? exp(fl0) : 0.0f;
        const float di1 = (i1 < L && fe1 == 0u) ? exp(fl1) : 0.0f;
        sDecayInit[i0] = di0; sDecayInit[i1] = di1;
        device float* dout = decay_out + chunk_hv * 132ul;
        dout[i0] = di0; dout[i1] = di1;
    }

    const uint max_c8 = (sg + 1u) * 2u, blk_row_base = (sg * (sg + 1u)) >> 1;
    threadgroup float* sBlk = sBuf;
    threadgroup float* sTmp = sBuf + 10u * 256u;
    threadgroup float* sStrip = sTmp;

    {
        simdgroup_float8x8 GK[2][8], GQK[2][8];
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                GK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                GQK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        gdn_wy_accum_gk_gqk(q_in, k_in, sBuf, t_base, L, hk, HK, tid, sg, max_c8, GK, GQK);

        if (tid < 64u) {
            device float* dout = decay_out + chunk_hv * 132ul;
            const uint last_i = L - 1u;
            const uint ep_end = sEpoch[last_i];
            const float gm_end = sGamma[last_i];
            dout[64u + tid] = (tid < L && sEpoch[tid] == ep_end) ? exp(gm_end - sGamma[tid]) : 0.0f;
            if (tid == 0u) dout[128u] = (ep_end == 0u) ? exp(gm_end) : 0.0f;
        }

        device float* m_base = M_out + chunk_hv * 4096ul;
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            const uint i = sg * 16u + r8 * 8u + fm;
            const float gi = sGamma[i];
            const uint ei = sEpoch[i];
            const float bi = sBeta[i];
            const bool i_ok = (i < L);
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                const uint j0 = c8 * 8u + fn, j1 = j0 + 1u;
                if (c8 < max_c8) {
                    const float gk0 = GK[r8][c8].thread_elements()[0], gk1 = GK[r8][c8].thread_elements()[1];
                    const float gqk0 = GQK[r8][c8].thread_elements()[0], gqk1 = GQK[r8][c8].thread_elements()[1];
                    const float gam0 = (i_ok && j0 <= i && ei == sEpoch[j0]) ? exp(gi - sGamma[j0]) : 0.0f;
                    const float gam1 = (i_ok && j1 <= i && ei == sEpoch[j1]) ? exp(gi - sGamma[j1]) : 0.0f;
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(gam0 * gqk0, gam1 * gqk1);
                    threadgroup float* dst_b = sBlk + (blk_row_base + (c8 >> 1)) * 256u + (r8 * 8u + fm) * 16u + (c8 & 1u) * 8u + fn;
                    dst_b[0] = (j0 < i) ? (bi * gam0 * gk0) : ((j0 == i) ? 1.0f : 0.0f);
                    dst_b[1] = (j1 < i) ? (bi * gam1 * gk1) : ((j1 == i) ? 1.0f : 0.0f);
                } else {
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(0.0f, 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    mometal_wy_invert_ut64_f32(sBlk, sTmp, sg, lane);

    const uint st_row = tid >> 1, st_c0 = (tid & 1u) * 8u;

    // W = T diag(beta * decay_init) K
    device float* W_base = W_out + chunk_hv * (64ul * GDN_DK);
    for (uint d0 = 0u; d0 < GDN_DK; d0 += 16u) {
        const float sc = (st_row < L) ? (sBeta[st_row] * sDecayInit[st_row]) : 0.0f;
        const ulong xoff = ((ulong)(t_base + st_row) * HK + hk) * GDN_DK + d0 + st_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d)
            sStrip[st_row * 16u + st_c0 + d] = (st_row < L) ? (sc * float(k_in[xoff + d])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = a00, a10 = a00, a11 = a00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, x0, x1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(x0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(x1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(a00, t0, x0, a00);
                simdgroup_multiply_accumulate(a01, t0, x1, a01);
                simdgroup_multiply_accumulate(a10, t1, x0, a10);
                simdgroup_multiply_accumulate(a11, t1, x1, a11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = r0 + 8u, c0 = d0 + fn, c1 = c0 + 8u;
        *(device float2*)(W_base + (ulong)r0 * GDN_DK + c0) = float2(a00.thread_elements()[0], a00.thread_elements()[1]);
        *(device float2*)(W_base + (ulong)r1 * GDN_DK + c0) = float2(a10.thread_elements()[0], a10.thread_elements()[1]);
        *(device float2*)(W_base + (ulong)r0 * GDN_DK + c1) = float2(a01.thread_elements()[0], a01.thread_elements()[1]);
        *(device float2*)(W_base + (ulong)r1 * GDN_DK + c1) = float2(a11.thread_elements()[0], a11.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Utilde = T diag(beta) V
    device float* U_base = U_out + chunk_hv * (64ul * DV);
    for (uint d0 = 0u; d0 < DV; d0 += 16u) {
        const float sc = (st_row < L) ? sBeta[st_row] : 0.0f;
        const ulong xoff = F32_IO
            ? ((ulong)(t_base + st_row) * C + hv * DV + d0 + st_c0)
            : (((ulong)(t_base + st_row) * HV + hv) * DV + d0 + st_c0);
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d)
            sStrip[st_row * 16u + st_c0 + d] = (st_row < L) ? (sc * float(v_in[xoff + d])) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = a00, a10 = a00, a11 = a00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, x0, x1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(x0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(x1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(a00, t0, x0, a00);
                simdgroup_multiply_accumulate(a01, t0, x1, a01);
                simdgroup_multiply_accumulate(a10, t1, x0, a10);
                simdgroup_multiply_accumulate(a11, t1, x1, a11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = r0 + 8u, c0 = d0 + fn, c1 = c0 + 8u;
        *(device float2*)(U_base + (ulong)r0 * DV + c0) = float2(a00.thread_elements()[0], a00.thread_elements()[1]);
        *(device float2*)(U_base + (ulong)r1 * DV + c0) = float2(a10.thread_elements()[0], a10.thread_elements()[1]);
        *(device float2*)(U_base + (ulong)r0 * DV + c1) = float2(a01.thread_elements()[0], a01.thread_elements()[1]);
        *(device float2*)(U_base + (ulong)r1 * DV + c1) = float2(a11.thread_elements()[0], a11.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("tfc_gdn_wy_factor_f16")]]
kernel void tfc_gdn_wy_factor_impl<half, false>(
    const device half*, const device half*, const device half*, const device float*, const device float*,
    device float*, device float*, device float*, device float*, constant TfcGdnWyRt&, uint2, uint, uint, uint);

template [[host_name("tfc_gdn_wy_factor_f32")]]
kernel void tfc_gdn_wy_factor_impl<float, true>(
    const device float*, const device float*, const device float*, const device float*, const device float*,
    device float*, device float*, device float*, device float*, constant TfcGdnWyRt&, uint2, uint, uint, uint);

// ============================================================================
// 6. Chunkwise extended-WY recurrence (FP16/BF16-SR or FP32/FP32)
// ============================================================================
template <typename IoT, typename StT>
kernel void tfc_gdn_wy_recurrence_impl(
    const device IoT* q_in      [[buffer(0)]],
    const device IoT* k_in      [[buffer(1)]],
    const device float* W_in    [[buffer(2)]],
    const device float* U_in    [[buffer(3)]],
    const device float* M_in    [[buffer(4)]],
    const device float* decay_in [[buffer(5)]],
    const device StT* state_in  [[buffer(6)]],
    device IoT* y_out           [[buffer(7)]],
    device StT* state_out       [[buffer(8)]],
    constant TfcGdnWyRt& p      [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv;
    const uint GQ = HV / HK;
    constexpr uint BT = 64u;
    const uint dv_tg = tgid.x * 32u, hv = tgid.y;
    if (dv_tg >= DV || hv >= HV) return;
    const uint hk = hv / GQ;

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r = dv_tg + sg * 8u + fm;

    threadgroup float sBuf[2304];
    threadgroup float sDec[132];
    simdgroup_float8x8 S_reg[GDN_NJ];

    const ulong st_row = ((ulong)hv * DV + dv_r) * GDN_DK;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < GDN_NJ; ++j) {
        const float2 sv = gdn_load_st2(state_in, st_row + j * 8u + fn);
        S_reg[j].thread_elements()[0] = sv.x;
        S_reg[j].thread_elements()[1] = sv.y;
    }

    const uint ld_row = tid >> 1, ld_c16 = (tid & 1u) * 16u;
    threadgroup float* tr_dst = sBuf + ld_c16 * 68u + ld_row;

    for (uint c_idx = 0u; c_idx < p.num_chunks; ++c_idx) {
        const uint t_base = c_idx * BT;
        if (t_base >= p.M) break;
        const uint L = min(BT, p.M - t_base);
        const ulong chunk_hv = (ulong)c_idx * HV + hv;
        sDec[tid] = decay_in[chunk_hv * 132ul + tid];
        if (tid == 0u) sDec[128u] = decay_in[chunk_hv * 132ul + 128u];

        // 1. SW = S W^T (retain runtime `sl * 32u < p.Dk` guard so Apple GPU compiler schedules slices cleanly)
        simdgroup_float8x8 U_reg[8];
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) U_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const device float* w_base = W_in + chunk_hv * (64ul * GDN_DK);
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < GDN_NSL; ++sl) if (sl * 32u < p.Dk) {
            const device float4* w4 = (const device float4*)(w_base + (ulong)ld_row * GDN_DK + sl * 32u + ld_c16);
            gdn_tr16(tr_dst, w4[0], w4[1], w4[2], w4[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kb = 0u; kb < 4u; ++kb) {
                #pragma clang loop unroll(full)
                for (uint tb = 0u; tb < 8u; ++tb) {
                    simdgroup_float8x8 w_t;
                    simdgroup_load(w_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(U_reg[tb], S_reg[sl * 4u + kb], w_t, U_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. U^T = Utilde^T - SW
        {
            const device float4* u4 = (const device float4*)(U_in + chunk_hv * (64ul * DV) + (ulong)ld_row * DV + dv_tg + ld_c16);
            gdn_tr16(tr_dst, u4[0], u4[1], u4[2], u4[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            simdgroup_float8x8 ut_f;
            simdgroup_load(ut_f, sBuf + (sg * 8u) * 68u + tb * 8u, 68u);
            U_reg[tb].thread_elements()[0] = ut_f.thread_elements()[0] - U_reg[tb].thread_elements()[0];
            U_reg[tb].thread_elements()[1] = ut_f.thread_elements()[1] - U_reg[tb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3 and 4. Y^T = (S Q^T) diag(decay_init) + U^T M^T
        {
            simdgroup_float8x8 Y_reg[8];
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) Y_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint sl = 0u; sl < GDN_NSL; ++sl) {
                if (ld_row < L) {
                    gdn_tr16_load(tr_dst, q_in, ((ulong)(t_base + ld_row) * HK + hk) * GDN_DK + sl * 32u + ld_c16);
                } else {
                    gdn_tr16(tr_dst, float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint kb = 0u; kb < 4u; ++kb) {
                    #pragma clang loop unroll(full)
                    for (uint tb = 0u; tb < 8u; ++tb) {
                        simdgroup_float8x8 q_t;
                        simdgroup_load(q_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                        simdgroup_multiply_accumulate(Y_reg[tb], S_reg[sl * 4u + kb], q_t, Y_reg[tb]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                Y_reg[tb].thread_elements()[0] *= sDec[tb * 8u + fn];
                Y_reg[tb].thread_elements()[1] *= sDec[tb * 8u + fn + 1u];
            }
            const device float* m_base = M_in + chunk_hv * 4096ul;
            {
                const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + ld_c16);
                gdn_tr16(tr_dst, m4[0], m4[1], m4[2], m4[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 4u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint tb = jb; tb < 8u; ++tb) {
                    simdgroup_float8x8 m_t;
                    simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], U_reg[jb], m_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ld_row >= 32u) {
                const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + 32u + ld_c16);
                gdn_tr16(tr_dst, m4[0], m4[1], m4[2], m4[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 4u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint tb = 4u + jb; tb < 8u; ++tb) {
                    simdgroup_float8x8 m_t;
                    simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], U_reg[4u + jb], m_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                sBuf[(tb * 8u + fn) * 36u + sg * 8u + fm] = Y_reg[tb].thread_elements()[0];
                sBuf[(tb * 8u + fn + 1u) * 36u + sg * 8u + fm] = Y_reg[tb].thread_elements()[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ld_row < L) {
                const threadgroup float4* sp = (const threadgroup float4*)(sBuf + ld_row * 36u + ld_c16);
                gdn_store_y16(y_out, ((ulong)(t_base + ld_row) * HV + hv) * DV + dv_tg + ld_c16, sp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. S = decay_chunk S + U^T (decay_to_end K)
        const float decay_chunk = sDec[128u];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < GDN_NJ; ++j) {
            if (decay_chunk == 0.0f) {
                S_reg[j].thread_elements()[0] = 0.0f;
                S_reg[j].thread_elements()[1] = 0.0f;
            } else {
                S_reg[j].thread_elements()[0] *= decay_chunk;
                S_reg[j].thread_elements()[1] *= decay_chunk;
            }
        }
        const float dec_end_row = (ld_row < L) ? sDec[64u + ld_row] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < GDN_NSL; ++sl) {
            threadgroup float4* dp = (threadgroup float4*)(sBuf + ld_row * 36u + ld_c16);
            if (ld_row < L && dec_end_row != 0.0f) {
                gdn_load_k16_scaled(dp, k_in, ((ulong)(t_base + ld_row) * HK + hk) * GDN_DK + sl * 32u + ld_c16, dec_end_row);
            } else {
                dp[0] = float4(0.0f); dp[1] = float4(0.0f); dp[2] = float4(0.0f); dp[3] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 8u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint kb = 0u; kb < 4u; ++kb) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, sBuf + (jb * 8u) * 36u + kb * 8u, 36u);
                    simdgroup_multiply_accumulate(S_reg[sl * 4u + kb], U_reg[jb], k_m, S_reg[sl * 4u + kb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gdn_wy_commit_state(state_out, k_in, decay_in, p, HK, HV, hk, hv, dv_r, fn, lane, st_row, S_reg);
}

template [[host_name("tfc_gdn_wy_recurrence_f16_bf16")]]
kernel void tfc_gdn_wy_recurrence_impl<half, ushort>(
    const device half*, const device half*, const device float*, const device float*, const device float*,
    const device float*, const device ushort*, device half*, device ushort*, constant TfcGdnWyRt&, uint2, uint, uint, uint);

template [[host_name("tfc_gdn_wy_recurrence_f32_f32")]]
kernel void tfc_gdn_wy_recurrence_impl<float, float>(
    const device float*, const device float*, const device float*, const device float*, const device float*,
    const device float*, const device float*, device float*, device float*, constant TfcGdnWyRt&, uint2, uint, uint, uint);

// ============================================================================
// 7. Tree-WY winning-path state commit (BF16 with SR or exact FP32 via FC_GDN_STATE_BF16)
// ============================================================================
kernel void tfc_gdn_tree_wy_commit(
    const device float* k_in     [[buffer(0)]],
    const device float* u_in     [[buffer(1)]],
    const device float2* gamma_in [[buffer(2)]],
    const device uchar* state_in_raw  [[buffer(3)]],
    device uchar* state_out_raw       [[buffer(4)]],
    constant TfcGdnCommitRt& p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]])
{
    const bool ST_BF16 = is_function_constant_defined(kGdnStateBf16) ? kGdnStateBf16 : true;
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv;
    const uint GQ = HV / HK;
    const uint dv_tg = tgid.x * 32u, hv = tgid.y;
    if (dv_tg >= DV || hv >= HV) return;
    const uint hk = hv / GQ;

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r = dv_tg + sg * 8u + fm;
    const ulong st_row = ((ulong)hv * DV + dv_r) * GDN_DK;
    const uint L = min(p.len, 192u);

    if (L == 0u) {
        if (state_out_raw != state_in_raw) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < GDN_NJ; ++j) {
                const uint dk0 = j * 8u + fn;
                if (ST_BF16) {
                    *(device ushort2*)(((device ushort*)state_out_raw) + st_row + dk0) =
                        *(const device ushort2*)(((const device ushort*)state_in_raw) + st_row + dk0);
                } else {
                    *(device float2*)(((device float*)state_out_raw) + st_row + dk0) =
                        *(const device float2*)(((const device float*)state_in_raw) + st_row + dk0);
                }
            }
        }
        return;
    }

    threadgroup float sK[8][GDN_DK];
    threadgroup float sU[32][8];
    const uint w_node = uint(p.path[L - 1u]);
    const float2 gw = gamma_in[(ulong)(p.u_slot_base + w_node) * HV + hv];
    const float gamma_w = gw.x;
    const uint epoch_w = as_type<uint>(gw.y);
    const float decay_base = (epoch_w == 0u) ? exp(gamma_w) : 0.0f;

    simdgroup_float8x8 S_reg[GDN_NJ];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < GDN_NJ; ++j) {
        float e0 = 0.0f, e1 = 0.0f;
        if (decay_base != 0.0f) {
            if (ST_BF16) {
                const ushort2 b2 = *(const device ushort2*)(((const device ushort*)state_in_raw) + st_row + j * 8u + fn);
                e0 = tfc_bf16f(b2.x) * decay_base;
                e1 = tfc_bf16f(b2.y) * decay_base;
            } else {
                const float2 f2 = *(const device float2*)(((const device float*)state_in_raw) + st_row + j * 8u + fn);
                e0 = f2.x * decay_base;
                e1 = f2.y * decay_base;
            }
        }
        S_reg[j].thread_elements()[0] = e0;
        S_reg[j].thread_elements()[1] = e1;
    }

    const uint dk = tid;
    for (uint r0 = 0u; r0 < L; r0 += 8u) {
        const uint nr = min(8u, L - r0);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nr) {
                const uint node = uint(p.path[r0 + r]);
                const float2 gr = gamma_in[(ulong)(p.u_slot_base + node) * HV + hv];
                const float dec_r = (as_type<uint>(gr.y) == epoch_w) ? exp(gamma_w - gr.x) : 0.0f;
                sK[r][dk] = dec_r * k_in[((ulong)(p.k_slot_base + node) * HK + hk) * GDN_DK + dk];
            } else {
                sK[r][dk] = 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint dv_l = idx >> 3, r = idx & 7u;
            if (r < nr) {
                const uint node = uint(p.path[r0 + r]);
                sU[dv_l][r] = u_in[((ulong)(p.u_slot_base + node) * HV + hv) * DV + dv_tg + dv_l];
            } else {
                sU[dv_l][r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 u_tile;
        simdgroup_load(u_tile, &sU[sg * 8u][0], 8u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < GDN_NJ; ++j) {
            simdgroup_float8x8 k_tile;
            simdgroup_load(k_tile, &sK[0][j * 8u], GDN_DK);
            simdgroup_multiply_accumulate(S_reg[j], u_tile, k_tile, S_reg[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ST_BF16) {
        uint sr_seed = p.sr_salt ^ (L * 0x9E3779B9u) ^ (w_node * 0x165667B1u) ^ (as_type<uint>(gamma_w) * 0xC2B2AE35u);
        sr_seed ^= as_type<uint>(k_in[((ulong)(p.k_slot_base + w_node) * HK + hk) * GDN_DK + lane]) * 0x27D4EB2Du;
        sr_seed ^= as_type<uint>(u_in[((ulong)(p.u_slot_base + w_node) * HV + hv) * DV + dv_r]) * 0x85EBCA6Bu;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < GDN_NJ; ++j) {
            const uint dk0 = j * 8u + fn;
            const uint cell_seed = sr_seed ^ (((hv * 131u + dv_r) * 257u + dk0) << 2u);
            const ushort4 b4 = gdn_bf16x4_sr(
                float4(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1], 0.0f, 0.0f), cell_seed);
            *(device ushort2*)(((device ushort*)state_out_raw) + st_row + dk0) = ushort2(b4.x, b4.y);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < GDN_NJ; ++j) {
            const uint dk0 = j * 8u + fn;
            *(device float2*)(((device float*)state_out_raw) + st_row + dk0) =
                float2(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1]);
        }
    }
}

inline void gdn_load_and_advance_conv_state(
    const device float* conv_state_in,
    device float* conv_state_out,
    const device float* prev_qkv_in,
    constant TfcGdnPrevConvParams& cp,
    uint C, uint c,
    thread float& cs0, thread float& cs1, thread float& cs2)
{
    const uint plen = min(cp.prev_len, 8u);
    if (plen >= 3u) {
        cs0 = prev_qkv_in[(ulong)cp.prev_path[plen - 3u] * C + c];
        cs1 = prev_qkv_in[(ulong)cp.prev_path[plen - 2u] * C + c];
        cs2 = prev_qkv_in[(ulong)cp.prev_path[plen - 1u] * C + c];
        conv_state_out[c]          = cs0;
        conv_state_out[C + c]      = cs1;
        conv_state_out[2u * C + c] = cs2;
    } else if (plen == 2u) {
        cs0 = conv_state_in[2u * C + c];
        cs1 = prev_qkv_in[(ulong)cp.prev_path[0u] * C + c];
        cs2 = prev_qkv_in[(ulong)cp.prev_path[1u] * C + c];
        conv_state_out[c]          = cs0;
        conv_state_out[C + c]      = cs1;
        conv_state_out[2u * C + c] = cs2;
    } else if (plen == 1u) {
        cs0 = conv_state_in[C + c];
        cs1 = conv_state_in[2u * C + c];
        cs2 = prev_qkv_in[(ulong)cp.prev_path[0u] * C + c];
        conv_state_out[c]          = cs0;
        conv_state_out[C + c]      = cs1;
        conv_state_out[2u * C + c] = cs2;
    } else {
        cs0 = conv_state_in[c];
        cs1 = conv_state_in[C + c];
        cs2 = conv_state_in[2u * C + c];
    }
}

// ============================================================================
// 8. Specialized Tree Prework (+ optional Fused ConvCommit) & Tree-WY Verify
// ============================================================================
kernel void tfc_gdn_prework_tree(
    const device float* qkv_in          [[buffer(0)]],
    const device ushort* conv_w         [[buffer(1)]],
    const device float* conv_state_in   [[buffer(2)]],
    device float* conv_state_out        [[buffer(3)]],
    device float* qkv_conv_out          [[buffer(4)]],
    device float* q_out                 [[buffer(5)]],
    device float* k_out                 [[buffer(6)]],
    const device float* a_in            [[buffer(7)]],
    const device float* b_in            [[buffer(8)]],
    const device ushort* A_log          [[buffer(9)]],
    const device ushort* dt_bias        [[buffer(10)]],
    device float* g_out                 [[buffer(11)]],
    device float* beta_out              [[buffer(12)]],
    constant TfcGdnPrepRt& p            [[buffer(13)]],
    constant TfcGdnTreeParams& tp       [[buffer(14)]],
    const device float* prev_qkv_in     [[buffer(15), function_constant(kGdnFusedCommit)]],
    constant TfcGdnPrevConvParams& cp   [[buffer(16), function_constant(kGdnFusedCommit)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]])
{
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv;
    const uint KEY = HK * GDN_DK;
    const uint C = 2u * KEY + HV * DV;
    const uint t_end = min(p.M, 16u);
    if (tgid.x < 2u * HK) {
        const bool is_k = (tgid.x >= HK);
        const uint hk = is_k ? (tgid.x - HK) : tgid.x;
        const uint c = (is_k ? KEY : 0u) + hk * GDN_DK + tid;
        const float w0 = tfc_bf16f(conv_w[c * 4u + 0u]), w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
        const float w2 = tfc_bf16f(conv_w[c * 4u + 2u]), w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
        float cs0, cs1, cs2;
        if (kGdnFusedCommit) {
            gdn_load_and_advance_conv_state(conv_state_in, conv_state_out, prev_qkv_in, cp, C, c, cs0, cs1, cs2);
        } else {
            (void)conv_state_out;
            cs0 = conv_state_in[c]; cs1 = conv_state_in[C + c]; cs2 = conv_state_in[2u * C + c];
        }
        const float inv_scale = rsqrt(float(GDN_DK));
        const float qk_scale = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];
        for (uint t = 0u; t < t_end; ++t) {
            const int p1 = tp.parent[t];
            const int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
            const int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
            const float x3 = (p3 >= 0) ? qkv_in[(uint)p3 * C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
            const float x2 = (p2 >= 0) ? qkv_in[(uint)p2 * C + c] : ((p2 == -2) ? cs1 : cs2);
            const float x1 = (p1 >= 0) ? qkv_in[(uint)p1 * C + c] : cs2;
            const float x0 = qkv_in[t * C + c];
            const float sv = tfc_silu(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
            const float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            const float mul = rsqrt(tot / float(GDN_DK) + p.eps) * qk_scale;
            out_base[(t * HK + hk) * GDN_DK + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint hv = tgid.x - 2u * HK;
    if (hv >= HV || tid >= DV) return;
    const uint c = 2u * KEY + hv * DV + tid;
    const float w0 = tfc_bf16f(conv_w[c * 4u + 0u]), w1 = tfc_bf16f(conv_w[c * 4u + 1u]);
    const float w2 = tfc_bf16f(conv_w[c * 4u + 2u]), w3 = tfc_bf16f(conv_w[c * 4u + 3u]);
    float cs0, cs1, cs2;
    if (kGdnFusedCommit) {
        gdn_load_and_advance_conv_state(conv_state_in, conv_state_out, prev_qkv_in, cp, C, c, cs0, cs1, cs2);
    } else {
        (void)conv_state_out;
        cs0 = conv_state_in[c]; cs1 = conv_state_in[C + c]; cs2 = conv_state_in[2u * C + c];
    }
    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) { neg_ea = -exp(tfc_bf16f(A_log[hv])); dtb = tfc_bf16f(dt_bias[hv]); }
    for (uint t = 0u; t < t_end; ++t) {
        const int p1 = tp.parent[t];
        const int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
        const int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
        const float x3 = (p3 >= 0) ? qkv_in[(uint)p3 * C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
        const float x2 = (p2 >= 0) ? qkv_in[(uint)p2 * C + c] : ((p2 == -2) ? cs1 : cs2);
        const float x1 = (p1 >= 0) ? qkv_in[(uint)p1 * C + c] : cs2;
        const float x0 = qkv_in[t * C + c];
        qkv_conv_out[t * C + c] = tfc_silu(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
        if (tid == 0u) {
            const uint gi = t * HV + hv;
            g_out[gi] = exp(neg_ea * tfc_softplus(a_in[gi] + dtb));
            beta_out[gi] = tfc_sigmoid(b_in[gi]);
        }
    }
}

kernel void tfc_gdn_tree_wy_verify_m8(
    const device float*  q_in      [[buffer(0)]],
    const device float*  k_in      [[buffer(1)]],
    const device float*  v_in      [[buffer(2)]],
    const device float*  g_in      [[buffer(3)]],
    const device float*  beta_in   [[buffer(4)]],
    const device ushort* state_in  [[buffer(5)]],
    device float*        y_out     [[buffer(6)]],
    device float*        u_out     [[buffer(7)]],
    device float2*       gamma_out [[buffer(8)]],
    constant TfcGdnTreeWyParams& p [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]])
{
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv, GQ = HV / HK;
    const uint n_m = min(p.M, 8u);
    const uint hv = tgid.y, hk = hv / GQ;
    if (n_m == 0u || hv >= HV) return;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r = tgid.x * 32u + sg * 8u + fm;
    const bool dv_ok = (dv_r < DV);
    threadgroup float sK[8][GDN_DK], sQ[8][GDN_DK], sW[8][GDN_DK], sT[8][8], sM[8][8];
    threadgroup float sGamma[8], sBeta[8], sDec[8];
    threadgroup uint sEpoch[8], sMask[8];
    const uint dk = tid;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 8u; ++t) {
        sK[t][dk] = (t < n_m) ? k_in[(((ulong)(p.slot_base + t)) * HK + hk) * GDN_DK + dk] : 0.0f;
        sQ[t][dk] = (t < n_m) ? q_in[(((ulong)(p.slot_base + t)) * HK + hk) * GDN_DK + dk] : 0.0f;
    }
    if (tid == 0u) {
        const bool build_mask = (p.mask[0] == 0u);
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_m) {
                const ulong gi = (ulong)(p.slot_base + i) * HV + hv;
                const float g = g_in[gi];
                sBeta[i] = beta_in[gi];
                const int par = p.parent[i];
                const uint par_ep = (par >= 0 && uint(par) < i) ? sEpoch[uint(par)] : 0u;
                const float par_gm = (par >= 0 && uint(par) < i) ? sGamma[uint(par)] : 0.0f;
                if (g > 1e-30f) { sEpoch[i] = par_ep; sGamma[i] = par_gm + log(g); }
                else { sEpoch[i] = par_ep + 1u; sGamma[i] = 0.0f; }
                sDec[i] = (sEpoch[i] == 0u) ? exp(sGamma[i]) : 0.0f;
                if (build_mask) {
                    const uint pm = (par >= 0 && uint(par) < i) ? sMask[uint(par)] : 0u;
                    sMask[i] = pm | (1u << i);
                } else {
                    sMask[i] = p.mask[i];
                }
                if (tgid.x == 0u) gamma_out[(ulong)(p.out_base + i) * HV + hv] = float2(sGamma[i], as_type<float>(sEpoch[i]));
            } else {
                sBeta[i] = 0.0f; sEpoch[i] = 0u; sGamma[i] = 0.0f; sDec[i] = 0.0f; sMask[i] = 1u << i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < GDN_DK; k0 += 8u) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &sK[0][k0], GDN_DK);
            simdgroup_load(y, &sK[0][k0], GDN_DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &sT[0][0], 8u);
    } else if (sg == 1u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < GDN_DK; k0 += 8u) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &sQ[0][k0], GDN_DK);
            simdgroup_load(y, &sK[0][k0], GDN_DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &sM[0][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint c = lane & 7u;
        float t_col[8];
        for (uint r = 0u; r < 8u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const bool anc = (r < n_m) && (c < n_m) && (((sMask[r] >> c) & 1u) != 0u);
            const float gam = (anc && sEpoch[r] == sEpoch[c]) ? exp(sGamma[r] - sGamma[c]) : 0.0f;
            if (lane < 8u) sM[r][c] = gam * sM[r][c];
            const float lr = (lane < 8u) ? ((c < r) ? (sBeta[r] * gam * sT[r][c]) : ((c == r) ? 1.0f : 0.0f)) : 0.0f;
            if (r == 0u) {
                if (lane < 8u) sT[0][c] = (c == 0u) ? 1.0f : 0.0f;
            } else {
                float sum = 0.0f;
                for (uint k = 0u; k < r; ++k) sum = fma(simd_shuffle(lr, k), t_col[k], sum);
                if (lane < r) { const float val = -sum; t_col[r] = val; sT[r][lane] = val; }
                else if (lane < 8u) sT[r][c] = (c == r) ? 1.0f : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float ksc[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) ksc[j] = (j < n_m) ? (sBeta[j] * sDec[j] * sK[j][dk]) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j <= i; ++j) acc = fma(sT[i][j], ksc[j], acc);
            sW[i][dk] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 SW = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 SQ = SW;
    const ulong st_row = ((ulong)hv * DV + dv_r) * GDN_DK;
    for (uint k0 = 0u; k0 < GDN_DK; k0 += 8u) {
        simdgroup_float8x8 s_tile, w_t, q_t;
        if (dv_ok) {
            const ushort2 b2 = *(const device ushort2*)(state_in + st_row + k0 + fn);
            s_tile.thread_elements()[0] = tfc_bf16f(b2.x);
            s_tile.thread_elements()[1] = tfc_bf16f(b2.y);
        } else {
            s_tile.thread_elements()[0] = 0.0f;
            s_tile.thread_elements()[1] = 0.0f;
        }
        simdgroup_load(w_t, &sW[0][k0], GDN_DK, ulong2(0, 0), true);
        simdgroup_load(q_t, &sQ[0][k0], GDN_DK, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(SW, s_tile, w_t, SW);
        simdgroup_multiply_accumulate(SQ, s_tile, q_t, SQ);
    }
    const uint t0 = fn, t1 = fn + 1u;
    const ulong v_ch = (ulong)p.v_offset + (ulong)hv * DV + dv_r;
    simdgroup_float8x8 Vb, U, t_t, m_t;
    Vb.thread_elements()[0] = (t0 < n_m && dv_ok) ? (sBeta[t0] * v_in[(ulong)(p.slot_base + t0) * p.v_stride + v_ch]) : 0.0f;
    Vb.thread_elements()[1] = (t1 < n_m && dv_ok) ? (sBeta[t1] * v_in[(ulong)(p.slot_base + t1) * p.v_stride + v_ch]) : 0.0f;
    U.thread_elements()[0] = -SW.thread_elements()[0];
    U.thread_elements()[1] = -SW.thread_elements()[1];
    simdgroup_load(t_t, &sT[0][0], 8u, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(U, Vb, t_t, U);
    if (t0 < n_m && dv_ok) u_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r] = U.thread_elements()[0];
    if (t1 < n_m && dv_ok) u_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r] = U.thread_elements()[1];
    SQ.thread_elements()[0] *= sDec[t0];
    SQ.thread_elements()[1] *= sDec[t1];
    simdgroup_load(m_t, &sM[0][0], 8u, ulong2(0, 0), true);
    simdgroup_float8x8 Y = SQ;
    simdgroup_multiply_accumulate(Y, U, m_t, Y);
    if (t0 < n_m && dv_ok) y_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r] = Y.thread_elements()[0];
    if (t1 < n_m && dv_ok) y_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r] = Y.thread_elements()[1];
}

// ============================================================================
// 9. Fused Speculative GDN Tree-WY Commit+Verify+GatedNorm
//    Eliminates 96 pending-commit dispatches, 75.5 MB redundant SSM state read,
//    48 gated_norm dispatches/barriers, and 9.4 MB y_out scratch per DFlash2 round.
// ============================================================================
kernel void tfc_gdn_tree_wy_verify_norm_m8(
    const device float*  q_in             [[buffer(0)]],
    const device float*  k_in             [[buffer(1)]],
    const device float*  v_in             [[buffer(2)]],
    const device float*  g_in             [[buffer(3)]],
    const device float*  beta_in          [[buffer(4)]],
    device uchar*        state_io_raw     [[buffer(5)]],
    const device float*  z_in             [[buffer(6)]],
    const device ushort* norm_w           [[buffer(7)]],
    device half*         norm_out         [[buffer(8)]],
    constant TfcGdnTreeWyParams& p        [[buffer(9)]],
    device float*        u_out            [[buffer(10)]],
    device float2*       gamma_out        [[buffer(11)]],
    const device float*  prev_k_in        [[buffer(12)]],
    const device float*  prev_u_in        [[buffer(13)]],
    const device float2* prev_gamma_in    [[buffer(14)]],
    constant TfcGdnFusedCommitParams& cp  [[buffer(15)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sg                              [[simdgroup_index_in_threadgroup]])
{
    const bool HAS_COMMIT = is_function_constant_defined(kGdnFusedCommit) ? kGdnFusedCommit : false;
    const bool ST_BF16    = is_function_constant_defined(kGdnStateBf16) ? kGdnStateBf16 : true;
    const uint HK = kGdnHk, HV = kGdnHv, DV = kGdnDv, GQ = HV / HK;
    const uint n_m = min(p.M, 8u);
    const uint hv = tgid.y, hk = hv / GQ;
    if (n_m == 0u || hv >= HV) return;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r0 = sg * 16u + fm;
    const uint dv_r1 = sg * 16u + 8u + fm;
    const bool dv0_ok = (dv_r0 < DV);
    const bool dv1_ok = (dv_r1 < DV);

    // 12,960 B total TG memory (<= 16 KB -> fits 2 TGs/core on Apple GPU).
    // sK[8][128] is reused for sK_prev after sW is built; sT[8][8] is reused for sSq after U is built.
    threadgroup float sK[8][GDN_DK], sQ[8][GDN_DK], sW[8][GDN_DK], sT[8][8], sM[8][8];
    threadgroup float sGamma[8], sBeta[8], sDec[8];
    threadgroup uint  sEpoch[8], sMask[8];

    const uint t_half = tid >> 7;
    const uint dk_loc = tid & 127u;
    #pragma clang loop unroll(full)
    for (uint t = t_half; t < 8u; t += 2u) {
        sK[t][dk_loc] = (t < n_m) ? k_in[(((ulong)(p.slot_base + t)) * HK + hk) * GDN_DK + dk_loc] : 0.0f;
        sQ[t][dk_loc] = (t < n_m) ? q_in[(((ulong)(p.slot_base + t)) * HK + hk) * GDN_DK + dk_loc] : 0.0f;
    }
    if (tid == 0u) {
        const bool build_mask = (p.mask[0] == 0u);
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_m) {
                const ulong gi = (ulong)(p.slot_base + i) * HV + hv;
                const float g = g_in[gi];
                sBeta[i] = beta_in[gi];
                const int par = p.parent[i];
                const uint par_ep = (par >= 0 && uint(par) < i) ? sEpoch[uint(par)] : 0u;
                const float par_gm = (par >= 0 && uint(par) < i) ? sGamma[uint(par)] : 0.0f;
                if (g > 1e-30f) { sEpoch[i] = par_ep; sGamma[i] = par_gm + log(g); }
                else { sEpoch[i] = par_ep + 1u; sGamma[i] = 0.0f; }
                sDec[i] = (sEpoch[i] == 0u) ? exp(sGamma[i]) : 0.0f;
                if (build_mask) {
                    const uint pm = (par >= 0 && uint(par) < i) ? sMask[uint(par)] : 0u;
                    sMask[i] = pm | (1u << i);
                } else {
                    sMask[i] = p.mask[i];
                }
                gamma_out[(ulong)(p.out_base + i) * HV + hv] = float2(sGamma[i], as_type<float>(sEpoch[i]));
            } else {
                sBeta[i] = 0.0f; sEpoch[i] = 0u; sGamma[i] = 0.0f; sDec[i] = 0.0f; sMask[i] = 1u << i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < GDN_DK; k0 += 8u) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &sK[0][k0], GDN_DK);
            simdgroup_load(y, &sK[0][k0], GDN_DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &sT[0][0], 8u);
    } else if (sg == 1u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < GDN_DK; k0 += 8u) {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, &sQ[0][k0], GDN_DK);
            simdgroup_load(y, &sK[0][k0], GDN_DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, x, y, acc);
        }
        simdgroup_store(acc, &sM[0][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint c = lane & 7u;
        float t_col[8];
        for (uint r = 0u; r < 8u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const bool anc = (r < n_m) && (c < n_m) && (((sMask[r] >> c) & 1u) != 0u);
            const float gam = (anc && sEpoch[r] == sEpoch[c]) ? exp(sGamma[r] - sGamma[c]) : 0.0f;
            if (lane < 8u) sM[r][c] = gam * sM[r][c];
            const float lr = (lane < 8u) ? ((c < r) ? (sBeta[r] * gam * sT[r][c]) : ((c == r) ? 1.0f : 0.0f)) : 0.0f;
            if (r == 0u) {
                if (lane < 8u) sT[0][c] = (c == 0u) ? 1.0f : 0.0f;
            } else {
                float sum = 0.0f;
                for (uint k = 0u; k < r; ++k) sum = fma(simd_shuffle(lr, k), t_col[k], sum);
                if (lane < r) { const float val = -sum; t_col[r] = val; sT[r][lane] = val; }
                else if (lane < 8u) sT[r][c] = (c == r) ? 1.0f : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float ksc[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) ksc[j] = (j < n_m) ? (sBeta[j] * sDec[j] * sK[j][dk_loc]) : 0.0f;
        const uint i_beg = t_half * 4u;
        #pragma clang loop unroll(full)
        for (uint ii = 0u; ii < 4u; ++ii) {
            const uint i = i_beg + ii;
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) acc = fma(sT[i][j], ksc[j], acc);
            sW[i][dk_loc] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint prev_L = HAS_COMMIT ? min(cp.prev_len, 8u) : 0u;
    float decay_base = 1.0f;
    uint sr_seed0 = 0u, sr_seed1 = 0u;
    simdgroup_float8x8 u_tile0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u_tile1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (HAS_COMMIT && prev_L > 0u) {
        const uint w_node = cp.prev_path[prev_L - 1u];
        const float2 gw = prev_gamma_in[(ulong)w_node * HV + hv];
        const float gamma_w = gw.x;
        const uint epoch_w = as_type<uint>(gw.y);
        decay_base = (epoch_w == 0u) ? exp(gamma_w) : 0.0f;

        // Reuse dead sK[8][128] for scaled prev_k_in along the committed path.
        #pragma clang loop unroll(full)
        for (uint r = t_half; r < 8u; r += 2u) {
            if (r < prev_L) {
                const uint node = cp.prev_path[r];
                const float2 gr = prev_gamma_in[(ulong)node * HV + hv];
                const float dec_r = (as_type<uint>(gr.y) == epoch_w) ? exp(gamma_w - gr.x) : 0.0f;
                sK[r][dk_loc] = dec_r * prev_k_in[((ulong)node * HK + hk) * GDN_DK + dk_loc];
            } else {
                sK[r][dk_loc] = 0.0f;
            }
        }
        const uint r0 = fn, r1 = fn + 1u;
        u_tile0.thread_elements()[0] = (r0 < prev_L && dv0_ok) ? prev_u_in[((ulong)cp.prev_path[r0] * HV + hv) * DV + dv_r0] : 0.0f;
        u_tile0.thread_elements()[1] = (r1 < prev_L && dv0_ok) ? prev_u_in[((ulong)cp.prev_path[r1] * HV + hv) * DV + dv_r0] : 0.0f;
        u_tile1.thread_elements()[0] = (r0 < prev_L && dv1_ok) ? prev_u_in[((ulong)cp.prev_path[r0] * HV + hv) * DV + dv_r1] : 0.0f;
        u_tile1.thread_elements()[1] = (r1 < prev_L && dv1_ok) ? prev_u_in[((ulong)cp.prev_path[r1] * HV + hv) * DV + dv_r1] : 0.0f;

        uint k_seed = cp.sr_salt ^ (prev_L * 0x9E3779B9u) ^ (w_node * 0x165667B1u) ^ (as_type<uint>(gamma_w) * 0xC2B2AE35u);
        k_seed ^= as_type<uint>(prev_k_in[((ulong)w_node * HK + hk) * GDN_DK + lane]) * 0x27D4EB2Du;
        sr_seed0 = k_seed ^ ((dv0_ok ? as_type<uint>(prev_u_in[((ulong)w_node * HV + hv) * DV + dv_r0]) : 0u) * 0x85EBCA6Bu);
        sr_seed1 = k_seed ^ ((dv1_ok ? as_type<uint>(prev_u_in[((ulong)w_node * HV + hv) * DV + dv_r1]) : 0u) * 0x85EBCA6Bu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 SW0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 SQ0 = SW0;
    simdgroup_float8x8 SW1 = SW0;
    simdgroup_float8x8 SQ1 = SW0;
    const ulong st_row0 = ((ulong)hv * DV + dv_r0) * GDN_DK;
    const ulong st_row1 = ((ulong)hv * DV + dv_r1) * GDN_DK;
    for (uint k0 = 0u; k0 < GDN_DK; k0 += 8u) {
        const uint dk0 = k0 + fn;
        simdgroup_float8x8 s_tile0, s_tile1;
        if (HAS_COMMIT && prev_L > 0u) {
            float e00 = 0.0f, e01 = 0.0f, e10 = 0.0f, e11 = 0.0f;
            if (decay_base != 0.0f) {
                if (ST_BF16) {
                    if (dv0_ok) {
                        const ushort2 b0 = *(const device ushort2*)(((const device ushort*)state_io_raw) + st_row0 + dk0);
                        e00 = tfc_bf16f(b0.x) * decay_base;
                        e01 = tfc_bf16f(b0.y) * decay_base;
                    }
                    if (dv1_ok) {
                        const ushort2 b1 = *(const device ushort2*)(((const device ushort*)state_io_raw) + st_row1 + dk0);
                        e10 = tfc_bf16f(b1.x) * decay_base;
                        e11 = tfc_bf16f(b1.y) * decay_base;
                    }
                } else {
                    if (dv0_ok) {
                        const float2 f0 = *(const device float2*)(((const device float*)state_io_raw) + st_row0 + dk0);
                        e00 = f0.x * decay_base;
                        e01 = f0.y * decay_base;
                    }
                    if (dv1_ok) {
                        const float2 f1 = *(const device float2*)(((const device float*)state_io_raw) + st_row1 + dk0);
                        e10 = f1.x * decay_base;
                        e11 = f1.y * decay_base;
                    }
                }
            }
            s_tile0.thread_elements()[0] = e00; s_tile0.thread_elements()[1] = e01;
            s_tile1.thread_elements()[0] = e10; s_tile1.thread_elements()[1] = e11;

            simdgroup_float8x8 k_prev_tile;
            simdgroup_load(k_prev_tile, &sK[0][k0], GDN_DK);
            simdgroup_multiply_accumulate(s_tile0, u_tile0, k_prev_tile, s_tile0);
            simdgroup_multiply_accumulate(s_tile1, u_tile1, k_prev_tile, s_tile1);

            if (ST_BF16) {
                const uint cell_seed0 = sr_seed0 ^ (((hv * 131u + dv_r0) * 257u + dk0) << 2u);
                const uint cell_seed1 = sr_seed1 ^ (((hv * 131u + dv_r1) * 257u + dk0) << 2u);
                const ushort4 r0 = gdn_bf16x4_sr(
                    float4(s_tile0.thread_elements()[0], s_tile0.thread_elements()[1], 0.0f, 0.0f), cell_seed0);
                const ushort4 r1 = gdn_bf16x4_sr(
                    float4(s_tile1.thread_elements()[0], s_tile1.thread_elements()[1], 0.0f, 0.0f), cell_seed1);
                if (dv0_ok) *(device ushort2*)(((device ushort*)state_io_raw) + st_row0 + dk0) = ushort2(r0.x, r0.y);
                if (dv1_ok) *(device ushort2*)(((device ushort*)state_io_raw) + st_row1 + dk0) = ushort2(r1.x, r1.y);
                // Feed exact BF16-rounded state into SW/SQ for 0-bit drift vs unfused commit + verify.
                s_tile0.thread_elements()[0] = dv0_ok ? tfc_bf16f(r0.x) : 0.0f;
                s_tile0.thread_elements()[1] = dv0_ok ? tfc_bf16f(r0.y) : 0.0f;
                s_tile1.thread_elements()[0] = dv1_ok ? tfc_bf16f(r1.x) : 0.0f;
                s_tile1.thread_elements()[1] = dv1_ok ? tfc_bf16f(r1.y) : 0.0f;
            } else {
                if (dv0_ok) {
                    *(device float2*)(((device float*)state_io_raw) + st_row0 + dk0) =
                        float2(s_tile0.thread_elements()[0], s_tile0.thread_elements()[1]);
                }
                if (dv1_ok) {
                    *(device float2*)(((device float*)state_io_raw) + st_row1 + dk0) =
                        float2(s_tile1.thread_elements()[0], s_tile1.thread_elements()[1]);
                }
            }
        } else {
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
            if (ST_BF16) {
                if (dv0_ok) {
                    const ushort2 b0 = *(const device ushort2*)(((const device ushort*)state_io_raw) + st_row0 + dk0);
                    s00 = tfc_bf16f(b0.x);
                    s01 = tfc_bf16f(b0.y);
                }
                if (dv1_ok) {
                    const ushort2 b1 = *(const device ushort2*)(((const device ushort*)state_io_raw) + st_row1 + dk0);
                    s10 = tfc_bf16f(b1.x);
                    s11 = tfc_bf16f(b1.y);
                }
            } else {
                if (dv0_ok) {
                    const float2 f0 = *(const device float2*)(((const device float*)state_io_raw) + st_row0 + dk0);
                    s00 = f0.x;
                    s01 = f0.y;
                }
                if (dv1_ok) {
                    const float2 f1 = *(const device float2*)(((const device float*)state_io_raw) + st_row1 + dk0);
                    s10 = f1.x;
                    s11 = f1.y;
                }
            }
            s_tile0.thread_elements()[0] = s00;
            s_tile0.thread_elements()[1] = s01;
            s_tile1.thread_elements()[0] = s10;
            s_tile1.thread_elements()[1] = s11;
        }
        simdgroup_float8x8 w_t, q_t;
        simdgroup_load(w_t, &sW[0][k0], GDN_DK, ulong2(0, 0), true);
        simdgroup_load(q_t, &sQ[0][k0], GDN_DK, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(SW0, s_tile0, w_t, SW0);
        simdgroup_multiply_accumulate(SQ0, s_tile0, q_t, SQ0);
        simdgroup_multiply_accumulate(SW1, s_tile1, w_t, SW1);
        simdgroup_multiply_accumulate(SQ1, s_tile1, q_t, SQ1);
    }

    const uint t0 = fn, t1 = fn + 1u;
    const ulong v_ch0 = (ulong)p.v_offset + (ulong)hv * DV + dv_r0;
    const ulong v_ch1 = (ulong)p.v_offset + (ulong)hv * DV + dv_r1;
    simdgroup_float8x8 Vb0, Vb1, U0, U1, t_t, m_t;
    Vb0.thread_elements()[0] = (t0 < n_m && dv0_ok) ? (sBeta[t0] * v_in[(ulong)(p.slot_base + t0) * p.v_stride + v_ch0]) : 0.0f;
    Vb0.thread_elements()[1] = (t1 < n_m && dv0_ok) ? (sBeta[t1] * v_in[(ulong)(p.slot_base + t1) * p.v_stride + v_ch0]) : 0.0f;
    Vb1.thread_elements()[0] = (t0 < n_m && dv1_ok) ? (sBeta[t0] * v_in[(ulong)(p.slot_base + t0) * p.v_stride + v_ch1]) : 0.0f;
    Vb1.thread_elements()[1] = (t1 < n_m && dv1_ok) ? (sBeta[t1] * v_in[(ulong)(p.slot_base + t1) * p.v_stride + v_ch1]) : 0.0f;
    U0.thread_elements()[0] = -SW0.thread_elements()[0];
    U0.thread_elements()[1] = -SW0.thread_elements()[1];
    U1.thread_elements()[0] = -SW1.thread_elements()[0];
    U1.thread_elements()[1] = -SW1.thread_elements()[1];
    simdgroup_load(t_t, &sT[0][0], 8u, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(U0, Vb0, t_t, U0);
    simdgroup_multiply_accumulate(U1, Vb1, t_t, U1);
    if (t0 < n_m) {
        if (dv0_ok) u_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r0] = U0.thread_elements()[0];
        if (dv1_ok) u_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r1] = U1.thread_elements()[0];
    }
    if (t1 < n_m) {
        if (dv0_ok) u_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r0] = U0.thread_elements()[1];
        if (dv1_ok) u_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r1] = U1.thread_elements()[1];
    }

    SQ0.thread_elements()[0] *= sDec[t0];
    SQ0.thread_elements()[1] *= sDec[t1];
    SQ1.thread_elements()[0] *= sDec[t0];
    SQ1.thread_elements()[1] *= sDec[t1];
    simdgroup_load(m_t, &sM[0][0], 8u, ulong2(0, 0), true);
    simdgroup_float8x8 Y0 = SQ0, Y1 = SQ1;
    simdgroup_multiply_accumulate(Y0, U0, m_t, Y0);
    simdgroup_multiply_accumulate(Y1, U1, m_t, Y1);

    // Wait for all SGs to finish reading sT before reusing sT[8][8] as per-SG sum-of-squares scratch.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float y00 = dv0_ok ? Y0.thread_elements()[0] : 0.0f;
    const float y01 = dv0_ok ? Y0.thread_elements()[1] : 0.0f;
    const float y10 = dv1_ok ? Y1.thread_elements()[0] : 0.0f;
    const float y11 = dv1_ok ? Y1.thread_elements()[1] : 0.0f;
    float sq0 = fma(y00, y00, y10 * y10);
    float sq1 = fma(y01, y01, y11 * y11);
    sq0 += simd_shuffle_xor(sq0, 2u);  sq1 += simd_shuffle_xor(sq1, 2u);
    sq0 += simd_shuffle_xor(sq0, 4u);  sq1 += simd_shuffle_xor(sq1, 4u);
    sq0 += simd_shuffle_xor(sq0, 16u); sq1 += simd_shuffle_xor(sq1, 16u);
    if (fm == 0u) {
        sT[sg][t0] = sq0;
        sT[sg][t1] = sq1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool use_sigmoid = is_function_constant_defined(kGdnGateSigmoid) ? kGdnGateSigmoid : false;
    const float nw0 = dv0_ok ? tfc_bf16f(norm_w[dv_r0]) : 0.0f;
    const float nw1 = dv1_ok ? tfc_bf16f(norm_w[dv_r1]) : 0.0f;
    if (t0 < n_m) {
        const float tot0 = ((sT[0][t0] + sT[1][t0]) + (sT[2][t0] + sT[3][t0]))
                         + ((sT[4][t0] + sT[5][t0]) + (sT[6][t0] + sT[7][t0]));
        const float ir0 = rsqrt(tot0 / float(DV) + cp.norm_eps);
        const ulong base0 = ((ulong)(p.out_base + t0) * HV + hv) * DV;
        if (dv0_ok) {
            const float z00 = z_in[base0 + dv_r0];
            const float g00 = use_sigmoid ? tfc_sigmoid(z00) : tfc_silu(z00);
            norm_out[base0 + dv_r0] = tfc_clamp_h(y00 * ir0 * nw0 * g00);
        }
        if (dv1_ok) {
            const float z10 = z_in[base0 + dv_r1];
            const float g10 = use_sigmoid ? tfc_sigmoid(z10) : tfc_silu(z10);
            norm_out[base0 + dv_r1] = tfc_clamp_h(y10 * ir0 * nw1 * g10);
        }
    }
    if (t1 < n_m) {
        const float tot1 = ((sT[0][t1] + sT[1][t1]) + (sT[2][t1] + sT[3][t1]))
                         + ((sT[4][t1] + sT[5][t1]) + (sT[6][t1] + sT[7][t1]));
        const float ir1 = rsqrt(tot1 / float(DV) + cp.norm_eps);
        const ulong base1 = ((ulong)(p.out_base + t1) * HV + hv) * DV;
        if (dv0_ok) {
            const float z01 = z_in[base1 + dv_r0];
            const float g01 = use_sigmoid ? tfc_sigmoid(z01) : tfc_silu(z01);
            norm_out[base1 + dv_r0] = tfc_clamp_h(y01 * ir1 * nw0 * g01);
        }
        if (dv1_ok) {
            const float z11 = z_in[base1 + dv_r1];
            const float g11 = use_sigmoid ? tfc_sigmoid(z11) : tfc_silu(z11);
            norm_out[base1 + dv_r1] = tfc_clamp_h(y11 * ir1 * nw1 * g11);
        }
    }
}
