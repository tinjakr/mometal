// Offline Two-Tier Template + Function Constant (TFC) shader library for mometal v2.
// Tier-1 MSL templates fix register-sizing arrays & unroll bounds at compile time (zero register spills).
// Tier-2 [[function_constant]] IDs (from shaders/mometal_fc.h) specialize unbounded model shapes at PSO creation.
#include <metal_stdlib>
#include "../mometal_fc.h"
#include "../mometal_abi.h"
#include "../core/mometal_load.h"
#include "../core/mometal_quant.h"
#include "../core/mometal_epilogue.h"
#include "../core/kv_codec.h"

using namespace metal;

// Function constants mapped strictly to global non-overlapping slots in shaders/mometal_fc.h
constant bool FC_TFC_ALIGNED16     [[function_constant(FC_ALIGNED16)]];
constant uint FC_TFC_EPILOGUE      [[function_constant(FC_EPILOGUE)]];
constant bool FC_TFC_ADD_RESIDUAL  [[function_constant(FC_ADD_RESIDUAL)]];
constant bool FC_TFC_OUT_F16       [[function_constant(FC_OUT_F16)]];
constant bool FC_TFC_NORM_PLUS_ONE [[function_constant(FC_NORM_PLUS_ONE)]];
constant uint FC_TFC_DIM_D         [[function_constant(FC_DIM_D)]];
constant uint FC_TFC_DIM_N         [[function_constant(FC_DIM_N)]];
constant uint FC_TFC_DIM_K         [[function_constant(FC_DIM_K)]];
constant uint FC_TFC_DIM_VOCAB     [[function_constant(FC_DIM_VOCAB)]];
constant uint FC_TFC_HC_BRANCHES   [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_TFC_CONV_WIDTH    [[function_constant(FC_CONV_WIDTH)]];
constant bool FC_TFC_SKIP_LOGITS   [[function_constant(FC_SKIP_LOGITS)]];
constant uint FC_TFC_QS_RAW        [[function_constant(FC_QUANT_SCHEME)]];
constant bool HAS_FC_TFC_QS        = is_function_constant_defined(FC_TFC_QS_RAW);
constant uint FC_TFC_QS            = HAS_FC_TFC_QS ? FC_TFC_QS_RAW : 0u;
constant uint FC_TFC_QS0           = qscheme_lane(FC_TFC_QS, 0u);

// ============================================================================
// 1. ANE 32x32 Bank-Conflict-Free Transpose (replaces kgen_ane.cpp)
// ============================================================================
struct TfcAneTransposeRt { uint R; uint C; uint ss; uint ds; };

template <typename SrcT, typename DstT>
kernel void tfc_ane_transpose_impl(
    const device SrcT* src [[buffer(0)]],
    device DstT* dst       [[buffer(1)]],
    constant TfcAneTransposeRt& p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 t  [[thread_position_in_threadgroup]]
) {
    threadgroup float tile[32][33];
    const uint c0 = tg.x * 32u, r0 = tg.y * 32u;
    for (uint i = t.y; i < 32u; i += 8u) {
        const uint r = r0 + i, c = c0 + t.x;
        if (r < p.R && c < p.C) tile[i][t.x] = float(src[ulong(r) * p.ss + c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t.y; i < 32u; i += 8u) {
        const uint c = c0 + i, r = r0 + t.x;
        if (r < p.R && c < p.C) dst[ulong(c) * p.ds + r] = DstT(tile[t.x][i]);
    }
}

template [[host_name("tfc_ane_transpose_f16_f16")]] kernel void tfc_ane_transpose_impl<half,  half> (const device half*,  device half*,  constant TfcAneTransposeRt&, uint2, uint2);
template [[host_name("tfc_ane_transpose_f32_f16")]] kernel void tfc_ane_transpose_impl<float, half> (const device float*, device half*,  constant TfcAneTransposeRt&, uint2, uint2);
template [[host_name("tfc_ane_transpose_f16_f32")]] kernel void tfc_ane_transpose_impl<half,  float>(const device half*,  device float*, constant TfcAneTransposeRt&, uint2, uint2);
template [[host_name("tfc_ane_transpose_f32_f32")]] kernel void tfc_ane_transpose_impl<float, float>(const device float*, device float*, constant TfcAneTransposeRt&, uint2, uint2);

// ============================================================================
// 2. RMSNorm Rows (TFC specialized by FC_DIM_D, FC_OUT_F16, FC_NORM_PLUS_ONE)
// ============================================================================
struct TfcRowNormRt { uint M; uint D; float eps; };

kernel void tfc_rmsnorm_rows(
    const device float*  X   [[buffer(0)]],
    const device ushort* nw  [[buffer(1)]],
    device uchar*        Y   [[buffer(2)]],
    constant TfcRowNormRt& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const uint D = (FC_TFC_DIM_D > 0u) ? FC_TFC_DIM_D : p.D;
    const uint sg = tid >> 5u, lane = tid & 31u, nsg = (tg_size + 31u) >> 5u;
    threadgroup float shared_sums[32];

    const ulong r = ulong(row) * D;
    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        const float v = X[r + i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) shared_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < nsg) ? shared_sums[lane] : 0.0f);
        if (lane == 0u) shared_sums[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = shared_sums[0];

    device float* yf = (device float*)Y;
    device half*  yh = (device half*)Y;
    for (uint i = tid; i < D; i += tg_size) {
        const float w = tfc_bf16f(nw[i]) + (FC_TFC_NORM_PLUS_ONE ? 1.0f : 0.0f);
        const float out = X[r + i] * inv_rms * w;
        if (FC_TFC_OUT_F16) yh[r + i] = tfc_clamp_h(out);
        else                yf[r + i] = out;
    }
}

// ============================================================================
// 3. MTP Fusion, Q4 Row Embed, & Pick (replaces kgen_rows.cpp MTP helpers)
// ============================================================================
kernel void tfc_mtp_fuse(
    const device float4* FE [[buffer(0)]],
    const device float4* FH [[buffer(1)]],
    device float4*       H  [[buffer(2)]],
    constant uint&       M  [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    const uint D4 = FC_TFC_DIM_D >> 2u;
    const uint HC = FC_TFC_HC_BRANCHES;
    const uint m = i / (HC * D4);
    if (m >= M) return;
    H[i] = FE[m * D4 + (i % D4)] + FH[i];
}

kernel void tfc_embed_q4_rows(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device uint*  ids [[buffer(3)]],
    device float*       Y   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D  = FC_TFC_DIM_D;
    const uint V  = FC_TFC_DIM_VOCAB;
    const uint KW = D >> 3u;
    const uint KG = D >> 6u;
    const uint w = gid.x, r = gid.y;
    if (w >= KW) return;
    uint t = ids[r];
    if (t >= V) t = 0u;
    device float* y = Y + ulong(r) * D + (w << 3u);
    if (qscheme_is_q4_g64(FC_TFC_QS0)) {
        const uint q = tfc_ld_u32(W, ulong(t) * KW + w);
        const float sc = tfc_bf16f(tfc_ld_u16(S, ulong(t) * KG + (w >> 3u)));
        const float bi = tfc_bf16f(tfc_ld_u16(B, ulong(t) * KG + (w >> 3u)));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) y[j] = fma(sc, float((q >> (4u * j)) & 0xFu), bi);
    } else {
        const uint k_elem = w << 3u;
        const ulong rb = qscheme_row_bytes(D, FC_TFC_QS0);
        const ulong sb_row = ulong(qscheme_groups(D, FC_TFC_QS0)) * 2ul;
        const device uchar* rw = W + ulong(t) * rb;
        const float4 f0 = tfc_unpack4_codes_f4(rw, k_elem,      FC_TFC_QS0);
        const float4 f1 = tfc_unpack4_codes_f4(rw, k_elem + 4u, FC_TFC_QS0);
        if (qscheme_is_unquant(FC_TFC_QS0)) {
            *(device float4*)(y)      = f0;
            *(device float4*)(y + 4u) = f1;
        } else {
            const uint gi = qscheme_group_idx(k_elem, FC_TFC_QS0);
            const float sc = tfc_bf16f(tfc_ld_u16_b(S + ulong(t) * sb_row + ulong(gi) * 2ul));
            const float bi = tfc_bf16f(tfc_ld_u16_b(B + ulong(t) * sb_row + ulong(gi) * 2ul));
            *(device float4*)(y)      = fma(float4(sc), f0, float4(bi));
            *(device float4*)(y + 4u) = fma(float4(sc), f1, float4(bi));
        }
    }
}

kernel void tfc_mtp_pick(
    const device uint*  drafts [[buffer(0)]],
    const device uint*  am     [[buffer(1)]],
    const device float* TH     [[buffer(2)]],
    const device float* H      [[buffer(3)]],
    device float*       hlast  [[buffer(4)]],
    device float*       hpend  [[buffer(5)]],
    device uint*        n_out  [[buffer(6)]],
    constant uint&      k      [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint HCD = FC_TFC_HC_BRANCHES * FC_TFC_DIM_D;
    threadgroup uint s_n[1];
    if (tid == 0u) {
        uint n = 0u;
        while (n < k && drafts[n] == am[n]) ++n;
        s_n[0] = n;
        n_out[0] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong o = ulong(s_n[0]) * HCD;
    for (uint i = tid; i < HCD; i += tg_size) {
        hlast[i] = TH[o + i];
        hpend[i] = H[o + i];
    }
}

// ============================================================================
// 4. Two-Tier TFC PLE Gate & Dilated Causal Conv (Tier-1 NV register template)
// ============================================================================
struct TfcPleRt { uint M; float eps; uint state_valid; uint dil; };

template <uint NV>
kernel void tfc_ple_gate_impl(
    device float*       K   [[buffer(0)]],
    const device float* V   [[buffer(1)]],
    const device float* H   [[buffer(2)]],
    const device float* WK  [[buffer(3)]],
    const device float* WQ  [[buffer(4)]],
    const device float* WC  [[buffer(5)]],
    device float*       SIG [[buffer(6)]],
    constant TfcPleRt&  p   [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint D   = FC_TFC_DIM_D;
    const uint HC  = FC_TFC_HC_BRANCHES;
    const uint NSG = (tg_size + 31u) >> 5u;
    const uint m = tg / HC, s = tg - m * HC;
    if (m >= p.M) return;

    device float4* k4        = (device float4*)(K + ulong(tg) * D);
    const device float4* h4  = (const device float4*)(H + ulong(tg) * D);
    const device float4* v4  = (const device float4*)(V + ulong(m) * D);
    const device float4* wk4 = (const device float4*)(WK + ulong(s) * D);
    const device float4* wq4 = (const device float4*)(WQ + ulong(s) * D);
    const device float4* wc4 = (const device float4*)(WC + ulong(s) * D);

    threadgroup float red[4][32];
    float skk = 0.0f, sqq = 0.0f, skq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NV; ++j) {
        const uint i = j * tg_size + tid;
        if (i < (D >> 2u)) {
            const float4 kv = k4[i], qv = h4[i];
            skk += dot(kv, kv);
            sqq += dot(qv, qv);
            skq += dot(kv * wk4[i], qv * wq4[i]);
        }
    }
    skk = simd_sum(skk); sqq = simd_sum(sqq); skq = simd_sum(skq);
    if (lane == 0u) { red[0][sg] = skk; red[1][sg] = sqq; red[2][sg] = skq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = 0.0f, tq = 0.0f, tkq = 0.0f;
    for (uint j = 0u; j < NSG; ++j) { tk += red[0][j]; tq += red[1][j]; tkq += red[2][j]; }
    const float rk = rsqrt(tk / float(D) + p.eps);
    const float rq = rsqrt(tq / float(D) + p.eps);
    const float g = (tkq * rk * rq) * rsqrt(float(D));
    const float sgm = tfc_sigmoid(sign(g) * sqrt(max(fabs(g), 1e-6f)));

    float4 gv[NV];
    float sgg = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NV; ++j) {
        const uint i = j * tg_size + tid;
        if (i < (D >> 2u)) {
            gv[j] = sgm * v4[i];
            sgg += dot(gv[j], gv[j]);
        } else {
            gv[j] = float4(0.0f);
        }
    }
    sgg = simd_sum(sgg);
    if (lane == 0u) red[3][sg] = sgg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tg2 = 0.0f;
    for (uint j = 0u; j < NSG; ++j) tg2 += red[3][j];
    const float rc = rsqrt(tg2 / float(D) + p.eps);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NV; ++j) {
        const uint i = j * tg_size + tid;
        if (i < (D >> 2u)) k4[i] = gv[j] * rc * wc4[i];
    }
    if (tid == 0u) SIG[tg] = sgm;
}

template [[host_name("tfc_ple_gate_nv1")]] kernel void tfc_ple_gate_impl<1u>(device float*, const device float*, const device float*, const device float*, const device float*, const device float*, device float*, constant TfcPleRt&, uint, uint, uint, uint, uint);
template [[host_name("tfc_ple_gate_nv2")]] kernel void tfc_ple_gate_impl<2u>(device float*, const device float*, const device float*, const device float*, const device float*, const device float*, device float*, constant TfcPleRt&, uint, uint, uint, uint, uint);
template [[host_name("tfc_ple_gate_nv4")]] kernel void tfc_ple_gate_impl<4u>(device float*, const device float*, const device float*, const device float*, const device float*, const device float*, device float*, constant TfcPleRt&, uint, uint, uint, uint, uint);
template [[host_name("tfc_ple_gate_nv8")]] kernel void tfc_ple_gate_impl<8u>(device float*, const device float*, const device float*, const device float*, const device float*, const device float*, device float*, constant TfcPleRt&, uint, uint, uint, uint, uint);

kernel void tfc_ple_conv(
    device float*       H      [[buffer(0)]],
    const device float* NC     [[buffer(1)]],
    const device float* V      [[buffer(2)]],
    const device float* SIG    [[buffer(3)]],
    const device float* CW     [[buffer(4)]],
    const device float* ST_IN  [[buffer(5)]],
    device float*       ST_OUT [[buffer(6)]],
    constant TfcPleRt&  p      [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint D    = FC_TFC_DIM_D;
    const uint HC   = FC_TFC_HC_BRANCHES;
    const uint C    = HC * D;
    const uint TAPS = FC_TFC_CONV_WIDTH;
    const uint DIL  = max(p.dil, 1u);
    const uint NS   = (TAPS - 1u) * DIL;
    const uint c = gid.x, r = gid.y;
    if (c >= C) return;
    if (r < p.M) {
        float acc = 0.0f;
        for (uint j = 0u; j < TAPS; ++j) {
            const uint f = r + j * DIL;
            const float x = (f >= NS) ? NC[ulong(f - NS) * C + c]
                                      : ((p.state_valid != 0u) ? ST_IN[ulong(f) * C + c] : 0.0f);
            acc = fma(CW[c * TAPS + j], x, acc);
        }
        const uint s = c / D, d = c - s * D;
        const float gated = SIG[r * HC + s] * V[ulong(r) * D + d];
        const ulong o = ulong(r) * C + c;
        H[o] = H[o] + (gated + tfc_silu(acc));
    } else if (r < p.M + NS) {
        const float x = (r >= NS) ? NC[ulong(r - NS) * C + c]
                                  : ((p.state_valid != 0u) ? ST_IN[ulong(r) * C + c] : 0.0f);
        ST_OUT[ulong(r - p.M) * C + c] = x;
    }
}

// ============================================================================
// 5. Two-Tier TFC Q4_AFFINE_G64 Multi-Row GEMV (Tier-1 MR=1..4, Tier-2 N/K/Epi)
// ============================================================================
template <uint MR>
kernel void tfc_gemv_q4_mr_impl(
    const device uchar* W0    [[buffer(0)]],
    const device uchar* S0    [[buffer(1)]],
    const device uchar* B0    [[buffer(2)]],
    const device half*  X     [[buffer(3)]],
    device float*       Y     [[buffer(4)]],
    device ArgmaxOut*   parts [[buffer(5)]],
    constant QmmParams& p     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N  = (FC_TFC_DIM_N > 0u) ? FC_TFC_DIM_N : p.N;
    const uint K  = (FC_TFC_DIM_K > 0u) ? FC_TFC_DIM_K : p.K;
    const uint KW = K >> 3u;
    const uint KG = K >> 6u;
    const uint M  = p.M;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    if (o0 >= N) return;

    float acc[MR][2];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; ++m) { acc[m][0] = 0.0f; acc[m][1] = 0.0f; }

    const ulong rb = qscheme_row_bytes(K, FC_TFC_QS0);
    const ulong sb_row = ulong(qscheme_groups(K, FC_TFC_QS0)) * 2ul;
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3u;
        const uint g  = wi >> 3u;
        if (qscheme_is_q4_g64(FC_TFC_QS0)) {
            uint4 uq[2];
            float sc[2], bi[2];
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint o = min(o0 + rr, N - 1u);
                uq[rr] = tfc_ld_u32x4(W0, ulong(o) * KW + wi, FC_TFC_ALIGNED16);
                sc[rr] = tfc_bf16f(tfc_ld_u16(S0, ulong(o) * KG + g));
                bi[rr] = tfc_bf16f(tfc_ld_u16(B0, ulong(o) * KG + g));
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    half4 xv[8];
                    float xs = 0.0f;
                    const device half4* xp = (const device half4*)(X + ulong(m) * K + k0);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) {
                        const half4 v = xp[j];
                        xv[j] = v;
                        xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
                    }
                    #pragma clang loop unroll(full)
                    for (uint rr = 0u; rr < 2u; ++rr) {
                        acc[m][rr] = fma(sc[rr], tfc_dot32_q4_f16(uq[rr], xv), fma(bi[rr], xs, acc[m][rr]));
                    }
                }
            }
        } else {
            half4 a0[2], a1[2], a2[2], a3[2], b0[2], b1[2], b2[2], b3[2];
            float sc[2], bi[2];
            const uint gi = qscheme_group_idx(k0, FC_TFC_QS0);
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; ++rr) {
                const uint o = min(o0 + rr, N - 1u);
                const device uchar* rw = W0 + ulong(o) * rb;
                tfc_unpack16_codes_h4(rw, k0,       FC_TFC_QS0, FC_TFC_ALIGNED16, a0[rr], a1[rr], a2[rr], a3[rr]);
                tfc_unpack16_codes_h4(rw, k0 + 16u, FC_TFC_QS0, FC_TFC_ALIGNED16, b0[rr], b1[rr], b2[rr], b3[rr]);
                if (qscheme_is_unquant(FC_TFC_QS0)) {
                    sc[rr] = 1.0f; bi[rr] = 0.0f;
                } else {
                    sc[rr] = tfc_bf16f(tfc_ld_u16_b(S0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                    bi[rr] = tfc_bf16f(tfc_ld_u16_b(B0 + ulong(o) * sb_row + ulong(gi) * 2ul));
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < MR; ++m) {
                if (m < M) {
                    const device half4* xp = (const device half4*)(X + ulong(m) * K + k0);
                    const float4 fx0 = float4(xp[0]), fx1 = float4(xp[1]), fx2 = float4(xp[2]), fx3 = float4(xp[3]);
                    const float4 fx4 = float4(xp[4]), fx5 = float4(xp[5]), fx6 = float4(xp[6]), fx7 = float4(xp[7]);
                    const float4 s4 = (fx0 + fx1) + (fx2 + fx3) + (fx4 + fx5) + (fx6 + fx7);
                    const float xs = (s4.x + s4.y) + (s4.z + s4.w);
                    #pragma clang loop unroll(full)
                    for (uint rr = 0u; rr < 2u; ++rr) {
                        const float4 dp = fma(float4(a0[rr]), fx0, float4(a1[rr]) * fx1)
                                        + fma(float4(a2[rr]), fx2, float4(a3[rr]) * fx3)
                                        + fma(float4(b0[rr]), fx4, float4(b1[rr]) * fx5)
                                        + fma(float4(b2[rr]), fx6, float4(b3[rr]) * fx7);
                        const float raw = (dp.x + dp.y) + (dp.z + dp.w);
                        acc[m][rr] = qscheme_is_unquant(FC_TFC_QS0) ? (acc[m][rr] + raw) : fma(sc[rr], raw, fma(bi[rr], xs, acc[m][rr]));
                    }
                }
            }
        }
    }

    if (FC_TFC_EPILOGUE == tfc_epi::ARGMAX) {
        threadgroup float sv[MR][4];
        threadgroup uint  si[MR][4];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                float sg_best_v = -INFINITY;
                uint  sg_best_i = 0u;
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 2u; ++rr) {
                    const float v = simd_sum(acc[m][rr]);
                    const uint o = o0 + rr;
                    if (lane == 0u && o < N) {
                        if (!FC_TFC_SKIP_LOGITS && p.add_residual == 0u) Y[ulong(m) * N + o] = v;
                        if (tfc_is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) {
                            sg_best_v = v; sg_best_i = o;
                        }
                    }
                }
                if (lane == 0u) { sv[m][sg] = sg_best_v; si[m][sg] = sg_best_i; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < MR && lane < M) {
            const uint m = lane;
            float bv = -INFINITY;
            uint  bi = 0u;
            for (uint s = 0u; s < 4u; ++s) {
                const float v = sv[m][s]; const uint i = si[m][s];
                if (tfc_is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
            }
            const uint n_tgs = (N + 7u) >> 3u;
            parts[ulong(m) * n_tgs + tgid.x].val = bv;
            parts[ulong(m) * n_tgs + tgid.x].idx = bi;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; ++m) {
            if (m < M) {
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 2u; ++rr) {
                    const float v = simd_sum(acc[m][rr]);
                    const uint o = o0 + rr;
                    if (lane == 0u && o < N) {
                        const ulong dst = ulong(m) * N + o;
                        Y[dst] = FC_TFC_ADD_RESIDUAL ? (Y[dst] + v) : v;
                    }
                }
            }
        }
    }
}

template [[host_name("tfc_gemv_q4_m1")]]  kernel void tfc_gemv_q4_mr_impl<1u> (const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint3, uint, uint);
template [[host_name("tfc_gemv_q4_m2")]]  kernel void tfc_gemv_q4_mr_impl<2u> (const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint3, uint, uint);
template [[host_name("tfc_gemv_q4_m3")]]  kernel void tfc_gemv_q4_mr_impl<3u> (const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint3, uint, uint);
template [[host_name("tfc_gemv_q4_m4")]]  kernel void tfc_gemv_q4_mr_impl<4u> (const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint3, uint, uint);
template [[host_name("tfc_gemv_q4_m8")]]  kernel void tfc_gemv_q4_mr_impl<8u> (const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint3, uint, uint);
template [[host_name("tfc_gemv_q4_m16")]] kernel void tfc_gemv_q4_mr_impl<16u>(const device uchar*, const device uchar*, const device uchar*, const device half*, device float*, device ArgmaxOut*, constant QmmParams&, uint3, uint, uint);
