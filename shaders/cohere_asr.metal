// ============================================================================
// cohere_asr.metal — Native Metal 3.0 kernels for CohereAsrV2
//   (CohereLabs/cohere-transcribe-2.0 & cohere-transcribe-2.0-nano)
//
// Supports BF16 / F16 / F32 dense weights AND MLX affine Q8_G64 / Q4_G64
// quantized weights natively with FP32 activations (zero FP16 underflow on
// rms_norm_eps = 2^-32 and exact BatchNorm/RoPE/SDPA parity).
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mometal_math.h"
using namespace metal;

// QuantKind values matching CohereAsrV2 LinearWeight::quant_kind:
//   0 = BF16, 1 = F16, 2 = F32, 3 = MLX_Q8 (group_size), 4 = MLX_Q4 (group_size)

inline ushort casr_ld_u16(const device uchar* p) {
    if ((ulong(p) & 1ul) == 0ul) return *(const device ushort*)p;
    return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint casr_ld_u32(const device uchar* p) {
    if ((ulong(p) & 3ul) == 0ul) return *(const device uint*)p;
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline float casr_ld_scalar(const device uchar* base, ulong idx, uint dtype) {
    if (dtype == 0u) return bf16_to_f32(casr_ld_u16(base + (idx << 1)));
    if (dtype == 1u) return float(as_type<half>(casr_ld_u16(base + (idx << 1))));
    return as_type<float>(casr_ld_u32(base + (idx << 2)));
}

inline float casr_ld_weight_elem(
    const device uchar* W,
    const device uchar* S,
    const device uchar* B,
    uint row,
    uint col,
    uint K,
    uint quant_kind,
    uint group_size,
    uint scale_dtype
) {
    if (quant_kind == 0u) {
        return bf16_to_f32(casr_ld_u16(W + ((ulong(row) * K + col) << 1)));
    }
    if (quant_kind == 1u) {
        return float(as_type<half>(casr_ld_u16(W + ((ulong(row) * K + col) << 1))));
    }
    if (quant_kind == 2u) {
        return as_type<float>(casr_ld_u32(W + ((ulong(row) * K + col) << 2)));
    }
    const uint n_groups = (K + group_size - 1u) / group_size;
    const ulong g_idx = ulong(row) * n_groups + (col / group_size);
    const float sc = casr_ld_scalar(S, g_idx, scale_dtype);
    const float bi = casr_ld_scalar(B, g_idx, scale_dtype);
    if (quant_kind == 3u) {
        const uchar q = W[ulong(row) * K + col];
        return float(q) * sc + bi;
    }
    // quant_kind == 4u: MLX Q4 affine (2 nibbles per byte, low nibble first)
    const uchar packed = W[ulong(row) * (K >> 1) + (col >> 1)];
    const uchar q = (col & 1u) ? (packed >> 4u) : (packed & 0xFu);
    return float(q) * sc + bi;
}

// ----------------------------------------------------------------------------
// 1. Subsampler Conv2d (k=3, stride=2, pad=1): standard (C_in=1) & depthwise
//    X: [T_in, F_in, C_in] FP32 -> Y: [T_out, F_out, C_out] FP32
//    Weight flat layout: [C_out, 3, 3] (identical in MLX [O,3,3,1] & HF [O,1,3,3])
// ----------------------------------------------------------------------------
struct CohereConv2dS2Params {
    uint T_in;
    uint F_in;
    uint C_in;
    uint T_out;
    uint F_out;
    uint C_out;
    uint valid_out;
    uint is_depthwise; // 0 = standard (C_in=1 -> C_out), 1 = depthwise (C_in == C_out)
    uint apply_silu;
    uint w_dtype;      // 0=BF16, 1=F16, 2=F32
};

kernel void cohere_conv2d_s2(
    const device float*  X [[buffer(0)]],
    const device uchar*  W [[buffer(1)]],
    const device uchar*  B [[buffer(2)]],
    device float*        Y [[buffer(3)]],
    constant CohereConv2dS2Params& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c >= p.C_out || f >= p.F_out || t >= p.T_out) return;

    const ulong out_idx = (ulong(t) * p.F_out + f) * p.C_out + c;
    if (t >= p.valid_out) {
        Y[out_idx] = 0.0f;
        return;
    }

    float acc = casr_ld_scalar(B, c, p.w_dtype);
    const uint cin = p.is_depthwise ? c : 0u;
    const ulong w_base = ulong(c) * 9ul;

    #pragma clang loop unroll(full)
    for (int kh = 0; kh < 3; ++kh) {
        const int ti = int(t) * 2 + kh - 1;
        if (ti < 0 || ti >= int(p.T_in)) continue;
        #pragma clang loop unroll(full)
        for (int kw = 0; kw < 3; ++kw) {
            const int fi = int(f) * 2 + kw - 1;
            if (fi < 0 || fi >= int(p.F_in)) continue;
            const float xv = X[(ulong(ti) * p.F_in + uint(fi)) * p.C_in + cin];
            const float wv = casr_ld_scalar(W, w_base + ulong(kh * 3 + kw), p.w_dtype);
            acc += xv * wv;
        }
    }
    Y[out_idx] = p.apply_silu ? silu_f32(acc) : acc;
}

// ----------------------------------------------------------------------------
// 2. Subsampler Pointwise 1x1 Conv2d (C_in=256 -> C_out=256) + mask + SiLU
//    X: [T, F, C_in] FP32 -> Y: [T, F, C_out] FP32
//    Weight flat layout: [C_out, C_in] (identical in MLX [O,1,1,I] & HF [O,I,1,1])
// ----------------------------------------------------------------------------
struct CohereConv2dPwParams {
    uint T;
    uint F;
    uint C_in;
    uint C_out;
    uint valid_len;
    uint apply_silu;
    uint w_dtype;
};

kernel void cohere_conv2d_pw1(
    const device float*  X [[buffer(0)]],
    const device uchar*  W [[buffer(1)]],
    const device uchar*  B [[buffer(2)]],
    device float*        Y [[buffer(3)]],
    constant CohereConv2dPwParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c_out = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c_out >= p.C_out || f >= p.F || t >= p.T) return;

    const ulong out_idx = (ulong(t) * p.F + f) * p.C_out + c_out;
    if (t >= p.valid_len) {
        Y[out_idx] = 0.0f;
        return;
    }

    const device float* x_row = X + (ulong(t) * p.F + f) * p.C_in;
    const ulong w_row = ulong(c_out) * p.C_in;
    float acc = casr_ld_scalar(B, c_out, p.w_dtype);
    for (uint ci = 0; ci < p.C_in; ++ci) {
        acc += x_row[ci] * casr_ld_scalar(W, w_row + ci, p.w_dtype);
    }
    Y[out_idx] = p.apply_silu ? silu_f32(acc) : acc;
}

// ----------------------------------------------------------------------------
// 3. Subsampler Flatten: NHWC [T, F, C] -> channel-major [T, C * F]
// ----------------------------------------------------------------------------
struct CohereFlattenParams {
    uint T;
    uint F;
    uint C;
};

kernel void cohere_subsampler_flatten(
    const device float* X [[buffer(0)]],
    device float*       Y [[buffer(1)]],
    constant CohereFlattenParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint f = gid.x;
    const uint c = gid.y;
    const uint t = gid.z;
    if (f >= p.F || c >= p.C || t >= p.T) return;
    Y[ulong(t) * (p.C * p.F) + ulong(c) * p.F + f] = X[(ulong(t) * p.F + f) * p.C + c];
}

// ----------------------------------------------------------------------------
// 4. Unified Linear: GEMV (M==1) and Tiled Simdgroup MMA GEMM (M>1)
//    Supports BF16, F16, F32, MLX_Q8_G64, MLX_Q4_G64 + optional bias + res_scale
// ----------------------------------------------------------------------------
struct CohereLinearParams {
    uint  M;
    uint  N;
    uint  K;
    uint  quant_kind;   // 0=BF16, 1=F16, 2=F32, 3=MLX_Q8, 4=MLX_Q4
    uint  group_size;   // 64 for MLX Q8/Q4
    uint  scale_dtype;  // 0=BF16, 1=F16, 2=F32
    uint  has_bias;     // 0 or 1
    uint  bias_dtype;   // 0=BF16, 1=F16, 2=F32
    float res_scale;    // 0.0 => overwrite Y; >0.0 => Y += res_scale * out
};

// M == 1 fast simdgroup GEMV: 4 simdgroups (128 threads), 1 SG per output row -> 4 rows/TG.
kernel void cohere_linear_gemv(
    const device float*  X [[buffer(0)]],
    const device uchar*  W [[buffer(1)]],
    const device uchar*  S [[buffer(2)]],
    const device uchar*  B [[buffer(3)]],
    const device uchar*  bias [[buffer(4)]],
    device float*        Y [[buffer(5)]],
    constant CohereLinearParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = tgid * 4u + sg;
    if (n >= p.N) return;

    float acc = 0.0f;
    if (p.quant_kind == 3u) {
        const uint gs = p.group_size;
        const uint n_groups = (p.K + gs - 1u) / gs;
        const ulong row_w = ulong(n) * p.K;
        const ulong row_g = ulong(n) * n_groups;
        for (uint g = 0; g < n_groups; ++g) {
            const float sc = casr_ld_scalar(S, row_g + g, p.scale_dtype);
            const float bi = casr_ld_scalar(B, row_g + g, p.scale_dtype);
            const uint k0 = g * gs;
            const uint k_end = min(k0 + gs, p.K);
            float g_dot = 0.0f;
            float g_sum = 0.0f;
            for (uint k = k0 + lane; k < k_end; k += 32u) {
                const float xv = X[k];
                const float qv = float(W[row_w + k]);
                g_dot += xv * qv;
                g_sum += xv;
            }
            acc += g_dot * sc + g_sum * bi;
        }
    } else if (p.quant_kind == 4u) {
        const uint gs = p.group_size;
        const uint n_groups = (p.K + gs - 1u) / gs;
        const ulong row_w = ulong(n) * (p.K >> 1);
        const ulong row_g = ulong(n) * n_groups;
        for (uint g = 0; g < n_groups; ++g) {
            const float sc = casr_ld_scalar(S, row_g + g, p.scale_dtype);
            const float bi = casr_ld_scalar(B, row_g + g, p.scale_dtype);
            const uint k0 = g * gs;
            const uint k_end = min(k0 + gs, p.K);
            float g_dot = 0.0f;
            float g_sum = 0.0f;
            for (uint k = k0 + lane * 2u; k < k_end; k += 64u) {
                const uchar pk = W[row_w + (k >> 1)];
                const float x0 = X[k];
                g_dot += x0 * float(pk & 0xFu);
                g_sum += x0;
                if (k + 1u < k_end) {
                    const float x1 = X[k + 1u];
                    g_dot += x1 * float(pk >> 4u);
                    g_sum += x1;
                }
            }
            acc += g_dot * sc + g_sum * bi;
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            acc += X[k] * casr_ld_weight_elem(W, S, B, n, k, p.K, p.quant_kind, p.group_size, p.scale_dtype);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias) acc += casr_ld_scalar(bias, n, p.bias_dtype);
        if (p.res_scale > 0.0f) {
            Y[n] += p.res_scale * acc;
        } else {
            Y[n] = acc;
        }
    }
}

// M > 1 tiled simdgroup MMA GEMM: BM=32, BN=32, BK=32, 4 simdgroups (128 threads).
// Each SG computes a 16x16 output sub-tile (2x2 of 8x8 FP32 accumulators).
kernel void cohere_linear_gemm(
    const device float*  X [[buffer(0)]],
    const device uchar*  W [[buffer(1)]],
    const device uchar*  S [[buffer(2)]],
    const device uchar*  B [[buffer(3)]],
    const device uchar*  bias [[buffer(4)]],
    device float*        Y [[buffer(5)]],
    constant CohereLinearParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 16u;

    // 128 threads load 32x32 tile -> 8 elements per thread (row = tid / 4, col_base = (tid % 4) * 8)
    const uint r_loc = tid >> 2;         // 0..31
    const uint c_loc = (tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm = m0 + r_loc;
    const uint gn = n0 + r_loc;

    const uint gs = p.group_size;
    const uint n_groups = (p.quant_kind >= 3u) ? ((p.K + gs - 1u) / gs) : 1u;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        // Load A tile [32 x 32]
        if (gm < p.M) {
            const ulong x_base = ulong(gm) * p.K + k0 + c_loc;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                const uint gk = k0 + c_loc + j;
                sA[r_loc][c_loc + j] = (gk < p.K) ? clamp_f16(X[x_base + j]) : half(0.0h);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) sA[r_loc][c_loc + j] = half(0.0h);
        }

        // Load B tile [32 x 32] (row = output neuron gn, col = k)
        if (gn < p.N) {
            if (p.quant_kind == 3u) {
                const uint gk0 = k0 + c_loc;
                const uint g = gk0 / gs;
                const float sc = casr_ld_scalar(S, ulong(gn) * n_groups + g, p.scale_dtype);
                const float bi = casr_ld_scalar(B, ulong(gn) * n_groups + g, p.scale_dtype);
                const ulong w_base = ulong(gn) * p.K + gk0;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) {
                    const uint gk = gk0 + j;
                    sB[r_loc][c_loc + j] = (gk < p.K) ? clamp_f16(float(W[w_base + j]) * sc + bi) : half(0.0h);
                }
            } else if (p.quant_kind == 4u) {
                const uint gk0 = k0 + c_loc;
                const uint g = gk0 / gs;
                const float sc = casr_ld_scalar(S, ulong(gn) * n_groups + g, p.scale_dtype);
                const float bi = casr_ld_scalar(B, ulong(gn) * n_groups + g, p.scale_dtype);
                const ulong w_row = ulong(gn) * (p.K >> 1);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j += 2u) {
                    const uint gk = gk0 + j;
                    if (gk < p.K) {
                        const uchar pk = W[w_row + (gk >> 1)];
                        sB[r_loc][c_loc + j]      = clamp_f16(float(pk & 0xFu) * sc + bi);
                        sB[r_loc][c_loc + j + 1u] = (gk + 1u < p.K) ? clamp_f16(float(pk >> 4u) * sc + bi) : half(0.0h);
                    } else {
                        sB[r_loc][c_loc + j]      = half(0.0h);
                        sB[r_loc][c_loc + j + 1u] = half(0.0h);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) {
                    const uint gk = k0 + c_loc + j;
                    const float wv = (gk < p.K)
                        ? casr_ld_weight_elem(W, S, B, gn, gk, p.K, p.quant_kind, gs, p.scale_dtype)
                        : 0.0f;
                    sB[r_loc][c_loc + j] = clamp_f16(wv);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) sB[r_loc][c_loc + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sA[sg_m + 0u][ks], 36u);
            simdgroup_load(ma1, &sA[sg_m + 8u][ks], 36u);
            simdgroup_load(mb0, &sB[sg_n + 0u][ks], 36u, 0ul, /*transpose=*/true);
            simdgroup_load(mb1, &sB[sg_n + 8u][ks], 36u, 0ul, /*transpose=*/true);

            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse sA/sB memory via a 32x32 FP32 staging tile in threadgroup memory for clean bounds + bias + residual writeout
    threadgroup float sOut[32][36];
    simdgroup_store(acc[0][0], &sOut[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(acc[0][1], &sOut[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(acc[1][0], &sOut[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(acc[1][1], &sOut[sg_m + 8u][sg_n + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gm < p.M) {
        const ulong y_row = ulong(gm) * p.N;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            const uint col = c_loc + j;
            const uint gcol = n0 + col;
            if (gcol >= p.N) continue;
            float val = sOut[r_loc][col];
            if (p.has_bias) val += casr_ld_scalar(bias, gcol, p.bias_dtype);
            if (p.res_scale > 0.0f) {
                Y[y_row + gcol] += p.res_scale * val;
            } else {
                Y[y_row + gcol] = val;
            }
        }
    }
    (void)lane;
}

// ----------------------------------------------------------------------------
// 5. Row-wise RMSNorm: Y[t, d] = X[t, d] * rsqrt(mean(X[t]^2) + eps) * W[d]
// ----------------------------------------------------------------------------
struct CohereRmsNormParams {
    uint  T;
    uint  D;
    uint  w_dtype;
    float eps;
};

kernel void cohere_rmsnorm(
    const device float* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant CohereRmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.T) return;
    const device float* xr = X + ulong(tgid) * p.D;
    device float* yr = Y + ulong(tgid) * p.D;

    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        const float v = xr[d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    if (tid < 8u) tot = sm[tid];
    tot = simd_sum(tot);
    if (tid == 0u) sm[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sm[0];
    for (uint d = tid; d < p.D; d += 256u) {
        yr[d] = xr[d] * inv_rms * casr_ld_scalar(W, d, p.w_dtype);
    }
}

// ----------------------------------------------------------------------------
// 6. SwiGLU Elementwise: out[i] = silu(gate[i]) * up[i]
// ----------------------------------------------------------------------------
kernel void cohere_silu_mul(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = silu_f32(gate[gid]) * up[gid];
}

// ----------------------------------------------------------------------------
// 7. Per-Head RMSNorm + Optional NeoX Half-Split RoPE (in-place or copy)
//    X: [T, H * D] -> Y: [T, H * D] (at row offset dst_row_offset in Y for KV cache!)
// ----------------------------------------------------------------------------
struct CohereQkRopeParams {
    uint  T;
    uint  H;
    uint  D;
    uint  w_dtype;
    uint  apply_rope;
    uint  pos_offset;
    uint  dst_row_offset;
    float eps;
    float rope_theta;
};

kernel void cohere_qknorm_rope(
    const device float* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant CohereQkRopeParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = head, y = t
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.H || t >= p.T) return;

    const device float* src = X + (ulong(t) * p.H + h) * p.D;
    device float* dst = Y + (ulong(t + p.dst_row_offset) * p.H + h) * p.D;

    float ss = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        const float v = src[d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float inv_rms = rsqrt(ss / float(p.D) + p.eps);

    if (!p.apply_rope) {
        for (uint d = lane; d < p.D; d += 32u) {
            dst[d] = src[d] * inv_rms * casr_ld_scalar(W, d, p.w_dtype);
        }
        return;
    }

    const uint half_d = p.D >> 1;
    const float pos = float(t + p.pos_offset);
    for (uint i = lane; i < half_d; i += 32u) {
        const float x0 = src[i] * inv_rms * casr_ld_scalar(W, i, p.w_dtype);
        const float x1 = src[i + half_d] * inv_rms * casr_ld_scalar(W, i + half_d, p.w_dtype);
        const float freq = pow(p.rope_theta, -float(2u * i) / float(p.D));
        const float ang = pos * freq;
        const float ca = cos(ang);
        const float sa = sin(ang);
        dst[i]          = x0 * ca - x1 * sa;
        dst[i + half_d] = x1 * ca + x0 * sa;
    }
}

// ----------------------------------------------------------------------------
// 8. Exact Online-Softmax Scaled Dot-Product Attention (Bidirectional / Causal / GQA / Cross)
//    Q: [T_q, H_q, D], K: [T_k_cap, H_kv, D], V: [T_k_cap, H_kv, D], O: [T_q, H_q, D]
//    1 simdgroup (32 threads) per (t_q, h_q); D <= 160 (<= 5 floats per lane!)
// ----------------------------------------------------------------------------
struct CohereSdpaParams {
    uint  T_q;
    uint  valid_q;
    uint  valid_k;
    uint  H_q;
    uint  H_kv;
    uint  D;
    uint  is_causal;
    uint  pos_offset;
    float scale;
};

kernel void cohere_sdpa(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device float*       O [[buffer(3)]],
    constant CohereSdpaParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = h_q, y = t_q
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint hq = tgid.x;
    const uint tq = tgid.y;
    if (hq >= p.H_q || tq >= p.T_q) return;

    device float* o_ptr = O + (ulong(tq) * p.H_q + hq) * p.D;
    if (tq >= p.valid_q) {
        for (uint d = lane; d < p.D; d += 32u) o_ptr[d] = 0.0f;
        return;
    }

    const uint group = p.H_q / p.H_kv;
    const uint hkv = hq / group;
    const uint k_end = p.is_causal ? min(p.valid_k, p.pos_offset + tq + 1u) : p.valid_k;
    if (k_end == 0u) {
        for (uint d = lane; d < p.D; d += 32u) o_ptr[d] = 0.0f;
        return;
    }

    const device float* q_ptr = Q + (ulong(tq) * p.H_q + hq) * p.D;
    // Cache Q elements in registers (D <= 160 => max 5 per lane)
    float q_reg[6];
    float o_reg[6];
    const uint n_chunks = (p.D + 31u) >> 5;
    for (uint c = 0; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        q_reg[c] = (d < p.D) ? (q_ptr[d] * p.scale) : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint tk = 0; tk < k_end; ++tk) {
        const ulong kv_off = (ulong(tk) * p.H_kv + hkv) * p.D;
        const device float* k_ptr = K + kv_off;
        const device float* v_ptr = V + kv_off;

        float dot = 0.0f;
        for (uint c = 0; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.D) dot += q_reg[c] * k_ptr[d];
        }
        const float score = simd_sum(dot);
        const float m_new = max(m_i, score);
        const float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        l_i = l_i * alpha + beta;
        for (uint c = 0; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            const float vv = (d < p.D) ? v_ptr[d] : 0.0f;
            o_reg[c] = o_reg[c] * alpha + beta * vv;
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        if (d < p.D) o_ptr[d] = o_reg[c] * inv_l;
    }
}

// ----------------------------------------------------------------------------
// 9. Conformer Convolution Module: GLU + Valid Mask, then Depthwise Conv1d + BN + SiLU
// ----------------------------------------------------------------------------
struct CohereConvGluParams {
    uint T;
    uint H;
    uint valid_len;
};

kernel void cohere_conv_glu_mask(
    const device float* X [[buffer(0)]], // [T, 2*H]
    device float*       Y [[buffer(1)]], // [T, H]
    constant CohereConvGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // x = h, y = t
) {
    const uint h = gid.x;
    const uint t = gid.y;
    if (h >= p.H || t >= p.T) return;
    if (t >= p.valid_len) {
        Y[ulong(t) * p.H + h] = 0.0f;
        return;
    }
    const ulong base = ulong(t) * (2u * p.H);
    const float a = X[base + h];
    const float b = X[base + p.H + h];
    Y[ulong(t) * p.H + h] = a * sigmoid_f32(b);
}

struct CohereDwConv1dParams {
    uint T;
    uint H;
    uint K; // kernel_size = 9 (pad = 4)
    uint w_dtype;
};

kernel void cohere_depthwise_conv1d_bn_silu(
    const device float* X        [[buffer(0)]], // [T, H]
    const device uchar* W        [[buffer(1)]], // [H, K]
    const device uchar* B        [[buffer(2)]], // [H]
    const device float* bn_scale [[buffer(3)]], // [H] pre-folded w / sqrt(var + 1e-5)
    const device float* bn_shift [[buffer(4)]], // [H] pre-folded b - mean * scale
    device float*       Y        [[buffer(5)]], // [T, H]
    constant CohereDwConv1dParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]] // x = h, y = t
) {
    const uint h = gid.x;
    const uint t = gid.y;
    if (h >= p.H || t >= p.T) return;

    const int pad = int(p.K >> 1);
    float acc = casr_ld_scalar(B, h, p.w_dtype);
    const ulong w_base = ulong(h) * p.K;
    for (uint k = 0; k < p.K; ++k) {
        const int ti = int(t) + int(k) - pad;
        if (ti < 0 || ti >= int(p.T)) continue;
        acc += X[ulong(ti) * p.H + h] * casr_ld_scalar(W, w_base + k, p.w_dtype);
    }
    const float bn = acc * bn_scale[h] + bn_shift[h];
    Y[ulong(t) * p.H + h] = silu_f32(bn);
}

// ----------------------------------------------------------------------------
// 10. Token Embedding Lookup (BF16 / F16 / F32 / MLX Q8_G64 / MLX Q4_G64)
// ----------------------------------------------------------------------------
struct CohereEmbedParams {
    uint T;
    uint D;
    uint quant_kind;
    uint group_size;
    uint scale_dtype;
};

kernel void cohere_embed_lookup(
    const device int*   ids [[buffer(0)]],
    const device uchar* W   [[buffer(1)]],
    const device uchar* S   [[buffer(2)]],
    const device uchar* B   [[buffer(3)]],
    device float*       Y   [[buffer(4)]],
    constant CohereEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // x = d, y = t
) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    const uint row = uint(max(0, ids[t]));
    Y[ulong(t) * p.D + d] = casr_ld_weight_elem(W, S, B, row, d, p.D, p.quant_kind, p.group_size, p.scale_dtype);
}

// ----------------------------------------------------------------------------
// 11. Single-TG GPU Argmax over Vocab Logits (16384 floats -> 1 uint32 index)
// ----------------------------------------------------------------------------
kernel void cohere_argmax(
    const device float* logits [[buffer(0)]],
    device uint*        out_id [[buffer(1)]],
    constant uint&      vocab  [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < vocab; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Intra-simdgroup reduction
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    if (lane == 0u) {
        sm_v[sg] = best_v;
        sm_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sm_v[0];
        uint  fi = sm_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[s] > fv || (sm_v[s] == fv && sm_i[s] < fi)) {
                fv = sm_v[s];
                fi = sm_i[s];
            }
        }
        out_id[0] = fi;
    }
}
