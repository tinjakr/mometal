// Standalone verification & silicon benchmark suite for Apple9 Micro-LUT QTIP-256st (L=8) MoE
// (QtipMoeCache + QtipMoeEncoder + shaders/qtip_moe.metal).
//
// Verification Gate:
//   1. Exact 0-diff CPU vs GPU weight decode (max|diff| < 1e-6) for R = 2.0, 2.5, 3.0, 3.5
//      + exact Block-256 FWHT GPU vs CPU parity + Fisher-WF policy RAM ledger check.
//   2. Exact CPU vs GPU M=1 and M=8 grouped MoE (E=256, D=2048, I=512, top_k=8) covering:
//        - M=1 fused 4-dispatch path (serial & concurrent encoders)
//        - M=8 hybrid mix (cnt<=2 V4 SOA+LUT + cnt>=3 simdgroup_half8x8 MMA8+LUT)
//        - M=8 all-sparse (cnt<=2, n_dense==0) and all-dense (cnt==8, n_sparse==0)
//        - Full Qwen4 drop-in `encode_gu_dn_inject` (Q4 shared_down + HC=4 inject)
//      Checks max_rel_L2 < 5e-4 and bit-exact repeat determinism (memcmp == 0).
//   3. Real Qwen4-35B-A3B-4bit Layer 10 (256E) offline cache build -> atomic save -> warm <1 ms
//      MAP_SHARED reopen -> 0 bit diffs + exact weight rel-MSE vs Q4_G64 + GPU parity +
//      uncontended cold-DRAM M=1 & M=8 speedup vs Q4_G64!

#include "metal_ctx.hpp"
#include "qtip_moe_cache.hpp"
#include "safetensors.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

inline uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_to_f32(uint16_t u) {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

inline uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>(u >> 16u);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float cpu_silu(float x) {
    return (x > -80.0f) ? (x / (1.0f + std::exp(-x))) : 0.0f;
}

struct Metrics {
    double rel_l2  = 0.0;
    double cosine  = 0.0;
    double max_abs = 0.0;
};

Metrics compare_vec(const float* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0, dot = 0.0, gn = 0.0, rn = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i], d = g - r;
        num += d * d;
        den += r * r;
        dot += g * r;
        gn  += g * g;
        rn  += r * r;
        ma  = std::max(ma, std::abs(d));
    }
    Metrics m;
    m.rel_l2  = std::sqrt(num / std::max(den, 1e-30));
    m.cosine  = dot / std::sqrt(std::max(gn * rn, 1e-30));
    m.max_abs = ma;
    return m;
}

double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void pack_mlx_q4_g64(const float* W, uint32_t N, uint32_t K,
                     std::vector<uint32_t>& out_w,
                     std::vector<uint16_t>& out_s_bf16,
                     std::vector<uint16_t>& out_b_bf16,
                     std::vector<float>* out_dequant = nullptr) {
    const uint32_t KW = K / 8u;
    const uint32_t G  = K / 64u;
    out_w.assign(static_cast<size_t>(N) * KW, 0u);
    out_s_bf16.assign(static_cast<size_t>(N) * G, 0u);
    out_b_bf16.assign(static_cast<size_t>(N) * G, 0u);
    if (out_dequant) out_dequant->assign(static_cast<size_t>(N) * K, 0.0f);

    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t g = 0u; g < G; ++g) {
            const float* src = W + static_cast<size_t>(r) * K + g * 64u;
            float mn = src[0], mx = src[0];
            for (uint32_t i = 1u; i < 64u; ++i) {
                mn = std::min(mn, src[i]);
                mx = std::max(mx, src[i]);
            }
            const float sc_raw = (mx - mn > 1e-8f) ? ((mx - mn) / 15.0f) : 1e-6f;
            const uint16_t sb = f32_to_bf16(sc_raw);
            const uint16_t bb = f32_to_bf16(mn);
            out_s_bf16[static_cast<size_t>(r) * G + g] = sb;
            out_b_bf16[static_cast<size_t>(r) * G + g] = bb;
            const float sc = bf16_to_f32(sb);
            const float bi = bf16_to_f32(bb);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                uint32_t u = 0u;
                for (uint32_t ni = 0u; ni < 8u; ++ni) {
                    const uint32_t idx = wi * 8u + ni;
                    int q = static_cast<int>(std::lround((src[idx] - bi) * inv_sc));
                    q = std::clamp(q, 0, 15);
                    u |= (static_cast<uint32_t>(q) << (ni * 4u));
                    if (out_dequant) {
                        (*out_dequant)[static_cast<size_t>(r) * K + g * 64u + idx] = static_cast<float>(q) * sc + bi;
                    }
                }
                out_w[static_cast<size_t>(r) * KW + g * 8u + wi] = u;
            }
        }
    }
}

void dequant_q4_g64_tv_expert(const mi::TensorView& w_tv, const mi::TensorView& s_tv, const mi::TensorView& b_tv,
                              uint32_t e, uint32_t N, uint32_t K, std::vector<float>& out) {
    out.resize(static_cast<size_t>(N) * K);
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)w_tv.buffer contents]) + w_tv.offset;
    const uint8_t* s_base = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)s_tv.buffer contents]) + s_tv.offset;
    const uint8_t* b_base = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)b_tv.buffer contents]) + b_tv.offset;
    const bool is_f16 = (s_tv.dtype == mi::DType::F16);

    const size_t ew_off = static_cast<size_t>(e) * N * KW * 4u;
    const size_t es_off = static_cast<size_t>(e) * N * G * 2u;
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t g = 0u; g < G; ++g) {
            uint16_t sraw = 0, braw = 0;
            const size_t soff = es_off + (static_cast<size_t>(r) * G + g) * 2u;
            std::memcpy(&sraw, s_base + soff, 2);
            std::memcpy(&braw, b_base + soff, 2);
            const float sc = is_f16 ? f16_to_f32(sraw) : bf16_to_f32(sraw);
            const float bi = is_f16 ? f16_to_f32(braw) : bf16_to_f32(braw);
            for (uint32_t wi = 0u; wi < 8u; ++wi) {
                uint32_t u = 0u;
                std::memcpy(&u, w_base + ew_off + (static_cast<size_t>(r) * KW + g * 8u + wi) * 4u, 4);
                float* d8 = out.data() + static_cast<size_t>(r) * K + g * 64u + wi * 8u;
                for (uint32_t ni = 0u; ni < 8u; ++ni) {
                    d8[ni] = static_cast<float>((u >> (ni * 4u)) & 15u) * sc + bi;
                }
            }
        }
    }
}

// Inline apples-to-apples Q4_G64 MoE Metal kernels (exact #59 Q4_G64 M=1 GEMV + M=8 simdgroup_half8x8 MMA)
// for honest uncontended cold-DRAM speedup measurement against QtipMoeEncoder on real Qwen4 Layer 10!
const char* kQ4MoeBenchMetal = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Q4MoeP { uint E, D, I, M, top_k, pad0, pad1, pad2; };
struct Q4Item { uint expert_id, slot_off, tok_count, pad0; };

inline uint ld_u32u(const device uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}
inline uint4 ld_u16bu(const device uchar* p) {
    return uint4(ld_u32u(p), ld_u32u(p + 4u), ld_u32u(p + 8u), ld_u32u(p + 12u));
}
inline float ld_bf16u(const device uchar* p) {
    return as_type<float>((uint(p[0]) | (uint(p[1]) << 8u)) << 16u);
}
inline float q4_dot32_f16(uint4 uq, const thread half4* xv) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        const uint u = ws[t];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        a0 = fma(float4(h0.x, h1.x, h2.x, h3.x), float4(xv[2u * t]), a0);
        a1 = fma(float4(h0.y, h1.y, h2.y, h3.y), float4(xv[2u * t + 1u]), a1);
    }
    const float4 s = a0 + a1;
    return (s.x + s.y) + (s.z + s.w);
}
inline float q4_silu(float x) { return (x > -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f; }

// Q4_G64 M=1 Fused Gate+Up+SwiGLU: Grid (I/4, top_k, 1), TG (128, 1, 1) (matches qwen4 f_gu1!)
kernel void q4_m1_gu(
    const device uchar* GW [[buffer(0)]], const device uchar* GS [[buffer(1)]], const device uchar* GB [[buffer(2)]],
    const device uchar* UW [[buffer(3)]], const device uchar* US [[buffer(4)]], const device uchar* UB [[buffer(5)]],
    const device half*  X  [[buffer(6)]], const device uint* EIDS [[buffer(7)]],
    device half*        MID [[buffer(8)]], constant Q4MoeP& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.x * 4u + sg;
    const uint slot = tgid.y;
    if (row >= p.I || slot >= p.top_k) return;
    const uint e = EIDS[slot];
    const uint KW4 = p.D >> 5u, KG = p.D >> 6u;
    const ulong ro = ulong(e) * p.I + row;
    float ga = 0.0f, ua = 0.0f;
    for (uint w4 = lane; w4 < KW4; w4 += 32u) {
        const uint k0 = w4 << 5u, g = w4 >> 1u;
        half4 xv[8]; float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 v = xp[j]; xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        const ulong woff = (ro * KW4 + w4) * 16ul;
        const ulong soff = (ro * KG + g) * 2ul;
        ga = fma(ld_bf16u(GS + soff), q4_dot32_f16(ld_u16bu(GW + woff), xv), fma(ld_bf16u(GB + soff), xs, ga));
        ua = fma(ld_bf16u(US + soff), q4_dot32_f16(ld_u16bu(UW + woff), xv), fma(ld_bf16u(UB + soff), xs, ua));
    }
    const float gv = simd_sum(ga), uv = simd_sum(ua);
    if (lane == 0u) MID[ulong(slot) * p.I + row] = half(clamp(q4_silu(gv) * uv, -65504.0f, 65504.0f));
}

// Q4_G64 M=1 Fused Down + Weighted Sum: Grid (D/4, 1, 1), TG (128, 1, 1)
kernel void q4_m1_dn(
    const device uchar* DW [[buffer(0)]], const device uchar* DS [[buffer(1)]], const device uchar* DB [[buffer(2)]],
    const device half*  MID [[buffer(3)]], const device uint* EIDS [[buffer(4)]], const device float* EWTS [[buffer(5)]],
    device float*       Y   [[buffer(6)]], constant Q4MoeP& p [[buffer(7)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid_x * 4u + sg;
    if (row >= p.D) return;
    const uint KW4 = p.I >> 5u, KG = p.I >> 6u;
    float y_acc = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const uint e = EIDS[j];
        const ulong ro = ulong(e) * p.D + row;
        float acc = 0.0f;
        if (lane < KW4) {
            const uint k0 = lane << 5u, g = lane >> 1u;
            half4 xv[8]; float xs = 0.0f;
            const device half4* xp = (const device half4*)(MID + ulong(j) * p.I + k0);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) {
                const half4 v = xp[t]; xv[t] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            const ulong woff = (ro * KW4 + lane) * 16ul;
            const ulong soff = (ro * KG + g) * 2ul;
            acc = fma(ld_bf16u(DS + soff), q4_dot32_f16(ld_u16bu(DW + woff), xv), ld_bf16u(DB + soff) * xs);
        }
        const float dv = simd_sum(acc);
        y_acc = fma(EWTS[j], dv, y_acc);
    }
    if (lane == 0u) Y[row] = y_acc;
}

// Q4_G64 M=8 Grouped MMA (matches #59 q4_g64_moe_grouped ref!): Grid (N/128, n_items, 1), TG (128, 1, 1)
kernel void q4_m8_gu_mma(
    const device uchar*  GW [[buffer(0)]], const device uchar* GS [[buffer(1)]], const device uchar* GB [[buffer(2)]],
    const device uchar*  UW [[buffer(3)]], const device uchar* US [[buffer(4)]], const device uchar* UB [[buffer(5)]],
    const device half*   X  [[buffer(6)]], const device Q4Item* items [[buffer(7)]], const device uint* sorted [[buffer(8)]],
    device half*         MID [[buffer(9)]], constant Q4MoeP& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.I, K = p.D, KW4 = K >> 5u, KG = K >> 6u;
    const Q4Item it = items[tgid.y];
    const uint e = it.expert_id, p0 = it.slot_off, cnt = it.tok_count;
    constexpr uint BK = 32u, BN = 128u;
    const uint n0 = tgid.x * BN, wrow = n0 + tid;
    threadgroup half sA[8][BK];
    threadgroup half sB[BN][BK];
    threadgroup float sG[8][BN];
    simdgroup_float8x8 acc_g[4], acc_u[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        acc_g[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = (ar < cnt);
    const uint sl_a = aok ? sorted[p0 + ar] : 0u;
    const device half* ap = X + ulong(sl_a / p.top_k) * K + ac;
    const ulong ro = ulong(e) * N + wrow;

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        if (ar < 8u) *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
        const uint w4 = k0 >> 5u, g = k0 >> 6u;
        const ulong woff = (ro * KW4 + w4) * 16ul, soff = (ro * KG + g) * 2ul;
        // Gate decode -> sB
        {
            const uint4 uq = ld_u16bu(GW + woff);
            const half2 sc2 = half2(half(ld_bf16u(GS + soff))), bi2 = half2(half(ld_bf16u(GB + soff)));
            threadgroup half4* dst = (threadgroup half4*)(&sB[tid][0]);
            const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = ws[w];
                const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                dst[2u * w] = half4(h0.x, h1.x, h2.x, h3.x); dst[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a; simdgroup_load(a, &sA[0][kk], BK);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 b; simdgroup_load(b, &sB[sg * 32u + j * 8u][kk], BK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g[j], a, b, acc_g[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Up decode -> sB
        {
            const uint4 uq = ld_u16bu(UW + woff);
            const half2 sc2 = half2(half(ld_bf16u(US + soff))), bi2 = half2(half(ld_bf16u(UB + soff)));
            threadgroup half4* dst = (threadgroup half4*)(&sB[tid][0]);
            const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = ws[w];
                const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
                dst[2u * w] = half4(h0.x, h1.x, h2.x, h3.x); dst[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a; simdgroup_load(a, &sA[0][kk], BK);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 b; simdgroup_load(b, &sB[sg * 32u + j * 8u][kk], BK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_u[j], a, b, acc_u[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc_g[j], &sG[0][sg * 32u + j * 8u], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sU[8][BN];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc_u[j], &sU[0][sg * 32u + j * 8u], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < cnt; ++m) {
        const uint sl = sorted[p0 + m];
        MID[ulong(sl) * N + wrow] = half(clamp(q4_silu(sG[m][tid]) * sU[m][tid], -65504.0f, 65504.0f));
    }
}

kernel void q4_m8_dn_mma(
    const device uchar*  DW [[buffer(0)]], const device uchar* DS [[buffer(1)]], const device uchar* DB [[buffer(2)]],
    const device half*   MID [[buffer(3)]], const device Q4Item* items [[buffer(4)]], const device uint* sorted [[buffer(5)]],
    device float*        SLOTS [[buffer(6)]], constant Q4MoeP& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.D, K = p.I, KW4 = K >> 5u, KG = K >> 6u;
    const Q4Item it = items[tgid.y];
    const uint e = it.expert_id, p0 = it.slot_off, cnt = it.tok_count;
    constexpr uint BK = 32u, BN = 128u;
    const uint n0 = tgid.x * BN, wrow = n0 + tid;
    threadgroup half sA[8][BK];
    threadgroup half sB[BN][BK];
    threadgroup float sO[8][BN];
    simdgroup_float8x8 acc[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint ar = tid >> 2u, ac = (tid & 3u) * 8u;
    const bool aok = (ar < cnt);
    const uint sl_a = aok ? sorted[p0 + ar] : 0u;
    const device half* ap = MID + ulong(sl_a) * K + ac;
    const ulong ro = ulong(e) * N + wrow;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        if (ar < 8u) *(threadgroup uint4*)(&sA[ar][ac]) = aok ? *(const device uint4*)(ap + k0) : uint4(0u);
        const uint w4 = k0 >> 5u, g = k0 >> 6u;
        const ulong woff = (ro * KW4 + w4) * 16ul, soff = (ro * KG + g) * 2ul;
        const uint4 uq = ld_u16bu(DW + woff);
        const half2 sc2 = half2(half(ld_bf16u(DS + soff))), bi2 = half2(half(ld_bf16u(DB + soff)));
        threadgroup half4* dst = (threadgroup half4*)(&sB[tid][0]);
        const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            const uint u = ws[w];
            const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
            const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc2, bi2);
            dst[2u * w] = half4(h0.x, h1.x, h2.x, h3.x); dst[2u * w + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a; simdgroup_load(a, &sA[0][kk], BK);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 b; simdgroup_load(b, &sB[sg * 32u + j * 8u][kk], BK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[j], &sO[0][sg * 32u + j * 8u], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < cnt; ++m) {
        const uint sl = sorted[p0 + m];
        SLOTS[ulong(sl) * N + wrow] = sO[m][tid];
    }
}

kernel void q4_m8_reduce(
    const device float* SLOTS [[buffer(0)]], const device float* EWTS [[buffer(1)]],
    device float* Y [[buffer(2)]], constant Q4MoeP& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x * 32u + lane, m = tgid.y;
    if (m >= p.M || row >= p.D) return;
    float a = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        const ulong sl = ulong(m) * p.top_k + j;
        a = fma(EWTS[sl], SLOTS[sl * p.D + row], a);
    }
    Y[ulong(m) * p.D + row] = a;
}
)METAL";

struct Q4MoeP { uint32_t E, D, I, M, top_k, pad0, pad1, pad2; };
struct Q4Item { uint32_t expert_id, slot_off, tok_count, pad0; };

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string shader_dir = (argc > 1) ? argv[1] : "shaders";
        std::string model_dir;
        if (argc > 2) {
            model_dir = argv[2];
        } else if (const char* env_q4 = std::getenv("MOMETAL_QWEN4_MODEL"); env_q4 && env_q4[0]) {
            model_dir = env_q4;
        } else if (const char* env_m = std::getenv("MOMETAL_MODELS_DIR"); env_m && env_m[0]) {
            model_dir = std::string(env_m) + "/Qwen4-35B-A3B-4bit";
        } else if (const char* home = std::getenv("HOME"); home && home[0]) {
            model_dir = std::string(home) + "/Models/Qwen4-35B-A3B-4bit";
        }

        mi::MetalContext ctx;
        std::printf("=== Apple9 QTIP-256st (L=8) MoE Verification Suite (Device: %s) ===\n",
                    ctx.device_name().c_str());

        constexpr uint32_t E     = 256u;
        constexpr uint32_t D     = 2048u;
        constexpr uint32_t I     = 512u;
        constexpr uint32_t TOP_K = 8u;
        constexpr uint32_t HC    = 4u;
        constexpr uint32_t MAX_M = 512u;

        mi::QtipMoeEncoder qenc;
        if (!qenc.init(ctx, shader_dir, E, D, I, TOP_K, HC, MAX_M)) {
            std::fprintf(stderr, "FAIL: QtipMoeEncoder::init failed (shader_dir=%s)\n", shader_dir.c_str());
            return 1;
        }
        if (qenc.mtl_buffers().size() != 10u || qenc.scratch_buffers().size() != 10u) {
            std::fprintf(stderr, "FAIL: unexpected mtl_buffers/scratch_buffers count (%zu)\n",
                         qenc.mtl_buffers().size());
            return 1;
        }

        std::mt19937 rng(20261214);
        std::normal_distribution<float> nd(0.0f, 0.04f);

        // ====================================================================
        // PART 0: Fisher-WF Policy Ledger & Block-256 FWHT GPU vs CPU Parity
        // ====================================================================
        std::printf("\n--- PART 0: Policy Ledger & Block-256 FWHT Parity ---\n");
        {
            auto check_policy = [](mi::QtipMoeMode mode, double exp_bpw_lo, double exp_bpw_hi) -> bool {
                auto specs = mi::QtipMoeCache::build_qwen4_specs(mode, 40u, 256u, 2048u, 512u);
                if (specs.size() != 40u) return false;
                double bpw_sum = 0.0;
                uint32_t n_q4 = 0u, n_qtip = 0u;
                for (const auto& sp : specs) {
                    if (sp.rate == mi::QtipRate::NativeQ4) {
                        ++n_q4;
                        bpw_sum += 4.5;
                    } else {
                        ++n_qtip;
                        const double b_gu = mi::qtip_effective_bpw(sp.rate, sp.D);
                        const double b_dn = mi::qtip_effective_bpw(sp.rate, sp.I);
                        bpw_sum += (2.0 * b_gu + b_dn) / 3.0;
                    }
                }
                const double avg_bpw = bpw_sum / 40.0;
                const double q4_gb = 32.21225472e9 * 4.5 / 8.0 / 1e9;
                const double qt_gb = 32.21225472e9 * avg_bpw / 8.0 / 1e9;
                std::printf("  [PASS] Policy %-8s | Q4=%u QTIP=%u | avg_bpw=%.3f | MoE RAM=%.2f GB (saved -%.2f GB)\n",
                            mi::qtip_moe_mode_name(mode), n_q4, n_qtip, avg_bpw, qt_gb, q4_gb - qt_gb);
                return avg_bpw >= exp_bpw_lo && avg_bpw <= exp_bpw_hi;
            };
            if (!check_policy(mi::QtipMoeMode::FisherC, 3.19, 3.22) ||
                !check_policy(mi::QtipMoeMode::FisherA, 2.78, 2.81) ||
                !check_policy(mi::QtipMoeMode::FisherE, 3.14, 3.17)) {
                std::fprintf(stderr, "FAIL: Fisher-WF policy bpw out of expected range\n");
                return 1;
            }

            // Block-256 FWHT GPU vs CPU parity (M=8, K=2048)
            constexpr uint32_t FR = 8u, FK = 2048u, FSEED = 777123u;
            std::vector<uint16_t> x_in_h(FR * FK);
            std::vector<float>    x_in_f(FR * FK);
            for (size_t i = 0; i < FR * FK; ++i) {
                x_in_h[i] = f32_to_f16(nd(rng) * 20.0f);
                x_in_f[i] = f16_to_f32(x_in_h[i]);
            }
            std::vector<float> x_cpu(FR * FK), x_roundtrip(FR * FK);
            mi::QtipMoeCache::fwht256_rows_f32(x_in_f.data(), x_cpu.data(), FR, FK, FSEED);
            mi::QtipMoeCache::ifwht256_rows_f32(x_cpu.data(), x_roundtrip.data(), FR, FK, FSEED);
            const Metrics m_rt = compare_vec(x_roundtrip.data(), x_in_f.data(), FR * FK);

            id<MTLBuffer> b_in  = ctx.alloc_shared_copy(x_in_h.data(), x_in_h.size() * 2u);
            id<MTLBuffer> b_out = ctx.alloc_shared(x_in_h.size() * 2u);
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            qenc.encode_fwht256(enc, b_in, b_out, FR, FK, FSEED);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mi::MetalContext::check_command_buffer(cb, "fwht256");

            const uint16_t* gp = static_cast<const uint16_t*>([b_out contents]);
            std::vector<float> x_gpu(FR * FK);
            for (size_t i = 0; i < FR * FK; ++i) x_gpu[i] = f16_to_f32(gp[i]);
            const Metrics m_fw = compare_vec(x_gpu.data(), x_cpu.data(), FR * FK);
            std::printf("  [PASS] qtip_fwht256_f16 | GPU vs CPU rel_L2=%.2e max=%.2e | CPU iFWHT(FWHT) err=%.2e\n",
                        m_fw.rel_l2, m_fw.max_abs, m_rt.rel_l2);
            if (m_fw.rel_l2 > 5e-4 || m_rt.rel_l2 > 1e-6) {
                std::fprintf(stderr, "FAIL: Block-256 FWHT parity failed\n");
                return 1;
            }
        }

        // ====================================================================
        // PART 1: Exact 0-Diff CPU vs GPU Weight Decode (R = 2.0, 2.5, 3.0, 3.5)
        // ====================================================================
        std::printf("\n--- PART 1: Exact 0-Diff CPU vs GPU Weight Decode (R = 2.0, 2.5, 3.0, 3.5) ---\n");
        {
            constexpr uint32_t DN = 512u, DK = 2048u;
            std::vector<float> W_raw(static_cast<size_t>(DN) * DK);
            double w_energy = 0.0;
            for (float& w : W_raw) {
                w = nd(rng);
                w_energy += static_cast<double>(w) * w;
            }
            id<MTLBuffer> b_wout = ctx.alloc_shared(static_cast<size_t>(DN) * DK * sizeof(float));

            const mi::QtipRate rates[4] = {mi::QtipRate::R20, mi::QtipRate::R25, mi::QtipRate::R30, mi::QtipRate::R35};
            for (mi::QtipRate rate : rates) {
                std::vector<uint32_t> pay;
                std::vector<uint8_t>  tail;
                std::vector<uint16_t> sc;
                std::vector<float>    W_enc_rot;
                mi::QtipMoeCache::encode_matrix_f32(W_raw.data(), DN, DK, rate, 4242u, /*apply_fwht=*/true,
                                                    pay, tail, sc, &W_enc_rot);

                std::vector<float> W_cpu_rot(static_cast<size_t>(DN) * DK);
                mi::QtipMoeCache::decode_matrix_f32(pay.data(), tail.data(), sc.data(), DN, DK, rate, W_cpu_rot.data());
                const Metrics m_enc_dec = compare_vec(W_cpu_rot.data(), W_enc_rot.data(), W_cpu_rot.size());

                // Weight-space rel-MSE vs original W_raw
                std::vector<float> W_unrot(static_cast<size_t>(DN) * DK);
                mi::QtipMoeCache::decode_matrix_unrotated_f32(pay.data(), tail.data(), sc.data(),
                                                              DN, DK, rate, 4242u, W_unrot.data());
                double mse_num = 0.0;
                for (size_t i = 0; i < W_raw.size(); ++i) {
                    const double d = static_cast<double>(W_raw[i]) - static_cast<double>(W_unrot[i]);
                    mse_num += d * d;
                }
                const double rel_mse = mse_num / w_energy;

                // GPU decode via encode_dequant_verify
                mi::QtipProjView pv;
                pv.pay.buffer    = ctx.alloc_shared_copy(pay.data(),  pay.size()  * 4u);
                pv.tail.buffer   = ctx.alloc_shared_copy(tail.data(), tail.size());
                pv.scales.buffer = ctx.alloc_shared_copy(sc.data(),   sc.size()   * 2u);
                pv.pay.nbytes    = pay.size()  * 4u;
                pv.tail.nbytes   = tail.size();
                pv.scales.nbytes = sc.size()   * 2u;
                pv.N = DN; pv.K = DK;

                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                qenc.encode_dequant_verify(enc, pv, rate, /*expert_idx=*/0u, b_wout);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                mi::MetalContext::check_command_buffer(cb, "dequant_verify");

                const float* W_gpu = static_cast<const float*>([b_wout contents]);
                const Metrics m_gpu = compare_vec(W_gpu, W_cpu_rot.data(), W_cpu_rot.size());
                std::printf("  [PASS] Rate %-3s (%.3fb) | GPU vs CPU max|diff|=%.2e | enc==dec max=%.2e | N(0,1) w_MSE=%.5f\n",
                            mi::qtip_rate_name(rate), mi::qtip_effective_bpw(rate, DK),
                            m_gpu.max_abs, m_enc_dec.max_abs, rel_mse);
                if (m_gpu.max_abs >= 1e-6 || m_enc_dec.max_abs >= 1e-6) {
                    std::fprintf(stderr, "FAIL: weight decode diff >= 1e-6 for rate %s\n", mi::qtip_rate_name(rate));
                    return 1;
                }
            }
        }

        // ====================================================================
        // PART 2: Full-Geometry (E=256, D=2048, I=512, top_k=8) M=1 & M=8 MoE
        //         Parity (SOA cnt<=2 + MMA8 cnt>=3 + Inject + Determinism)
        // ====================================================================
        std::printf("\n--- PART 2: Full-Geometry (E=256, D=2048, I=512, top_k=8) M=1 & M=8 Grouped MoE Parity ---\n");
        {
            // Routing scenarios exercising every single code path across full E=256 expert ID range!
            struct RouteCase {
                const char* name;
                uint32_t M;
                std::vector<uint32_t> eids; // [M * TOP_K]
                bool concurrent;
                bool expect_sparse;
                bool expect_dense;
            };
            // M=1 case (8 distinct experts across 0..255)
            std::vector<uint32_t> e_m1 = {0u, 37u, 64u, 111u, 128u, 191u, 223u, 255u};
            // M=8 hybrid mix: expert 0 hit 5x (dense), expert 128 hit 4x (dense), expert 255 hit 3x (dense),
            // experts 10..17 hit 2x (sparse cnt=2), remaining 36 slots hit 1x (sparse cnt=1) -> exact 64 slots!
            std::vector<uint32_t> e_m8_hybrid(8u * TOP_K);
            {
                std::vector<uint32_t> pool;
                for (int i = 0; i < 5; ++i) pool.push_back(0u);
                for (int i = 0; i < 4; ++i) pool.push_back(128u);
                for (int i = 0; i < 3; ++i) pool.push_back(255u);
                for (uint32_t k = 0; k < 8u; ++k) { pool.push_back(10u + k); pool.push_back(10u + k); }
                for (uint32_t k = 0; k < 36u; ++k) pool.push_back(150u + k);
                // Distribute across 8 tokens so every token has 8 distinct expert IDs!
                for (uint32_t m = 0u; m < 8u; ++m) {
                    for (uint32_t j = 0u; j < TOP_K; ++j) {
                        e_m8_hybrid[m * TOP_K + j] = pool[j * 8u + m];
                    }
                }
            }
            // M=8 all-sparse (cnt <= 2, n_dense == 0)
            std::vector<uint32_t> e_m8_sparse(8u * TOP_K);
            for (uint32_t m = 0u; m < 8u; ++m)
                for (uint32_t j = 0u; j < TOP_K; ++j)
                    e_m8_sparse[m * TOP_K + j] = (m / 2u) * 16u + j; // every expert hit exactly 2x or 1x!
            // Wait: m/2 in {0,1,2,3}, so each expert hit exactly 2x -> 32 experts x cnt=2 -> n_sparse=32, n_dense=0!

            // M=8 all-dense (every expert hit 8x -> n_sparse == 0, n_dense == 8!)
            std::vector<uint32_t> e_m8_dense(8u * TOP_K);
            for (uint32_t m = 0u; m < 8u; ++m)
                for (uint32_t j = 0u; j < TOP_K; ++j)
                    e_m8_dense[m * TOP_K + j] = e_m1[j];

            const std::vector<RouteCase> cases = {
                {"M1-fused-serial",   1u, e_m1,        false, false, false},
                {"M1-fused-concur",   1u, e_m1,        true,  false, false},
                {"M8-hybrid-SOA+MMA", 8u, e_m8_hybrid, true,  true,  true},
                {"M8-all-sparse",     8u, e_m8_sparse, true,  true,  false},
                {"M8-all-dense-MMA8", 8u, e_m8_dense,  true,  false, true},
            };

            // Collect unique expert IDs touched across all cases (~76 out of 256)
            std::set<uint32_t> active_experts;
            for (const auto& rc : cases) for (uint32_t e : rc.eids) active_experts.insert(e);

            // Synthesize FP32 weights ONLY for active_experts (keeps test fast while using full E=256 table!)
            std::unordered_map<uint32_t, std::vector<float>> wg_raw, wu_raw, wd_raw;
            for (uint32_t e : active_experts) {
                auto& g = wg_raw[e]; g.resize(static_cast<size_t>(I) * D);
                auto& u = wu_raw[e]; u.resize(static_cast<size_t>(I) * D);
                auto& d = wd_raw[e]; d.resize(static_cast<size_t>(D) * I);
                for (float& v : g) v = nd(rng);
                for (float& v : u) v = nd(rng);
                for (float& v : d) v = nd(rng);
            }

            // Shared expert Q4_G64 down_proj [D, I] with deliberate +6B unaligned offset for encode_gu_dn_inject test!
            std::vector<float> W_sh_dn(static_cast<size_t>(D) * I);
            for (float& v : W_sh_dn) v = nd(rng);
            std::vector<uint32_t> sh_w; std::vector<uint16_t> sh_s, sh_b; std::vector<float> W_sh_deq;
            pack_mlx_q4_g64(W_sh_dn.data(), D, I, sh_w, sh_s, sh_b, &W_sh_deq);
            auto mk_off_tv = [&](const void* data, size_t bytes, mi::DType dt, size_t off) -> mi::TensorView {
                id<MTLBuffer> b = ctx.alloc_shared(bytes + off + 16u);
                uint8_t* p = reinterpret_cast<uint8_t*>([b contents]);
                std::memset(p, 0xA5, off);
                std::memcpy(p + off, data, bytes);
                mi::TensorView tv; tv.buffer = b; tv.offset = off; tv.nbytes = bytes; tv.dtype = dt;
                return tv;
            };
            mi::TensorView sh_dn_w = mk_off_tv(sh_w.data(), sh_w.size() * 4u, mi::DType::U32,  6u);
            mi::TensorView sh_dn_s = mk_off_tv(sh_s.data(), sh_s.size() * 2u, mi::DType::BF16, 2u);
            mi::TensorView sh_dn_b = mk_off_tv(sh_b.data(), sh_b.size() * 2u, mi::DType::BF16, 2u);

            // Test rates R=2.0, R=2.5, R=3.0 (plus R=3.5 on M1 + M8-hybrid!)
            const mi::QtipRate test_rates[4] = {mi::QtipRate::R20, mi::QtipRate::R25, mi::QtipRate::R30, mi::QtipRate::R35};
            for (mi::QtipRate rate : test_rates) {
                uint32_t B = 0u, V = 0u, pay_u32 = 0u, n_edges = 0u;
                mi::qtip_rate_params(rate, B, V, pay_u32, n_edges);

                const size_t gu_pay_exp  = static_cast<size_t>(I) * (D / 256u) * pay_u32;
                const size_t gu_tail_exp = static_cast<size_t>(I) * (D / 256u);
                const size_t dn_pay_exp  = static_cast<size_t>(D) * (I / 256u) * pay_u32;
                const size_t dn_tail_exp = static_cast<size_t>(D) * (I / 256u);

                // Allocate full E=256 Metal buffers so full 64-bit expert stride math is exercised!
                id<MTLBuffer> bg_pay = ctx.alloc_shared(static_cast<size_t>(E) * gu_pay_exp  * 4u);
                id<MTLBuffer> bg_tl  = ctx.alloc_shared(static_cast<size_t>(E) * gu_tail_exp);
                id<MTLBuffer> bg_sc  = ctx.alloc_shared(static_cast<size_t>(E) * I * 2u);
                id<MTLBuffer> bu_pay = ctx.alloc_shared(static_cast<size_t>(E) * gu_pay_exp  * 4u);
                id<MTLBuffer> bu_tl  = ctx.alloc_shared(static_cast<size_t>(E) * gu_tail_exp);
                id<MTLBuffer> bu_sc  = ctx.alloc_shared(static_cast<size_t>(E) * I * 2u);
                id<MTLBuffer> bd_pay = ctx.alloc_shared(static_cast<size_t>(E) * dn_pay_exp  * 4u);
                id<MTLBuffer> bd_tl  = ctx.alloc_shared(static_cast<size_t>(E) * dn_tail_exp);
                id<MTLBuffer> bd_sc  = ctx.alloc_shared(static_cast<size_t>(E) * D * 2u);

                constexpr uint32_t kSeedGu = 300101u;
                constexpr uint32_t kSeedDn = 300102u;

                // Encode active experts in parallel (and save exact rotated decoded weights for CPU reference!)
                std::vector<uint32_t> active_vec(active_experts.begin(), active_experts.end());
                std::unordered_map<uint32_t, std::vector<float>> wg_rot, wu_rot, wd_rot;
                for (uint32_t e : active_vec) {
                    wg_rot[e].resize(static_cast<size_t>(I) * D);
                    wu_rot[e].resize(static_cast<size_t>(I) * D);
                    wd_rot[e].resize(static_cast<size_t>(D) * I);
                }
                {
                    uint32_t* bg_p = static_cast<uint32_t*>([bg_pay contents]);
                    uint8_t*  bg_t = static_cast<uint8_t*>([bg_tl contents]);
                    uint16_t* bg_s = static_cast<uint16_t*>([bg_sc contents]);
                    uint32_t* bu_p = static_cast<uint32_t*>([bu_pay contents]);
                    uint8_t*  bu_t = static_cast<uint8_t*>([bu_tl contents]);
                    uint16_t* bu_s = static_cast<uint16_t*>([bu_sc contents]);
                    uint32_t* bd_p = static_cast<uint32_t*>([bd_pay contents]);
                    uint8_t*  bd_t = static_cast<uint8_t*>([bd_tl contents]);
                    uint16_t* bd_s = static_cast<uint16_t*>([bd_sc contents]);

                    std::atomic<size_t> next_i{0};
                    const unsigned nt = std::min<unsigned>(10u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
                    std::vector<std::thread> ths;
                    ths.reserve(nt);
                    for (unsigned ti = 0u; ti < nt; ++ti) {
                        ths.emplace_back([&]() {
                            std::vector<uint32_t> pay; std::vector<uint8_t> tail; std::vector<uint16_t> sc;
                            while (true) {
                                const size_t idx_e = next_i.fetch_add(1u, std::memory_order_relaxed);
                                if (idx_e >= active_vec.size()) break;
                                const uint32_t e = active_vec[idx_e];
                                mi::QtipMoeCache::encode_matrix_f32(wg_raw[e].data(), I, D, rate, kSeedGu, true, pay, tail, sc, &wg_rot[e]);
                                std::memcpy(bg_p + static_cast<size_t>(e) * gu_pay_exp,  pay.data(),  pay.size()  * 4u);
                                std::memcpy(bg_t + static_cast<size_t>(e) * gu_tail_exp, tail.data(), tail.size());
                                std::memcpy(bg_s + static_cast<size_t>(e) * I,           sc.data(),   sc.size()   * 2u);

                                mi::QtipMoeCache::encode_matrix_f32(wu_raw[e].data(), I, D, rate, kSeedGu, true, pay, tail, sc, &wu_rot[e]);
                                std::memcpy(bu_p + static_cast<size_t>(e) * gu_pay_exp,  pay.data(),  pay.size()  * 4u);
                                std::memcpy(bu_t + static_cast<size_t>(e) * gu_tail_exp, tail.data(), tail.size());
                                std::memcpy(bu_s + static_cast<size_t>(e) * I,           sc.data(),   sc.size()   * 2u);

                                mi::QtipMoeCache::encode_matrix_f32(wd_raw[e].data(), D, I, rate, kSeedDn, true, pay, tail, sc, &wd_rot[e]);
                                std::memcpy(bd_p + static_cast<size_t>(e) * dn_pay_exp,  pay.data(),  pay.size()  * 4u);
                                std::memcpy(bd_t + static_cast<size_t>(e) * dn_tail_exp, tail.data(), tail.size());
                                std::memcpy(bd_s + static_cast<size_t>(e) * D,           sc.data(),   sc.size()   * 2u);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                }

                mi::QtipMoeLayerView lv;
                lv.gate.pay.buffer = bg_pay; lv.gate.tail.buffer = bg_tl; lv.gate.scales.buffer = bg_sc; lv.gate.N = I; lv.gate.K = D;
                lv.up.pay.buffer   = bu_pay; lv.up.tail.buffer   = bu_tl; lv.up.scales.buffer   = bu_sc; lv.up.N   = I; lv.up.K   = D;
                lv.down.pay.buffer = bd_pay; lv.down.tail.buffer = bd_tl; lv.down.scales.buffer = bd_sc; lv.down.N = D; lv.down.K = I;
                lv.E = E; lv.D = D; lv.I = I; lv.rate = rate; lv.seed_gu = kSeedGu; lv.seed_dn = kSeedDn;

                for (const auto& rc : cases) {
                    const uint32_t M = rc.M;
                    std::vector<uint16_t> x_h(static_cast<size_t>(M) * D);
                    std::vector<float>    x_f(static_cast<size_t>(M) * D);
                    for (size_t i = 0; i < x_h.size(); ++i) {
                        x_h[i] = f32_to_f16(nd(rng) * 15.0f);
                        x_f[i] = f16_to_f32(x_h[i]);
                    }
                    std::vector<float> ewts(static_cast<size_t>(M) * TOP_K);
                    for (uint32_t m = 0u; m < M; ++m) {
                        float ws = 0.0f;
                        for (uint32_t j = 0u; j < TOP_K; ++j) {
                            ewts[m * TOP_K + j] = 0.1f + std::fabs(nd(rng)) * 10.0f;
                            ws += ewts[m * TOP_K + j];
                        }
                        for (uint32_t j = 0u; j < TOP_K; ++j) ewts[m * TOP_K + j] /= ws;
                    }

                    // Exact CPU QTIP reference (including FP16 activation boundaries X_rot and MID_rot)
                    std::vector<float> x_rot_cpu(static_cast<size_t>(M) * D);
                    mi::QtipMoeCache::fwht256_rows_f32(x_f.data(), x_rot_cpu.data(), M, D, kSeedGu);
                    for (float& v : x_rot_cpu) v = f16_to_f32(f32_to_f16(v));

                    std::vector<float> mid_cpu(static_cast<size_t>(M) * TOP_K * I);
                    for (uint32_t m = 0u; m < M; ++m) {
                        const float* xm = x_rot_cpu.data() + static_cast<size_t>(m) * D;
                        for (uint32_t j = 0u; j < TOP_K; ++j) {
                            const uint32_t slot = m * TOP_K + j;
                            const uint32_t e    = rc.eids[slot];
                            const float* Wg = wg_rot[e].data();
                            const float* Wu = wu_rot[e].data();
                            for (uint32_t r = 0u; r < I; ++r) {
                                double gv = 0.0, uv = 0.0;
                                const float* gr = Wg + static_cast<size_t>(r) * D;
                                const float* ur = Wu + static_cast<size_t>(r) * D;
                                for (uint32_t k = 0u; k < D; ++k) {
                                    gv += static_cast<double>(gr[k]) * xm[k];
                                    uv += static_cast<double>(ur[k]) * xm[k];
                                }
                                const float mv = std::clamp(cpu_silu(static_cast<float>(gv)) * static_cast<float>(uv), -65504.0f, 65504.0f);
                                mid_cpu[static_cast<size_t>(slot) * I + r] = f16_to_f32(f32_to_f16(mv));
                            }
                        }
                    }
                    std::vector<float> mid_rot_cpu(mid_cpu.size());
                    mi::QtipMoeCache::fwht256_rows_f32(mid_cpu.data(), mid_rot_cpu.data(), M * TOP_K, I, kSeedDn);
                    for (float& v : mid_rot_cpu) v = f16_to_f32(f32_to_f16(v));

                    std::vector<float> y_cpu(static_cast<size_t>(M) * D, 0.0f);
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t j = 0u; j < TOP_K; ++j) {
                            const uint32_t slot = m * TOP_K + j;
                            const uint32_t e    = rc.eids[slot];
                            const float    wt   = ewts[slot];
                            const float*   mr   = mid_rot_cpu.data() + static_cast<size_t>(slot) * I;
                            const float*   Wd   = wd_rot[e].data();
                            for (uint32_t r = 0u; r < D; ++r) {
                                double dv = 0.0;
                                const float* dr = Wd + static_cast<size_t>(r) * I;
                                for (uint32_t k = 0u; k < I; ++k) dv += static_cast<double>(dr[k]) * mr[k];
                                y_cpu[static_cast<size_t>(m) * D + r] += wt * static_cast<float>(dv);
                            }
                        }
                    }

                    // Run GPU twice to verify BOTH accuracy (< 5e-4) AND bit-exact repeat determinism (memcmp == 0)!
                    id<MTLBuffer> b_x   = ctx.alloc_shared_copy(x_h.data(), x_h.size() * 2u);
                    id<MTLBuffer> b_eid = ctx.alloc_shared_copy(rc.eids.data(), rc.eids.size() * 4u);
                    id<MTLBuffer> b_wt  = ctx.alloc_shared_copy(ewts.data(), ewts.size() * 4u);
                    id<MTLBuffer> b_y1  = ctx.alloc_shared(static_cast<size_t>(M) * D * 4u);
                    id<MTLBuffer> b_y2  = ctx.alloc_shared(static_cast<size_t>(M) * D * 4u);

                    auto dispatch_once = [&](id<MTLBuffer> out_b) {
                        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = rc.concurrent
                            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                            : [cb computeCommandEncoder];
                        qenc.encode_moe(enc, lv, b_x, b_eid, b_wt, M, out_b);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        mi::MetalContext::check_command_buffer(cb, rc.name);
                    };
                    dispatch_once(b_y1);
                    dispatch_once(b_y2);

                    const float* y1 = static_cast<const float*>([b_y1 contents]);
                    const float* y2 = static_cast<const float*>([b_y2 contents]);
                    const bool det_ok = (std::memcmp(y1, y2, static_cast<size_t>(M) * D * 4u) == 0);
                    const Metrics met = compare_vec(y1, y_cpu.data(), y_cpu.size());

                    uint32_t n_sp = 0u, n_dn = 0u;
                    if (M >= 2u) {
                        const uint32_t* bc = static_cast<const uint32_t*>([(id<MTLBuffer>)qenc.bucket_counts_buffer() contents]);
                        n_sp = bc[0]; n_dn = bc[1];
                        if ((rc.expect_sparse && n_sp == 0u) || (!rc.expect_sparse && n_sp != 0u) ||
                            (rc.expect_dense  && n_dn == 0u) || (!rc.expect_dense  && n_dn != 0u)) {
                            std::fprintf(stderr, "FAIL [%s %s]: bucket split mismatch (sparse=%u dense=%u)\n",
                                         mi::qtip_rate_name(rate), rc.name, n_sp, n_dn);
                            return 1;
                        }
                    }

                    std::printf("  [PASS] %-3s %-18s M=%u (sp=%2u dn=%2u) | rel_L2=%.2e cos=%.7f | det=%s\n",
                                mi::qtip_rate_name(rate), rc.name, M, n_sp, n_dn,
                                met.rel_l2, met.cosine, det_ok ? "EXACT(0)" : "FAIL");
                    if (!det_ok || met.rel_l2 >= 5e-4) {
                        std::fprintf(stderr, "FAIL [%s %s]: rel_L2=%.4e (limit 5e-4) or non-deterministic\n",
                                     mi::qtip_rate_name(rate), rc.name, met.rel_l2);
                        return 1;
                    }

                    // Also test full Qwen4 `encode_gu_dn_inject` drop-in on R=3.0 for M=1 and M=8-hybrid!
                    if (rate == mi::QtipRate::R30 && (std::strcmp(rc.name, "M1-fused-concur") == 0 || std::strcmp(rc.name, "M8-hybrid-SOA+MMA") == 0)) {
                        std::vector<float> sg_v(M), inj_v(static_cast<size_t>(M) * HC), h_init(static_cast<size_t>(M) * HC * D);
                        std::vector<uint16_t> mid_init(static_cast<size_t>(M) * (TOP_K + 1u) * I, 0u);
                        for (uint32_t m = 0u; m < M; ++m) {
                            sg_v[m] = 0.35f + 0.05f * static_cast<float>(m);
                            for (uint32_t i = 0u; i < I; ++i) mid_init[(static_cast<size_t>(M) * TOP_K + m) * I + i] = f32_to_f16(nd(rng) * 8.0f);
                            for (uint32_t s = 0u; s < HC; ++s) {
                                inj_v[m * HC + s] = 0.5f + 0.25f * static_cast<float>(s);
                                for (uint32_t d = 0u; d < D; ++d) h_init[(static_cast<size_t>(m) * HC + s) * D + d] = 0.2f * std::sin(static_cast<float>(d + s + m));
                            }
                        }
                        id<MTLBuffer> b_sg  = ctx.alloc_shared_copy(sg_v.data(), sg_v.size() * 4u);
                        id<MTLBuffer> b_mid = ctx.alloc_shared_copy(mid_init.data(), mid_init.size() * 2u);
                        id<MTLBuffer> b_h   = ctx.alloc_shared_copy(h_init.data(), h_init.size() * 4u);
                        id<MTLBuffer> b_inj = ctx.alloc_shared_copy(inj_v.data(), inj_v.size() * 4u);
                        id<MTLBuffer> b_yi  = ctx.alloc_shared(static_cast<size_t>(M) * D * 4u);

                        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        qenc.encode_gu_dn_inject(enc, lv, sh_dn_w, sh_dn_s, sh_dn_b,
                                                 b_x, b_eid, b_wt, b_sg, b_mid, b_yi, b_h, b_inj, M, /*inject_hc=*/true);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        mi::MetalContext::check_command_buffer(cb, "encode_gu_dn_inject");

                        // Verify shared MID slots untouched!
                        const uint16_t* mid_after = static_cast<const uint16_t*>([b_mid contents]);
                        for (size_t idx_m = static_cast<size_t>(M) * TOP_K * I; idx_m < mid_init.size(); ++idx_m) {
                            if (mid_after[idx_m] != mid_init[idx_m]) {
                                std::fprintf(stderr, "FAIL: shared MID slot clobbered in encode_gu_dn_inject!\n");
                                return 1;
                            }
                        }
                        // Compute expected Y = y_cpu + sg * (W_sh_deq * sh_mid) and expected H
                        std::vector<float> y_exp = y_cpu;
                        for (uint32_t m = 0u; m < M; ++m) {
                            const uint16_t* shm = mid_init.data() + (static_cast<size_t>(M) * TOP_K + m) * I;
                            for (uint32_t r = 0u; r < D; ++r) {
                                double s = 0.0;
                                for (uint32_t c = 0u; c < I; ++c) s += static_cast<double>(W_sh_deq[static_cast<size_t>(r) * I + c]) * f16_to_f32(shm[c]);
                                y_exp[static_cast<size_t>(m) * D + r] += sg_v[m] * static_cast<float>(s);
                            }
                        }
                        const float* yi_gpu = static_cast<const float*>([b_yi contents]);
                        std::vector<float> h_exp = h_init;
                        for (uint32_t m = 0u; m < M; ++m)
                            for (uint32_t s = 0u; s < HC; ++s)
                                for (uint32_t d = 0u; d < D; ++d)
                                    h_exp[(static_cast<size_t>(m) * HC + s) * D + d] += yi_gpu[m * D + d] * inj_v[m * HC + s];
                        const Metrics myi = compare_vec(yi_gpu, y_exp.data(), y_exp.size());
                        const Metrics mhi = compare_vec(static_cast<const float*>([b_h contents]), h_exp.data(), h_exp.size());
                        std::printf("  [PASS] %-3s %-18s M=%u (shared+HC) | Y_rel_L2=%.2e H_max=%.2e\n",
                                    mi::qtip_rate_name(rate), "encode_gu_dn_inject", M, myi.rel_l2, mhi.max_abs);
                        if (myi.rel_l2 >= 5e-4 || mhi.max_abs >= 1e-4) {
                            std::fprintf(stderr, "FAIL: encode_gu_dn_inject parity failed\n");
                            return 1;
                        }
                    }
                }

                // Also verify large-M prefill batching (M=512, 4096 active slots -> exercises s_pos[4096]
                // and multi-chunk >8 dense splitting + sparse remainder) on R=3.0!
                if (rate == mi::QtipRate::R30) {
                    constexpr uint32_t M512 = 512u;
                    std::vector<uint32_t> e512(static_cast<size_t>(M512) * TOP_K);
                    std::vector<uint16_t> x512_h(static_cast<size_t>(M512) * D);
                    std::vector<float>    x512_f(static_cast<size_t>(M512) * D);
                    std::vector<float>    w512(static_cast<size_t>(M512) * TOP_K);
                    for (size_t i = 0; i < x512_h.size(); ++i) {
                        x512_h[i] = f32_to_f16(nd(rng) * 12.0f);
                        x512_f[i] = f16_to_f32(x512_h[i]);
                    }
                    const uint32_t n_act = static_cast<uint32_t>(active_vec.size());
                    for (uint32_t m = 0u; m < M512; ++m) {
                        float ws = 0.0f;
                        for (uint32_t j = 0u; j < TOP_K; ++j) {
                            const uint32_t idx_a = (m < 4u && j == 0u) ? (n_act - 1u) : ((m * 3u + j * 7u) % (n_act - 1u));
                            e512[m * TOP_K + j] = active_vec[idx_a];
                            w512[m * TOP_K + j] = 0.1f + std::fabs(nd(rng)) * 5.0f;
                            ws += w512[m * TOP_K + j];
                        }
                        for (uint32_t j = 0u; j < TOP_K; ++j) w512[m * TOP_K + j] /= ws;
                    }
                    id<MTLBuffer> bx5 = ctx.alloc_shared_copy(x512_h.data(), x512_h.size() * 2u);
                    id<MTLBuffer> be5 = ctx.alloc_shared_copy(e512.data(), e512.size() * 4u);
                    id<MTLBuffer> bw5 = ctx.alloc_shared_copy(w512.data(), w512.size() * 4u);
                    id<MTLBuffer> by5_1 = ctx.alloc_shared(static_cast<size_t>(M512) * D * 4u);
                    id<MTLBuffer> by5_2 = ctx.alloc_shared(static_cast<size_t>(M512) * D * 4u);
                    for (id<MTLBuffer> ob : {by5_1, by5_2}) {
                        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        qenc.encode_moe(enc, lv, bx5, be5, bw5, M512, ob);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        mi::MetalContext::check_command_buffer(cb, "M512-prefill-batch");
                    }
                    const float* y5_1 = static_cast<const float*>([by5_1 contents]);
                    const float* y5_2 = static_cast<const float*>([by5_2 contents]);
                    const bool det5 = (std::memcmp(y5_1, y5_2, static_cast<size_t>(M512) * D * 4u) == 0);
                    const uint32_t* bc5 = static_cast<const uint32_t*>([(id<MTLBuffer>)qenc.bucket_counts_buffer() contents]);
                    if (bc5[2] != M512 * TOP_K || bc5[3] == 0u) {
                        std::fprintf(stderr, "FAIL [M512]: unexpected bucket counts (sp=%u dn8=%u dn16=%u slots=%u)\n",
                                     bc5[0], bc5[1], bc5[3], bc5[2]);
                        return 1;
                    }
                    const uint32_t sample_rows[8] = {0u, 1u, 63u, 64u, 255u, 256u, 510u, 511u};
                    std::vector<float> y5_gpu_s(8u * D), y5_cpu_s(8u * D, 0.0f);
                    std::vector<float> x_rot_1(D), mid_1(I), mid_rot_1(I);
                    for (uint32_t si = 0u; si < 8u; ++si) {
                        const uint32_t m = sample_rows[si];
                        std::memcpy(y5_gpu_s.data() + si * D, y5_1 + static_cast<size_t>(m) * D, D * 4u);
                        mi::QtipMoeCache::fwht256_rows_f32(x512_f.data() + static_cast<size_t>(m) * D, x_rot_1.data(), 1u, D, kSeedGu);
                        for (float& v : x_rot_1) v = f16_to_f32(f32_to_f16(v));
                        for (uint32_t j = 0u; j < TOP_K; ++j) {
                            const uint32_t sl = m * TOP_K + j;
                            const uint32_t e = e512[sl];
                            const float wt = w512[sl];
                            const float* Wg = wg_rot[e].data();
                            const float* Wu = wu_rot[e].data();
                            const float* Wd = wd_rot[e].data();
                            for (uint32_t r = 0u; r < I; ++r) {
                                double gv = 0.0, uv = 0.0;
                                const float* gr = Wg + static_cast<size_t>(r) * D;
                                const float* ur = Wu + static_cast<size_t>(r) * D;
                                for (uint32_t k = 0u; k < D; ++k) {
                                    gv += static_cast<double>(gr[k]) * x_rot_1[k];
                                    uv += static_cast<double>(ur[k]) * x_rot_1[k];
                                }
                                mid_1[r] = f16_to_f32(f32_to_f16(std::clamp(cpu_silu(static_cast<float>(gv)) * static_cast<float>(uv), -65504.0f, 65504.0f)));
                            }
                            mi::QtipMoeCache::fwht256_rows_f32(mid_1.data(), mid_rot_1.data(), 1u, I, kSeedDn);
                            for (float& v : mid_rot_1) v = f16_to_f32(f32_to_f16(v));
                            for (uint32_t r = 0u; r < D; ++r) {
                                double dv = 0.0;
                                const float* dr = Wd + static_cast<size_t>(r) * I;
                                for (uint32_t k = 0u; k < I; ++k) dv += static_cast<double>(dr[k]) * mid_rot_1[k];
                                y5_cpu_s[si * D + r] += wt * static_cast<float>(dv);
                            }
                        }
                    }
                    const Metrics met5 = compare_vec(y5_gpu_s.data(), y5_cpu_s.data(), y5_cpu_s.size());
                    std::printf("  [PASS] %-3s %-18s M=%u (sp=%2u dn8=%2u dn16=%3u slots=%u) | rel_L2=%.2e cos=%.7f | det=%s\n",
                                mi::qtip_rate_name(rate), "M512-prefill-4096", M512, bc5[0], bc5[1], bc5[3], bc5[2],
                                met5.rel_l2, met5.cosine, det5 ? "EXACT(0)" : "FAIL");
                    if (!det5 || met5.rel_l2 >= 5e-4) {
                        std::fprintf(stderr, "FAIL [M512-prefill-4096]: rel_L2=%.4e or non-deterministic\n", met5.rel_l2);
                        return 1;
                    }
                    // Also verify precomputed sh_out_h reduce + encode_add_shared (used by tiled GPU & 3-slot ANE PACK_SH)!
                    std::vector<uint16_t> sh_out_h(static_cast<size_t>(M512) * D);
                    std::vector<float>    sg5(M512);
                    for (uint32_t m = 0u; m < M512; ++m) sg5[m] = 0.25f + 0.001f * static_cast<float>(m);
                    for (size_t i = 0; i < sh_out_h.size(); ++i) sh_out_h[i] = f32_to_f16(nd(rng) * 3.0f);
                    id<MTLBuffer> bsh5 = ctx.alloc_shared_copy(sh_out_h.data(), sh_out_h.size() * 2u);
                    id<MTLBuffer> bsg5 = ctx.alloc_shared_copy(sg5.data(), sg5.size() * 4u);
                    id<MTLBuffer> by5_sh = ctx.alloc_shared(static_cast<size_t>(M512) * D * 4u);
                    {
                        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        qenc.encode_gu_dn_inject(enc, lv, sh_dn_w, sh_dn_s, sh_dn_b,
                                                 bx5, be5, bw5, bsg5, nil, by5_sh, nil, nil,
                                                 M512, /*inject_hc=*/false, bsh5, 0u);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        mi::MetalContext::check_command_buffer(cb, "M512-reduce-sh-buf");
                    }
                    {
                        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        qenc.encode_add_shared(enc, by5_2, bsh5, 0u, bsg5, M512);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        mi::MetalContext::check_command_buffer(cb, "M512-add-shared");
                    }
                    const Metrics msh = compare_vec(static_cast<const float*>([by5_sh contents]),
                                                    static_cast<const float*>([by5_2 contents]),
                                                    static_cast<size_t>(M512) * D);
                    std::printf("  [PASS] %-3s %-18s M=%u (sh_buf==add_sh) | rel_L2=%.2e max=%.2e\n",
                                mi::qtip_rate_name(rate), "M512-sh-paths", M512, msh.rel_l2, msh.max_abs);
                    if (msh.max_abs > 1e-5) {
                        std::fprintf(stderr, "FAIL [M512-sh-paths]: max_abs=%.4e\n", msh.max_abs);
                        return 1;
                    }
                }
            }
        }

        // ====================================================================
        // PART 3: Real Qwen4-35B-A3B-4bit Layer 10 (256E) Cache Build -> Save
        //         -> Warm Reopen (0 Bit Diffs) + Rel-MSE + Cold-DRAM Speedup!
        // ====================================================================
        std::printf("\n--- PART 3: Real Qwen4-35B-A3B-4bit Layer 10 (256E) Cache, Rel-MSE & Cold-DRAM Speedup ---\n");
        if (!fs::exists(model_dir + "/model.safetensors.index.json")) {
            std::printf("  [SKIP] Model not found at %s (skipping real Layer-10 test)\n", model_dir.c_str());
            std::printf("\n[qtip-moe] ALL SYNTHETIC TESTS PASSED!\n");
            return 0;
        }

        // Load real Layer 10 Q4_G64 switch_mlp tensors via SafetensorsStore for exact MSE & cold-DRAM Q4 baseline!
        const std::string l10_prefix = "model.layers.10.mlp.switch_mlp";
        mi::SafetensorsStore st_l10;
        st_l10.load_dir_only(ctx.device(), model_dir, {l10_prefix, "language_model." + l10_prefix}, /*prefetch_now=*/true,
                             /*allow_unaligned_q4=*/true);
        st_l10.strip_key_prefix("language_model.");

        const mi::TensorView& q4_gw = st_l10.get(l10_prefix + ".gate_proj.weight");
        const mi::TensorView& q4_gs = st_l10.get(l10_prefix + ".gate_proj.scales");
        const mi::TensorView& q4_gb = st_l10.get(l10_prefix + ".gate_proj.biases");
        const mi::TensorView& q4_uw = st_l10.get(l10_prefix + ".up_proj.weight");
        const mi::TensorView& q4_us = st_l10.get(l10_prefix + ".up_proj.scales");
        const mi::TensorView& q4_ub = st_l10.get(l10_prefix + ".up_proj.biases");
        const mi::TensorView& q4_dw = st_l10.get(l10_prefix + ".down_proj.weight");
        const mi::TensorView& q4_ds = st_l10.get(l10_prefix + ".down_proj.scales");
        const mi::TensorView& q4_db = st_l10.get(l10_prefix + ".down_proj.biases");

        // Compile inline Q4_G64 MoE baseline pipelines once
        id<MTLLibrary> q4_lib = (id<MTLLibrary>)mi::MetalContext::compile_source_cached(
            ctx.device(), "qtip_test_q4_bench", kQ4MoeBenchMetal);
        id<MTLComputePipelineState> pso_q4_m1_gu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(ctx.device(), "qtip_test_q4_bench", q4_lib, "q4_m1_gu");
        id<MTLComputePipelineState> pso_q4_m1_dn = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(ctx.device(), "qtip_test_q4_bench", q4_lib, "q4_m1_dn");
        id<MTLComputePipelineState> pso_q4_m8_gu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(ctx.device(), "qtip_test_q4_bench", q4_lib, "q4_m8_gu_mma");
        id<MTLComputePipelineState> pso_q4_m8_dn = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(ctx.device(), "qtip_test_q4_bench", q4_lib, "q4_m8_dn_mma");
        id<MTLComputePipelineState> pso_q4_m8_rd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(ctx.device(), "qtip_test_q4_bench", q4_lib, "q4_m8_reduce");

        // Prepare realistic uncontended cold-DRAM test inputs sweeping ALL 256 Layer-10 experts (257-453 MB >> 48 MiB SLC!):
        //  - M=1 sweep: 32 disjoint M=1 MoE calls touching experts [0..7], [8..15], ..., [248..255] = 256E cold DRAM!
        //  - M=8 sweep: 5 disjoint M=8 MoE calls each touching 50 unique experts (Bin(8,1/32): 39x1 + 9x2 + 1x3 + 1x4 = 64 slots) = 250E cold DRAM!
        std::vector<uint16_t> x_bench_h(8u * D);
        for (uint16_t& v : x_bench_h) v = f32_to_f16(nd(rng) * 10.0f);
        id<MTLBuffer> b_xbench = ctx.alloc_shared_copy(x_bench_h.data(), x_bench_h.size() * 2u);
        id<MTLBuffer> b_ybench = ctx.alloc_shared(8u * D * 4u);
        id<MTLBuffer> b_q4_mid = ctx.alloc_shared(64u * I * 2u);
        id<MTLBuffer> b_q4_slt = ctx.alloc_shared(64u * D * 4u);

        // 32 disjoint M=1 expert sets
        std::vector<id<MTLBuffer>> m1_eids_buf(32u), m1_ewts_buf(32u);
        for (uint32_t g = 0u; g < 32u; ++g) {
            uint32_t ids[8]; float wts[8];
            for (uint32_t j = 0u; j < 8u; ++j) { ids[j] = g * 8u + j; wts[j] = 0.125f; }
            m1_eids_buf[g] = ctx.alloc_shared_copy(ids, sizeof(ids));
            m1_ewts_buf[g] = ctx.alloc_shared_copy(wts, sizeof(wts));
        }

        // 5 disjoint M=8 realistic Bin(8, 1/32) expert sets (50 unique experts x 5 = 250E cold DRAM!)
        std::vector<id<MTLBuffer>> m8_eids_buf(5u), m8_ewts_buf(5u), m8_q4_items(5u), m8_q4_sorted(5u);
        for (uint32_t g = 0u; g < 5u; ++g) {
            const uint32_t base_e = g * 50u;
            std::vector<uint32_t> pool;
            // 1x4 + 1x3 + 9x2 + 39x1 = 4 + 3 + 18 + 39 = 64 slots over 50 unique experts!
            for (int c = 0; c < 4; ++c) pool.push_back(base_e + 0u);
            for (int c = 0; c < 3; ++c) pool.push_back(base_e + 1u);
            for (uint32_t k = 0u; k < 9u; ++k)  { pool.push_back(base_e + 2u + k); pool.push_back(base_e + 2u + k); }
            for (uint32_t k = 0u; k < 39u; ++k) pool.push_back(base_e + 11u + k);
            std::vector<uint32_t> eids(64u);
            std::vector<float>    ewts(64u, 0.125f);
            for (uint32_t m = 0u; m < 8u; ++m)
                for (uint32_t j = 0u; j < 8u; ++j)
                    eids[m * 8u + j] = pool[j * 8u + m];
            m8_eids_buf[g] = ctx.alloc_shared_copy(eids.data(), eids.size() * 4u);
            m8_ewts_buf[g] = ctx.alloc_shared_copy(ewts.data(), ewts.size() * 4u);

            // Pre-bucket for Q4_G64 M=8 MMA baseline (exact same 50 unique experts!)
            std::vector<Q4Item> items;
            std::vector<uint32_t> sorted;
            for (uint32_t e = base_e; e < base_e + 50u; ++e) {
                const uint32_t off = static_cast<uint32_t>(sorted.size());
                for (uint32_t s = 0u; s < 64u; ++s) if (eids[s] == e) sorted.push_back(s);
                const uint32_t cnt = static_cast<uint32_t>(sorted.size()) - off;
                items.push_back(Q4Item{e, off, cnt, 0u});
            }
            m8_q4_items[g]  = ctx.alloc_shared_copy(items.data(), items.size() * sizeof(Q4Item));
            m8_q4_sorted[g] = ctx.alloc_shared_copy(sorted.data(), sorted.size() * 4u);
        }

        // Register Q4_G64 and QtipMoeEncoder buffers with MTLResidencySet (production execution path)
        ctx.add_resident_allocations(st_l10.mtl_buffers(), /*commit_now=*/false, /*required=*/false);
        ctx.add_resident_allocations(qenc.mtl_buffers(),   /*commit_now=*/true,  /*required=*/true);

        // Measure Q4_G64 cold-DRAM baselines using exact hardware GPU execution time (GPUEndTime - GPUStartTime)
        // in MTLDispatchTypeConcurrent encoders (matching production Qwen4 execution!).
        auto cb_gpu_ms = [](id<MTLCommandBuffer> cb, double fallback_ms) -> double {
            const CFTimeInterval dt = cb.GPUEndTime - cb.GPUStartTime;
            return (dt > 0.0) ? (dt * 1e3) : fallback_ms;
        };
        double q4_m1_ms = 0.0, q4_m8_ms = 0.0;
        {
            const Q4MoeP mp1{E, D, I, 1u, TOP_K, 0u, 0u, 0u};
            std::vector<double> ts;
            for (int r = 0; r < 24; ++r) {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (uint32_t g = 0u; g < 32u; ++g) {
                    if (g > 0u) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:pso_q4_m1_gu];
                    [enc setBuffer:(id<MTLBuffer>)q4_gw.buffer offset:q4_gw.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)q4_gs.buffer offset:q4_gs.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)q4_gb.buffer offset:q4_gb.offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)q4_uw.buffer offset:q4_uw.offset atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)q4_us.buffer offset:q4_us.offset atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)q4_ub.buffer offset:q4_ub.offset atIndex:5];
                    [enc setBuffer:b_xbench offset:0 atIndex:6];
                    [enc setBuffer:m1_eids_buf[g] offset:0 atIndex:7];
                    [enc setBuffer:b_q4_mid offset:0 atIndex:8];
                    [enc setBytes:&mp1 length:sizeof(mp1) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 4u, TOP_K, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:pso_q4_m1_dn];
                    [enc setBuffer:(id<MTLBuffer>)q4_dw.buffer offset:q4_dw.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)q4_ds.buffer offset:q4_ds.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)q4_db.buffer offset:q4_db.offset atIndex:2];
                    [enc setBuffer:b_q4_mid offset:0 atIndex:3];
                    [enc setBuffer:m1_eids_buf[g] offset:0 atIndex:4];
                    [enc setBuffer:m1_ewts_buf[g] offset:0 atIndex:5];
                    [enc setBuffer:b_ybench offset:0 atIndex:6];
                    [enc setBytes:&mp1 length:sizeof(mp1) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }
                [enc endEncoding];
                const auto t0 = std::chrono::steady_clock::now();
                [cb commit]; [cb waitUntilCompleted];
                const auto t1 = std::chrono::steady_clock::now();
                mi::MetalContext::check_command_buffer(cb, "q4_m1_bench");
                const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (r >= 16) ts.push_back(cb_gpu_ms(cb, wall_ms) / 32.0);
            }
            q4_m1_ms = median_ms(ts);
        }
        {
            const Q4MoeP mp8{E, D, I, 8u, TOP_K, 0u, 0u, 0u};
            std::vector<double> ts;
            for (int r = 0; r < 16; ++r) {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (uint32_t g = 0u; g < 5u; ++g) {
                    if (g > 0u) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:pso_q4_m8_gu];
                    [enc setBuffer:(id<MTLBuffer>)q4_gw.buffer offset:q4_gw.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)q4_gs.buffer offset:q4_gs.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)q4_gb.buffer offset:q4_gb.offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)q4_uw.buffer offset:q4_uw.offset atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)q4_us.buffer offset:q4_us.offset atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)q4_ub.buffer offset:q4_ub.offset atIndex:5];
                    [enc setBuffer:b_xbench offset:0 atIndex:6];
                    [enc setBuffer:m8_q4_items[g] offset:0 atIndex:7];
                    [enc setBuffer:m8_q4_sorted[g] offset:0 atIndex:8];
                    [enc setBuffer:b_q4_mid offset:0 atIndex:9];
                    [enc setBytes:&mp8 length:sizeof(mp8) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 128u, 50u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:pso_q4_m8_dn];
                    [enc setBuffer:(id<MTLBuffer>)q4_dw.buffer offset:q4_dw.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)q4_ds.buffer offset:q4_ds.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)q4_db.buffer offset:q4_db.offset atIndex:2];
                    [enc setBuffer:b_q4_mid offset:0 atIndex:3];
                    [enc setBuffer:m8_q4_items[g] offset:0 atIndex:4];
                    [enc setBuffer:m8_q4_sorted[g] offset:0 atIndex:5];
                    [enc setBuffer:b_q4_slt offset:0 atIndex:6];
                    [enc setBytes:&mp8 length:sizeof(mp8) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 128u, 50u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:pso_q4_m8_rd];
                    [enc setBuffer:b_q4_slt offset:0 atIndex:0];
                    [enc setBuffer:m8_ewts_buf[g] offset:0 atIndex:1];
                    [enc setBuffer:b_ybench offset:0 atIndex:2];
                    [enc setBytes:&mp8 length:sizeof(mp8) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 32u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                }
                [enc endEncoding];
                const auto t0 = std::chrono::steady_clock::now();
                [cb commit]; [cb waitUntilCompleted];
                const auto t1 = std::chrono::steady_clock::now();
                mi::MetalContext::check_command_buffer(cb, "q4_m8_bench");
                const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (r >= 8) ts.push_back(cb_gpu_ms(cb, wall_ms) / 5.0);
            }
            q4_m8_ms = median_ms(ts);
        }
        const double q4_l10_mb = (256.0 * 3.0 * 512.0 * 2048.0 * 4.5 / 8.0) / (1024.0 * 1024.0);
        std::printf("  [REF ] Q4_G64 Layer 10 (256E, %.1f MiB, 4.500b) | Cold-DRAM M=1: %.3f ms/L | M=8 (50E): %.3f ms/L\n",
                    q4_l10_mb, q4_m1_ms, q4_m8_ms);

        // Build -> atomic save -> warm reopen -> 0 bit diffs + rel-MSE + cold-DRAM bench for R=3.0 (FisherC) & R=2.5 (FisherA)!
        const std::string tmp_cache_dir = "/tmp/mometal_qtip_l10_test_" + std::to_string(getpid());
        fs::remove_all(tmp_cache_dir);
        fs::create_directories(tmp_cache_dir);
        auto cleanup_cache = [&]() {
            std::error_code ec;
            fs::remove_all(tmp_cache_dir, ec);
        };

        const struct { mi::QtipMoeMode mode; mi::QtipRate rate; double max_wmse; } real_runs[2] = {
            {mi::QtipMoeMode::FisherC, mi::QtipRate::R30, 0.0215},
            {mi::QtipMoeMode::FisherA, mi::QtipRate::R25, 0.0390},
        };

        for (const auto& rr : real_runs) {
            mi::QtipMoeLayerSpec sp;
            sp.layer_idx  = 10u;
            sp.src_prefix = l10_prefix;
            sp.E = E; sp.D = D; sp.I = I;
            sp.rate    = rr.rate;
            sp.seed_gu = 200003u + 10u * 4099u + 1u;
            sp.seed_dn = 200003u + 10u * 4099u + 2u;
            std::vector<mi::QtipMoeLayerSpec> specs = {sp};

            // 1. Cold build + atomic save (Metal GPU Viterbi encoder!)
            mi::QtipMoeCache cache_cold;
            if (!cache_cold.open_or_build(ctx.device(), model_dir, specs, rr.mode, tmp_cache_dir, &ctx) ||
                !cache_cold.ready() || cache_cold.last_open_was_hit() || !cache_cold.has_qtip_layer(0)) {
                cleanup_cache();
                std::fprintf(stderr, "FAIL: Layer 10 cold cache build failed for %s\n", mi::qtip_rate_name(rr.rate));
                return 1;
            }
            const double build_ms = cache_cold.last_open_ms();

            // 2. Warm MAP_SHARED NoCopy reopen
            mi::QtipMoeCache cache_warm;
            if (!cache_warm.open_or_build(ctx.device(), model_dir, specs, rr.mode, tmp_cache_dir) ||
                !cache_warm.ready() || !cache_warm.last_open_was_hit() ||
                cache_warm.cache_path() != cache_cold.cache_path() ||
                cache_warm.mapped_bytes() != cache_cold.mapped_bytes()) {
                cleanup_cache();
                std::fprintf(stderr, "FAIL: Layer 10 warm cache reopen failed for %s\n", mi::qtip_rate_name(rr.rate));
                return 1;
            }
            const double reopen_ms = cache_warm.last_open_ms();

            // 3. Verify 0 bit diffs across ALL 9 tensors (gate/up/down x pay/tail/scales) between cold and warm!
            const auto& lv_c = cache_cold.layer(0);
            const auto& lv_w = cache_warm.layer(0);
            auto check_tv_eq = [](const mi::TensorView& a, const mi::TensorView& b) -> bool {
                if (a.nbytes != b.nbytes || !a.host_ptr || !b.host_ptr) return false;
                return std::memcmp(a.host_ptr, b.host_ptr, a.nbytes) == 0;
            };
            const bool zero_bit_diffs =
                check_tv_eq(lv_c.gate.pay,    lv_w.gate.pay)    &&
                check_tv_eq(lv_c.gate.tail,   lv_w.gate.tail)   &&
                check_tv_eq(lv_c.gate.scales, lv_w.gate.scales) &&
                check_tv_eq(lv_c.up.pay,      lv_w.up.pay)      &&
                check_tv_eq(lv_c.up.tail,     lv_w.up.tail)     &&
                check_tv_eq(lv_c.up.scales,   lv_w.up.scales)   &&
                check_tv_eq(lv_c.down.pay,    lv_w.down.pay)    &&
                check_tv_eq(lv_c.down.tail,   lv_w.down.tail)   &&
                check_tv_eq(lv_c.down.scales, lv_w.down.scales);
            if (!zero_bit_diffs) {
                cleanup_cache();
                std::fprintf(stderr, "FAIL: Layer 10 cold vs warm cache bit mismatch!\n");
                return 1;
            }

            // 4. Exact weight-space rel-MSE vs real on-disk Layer 10 Q4_G64 (8 uniformly-spaced experts: 0,32,...,224)
            uint32_t B = 0u, V = 0u, pay_u32 = 0u, n_edges = 0u;
            mi::qtip_rate_params(rr.rate, B, V, pay_u32, n_edges);
            auto proj_rel_mse = [&](const mi::QtipProjView& pv, const mi::TensorView& qw,
                                    const mi::TensorView& qs, const mi::TensorView& qb,
                                    uint32_t N, uint32_t K, uint32_t seed) -> double {
                const size_t exp_pay_u  = static_cast<size_t>(N) * (K / 256u) * pay_u32;
                const size_t exp_tail_b = static_cast<size_t>(N) * (K / 256u);
                const uint32_t* pay_all = reinterpret_cast<const uint32_t*>(pv.pay.host_ptr);
                const uint8_t*  tl_all  = pv.tail.host_ptr;
                const uint16_t* sc_all  = reinterpret_cast<const uint16_t*>(pv.scales.host_ptr);

                double err2 = 0.0, ref2 = 0.0;
                std::vector<float> w_q4, w_qt(static_cast<size_t>(N) * K);
                for (uint32_t e = 0u; e < 256u; e += 32u) {
                    dequant_q4_g64_tv_expert(qw, qs, qb, e, N, K, w_q4);
                    mi::QtipMoeCache::decode_matrix_unrotated_f32(
                        pay_all + static_cast<size_t>(e) * exp_pay_u,
                        tl_all  + static_cast<size_t>(e) * exp_tail_b,
                        sc_all  + static_cast<size_t>(e) * N,
                        N, K, rr.rate, seed, w_qt.data());
                    for (size_t i = 0; i < w_q4.size(); ++i) {
                        const double r = w_q4[i], d = r - w_qt[i];
                        err2 += d * d;
                        ref2 += r * r;
                    }
                }
                return err2 / std::max(ref2, 1e-30);
            };
            const double mse_g = proj_rel_mse(lv_w.gate, q4_gw, q4_gs, q4_gb, I, D, sp.seed_gu);
            const double mse_u = proj_rel_mse(lv_w.up,   q4_uw, q4_us, q4_ub, I, D, sp.seed_gu);
            const double mse_d = proj_rel_mse(lv_w.down, q4_dw, q4_ds, q4_db, D, I, sp.seed_dn);
            const double mse_avg = (mse_g + mse_u + mse_d) / 3.0;

            // 5. Cold-DRAM silicon benchmark on REAL Layer 10 (256E) via reopened MAP_SHARED NoCopy buffers!
            ctx.add_resident_allocations(cache_warm.mtl_buffers(), /*commit_now=*/true, /*required=*/false);
            double qt_m1_ms = 0.0, qt_m8_ms = 0.0;
            {
                std::vector<double> ts;
                for (int r = 0; r < 24; ++r) {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (uint32_t g = 0u; g < 32u; ++g) {
                        if (g > 0u) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        qenc.encode_moe(enc, lv_w, b_xbench, m1_eids_buf[g], m1_ewts_buf[g], 1u, b_ybench);
                    }
                    [enc endEncoding];
                    const auto t0 = std::chrono::steady_clock::now();
                    [cb commit]; [cb waitUntilCompleted];
                    const auto t1 = std::chrono::steady_clock::now();
                    mi::MetalContext::check_command_buffer(cb, "qtip_l10_m1");
                    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (r >= 16) ts.push_back(cb_gpu_ms(cb, wall_ms) / 32.0);
                }
                qt_m1_ms = median_ms(ts);
            }
            {
                std::vector<double> ts;
                for (int r = 0; r < 16; ++r) {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (uint32_t g = 0u; g < 5u; ++g) {
                        if (g > 0u) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        qenc.encode_moe(enc, lv_w, b_xbench, m8_eids_buf[g], m8_ewts_buf[g], 8u, b_ybench);
                    }
                    [enc endEncoding];
                    const auto t0 = std::chrono::steady_clock::now();
                    [cb commit]; [cb waitUntilCompleted];
                    const auto t1 = std::chrono::steady_clock::now();
                    mi::MetalContext::check_command_buffer(cb, "qtip_l10_m8");
                    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (r >= 8) ts.push_back(cb_gpu_ms(cb, wall_ms) / 5.0);
                }
                qt_m8_ms = median_ms(ts);
            }
            ctx.remove_resident_allocations(cache_warm.mtl_buffers(), /*commit_now=*/true);

            // 6. Verify real Layer 10 GPU output vs real Q4_G64 GPU output (high cosine & finite!)
            {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                qenc.encode_moe(enc, lv_w, b_xbench, m8_eids_buf[0], m8_ewts_buf[0], 8u, b_ybench);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<float> y_qt(8u * D);
                std::memcpy(y_qt.data(), [b_ybench contents], y_qt.size() * 4u);

                const Q4MoeP mp8{E, D, I, 8u, TOP_K, 0u, 0u, 0u};
                id<MTLCommandBuffer> cb2 = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                [enc2 setComputePipelineState:pso_q4_m8_gu];
                [enc2 setBuffer:(id<MTLBuffer>)q4_gw.buffer offset:q4_gw.offset atIndex:0];
                [enc2 setBuffer:(id<MTLBuffer>)q4_gs.buffer offset:q4_gs.offset atIndex:1];
                [enc2 setBuffer:(id<MTLBuffer>)q4_gb.buffer offset:q4_gb.offset atIndex:2];
                [enc2 setBuffer:(id<MTLBuffer>)q4_uw.buffer offset:q4_uw.offset atIndex:3];
                [enc2 setBuffer:(id<MTLBuffer>)q4_us.buffer offset:q4_us.offset atIndex:4];
                [enc2 setBuffer:(id<MTLBuffer>)q4_ub.buffer offset:q4_ub.offset atIndex:5];
                [enc2 setBuffer:b_xbench offset:0 atIndex:6];
                [enc2 setBuffer:m8_q4_items[0] offset:0 atIndex:7];
                [enc2 setBuffer:m8_q4_sorted[0] offset:0 atIndex:8];
                [enc2 setBuffer:b_q4_mid offset:0 atIndex:9];
                [enc2 setBytes:&mp8 length:sizeof(mp8) atIndex:10];
                [enc2 dispatchThreadgroups:MTLSizeMake(I / 128u, 50u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc2 setComputePipelineState:pso_q4_m8_dn];
                [enc2 setBuffer:(id<MTLBuffer>)q4_dw.buffer offset:q4_dw.offset atIndex:0];
                [enc2 setBuffer:(id<MTLBuffer>)q4_ds.buffer offset:q4_ds.offset atIndex:1];
                [enc2 setBuffer:(id<MTLBuffer>)q4_db.buffer offset:q4_db.offset atIndex:2];
                [enc2 setBuffer:b_q4_mid offset:0 atIndex:3];
                [enc2 setBuffer:m8_q4_items[0] offset:0 atIndex:4];
                [enc2 setBuffer:m8_q4_sorted[0] offset:0 atIndex:5];
                [enc2 setBuffer:b_q4_slt offset:0 atIndex:6];
                [enc2 setBytes:&mp8 length:sizeof(mp8) atIndex:7];
                [enc2 dispatchThreadgroups:MTLSizeMake(D / 128u, 50u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc2 setComputePipelineState:pso_q4_m8_rd];
                [enc2 setBuffer:b_q4_slt offset:0 atIndex:0];
                [enc2 setBuffer:m8_ewts_buf[0] offset:0 atIndex:1];
                [enc2 setBuffer:b_ybench offset:0 atIndex:2];
                [enc2 setBytes:&mp8 length:sizeof(mp8) atIndex:3];
                [enc2 dispatchThreadgroups:MTLSizeMake(D / 32u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                const Metrics m_vs_q4 = compare_vec(y_qt.data(), static_cast<const float*>([b_ybench contents]), y_qt.size());

                const double qt_mb = static_cast<double>(cache_warm.mapped_bytes()) / (1024.0 * 1024.0);
                std::printf("  [PASS] QTIP Layer 10 %-3s (%.1f MiB, -%.1f%% RAM) | build=%.2fs reopen=%.2fms (0 bit diffs)\n",
                            mi::qtip_rate_name(rr.rate), qt_mb, 100.0 * (1.0 - qt_mb / q4_l10_mb),
                            build_ms / 1e3, reopen_ms);
                std::printf("         w_MSE vs Q4: g=%.5f u=%.5f d=%.5f (avg=%.5f) | M=8 MoE out cos vs Q4=%.5f\n",
                            mse_g, mse_u, mse_d, mse_avg, m_vs_q4.cosine);
                std::printf("         Cold-DRAM M=1: %.3f ms/L (%.2fx vs Q4) | M=8 (50E): %.3f ms/L (%.2fx vs Q4)\n",
                            qt_m1_ms, q4_m1_ms / qt_m1_ms, qt_m8_ms, q4_m8_ms / qt_m8_ms);

                if (mse_avg > rr.max_wmse || m_vs_q4.cosine < 0.94) {
                    cleanup_cache();
                    std::fprintf(stderr, "FAIL: Layer 10 accuracy out of bounds (mse=%.5f, cos=%.5f)\n", mse_avg, m_vs_q4.cosine);
                    return 1;
                }
            }
            cache_cold.release();
            cache_warm.release();
        }

        cleanup_cache();
        std::printf("\n[qtip-moe] ALL VERIFICATION GATES PASSED!\n");
        return 0;
    }
}
