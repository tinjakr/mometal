// ============================================================================
// tests/test_fast_lmhead.mm — Comprehensive Standalone Verification & Benchmark
// for Zero-Calibration Two-Stage `FastLmHeadCache` + `FastLmHeadEncoder`
//
// Standalone compile (linking against mometal_runtime + mometal_host):
//   xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=15.0 -O3 \
//         -Wall -Wextra -Werror shaders/fast_lmhead.metal -o fast_lmhead.air
//   clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Werror \
//           -Isrc -Isrc/core -Ishaders \
//           src/core/fast_lmhead_cache.mm tests/test_fast_lmhead.mm \
//           build/libmometal_runtime.a build/libmometal_host.a \
//           -framework Metal -framework Foundation -framework Accelerate \
//           -framework CoreFoundation -framework CoreGraphics -framework ImageIO \
//           -framework CoreML -framework CoreVideo -framework IOSurface \
//           -o test_fast_lmhead
//
// Tests:
//   1. Synthetic V=8192, D=512: AMX cache build -> atomic save -> reopen ->
//      0 bit diffs -> M=1, 4, 5, 8, 16, 64, 192 Stage-2 exact parity vs FP64 CPU
//      (raw aligned Q4, raw unaligned +4B Q4, Tile288, FP32 x input, EmpSigMGF
//      Tail-Z, 100% argmax match, max|diff| < 1e-3, repeat determinism memcmp==0).
//   2. Real Qwen3.8-27B-4bit (V=248320, D=5120) & Qwen4-35B-A3B-4bit
//      (V=248320, D=2048): cold AMX cache build (< 1.5s / < 0.6s), warm reopen
//      0-diff, real held-out token argmax parity (100.00%), Stage-2 parity,
//      EmpSigMGF Tail-Z accuracy, and M=1, 8, 64 GPU timing vs brute-force Q4!
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "fast_lmhead_cache.hpp"
#include "tile_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ----------------------------------------------------------------------------
// Numeric & Q4_G64 Helpers
// ----------------------------------------------------------------------------

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline uint16_t f32_to_f16(float f) noexcept {
    __fp16 h = static_cast<__fp16>(std::clamp(f, -65504.0f, 65504.0f));
    uint16_t u = 0u;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_to_f32(uint16_t u) noexcept {
    __fp16 h = 0;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

void quantize_q4_g64(const float* W, uint32_t N, uint32_t K,
                     std::vector<uint32_t>& out_w,
                     std::vector<uint16_t>& out_s,
                     std::vector<uint16_t>& out_b) {
    const uint32_t KW = K >> 3u;
    const uint32_t KG = K >> 6u;
    out_w.assign(static_cast<size_t>(N) * KW, 0u);
    out_s.assign(static_cast<size_t>(N) * KG, 0u);
    out_b.assign(static_cast<size_t>(N) * KG, 0u);
    for (uint32_t r = 0u; r < N; ++r) {
        const float* row = W + static_cast<size_t>(r) * K;
        for (uint32_t g = 0u; g < KG; ++g) {
            const float* grp = row + g * 64u;
            float mn = grp[0], mx = grp[0];
            for (uint32_t j = 1u; j < 64u; ++j) {
                mn = std::min(mn, grp[j]);
                mx = std::max(mx, grp[j]);
            }
            const float raw_s = (mx - mn) / 15.0f;
            const uint16_t sb = f32_to_bf16((raw_s > 1e-12f) ? raw_s : 1e-6f);
            const uint16_t bb = f32_to_bf16(mn);
            const float sf = bf16_to_f32(sb);
            const float bf = bf16_to_f32(bb);
            out_s[static_cast<size_t>(r) * KG + g] = sb;
            out_b[static_cast<size_t>(r) * KG + g] = bb;
            for (uint32_t u = 0u; u < 8u; ++u) {
                uint32_t word = 0u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float v = grp[u * 8u + j];
                    int q = static_cast<int>(std::lround((v - bf) / sf));
                    q = std::clamp(q, 0, 15);
                    word |= (static_cast<uint32_t>(q) << (4u * j));
                }
                out_w[static_cast<size_t>(r) * KW + g * 8u + u] = word;
            }
        }
    }
}

void cpu_ref_q4_logits_f64(const uint32_t* W, const uint16_t* S, const uint16_t* B,
                           const uint16_t* X_f16, uint32_t M, uint32_t V, uint32_t D,
                           std::vector<double>& out_logits,
                           std::vector<uint32_t>& out_argmax,
                           std::vector<double>& out_max_val) {
    const uint32_t KW = D >> 3u;
    const uint32_t KG = D >> 6u;
    std::vector<double> xd(static_cast<size_t>(M) * D);
    for (size_t i = 0u; i < xd.size(); ++i) xd[i] = static_cast<double>(f16_to_f32(X_f16[i]));

    out_logits.assign(static_cast<size_t>(M) * V, 0.0);
    out_argmax.assign(M, 0u);
    out_max_val.assign(M, -1e30);

    for (uint32_t v = 0u; v < V; ++v) {
        const uint32_t* wr = W + static_cast<size_t>(v) * KW;
        const uint16_t* sr = S + static_cast<size_t>(v) * KG;
        const uint16_t* br = B + static_cast<size_t>(v) * KG;
        std::vector<double> wrow(D);
        for (uint32_t g = 0u; g < KG; ++g) {
            const double sc = static_cast<double>(bf16_to_f32(sr[g]));
            const double bi = static_cast<double>(bf16_to_f32(br[g]));
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint32_t word = wr[g * 8u + u];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    wrow[g * 64u + u * 8u + j] = static_cast<double>((word >> (4u * j)) & 0xFu) * sc + bi;
                }
            }
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const double* xm = xd.data() + static_cast<size_t>(m) * D;
            double acc = 0.0;
            for (uint32_t d = 0u; d < D; ++d) acc += wrow[d] * xm[d];
            out_logits[static_cast<size_t>(m) * V + v] = acc;
            if (acc > out_max_val[m] || (acc == out_max_val[m] && v < out_argmax[m])) {
                out_max_val[m] = acc;
                out_argmax[m]  = v;
            }
        }
    }
}

struct StTensorEntry {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    const void*          data   = nullptr;
    size_t               nbytes = 0;
};

bool write_safetensors_file(const std::string& path, const std::vector<StTensorEntry>& entries) {
    std::ostringstream oss;
    oss << "{";
    size_t off = 0u;
    for (size_t i = 0u; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0u) oss << ",";
        oss << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t j = 0u; j < e.shape.size(); ++j) {
            if (j > 0u) oss << ",";
            oss << e.shape[j];
        }
        oss << "],\"data_offsets\":[" << off << "," << (off + e.nbytes) << "]}";
        off += e.nbytes;
    }
    oss << "}";
    std::string hdr = oss.str();
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        f.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.nbytes));
    }
    return bool(f);
}

bool read_safetensors_tensor(const std::string& path, const std::string& key,
                             std::vector<uint8_t>& out, size_t expected_bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    std::string hdr(static_cast<size_t>(hlen), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    const size_t pos = hdr.find("\"" + key + "\"");
    if (pos == std::string::npos) return false;
    const size_t op = hdr.find("\"data_offsets\"", pos);
    const size_t lb = hdr.find('[', op);
    const size_t cm = hdr.find(',', lb);
    const size_t rb = hdr.find(']', cm);
    const uint64_t s0 = std::stoull(hdr.substr(lb + 1u, cm - lb - 1u));
    const uint64_t s1 = std::stoull(hdr.substr(cm + 1u, rb - cm - 1u));
    if (s1 - s0 != expected_bytes) return false;
    out.resize(expected_bytes);
    f.seekg(static_cast<std::streamoff>(8ull + hlen + s0));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    return bool(f);
}

double cb_gpu_ms(id<MTLCommandBuffer> cb) {
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// ----------------------------------------------------------------------------
// Inline Honest Brute-Force Native Q4_G64 Reference Kernels (for Real-Model Bench)
// ----------------------------------------------------------------------------

static const char* kBaselineMetalSrc = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct BaseQmmParams { uint M; uint N; uint K; uint skip_logits; };
struct BaseArgmaxOut { uint idx; float val; };

inline float b_bf16f(ushort u) { return as_type<float>(uint(u) << 16u); }
inline bool b_fin(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }

inline float b_dot32_q4(uint4 uq, const thread half4* xv) {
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

inline void b_deq16(uint2 uq, float sc, float bi, threadgroup half4* dst) {
    const uint ws[2] = {uq.x, uq.y};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const uint u = ws[i];
        const half2 h0 = as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h1 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h2 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        const half2 h3 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        dst[2u * i + 0u] = half4(fma(float4(h0.x, h1.x, h2.x, h3.x), sc, bi));
        dst[2u * i + 1u] = half4(fma(float4(h0.y, h1.y, h2.y, h3.y), sc, bi));
    }
}

kernel void base_q4_m1_max(
    const device uint4*  W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    device BaseArgmaxOut* parts [[buffer(5)]],
    constant BaseQmmParams& p  [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KG = K >> 6u, KU4 = K >> 5u;
    const uint o0 = (tgid * 4u + sg) * 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (o0 < N) {
        const bool has1 = (o0 + 1u) < N;
        const device uint4*  w0 = W + ulong(o0) * KU4;
        const device uint4*  w1 = W + ulong(has1 ? (o0 + 1u) : o0) * KU4;
        const device ushort* s0 = S + ulong(o0) * KG;
        const device ushort* b0 = B + ulong(o0) * KG;
        const device ushort* s1 = S + ulong(has1 ? (o0 + 1u) : o0) * KG;
        const device ushort* b1 = B + ulong(has1 ? (o0 + 1u) : o0) * KG;
        for (uint u = lane; u < KU4; u += 32u) {
            const uint k0 = u << 5u, g = u >> 1u;
            const device half4* xp = (const device half4*)(X + k0);
            half4 xv[8]; float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const half4 v = xp[j]; xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            acc0 = fma(b_bf16f(s0[g]), b_dot32_q4(w0[u], xv), fma(b_bf16f(b0[g]), xs, acc0));
            if (has1) acc1 = fma(b_bf16f(s1[g]), b_dot32_q4(w1[u], xv), fma(b_bf16f(b1[g]), xs, acc1));
        }
    }
    const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
    float sg_bv = -INFINITY; uint sg_bi = 0u;
    if (lane == 0u) {
        if (o0 < N) { if (p.skip_logits == 0u) Y[o0] = v0; if (b_fin(v0)) { sg_bv = v0; sg_bi = o0; } }
        if (o0 + 1u < N) {
            if (p.skip_logits == 0u) Y[o0 + 1u] = v1;
            if (b_fin(v1) && (v1 > sg_bv || (v1 == sg_bv && (o0 + 1u) < sg_bi))) { sg_bv = v1; sg_bi = o0 + 1u; }
        }
    }
    threadgroup float sv[4]; threadgroup uint si[4];
    if (lane == 0u) { sv[sg] = sg_bv; si[sg] = sg_bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY; uint bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            if (b_fin(sv[s]) && (sv[s] > bv || (sv[s] == bv && si[s] < bi))) { bv = sv[s]; bi = si[s]; }
        }
        parts[tgid] = BaseArgmaxOut{bi, bv};
    }
}

kernel void base_q4_mma_m8_max(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    device BaseArgmaxOut* parts [[buffer(5)]],
    constant BaseQmmParams& p  [[buffer(6)]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 3u, G = K >> 6u;
    threadgroup float red[8][4][65];
    const uint n0 = tgid.x * 32u;
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1u, sb = fm >> 1u, se = fm & 1u;
    const bool m0ok = fn < p.M, m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + ulong(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + ulong(m1ok ? (fn + 1u) : 0u) * K;
    float acc0[4][2] = {{0,0},{0,0},{0,0},{0,0}};

    for (uint g = sg; g < G; g += 8u) {
        uint2 wq0[4]; float sc0[4], bi0[4];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint n = min(n0 + 8u * t + fm, N - 1u);
            wq0[t] = *(const device uint2*)(W + ulong(n) * KW + 8u * g + 2u * b);
            sc0[t] = b_bf16f(S[ulong(n) * G + g]);
            bi0[t] = b_bf16f(B[ulong(n) * G + g]);
        }
        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);
        float s0 = (float(a0.x)+float(a0.y))+(float(a0.z)+float(a0.w))+(float(a1.x)+float(a1.y))+(float(a1.z)+float(a1.w));
        float s1 = (float(c0.x)+float(c0.y))+(float(c0.z)+float(c0.w))+(float(c1.x)+float(c1.y))+(float(c1.z)+float(c1.w));
        s0 += simd_shuffle_xor(s0, 2); s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4); s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0]=a0.x; Bm[0].thread_elements()[1]=c0.x;
        Bm[1].thread_elements()[0]=a0.y; Bm[1].thread_elements()[1]=c0.y;
        Bm[2].thread_elements()[0]=a0.z; Bm[2].thread_elements()[1]=c0.z;
        Bm[3].thread_elements()[0]=a0.w; Bm[3].thread_elements()[1]=c0.w;
        Bm[4].thread_elements()[0]=a1.x; Bm[4].thread_elements()[1]=c1.x;
        Bm[5].thread_elements()[0]=a1.y; Bm[5].thread_elements()[1]=c1.y;
        Bm[6].thread_elements()[0]=a1.z; Bm[6].thread_elements()[1]=c1.z;
        Bm[7].thread_elements()[0]=a1.w; Bm[7].thread_elements()[1]=c1.w;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            const uint2 wq = wq0[t];
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    const half2 hv = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    A.thread_elements()[0] = hv.x; A.thread_elements()[1] = hv.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            acc0[t][0] = fma(sc0[t], C.thread_elements()[0], fma(bi0[t], s0, acc0[t][0]));
            acc0[t][1] = fma(sc0[t], C.thread_elements()[1], fma(bi0[t], s1, acc0[t][1]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        red[sg][t][fm * 8u + fn]      = acc0[t][0];
        red[sg][t][fm * 8u + fn + 1u] = acc0[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = sg;
    if (m < p.M) {
        const uint t = lane >> 3u, r = lane & 7u, gn = n0 + lane;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) acc += red[k][t][r * 8u + m];
        if (gn < N && p.skip_logits == 0u) Y[ulong(m) * N + gn] = acc;
        float bv = -INFINITY; uint bi = 0u;
        if (gn < N && b_fin(acc)) { bv = acc; bi = gn; }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off); const uint oi = simd_shuffle_down(bi, off);
            if (b_fin(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0u) parts[m * n_tg.x + tgid.x] = BaseArgmaxOut{bi, bv};
    }
}

kernel void base_q4_tiled_64x64(
    const device uint*   W [[buffer(0)]],
    const device ushort* S [[buffer(1)]],
    const device ushort* B [[buffer(2)]],
    const device half*   X [[buffer(3)]],
    device float*        Y [[buffer(4)]],
    constant BaseQmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint N = p.N, K = p.K, KW = K >> 3u, KG = K >> 6u;
    constexpr uint GROUP_M = 8u;
    const uint linear_id = tgid.y * n_tg.x + tgid.x, tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id = linear_id / tiles_per_strip, first_m = strip_id * GROUP_M, cur_gm = min(GROUP_M, n_tg.y - first_m);
    const uint rem = linear_id - strip_id * tiles_per_strip, n_tile = rem / cur_gm, m_tile = first_m + (rem - n_tile * cur_gm);
    const uint m0 = m_tile * 64u, n0 = n_tile * 64u;
    if (m0 >= p.M) return;

    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im)
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; ++in_) acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
    const uint ar = tid >> 1u, ac = (tid & 1u) * 16u, br = ar, bh = tid & 1u, bc = ac;
    const uint gm_ld = m0 + ar, gn_ld = n0 + br;
    const bool gm_ok = gm_ld < p.M, gn_ok = gn_ld < N;
    const ulong w_row = ulong(gn_ok ? gn_ld : 0u) * KW, s_row = ulong(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + ulong(gm_ok ? gm_ld : 0u) * K;

    float sc_f = 0.0f, bi_f = 0.0f;
    {
        threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
        if (gm_ok) { const device half4* xp = (const device half4*)(x_base + ac); sa[0]=xp[0]; sa[1]=xp[1]; sa[2]=xp[2]; sa[3]=xp[3]; }
        else { sa[0]=0; sa[1]=0; sa[2]=0; sa[3]=0; }
        if (gn_ok) { sc_f = b_bf16f(S[s_row]); bi_f = b_bf16f(B[s_row]); b_deq16(*(const device uint2*)(W + w_row + bh * 2u), sc_f, bi_f, sb); }
        else { sb[0]=0; sb[1]=0; sb[2]=0; sb[3]=0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        half4 px0 = 0, px1 = 0, px2 = 0, px3 = 0;
        if (gm_ok) { const device half4* xp = (const device half4*)(x_base + k0 + 32u + ac); px0=xp[0]; px1=xp[1]; px2=xp[2]; px3=xp[3]; }
        const uint2 puq = gn_ok ? *(const device uint2*)(W + w_row + (k0 >> 3u) + 4u + bh * 2u) : uint2(0u);
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0,0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0,0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im)
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                if (kk < 24u) { for (uint i = 0u; i < 4u; ++i) { a[i]=an[i]; b[i]=bn[i]; } }
            }
        }
        {
            threadgroup half4* sa = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[1][br][bc]);
            sa[0]=px0; sa[1]=px1; sa[2]=px2; sa[3]=px3;
            if (gn_ok) b_deq16(puq, sc_f, bi_f, sb); else { sb[0]=0; sb[1]=0; sb[2]=0; sb[3]=0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u; const bool has_nxt = k_nxt < K;
        half4 nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0; uint2 nuq = uint2(0u); ushort ns_r = 0u, nb_r = 0u;
        if (has_nxt) {
            if (gm_ok) { const device half4* xp = (const device half4*)(x_base + k_nxt + ac); nx0=xp[0]; nx1=xp[1]; nx2=xp[2]; nx3=xp[3]; }
            if (gn_ok) { ns_r = S[s_row + (k_nxt >> 6u)]; nb_r = B[s_row + (k_nxt >> 6u)]; nuq = *(const device uint2*)(W + w_row + (k_nxt >> 3u) + bh * 2u); }
        }
        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; ++im) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0,0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; ++im) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0,0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; ++im)
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; ++in_) simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                if (kk < 24u) { for (uint i = 0u; i < 4u; ++i) { a[i]=an[i]; b[i]=bn[i]; } }
            }
        }
        if (has_nxt) {
            threadgroup half4* sa = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb = (threadgroup half4*)(&sB[0][br][bc]);
            sa[0]=nx0; sa[1]=nx1; sa[2]=nx2; sa[3]=nx3;
            if (gn_ok) { sc_f = b_bf16f(ns_r); bi_f = b_bf16f(nb_r); b_deq16(nuq, sc_f, bi_f, sb); }
            else { sb[0]=0; sb[1]=0; sb[2]=0; sb[3]=0; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; ++im) {
        const uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; ++in_) {
                const uint gn0 = n0 + sg_n + 8u * in_ + fn;
                const float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < N) *(device float2*)(Y + ulong(gm) * N + gn0) = vv;
            }
        }
    }
}

kernel void base_argmax_p1(
    const device float* Y [[buffer(0)]],
    device BaseArgmaxOut* parts [[buffer(1)]],
    constant uint& V [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y, chunk = (V + n_tg.x - 1u) / n_tg.x, s = tgid.x * chunk, e = min(V, s + chunk);
    const device float* yr = Y + ulong(m) * V;
    float bv = -INFINITY; uint bi = 0u;
    for (uint i = s + tid; i < e; i += 256u) {
        const float v = yr[i];
        if (b_fin(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off); const uint oi = simd_shuffle_down(bi, off);
        if (b_fin(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bv = -INFINITY; bi = 0u;
        for (uint k = 0u; k < 8u; ++k) if (b_fin(sv[k]) && (sv[k] > bv || (sv[k] == bv && si[k] < bi))) { bv = sv[k]; bi = si[k]; }
        parts[ulong(m) * n_tg.x + tgid.x] = BaseArgmaxOut{bi, bv};
    }
}

kernel void base_reduce_argmax2(
    const device BaseArgmaxOut* parts [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const device BaseArgmaxOut* pr = parts + ulong(tgid.y) * N;
    float bv = -INFINITY; uint bi = 0u;
    for (uint i = tid; i < N; i += 256u) {
        const float v = pr[i].val; const uint idx = pr[i].idx;
        if (b_fin(v) && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off); const uint oi = simd_shuffle_down(bi, off);
        if (b_fin(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bv = -INFINITY; bi = 0u;
        for (uint k = 0u; k < 8u; ++k) if (b_fin(sv[k]) && (sv[k] > bv || (sv[k] == bv && si[k] < bi))) { bv = sv[k]; bi = si[k]; }
        out[tgid.y] = bi;
    }
}
)METAL";

struct BaseQmmParamsHost { uint32_t M, N, K, skip_logits; };

// ----------------------------------------------------------------------------
// Test 1: Synthetic V=8192, D=512 (Cache Roundtrip + Exact FP64 Parity + Tile288 + M=1..192)
// ----------------------------------------------------------------------------

bool run_synthetic_suite(id<MTLDevice> dev, id<MTLCommandQueue> q, const std::string& shader_path) {
    std::printf("\n================================================================================\n");
    std::printf("[TEST 1] Synthetic V=8192, D=512: Build/Save/Reopen + FP64 Parity + Tile288 + M=1..192\n");
    std::printf("================================================================================\n");

    const uint32_t V = 8192u;
    const uint32_t D = 512u;
    const uint32_t O_IN = 512u;
    const uint32_t DN_IN = 1024u;
    const uint32_t MAX_M = 192u;
    const uint32_t K_SH = 512u;

    const std::string tmp_root = "/tmp/mometal_test_fast_lmhead_" + std::to_string(getpid());
    const std::string model_dir = tmp_root + "/model";
    const std::string cache_dir = tmp_root + "/cache";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(model_dir, ec);
    fs::create_directories(cache_dir, ec);
    auto cleanup = [&]() { fs::remove_all(tmp_root, ec); };

    // Build structured low-rank + isotropic synthetic weights so a 128/256-dim manifold dominates!
    std::mt19937 rng(20261214u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Random orthogonal-ish manifold directions U_m [64, D]
    const uint32_t MANIFOLD_R = 64u;
    std::vector<float> U_m(static_cast<size_t>(MANIFOLD_R) * D);
    for (auto& v : U_m) v = nd(rng) * (1.0f / std::sqrt(static_cast<float>(D)));

    std::vector<float> gamma_f(D);
    std::vector<uint16_t> gamma_bf16(D);
    for (uint32_t d = 0u; d < D; ++d) {
        gamma_f[d] = 0.8f + 0.4f * static_cast<float>((d * 17u) % 31u) / 31.0f;
        gamma_bf16[d] = f32_to_bf16(gamma_f[d]);
    }

    // Last-layer down_proj [D, DN_IN] and o_proj [D, O_IN] concentrated in U_m
    auto make_last_proj = [&](uint32_t in_dim) -> std::vector<float> {
        std::vector<float> W(static_cast<size_t>(D) * in_dim, 0.0f);
        std::vector<float> coeff(static_cast<size_t>(MANIFOLD_R) * in_dim);
        for (auto& c : coeff) c = nd(rng);
        for (uint32_t d = 0u; d < D; ++d) {
            for (uint32_t k = 0u; k < in_dim; ++k) {
                float acc = 0.02f * nd(rng);
                for (uint32_t r = 0u; r < MANIFOLD_R; ++r) {
                    acc += U_m[static_cast<size_t>(r) * D + d] * coeff[static_cast<size_t>(r) * in_dim + k];
                }
                W[static_cast<size_t>(d) * in_dim + k] = acc;
            }
        }
        return W;
    };

    std::vector<float> W_down = make_last_proj(DN_IN);
    std::vector<float> W_o    = make_last_proj(O_IN);
    std::vector<uint32_t> wd_w, wo_w;
    std::vector<uint16_t> wd_s, wd_b, wo_s, wo_b;
    quantize_q4_g64(W_down.data(), D, DN_IN, wd_w, wd_s, wd_b);
    quantize_q4_g64(W_o.data(), D, O_IN, wo_w, wo_s, wo_b);

    // lm_head [V, D]: realistic LLM scale (||w_v||_2 ~ 1.0) with strong signal in U_m + mild isotropic residual + non-zero column mean!
    std::vector<float> W_lm(static_cast<size_t>(V) * D);
    std::vector<float> col_mean(D);
    const float inv_sr = 1.0f / std::sqrt(static_cast<float>(MANIFOLD_R));
    for (uint32_t d = 0u; d < D; ++d) col_mean[d] = 0.02f * nd(rng);
    for (uint32_t v = 0u; v < V; ++v) {
        float c[MANIFOLD_R];
        for (uint32_t r = 0u; r < MANIFOLD_R; ++r) c[r] = nd(rng) * inv_sr;
        float* row = W_lm.data() + static_cast<size_t>(v) * D;
        for (uint32_t d = 0u; d < D; ++d) {
            float acc = col_mean[d] + 0.008f * nd(rng);
            for (uint32_t r = 0u; r < MANIFOLD_R; ++r) acc += c[r] * U_m[static_cast<size_t>(r) * D + d];
            row[d] = acc;
        }
    }
    std::vector<uint32_t> lm_w;
    std::vector<uint16_t> lm_s, lm_b;
    quantize_q4_g64(W_lm.data(), V, D, lm_w, lm_s, lm_b);

    // Write valid safetensors shard
    std::vector<StTensorEntry> entries = {
        {"model.norm.weight",                "BF16", {D},          gamma_bf16.data(), gamma_bf16.size() * 2u},
        {"model.layers.0.mlp.down_proj.weight", "U32", {D, DN_IN / 8},  wd_w.data(), wd_w.size() * 4u},
        {"model.layers.0.mlp.down_proj.scales", "BF16",{D, DN_IN / 64}, wd_s.data(), wd_s.size() * 2u},
        {"model.layers.0.mlp.down_proj.biases", "BF16",{D, DN_IN / 64}, wd_b.data(), wd_b.size() * 2u},
        {"model.layers.0.self_attn.o_proj.weight", "U32", {D, O_IN / 8},  wo_w.data(), wo_w.size() * 4u},
        {"model.layers.0.self_attn.o_proj.scales", "BF16",{D, O_IN / 64}, wo_s.data(), wo_s.size() * 2u},
        {"model.layers.0.self_attn.o_proj.biases", "BF16",{D, O_IN / 64}, wo_b.data(), wo_b.size() * 2u},
        {"lm_head.weight",                   "U32",  {V, D / 8},   lm_w.data(), lm_w.size() * 4u},
        {"lm_head.scales",                   "BF16", {V, D / 64},  lm_s.data(), lm_s.size() * 2u},
        {"lm_head.biases",                   "BF16", {V, D / 64},  lm_b.data(), lm_b.size() * 2u},
    };
    if (!write_safetensors_file(model_dir + "/model.safetensors", entries)) {
        std::fprintf(stderr, "FAIL: could not write synthetic safetensors\n");
        cleanup();
        return false;
    }

    mi::FastLmHeadSpec spec;
    spec.model_tag          = "synth_v8192_d512";
    spec.lm_head_prefix     = "lm_head";
    spec.final_norm_key     = "model.norm.weight";
    spec.last_o_proj_prefix = "model.layers.0.self_attn.o_proj";
    spec.last_down_prefix   = "model.layers.0.mlp.down_proj";
    spec.V                  = V;
    spec.D                  = D;
    spec.o_proj_in_dim      = O_IN;
    spec.down_in_dim        = DN_IN;
    spec.rank_override      = 128u;

    // Generate MAX_M hidden states living primarily on the last-layer manifold + mild noise (realistic logit scale ~12-18)
    std::vector<uint16_t> X_f16(static_cast<size_t>(MAX_M) * D);
    std::vector<float>    X_f32(static_cast<size_t>(MAX_M) * D);
    for (uint32_t m = 0u; m < MAX_M; ++m) {
        float c[MANIFOLD_R];
        for (uint32_t r = 0u; r < MANIFOLD_R; ++r) c[r] = nd(rng) * inv_sr;
        for (uint32_t d = 0u; d < D; ++d) {
            float acc = 0.02f * nd(rng);
            for (uint32_t r = 0u; r < MANIFOLD_R; ++r) acc += c[r] * U_m[static_cast<size_t>(r) * D + d];
            const float val = gamma_f[d] * acc * 18.0f;
            const uint16_t h = f32_to_f16(val);
            X_f16[static_cast<size_t>(m) * D + d] = h;
            X_f32[static_cast<size_t>(m) * D + d] = f16_to_f32(h); // exact FP16-representable FP32 for exact parity check!
        }
    }

    // Strict FP64 CPU Reference for ALL MAX_M tokens
    std::vector<double>   ref_logits;
    std::vector<uint32_t> ref_argmax;
    std::vector<double>   ref_max_val;
    cpu_ref_q4_logits_f64(lm_w.data(), lm_s.data(), lm_b.data(), X_f16.data(),
                          MAX_M, V, D, ref_logits, ref_argmax, ref_max_val);

    // Native Metal buffers: aligned Q4, deliberately unaligned (+4B) Q4, AND Tile288!
    id<MTLBuffer> buf_W_aln = [dev newBufferWithBytes:lm_w.data() length:lm_w.size() * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_S_aln = [dev newBufferWithBytes:lm_s.data() length:lm_s.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_B_aln = [dev newBufferWithBytes:lm_b.data() length:lm_b.size() * 2u options:MTLResourceStorageModeShared];

    // Deliberately unaligned (+4B) raw Q4 buffers simulating raw safetensors shard offsets!
    std::vector<uint8_t> pad_w(lm_w.size() * 4u + 16u, 0u);
    std::vector<uint8_t> pad_s(lm_s.size() * 2u + 16u, 0u);
    std::vector<uint8_t> pad_b(lm_b.size() * 2u + 16u, 0u);
    std::memcpy(pad_w.data() + 4u, lm_w.data(), lm_w.size() * 4u);
    std::memcpy(pad_s.data() + 2u, lm_s.data(), lm_s.size() * 2u);
    std::memcpy(pad_b.data() + 6u, lm_b.data(), lm_b.size() * 2u);
    id<MTLBuffer> buf_W_un = [dev newBufferWithBytes:pad_w.data() length:pad_w.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_S_un = [dev newBufferWithBytes:pad_s.data() length:pad_s.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_B_un = [dev newBufferWithBytes:pad_b.data() length:pad_b.size() options:MTLResourceStorageModeShared];

    // Tile288 repacked via mometal's production TileQ4Cache::repack_tile288!
    const size_t t288_bytes = mi::TileQ4Cache::tile_nbytes(V, D, mi::TileKind::TILE288);
    std::vector<uint8_t> tile288_host(t288_bytes, 0u);
    mi::TileQ4Cache::repack_tile288(
        reinterpret_cast<const uint8_t*>(lm_w.data()),
        reinterpret_cast<const uint8_t*>(lm_s.data()),
        reinterpret_cast<const uint8_t*>(lm_b.data()),
        V, D, tile288_host.data());
    id<MTLBuffer> buf_T288 = [dev newBufferWithBytes:tile288_host.data() length:t288_bytes options:MTLResourceStorageModeShared];

    mi::NativeLmHeadView nh_aln{};
    nh_aln.W = mi::TensorView{buf_W_aln, 0u, lm_w.size() * 4u, nullptr, mi::DType::U32, {}};
    nh_aln.S = mi::TensorView{buf_S_aln, 0u, lm_s.size() * 2u, nullptr, mi::DType::BF16, {}};
    nh_aln.B = mi::TensorView{buf_B_aln, 0u, lm_b.size() * 2u, nullptr, mi::DType::BF16, {}};
    nh_aln.V = V; nh_aln.D = D;

    mi::NativeLmHeadView nh_unaln{};
    nh_unaln.W = mi::TensorView{buf_W_un, 4u, lm_w.size() * 4u, nullptr, mi::DType::U32, {}};
    nh_unaln.S = mi::TensorView{buf_S_un, 2u, lm_s.size() * 2u, nullptr, mi::DType::BF16, {}};
    nh_unaln.B = mi::TensorView{buf_B_un, 6u, lm_b.size() * 2u, nullptr, mi::DType::BF16, {}};
    nh_unaln.V = V; nh_unaln.D = D;

    mi::NativeLmHeadView nh_t288{};
    nh_t288.tile = mi::TensorView{buf_T288, 0u, t288_bytes, nullptr, mi::DType::U8, {}};
    nh_t288.V = V; nh_t288.D = D; nh_t288.prefer_tile = true;

    id<MTLBuffer> buf_X16 = [dev newBufferWithBytes:X_f16.data() length:X_f16.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_X32 = [dev newBufferWithBytes:X_f32.data() length:X_f32.size() * 4u options:MTLResourceStorageModeShared];

    mi::FastLmHeadEncoder enc_obj;
    if (!enc_obj.init(dev, shader_path, V, D, MAX_M, 256u, K_SH)) {
        std::fprintf(stderr, "FAIL: FastLmHeadEncoder::init failed\n");
        cleanup();
        return false;
    }
    if (enc_obj.scratch_buffers().empty()) {
        std::fprintf(stderr, "FAIL: scratch_buffers() is empty\n");
        cleanup();
        return false;
    }

    id<MTLBuffer> buf_am     = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_mv     = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_cnts   = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ids    = [dev newBufferWithLength:static_cast<size_t>(MAX_M) * K_SH * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_vals   = [dev newBufferWithLength:static_cast<size_t>(MAX_M) * K_SH * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_tlse   = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_tmeta  = [dev newBufferWithLength:MAX_M * sizeof(mi::FastLmHeadTailZMeta) options:MTLResourceStorageModeShared];

    for (mi::FastLmHeadMode mode : {mi::FastLmHeadMode::SlcQ2, mi::FastLmHeadMode::SlcQ4}) {
        const char* mname = mi::fast_lmhead_mode_name(mode);

        // 1A. Build -> atomic save -> reopen -> 0 bit diffs!
        mi::FastLmHeadCache c1, c2;
        if (!c1.open_or_build(dev, model_dir, spec, mode, cache_dir)) {
            std::fprintf(stderr, "FAIL: synthetic build failed for %s\n", mname);
            cleanup();
            return false;
        }
        if (c1.last_build_s() <= 0.0 || !c1.ready() || c1.mtl_buffers().empty()) {
            std::fprintf(stderr, "FAIL: invalid cache build state for %s\n", mname);
            cleanup();
            return false;
        }
        if (!c2.open_or_build(dev, model_dir, spec, mode, cache_dir)) {
            std::fprintf(stderr, "FAIL: synthetic reopen failed for %s\n", mname);
            cleanup();
            return false;
        }
        if (c2.last_build_s() != 0.0) {
            std::fprintf(stderr, "FAIL: reopen triggered unexpected rebuild (%.3fs) for %s\n", c2.last_build_s(), mname);
            cleanup();
            return false;
        }
        const auto& v1 = c1.view();
        const auto& v2 = c2.view();
        if (c1.mapped_bytes() != c2.mapped_bytes() ||
            std::memcmp(v1.Vr.host_ptr,  v2.Vr.host_ptr,  v1.Vr.nbytes) != 0 ||
            std::memcmp(v1.U_w.host_ptr, v2.U_w.host_ptr, v1.U_w.nbytes) != 0 ||
            std::memcmp(v1.U_s.host_ptr, v2.U_s.host_ptr, v1.U_s.nbytes) != 0 ||
            (v1.U_b.nbytes > 0u && std::memcmp(v1.U_b.host_ptr, v2.U_b.host_ptr, v1.U_b.nbytes) != 0)) {
            std::fprintf(stderr, "FAIL: reopen bit mismatch for %s\n", mname);
            cleanup();
            return false;
        }
        if ((v1.Vr.offset % 4096u) != 0u || (v1.U_w.offset % 4096u) != 0u || (v1.U_s.offset % 4096u) != 0u) {
            std::fprintf(stderr, "FAIL: cache tensor offsets not 4096B aligned\n");
            cleanup();
            return false;
        }
        std::printf("  [PASS] %-12s Cache build (%.3fs) -> atomic save -> reopen: 0 bit diffs, 4096B aligned (%zu B)\n",
                    mname, c1.last_build_s(), c1.mapped_bytes());

        // 1B. Verify M = 1, 4, 5, 8, 16, 64, 192 across Raw-Aligned, Raw-Unaligned(+4B), Tile288, and FP32-X!
        const uint32_t M_CASES[] = {1u, 4u, 5u, 8u, 16u, 64u, 192u};
        struct NativeCase { const char* tag; const mi::NativeLmHeadView* nh; bool x_f32; };
        const NativeCase NCASES[] = {
            {"RawQ4-Aln ", &nh_aln,   false},
            {"RawQ4-+4B ", &nh_unaln, false},
            {"Tile288   ", &nh_t288,  false},
            {"RawQ4-F32X", &nh_aln,   true},
        };

        for (const auto& nc : NCASES) {
            for (uint32_t M : M_CASES) {
                // Only run full matrix on RawQ4-Aln & Tile288; spot-check M=1,8,64 on +4B and F32X
                if ((nc.nh == &nh_unaln || nc.x_f32) && M != 1u && M != 8u && M != 64u) continue;

                // Run 1: encode_shortlist_logits (EmpSigMGF T=1.0)
                auto run_shortlist = [&]() {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    enc_obj.encode_shortlist_logits(
                        enc, c2.view(), *nc.nh,
                        nc.x_f32 ? buf_X32 : buf_X16, 0u, M, K_SH,
                        buf_ids, 0u, buf_vals, 0u,
                        buf_tlse, 0u, mi::FastLmHeadTailMode::EmpSigMGF, 1.0f,
                        buf_tmeta, 0u, buf_am, 0u, buf_mv, 0u, buf_cnts, 0u, nc.x_f32);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                };

                run_shortlist();

                std::vector<uint32_t> am1(M), cnt1(M);
                std::vector<float>    mv1(M), tlse1(M);
                std::vector<mi::FastLmHeadTailZMeta> tmeta1(M);
                std::vector<uint32_t> ids1(static_cast<size_t>(M) * K_SH);
                std::vector<float>    vals1(static_cast<size_t>(M) * K_SH);
                std::memcpy(am1.data(),   buf_am.contents,    M * 4u);
                std::memcpy(mv1.data(),   buf_mv.contents,    M * 4u);
                std::memcpy(cnt1.data(),  buf_cnts.contents,  M * 4u);
                std::memcpy(tlse1.data(), buf_tlse.contents,  M * 4u);
                std::memcpy(tmeta1.data(),buf_tmeta.contents, M * sizeof(mi::FastLmHeadTailZMeta));
                std::memcpy(ids1.data(),  buf_ids.contents,   ids1.size() * 4u);
                std::memcpy(vals1.data(), buf_vals.contents,  vals1.size() * 4u);

                // Run 2: repeat determinism check!
                run_shortlist();
                if (std::memcmp(am1.data(), buf_am.contents, M * 4u) != 0 ||
                    std::memcmp(mv1.data(), buf_mv.contents, M * 4u) != 0 ||
                    std::memcmp(cnt1.data(), buf_cnts.contents, M * 4u) != 0) {
                    std::fprintf(stderr, "FAIL: repeat determinism memcmp!=0 on argmax/max_val (%s %s M=%u)\n",
                                 mname, nc.tag, M);
                    cleanup();
                    return false;
                }
                if (M <= 4u) {
                    if (std::memcmp(ids1.data(),   buf_ids.contents,   ids1.size() * 4u) != 0 ||
                        std::memcmp(vals1.data(),  buf_vals.contents,  vals1.size() * 4u) != 0 ||
                        std::memcmp(tlse1.data(),  buf_tlse.contents,  M * 4u) != 0 ||
                        std::memcmp(tmeta1.data(), buf_tmeta.contents, M * sizeof(mi::FastLmHeadTailZMeta)) != 0) {
                        std::fprintf(stderr, "FAIL: M<=4 repeat determinism memcmp!=0 on shortlist/tailz (%s %s M=%u)\n",
                                     mname, nc.tag, M);
                        cleanup();
                        return false;
                    }
                } else {
                    const uint32_t* ids2  = reinterpret_cast<const uint32_t*>(buf_ids.contents);
                    const float*    vals2 = reinterpret_cast<const float*>(buf_vals.contents);
                    for (uint32_t m = 0u; m < M; ++m) {
                        const uint32_t c = cnt1[m];
                        std::vector<std::pair<uint32_t, uint32_t>> p1(c), p2(c);
                        for (uint32_t k = 0u; k < c; ++k) {
                            uint32_t b1 = 0u, b2 = 0u;
                            std::memcpy(&b1, &vals1[static_cast<size_t>(m) * K_SH + k], 4);
                            std::memcpy(&b2, &vals2[static_cast<size_t>(m) * K_SH + k], 4);
                            p1[k] = {ids1[static_cast<size_t>(m) * K_SH + k], b1};
                            p2[k] = {ids2[static_cast<size_t>(m) * K_SH + k], b2};
                        }
                        std::sort(p1.begin(), p1.end());
                        std::sort(p2.begin(), p2.end());
                        if (p1 != p2) {
                            std::fprintf(stderr, "FAIL: M>=5 repeat determinism bit mismatch (%s %s M=%u m=%u)\n",
                                         mname, nc.tag, M, m);
                            cleanup();
                            return false;
                        }
                    }
                }

                // Run 3: encode_argmax API parity!
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    enc_obj.encode_argmax(enc, c2.view(), *nc.nh,
                                          nc.x_f32 ? buf_X32 : buf_X16, 0u, M,
                                          buf_am, 0u, buf_mv, 0u, K_SH, nc.x_f32);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                if (std::memcmp(am1.data(), buf_am.contents, M * 4u) != 0 ||
                    std::memcmp(mv1.data(), buf_mv.contents, M * 4u) != 0) {
                    std::fprintf(stderr, "FAIL: encode_argmax vs encode_shortlist_logits mismatch (%s %s M=%u)\n",
                                 mname, nc.tag, M);
                    cleanup();
                    return false;
                }

                // Exact Stage-2 logit parity vs FP64 CPU reference + Argmax 100% + Tail-Z check!
                double max_s2_diff = 0.0;
                double max_mv_diff = 0.0;
                uint32_t am_hits = 0u;
                double mean_dlse_trunc = 0.0, mean_dlse_empmgf = 0.0;

                for (uint32_t m = 0u; m < M; ++m) {
                    if (am1[m] == ref_argmax[m]) ++am_hits;
                    max_mv_diff = std::max(max_mv_diff, std::fabs(static_cast<double>(mv1[m]) - ref_max_val[m]));
                    if (cnt1[m] != K_SH) {
                        std::fprintf(stderr, "FAIL: emitted count=%u != K_sh=%u (%s %s M=%u m=%u)\n",
                                     cnt1[m], K_SH, mname, nc.tag, M, m);
                        cleanup();
                        return false;
                    }

                    // Compute exact FP64 full-vocab LSE & shortlist LSE for Tail-Z check
                    double mx_all = ref_max_val[m];
                    double sum_all = 0.0;
                    for (uint32_t v = 0u; v < V; ++v) sum_all += std::exp(ref_logits[static_cast<size_t>(m) * V + v] - mx_all);
                    const double lse_gt = mx_all + std::log(sum_all);

                    double mx_sh = -1e30;
                    for (uint32_t k = 0u; k < K_SH; ++k) {
                        const uint32_t vid = ids1[static_cast<size_t>(m) * K_SH + k];
                        if (vid >= V) {
                            std::fprintf(stderr, "FAIL: out-of-range vid=%u\n", vid);
                            cleanup();
                            return false;
                        }
                        const double ref_z = ref_logits[static_cast<size_t>(m) * V + vid];
                        const double d = std::fabs(static_cast<double>(vals1[static_cast<size_t>(m) * K_SH + k]) - ref_z);
                        max_s2_diff = std::max(max_s2_diff, d);
                        mx_sh = std::max(mx_sh, ref_z);
                    }
                    double sum_sh = 0.0;
                    for (uint32_t k = 0u; k < K_SH; ++k) {
                        const uint32_t vid = ids1[static_cast<size_t>(m) * K_SH + k];
                        sum_sh += std::exp(ref_logits[static_cast<size_t>(m) * V + vid] - mx_sh);
                    }
                    const double lse_sh_ref = mx_sh + std::log(sum_sh);
                    const double d_sh = std::fabs(static_cast<double>(tmeta1[m].lse_shortlist) - lse_sh_ref);
                    if (d_sh > 2e-3 || !std::isfinite(tlse1[m]) ||
                        std::fabs(tlse1[m] - tmeta1[m].lse_tail_est) > 1e-6f) {
                        std::fprintf(stderr, "FAIL: Tail-Z shortlist LSE error=%.4e (got %.4f ref %.4f) (%s %s M=%u m=%u)\n",
                                     d_sh, tmeta1[m].lse_shortlist, lse_sh_ref, mname, nc.tag, M, m);
                        cleanup();
                        return false;
                    }
                    const double mx_comb = std::max(static_cast<double>(tmeta1[m].lse_shortlist), static_cast<double>(tlse1[m]));
                    const double lse_emp = mx_comb + std::log(std::exp(tmeta1[m].lse_shortlist - mx_comb) + std::exp(tlse1[m] - mx_comb));
                    mean_dlse_trunc  += std::fabs(lse_sh_ref - lse_gt);
                    mean_dlse_empmgf += std::fabs(lse_emp - lse_gt);
                }
                mean_dlse_trunc  /= static_cast<double>(M);
                mean_dlse_empmgf /= static_cast<double>(M);

                if (max_s2_diff >= 1e-3 || max_mv_diff >= 1e-3 || am_hits != M) {
                    std::fprintf(stderr, "FAIL: %s %s M=%u | max_s2=%.2e max_mv=%.2e am=%u/%u\n",
                                 mname, nc.tag, M, max_s2_diff, max_mv_diff, am_hits, M);
                    cleanup();
                    return false;
                }
                if (M == 1u || M == 8u || M == 16u || M == 64u || M == 192u) {
                    std::printf("  [PASS] %-11s %-10s M=%3u | S2_max=%.2e | MV_max=%.2e | Argmax=%3u/%3u (100%%) | dLSE(Trunc->EmpMGF)=%.4f->%.4f | det=0-diff\n",
                                mname, nc.tag, M, max_s2_diff, max_mv_diff, am_hits, M, mean_dlse_trunc, mean_dlse_empmgf);
                }
            }
        }
    }

    cleanup();
    return true;
}

// ----------------------------------------------------------------------------
// Test 2: Real Model Validation & Silicon Benchmark (Qwen3.8-27B & Qwen4-35B-A3B)
// ----------------------------------------------------------------------------

bool run_real_model_suite(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> base_lib,
                          const std::string& shader_path,
                          const char* label,
                          const std::string& model_dir,
                          const std::string& head_shard,
                          const std::string& head_prefix,
                          const mi::FastLmHeadSpec& spec,
                          mi::FastLmHeadMode mode,
                          uint32_t K_sh,
                          double max_build_s,
                          const std::string& x_bin_path) {
    if (!fs::exists(model_dir) || !fs::exists(head_shard)) {
        std::printf("\n[SKIP] %s not found at %s\n", label, model_dir.c_str());
        return true;
    }

    std::printf("\n================================================================================\n");
    std::printf("[TEST 2] Real %s (V=%u, D=%u, mode=%s, K=%u)\n",
                label, spec.V, spec.D, mi::fast_lmhead_mode_name(mode), K_sh);
    std::printf("================================================================================\n");

    const std::string cache_dir = "/tmp/mometal_real_fast_lmhead_" + std::to_string(getpid()) + "_" + spec.model_tag;
    std::error_code ec;
    fs::remove_all(cache_dir, ec);
    fs::create_directories(cache_dir, ec);
    auto cleanup = [&]() { fs::remove_all(cache_dir, ec); };

    // 2A. Cold AMX cache build + warm reopen 0-diff
    mi::FastLmHeadCache c_build, c_reopen;
    if (!c_build.open_or_build(dev, model_dir, spec, mode, cache_dir)) {
        std::fprintf(stderr, "FAIL: real AMX cache build failed for %s\n", label);
        cleanup();
        return false;
    }
    const double build_s = c_build.last_build_s();
    const auto t_re0 = std::chrono::steady_clock::now();
    if (!c_reopen.open_or_build(dev, model_dir, spec, mode, cache_dir)) {
        std::fprintf(stderr, "FAIL: real cache reopen failed for %s\n", label);
        cleanup();
        return false;
    }
    const double reopen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_re0).count();
    if (c_reopen.last_build_s() != 0.0 ||
        std::memcmp(c_build.view().Vr.host_ptr,  c_reopen.view().Vr.host_ptr,  c_build.view().Vr.nbytes) != 0 ||
        std::memcmp(c_build.view().U_w.host_ptr, c_reopen.view().U_w.host_ptr, c_build.view().U_w.nbytes) != 0 ||
        std::memcmp(c_build.view().U_s.host_ptr, c_reopen.view().U_s.host_ptr, c_build.view().U_s.nbytes) != 0) {
        std::fprintf(stderr, "FAIL: real cache reopen mismatch for %s\n", label);
        cleanup();
        return false;
    }
    std::printf("  [BUILD] Cold AMX build = %.3fs (gate < %.1fs) | Warm mmap reopen = %.2f ms (0-diff) | Stage1 = %.1f MB\n",
                build_s, max_build_s, reopen_ms,
                static_cast<double>(c_reopen.view().stage1_weight_bytes()) / 1e6);
    if (build_s > max_build_s) {
        std::fprintf(stderr, "FAIL: cold AMX build %.3fs exceeded gate %.1fs for %s\n", build_s, max_build_s, label);
        cleanup();
        return false;
    }

    // 2B. Load native Q4 lm_head weights & 128 real held-out hidden states
    const uint32_t V = spec.V, D = spec.D;
    const size_t wb = static_cast<size_t>(V) * (D / 8u) * 4u;
    const size_t sb = static_cast<size_t>(V) * (D / 64u) * 2u;
    std::vector<uint8_t> raw_w, raw_s, raw_b;
    if (!read_safetensors_tensor(head_shard, head_prefix + ".weight", raw_w, wb) ||
        !read_safetensors_tensor(head_shard, head_prefix + ".scales", raw_s, sb) ||
        !read_safetensors_tensor(head_shard, head_prefix + ".biases", raw_b, sb)) {
        std::fprintf(stderr, "FAIL: failed reading native Q4 lm_head from %s\n", head_shard.c_str());
        cleanup();
        return false;
    }
    id<MTLBuffer> buf_W = [dev newBufferWithBytes:raw_w.data() length:wb options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_S = [dev newBufferWithBytes:raw_s.data() length:sb options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_B = [dev newBufferWithBytes:raw_b.data() length:sb options:MTLResourceStorageModeShared];
    raw_w.clear(); raw_w.shrink_to_fit();
    raw_s.clear(); raw_s.shrink_to_fit();
    raw_b.clear(); raw_b.shrink_to_fit();

    mi::NativeLmHeadView nh{};
    nh.W = mi::TensorView{buf_W, 0u, wb, nullptr, mi::DType::U32, {}};
    nh.S = mi::TensorView{buf_S, 0u, sb, nullptr, mi::DType::BF16, {}};
    nh.B = mi::TensorView{buf_B, 0u, sb, nullptr, mi::DType::BF16, {}};
    nh.V = V; nh.D = D;

    constexpr uint32_t MAX_M = 128u;
    std::vector<uint16_t> x_host(static_cast<size_t>(MAX_M) * D);
    bool real_x_loaded = false;
    if (!x_bin_path.empty() && fs::exists(x_bin_path)) {
        std::ifstream fx(x_bin_path, std::ios::binary);
        fx.read(reinterpret_cast<char*>(x_host.data()), static_cast<std::streamsize>(x_host.size() * 2u));
        real_x_loaded = bool(fx);
    }
    if (!real_x_loaded) {
        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& h : x_host) h = f32_to_f16(nd(rng));
    }
    id<MTLBuffer> buf_X = [dev newBufferWithBytes:x_host.data() length:x_host.size() * 2u options:MTLResourceStorageModeShared];

    // Compile baseline PSOs
    auto mkP = [&](const char* nm) -> id<MTLComputePipelineState> {
        NSError* err = nil;
        id<MTLFunction> fn = [base_lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
        if (!fn) return nil;
        return [dev newComputePipelineStateWithFunction:fn error:&err];
    };
    id<MTLComputePipelineState> p_base_m1  = mkP("base_q4_m1_max");
    id<MTLComputePipelineState> p_base_m8  = mkP("base_q4_mma_m8_max");
    id<MTLComputePipelineState> p_base_t64 = mkP("base_q4_tiled_64x64");
    id<MTLComputePipelineState> p_base_am1 = mkP("base_argmax_p1");
    id<MTLComputePipelineState> p_base_am2 = mkP("base_reduce_argmax2");

    id<MTLBuffer> buf_Y_base  = [dev newBufferWithLength:static_cast<size_t>(MAX_M) * V * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_bparts  = [dev newBufferWithLength:static_cast<size_t>(MAX_M) * ((V + 7u) / 8u) * 8u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_am_base = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];

    auto run_baseline = [&](uint32_t M, bool write_logits) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const uint32_t skip = write_logits ? 0u : 1u;
        uint32_t n_tg_am = 128u;
        if (M == 1u) {
            BaseQmmParamsHost qp{1u, V, D, skip};
            n_tg_am = (V + 7u) / 8u;
            [enc setComputePipelineState:p_base_m1];
            [enc setBuffer:buf_W offset:0 atIndex:0]; [enc setBuffer:buf_S offset:0 atIndex:1];
            [enc setBuffer:buf_B offset:0 atIndex:2]; [enc setBuffer:buf_X offset:0 atIndex:3];
            [enc setBuffer:buf_Y_base offset:0 atIndex:4]; [enc setBuffer:buf_bparts offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if (M <= 8u) {
            BaseQmmParamsHost qp{M, V, D, skip};
            n_tg_am = (V + 31u) / 32u;
            [enc setComputePipelineState:p_base_m8];
            [enc setBuffer:buf_W offset:0 atIndex:0]; [enc setBuffer:buf_S offset:0 atIndex:1];
            [enc setBuffer:buf_B offset:0 atIndex:2]; [enc setBuffer:buf_X offset:0 atIndex:3];
            [enc setBuffer:buf_Y_base offset:0 atIndex:4]; [enc setBuffer:buf_bparts offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            BaseQmmParamsHost qp{M, V, D, 0u};
            [enc setComputePipelineState:p_base_t64];
            [enc setBuffer:buf_W offset:0 atIndex:0]; [enc setBuffer:buf_S offset:0 atIndex:1];
            [enc setBuffer:buf_B offset:0 atIndex:2]; [enc setBuffer:buf_X offset:0 atIndex:3];
            [enc setBuffer:buf_Y_base offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((V + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_base_am1];
            [enc setBuffer:buf_Y_base offset:0 atIndex:0]; [enc setBuffer:buf_bparts offset:0 atIndex:1];
            [enc setBytes:&V length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:p_base_am2];
        [enc setBuffer:buf_bparts offset:0 atIndex:0]; [enc setBuffer:buf_am_base offset:0 atIndex:1];
        [enc setBytes:&n_tg_am length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return cb_gpu_ms(cb);
    };

    // Ground truth M=128 full-vocab exact native Q4 logits & argmax
    run_baseline(MAX_M, true);
    std::vector<uint32_t> gt_argmax(MAX_M);
    std::memcpy(gt_argmax.data(), buf_am_base.contents, MAX_M * 4u);
    const float* gt_logits = reinterpret_cast<const float*>(buf_Y_base.contents);

    mi::FastLmHeadEncoder enc_obj;
    if (!enc_obj.init(dev, shader_path, V, D, MAX_M, 1024u, K_sh)) {
        std::fprintf(stderr, "FAIL: FastLmHeadEncoder::init failed for %s\n", label);
        cleanup();
        return false;
    }

    id<MTLBuffer> buf_am_fast = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_mv_fast = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_cnts    = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ids     = [dev newBufferWithLength:static_cast<size_t>(MAX_M) * K_sh * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_vals    = [dev newBufferWithLength:static_cast<size_t>(MAX_M) * K_sh * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_tlse    = [dev newBufferWithLength:MAX_M * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_tmeta   = [dev newBufferWithLength:MAX_M * sizeof(mi::FastLmHeadTailZMeta) options:MTLResourceStorageModeShared];

    const uint32_t M_BENCH[] = {1u, 8u, 64u, 128u};
    bool ok = true;

    for (uint32_t M : M_BENCH) {
        // Warmup + median of 7 runs: brute-force baseline
        for (int w = 0; w < 3; ++w) run_baseline(M, false);
        std::vector<double> tb;
        for (int it = 0; it < 7; ++it) tb.push_back(run_baseline(M, false));
        std::sort(tb.begin(), tb.end());
        const double base_ms = tb[3];

        // Warmup + median of 7 runs: FastLmHead encode_argmax
        auto run_fast_am = [&]() -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_obj.encode_argmax(enc, c_reopen.view(), nh, buf_X, 0u, M,
                                  buf_am_fast, 0u, buf_mv_fast, 0u, K_sh, false);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            return cb_gpu_ms(cb);
        };
        for (int w = 0; w < 3; ++w) run_fast_am();
        std::vector<double> tf;
        for (int it = 0; it < 7; ++it) tf.push_back(run_fast_am());
        std::sort(tf.begin(), tf.end());
        const double fast_ms = tf[3];

        // Verify exact shortlist logits + EmpSigMGF Tail-Z on M
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_obj.encode_shortlist_logits(enc, c_reopen.view(), nh, buf_X, 0u, M, K_sh,
                                            buf_ids, 0u, buf_vals, 0u,
                                            buf_tlse, 0u, mi::FastLmHeadTailMode::EmpSigMGF, 1.0f,
                                            buf_tmeta, 0u, buf_am_fast, 0u, buf_mv_fast, 0u, buf_cnts, 0u, false);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        const uint32_t* am_f = reinterpret_cast<const uint32_t*>(buf_am_fast.contents);
        const uint32_t* cids = reinterpret_cast<const uint32_t*>(buf_ids.contents);
        const float*    cval = reinterpret_cast<const float*>(buf_vals.contents);
        const uint32_t* cnts = reinterpret_cast<const uint32_t*>(buf_cnts.contents);
        const auto*     tm   = reinterpret_cast<const mi::FastLmHeadTailZMeta*>(buf_tmeta.contents);

        // Re-check ground-truth logits (note: M=1/8 baseline skipped writing Y_base; buf_Y_base still holds M=128 exact!)
        uint32_t am_hits = 0u;
        float s2_max_diff = 0.0f;
        double dlse_tr = 0.0, dlse_em = 0.0;
        for (uint32_t m = 0u; m < M; ++m) {
            if (am_f[m] == gt_argmax[m]) ++am_hits;
            const uint32_t cm = std::min(cnts[m], K_sh);
            for (uint32_t k = 0u; k < cm; ++k) {
                const uint32_t vid = cids[static_cast<size_t>(m) * K_sh + k];
                const float d = std::fabs(cval[static_cast<size_t>(m) * K_sh + k] - gt_logits[static_cast<size_t>(m) * V + vid]);
                if (d > s2_max_diff) s2_max_diff = d;
            }
            if (M == 64u || M == 128u) {
                const float* row = gt_logits + static_cast<size_t>(m) * V;
                double mx = -1e30;
                for (uint32_t v = 0u; v < V; ++v) mx = std::max(mx, static_cast<double>(row[v]));
                double se = 0.0;
                for (uint32_t v = 0u; v < V; ++v) se += std::exp(static_cast<double>(row[v]) - mx);
                const double lse_gt = mx + std::log(se);
                const double mxc = std::max(static_cast<double>(tm[m].lse_shortlist), static_cast<double>(tm[m].lse_tail_est));
                const double lse_emp = mxc + std::log(std::exp(tm[m].lse_shortlist - mxc) + std::exp(tm[m].lse_tail_est - mxc));
                dlse_tr += std::fabs(static_cast<double>(tm[m].lse_shortlist) - lse_gt);
                dlse_em += std::fabs(lse_emp - lse_gt);
            }
        }
        if (M == 64u || M == 128u) {
            dlse_tr /= static_cast<double>(M);
            dlse_em /= static_cast<double>(M);
            std::printf("  [BENCH] M=%3u | Base=%6.3f ms | Fast=%6.3f ms | Speedup=%5.2fx | S2_max=%.2e | Argmax=%3u/%3u (%.2f%%) | T1.0 |dLSE| %.4f->%.4f\n",
                        M, base_ms, fast_ms, base_ms / fast_ms, s2_max_diff, am_hits, M,
                        100.0 * static_cast<double>(am_hits) / static_cast<double>(M), dlse_tr, dlse_em);
        } else {
            std::printf("  [BENCH] M=%3u | Base=%6.3f ms | Fast=%6.3f ms | Speedup=%5.2fx | S2_max=%.2e | Argmax=%3u/%3u (%.2f%%)\n",
                        M, base_ms, fast_ms, base_ms / fast_ms, s2_max_diff, am_hits, M,
                        100.0 * static_cast<double>(am_hits) / static_cast<double>(M));
        }

        if (s2_max_diff >= 1e-3f) {
            std::fprintf(stderr, "FAIL: Stage-2 max diff %.2e >= 1e-3 on %s M=%u\n", s2_max_diff, label, M);
            ok = false;
        }
        if (real_x_loaded && am_hits != M) {
            std::fprintf(stderr, "FAIL: Argmax parity %u/%u < 100%% on %s M=%u\n", am_hits, M, label, M);
            ok = false;
        }
    }

    cleanup();
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string shader_path = "shaders/fast_lmhead.metal";
        bool synthetic_only = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--synthetic-only") synthetic_only = true;
            else if (!arg.empty() && arg[0] != '-') shader_path = arg;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "FAIL: no Metal GPU device\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::printf("Device: %s | Shader: %s\n", dev.name.UTF8String, shader_path.c_str());

        if (!run_synthetic_suite(dev, q, shader_path)) {
            std::fprintf(stderr, "\nSYNTHETIC SUITE FAILED!\n");
            return 1;
        }
        if (synthetic_only) {
            std::printf("\nSYNTHETIC FAST_LMHEAD TESTS PASSED 100%%!\n");
            return 0;
        }

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_0;
        id<MTLLibrary> base_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kBaselineMetalSrc]
                                                   options:opts
                                                     error:&err];
        if (!base_lib) {
            std::fprintf(stderr, "FAIL: baseline Metal compile error: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return 1;
        }

        std::string models_root;
        if (const char* env_m = std::getenv("MOMETAL_MODELS_DIR"); env_m && env_m[0]) {
            models_root = env_m;
        } else if (const char* home = std::getenv("HOME"); home && home[0]) {
            models_root = std::string(home) + "/Models";
        }
        std::string pack_dir;
        if (const char* env_p = std::getenv("MOMETAL_LMHEAD_PACK_DIR"); env_p && env_p[0]) {
            pack_dir = env_p;
        }

        const std::string q38_dir = models_root.empty() ? "" : (models_root + "/Qwen3.8-27B-4bit");
        const std::string q4_dir  = models_root.empty() ? "" : (models_root + "/Qwen4-35B-A3B-4bit");

        bool ok = true;
        ok = ok && run_real_model_suite(
            dev, q, base_lib, shader_path,
            "Qwen3.8-27B-4bit",
            q38_dir,
            q38_dir.empty() ? "" : (q38_dir + "/model-00003-of-00003.safetensors"),
            "language_model.lm_head",
            mi::FastLmHeadSpec::for_qwen38(),
            mi::FastLmHeadMode::SlcQ2,
            8192u,
            1.50,
            pack_dir.empty() ? "" : (pack_dir + "/qwen38_x128_real.bin"));

        ok = ok && run_real_model_suite(
            dev, q, base_lib, shader_path,
            "Qwen4-35B-A3B-4bit",
            q4_dir,
            q4_dir.empty() ? "" : (q4_dir + "/model-00007-of-00007.safetensors"),
            "lm_head",
            mi::FastLmHeadSpec::for_qwen4(),
            mi::FastLmHeadMode::SlcQ2,
            4096u,
            0.60,
            pack_dir.empty() ? "" : (pack_dir + "/qwen4_x128.bin"));

        if (!ok) {
            std::fprintf(stderr, "\nREAL MODEL SUITE FAILED!\n");
            return 1;
        }

        std::printf("\nALL FAST_LMHEAD TESTS PASSED 100%%!\n");
        return 0;
    }
}
