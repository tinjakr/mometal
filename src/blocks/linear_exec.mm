#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear_exec.hpp"
#include "../core/options.hpp"
#include "../core/metal_bind.hpp"
#include "../core/tile_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace mi::blocks {

namespace {

struct QmmParamsHost {
    uint32_t M, N, K, add_residual;
};

struct QmmSkParamsHost {
    uint32_t M, N, K, add_residual, num_splits;
};

struct UnivLinParamsHost {
    uint32_t M = 0u;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t add_residual = 0u;
    uint32_t row_bytes = 0u;
    uint32_t group_size = 64u;
    uint32_t scale_block_n = 0u;
    uint32_t scale_dtype = 3u;
    uint32_t num_splits = 1u;
    float    softcap = 0.0f;
    uint32_t k_blocks = 0u;
    uint32_t shift_pack = 0xFFFFu;
};
static_assert(sizeof(UnivLinParamsHost) == 48u);

inline uint32_t pow2_shift_or_ff(uint32_t v) noexcept {
    if (v == 0u || (v & (v - 1u)) != 0u) return 0xFFu;
    return static_cast<uint32_t>(__builtin_ctz(v));
}

inline UnivLinParamsHost make_univ_params(const MatRef& w, uint32_t M, uint32_t add_res,
                                          uint32_t num_splits = 1u, float softcap = 0.0f) noexcept {
    UnivLinParamsHost p{};
    p.M             = M;
    p.N             = w.out_dim;
    p.K             = w.in_dim;
    p.add_residual  = add_res;
    p.row_bytes     = w.effective_row_bytes();
    p.group_size    = w.group_size;
    p.scale_block_n = w.scale_block_n;
    p.scale_dtype   = w.scale_dtype;
    p.num_splits    = num_splits;
    p.softcap       = softcap;
    p.k_blocks      = (w.k_blocks_override != 0u)
        ? w.k_blocks_override
        : ((w.group_size > 0u) ? ((w.in_dim + w.group_size - 1u) / w.group_size) : 0u);
    p.shift_pack    = pow2_shift_or_ff(w.group_size) | (pow2_shift_or_ff(w.scale_block_n) << 8u);
    return p;
}

struct UnivS2GatherParamsHost {
    UnivLinParamsHost lin{};
    uint32_t K_sh = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(UnivS2GatherParamsHost) == 64u);

struct UnivAneStageParamsHost {
    UnivLinParamsHost lin{};
    uint32_t row_start     = 0u;
    uint32_t row_count     = 0u;
    uint32_t col_start     = 0u;
    uint32_t col_count     = 0u;
    uint32_t dst_stride_i8 = 0u;
    uint32_t fwht_blk      = 0u;
    float    fwht_scale    = 1.0f;
    uint32_t pad0          = 0u;
};
static_assert(sizeof(UnivAneStageParamsHost) == 80u);

inline TensorView view_or_dummy(const TensorView& tv, id<MTLBuffer> dummy) noexcept {
    if (tv.buffer != nil) return tv;
    TensorView d;
    d.buffer = dummy;
    d.offset = 0u;
    return d;
}

id<MTLLibrary> load_universal_library(id<MTLDevice> dev) {
    id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "universal_linear_m30.metallib");
    if (!lib) {
        throw std::runtime_error("LinearExec: failed to load universal_linear_m30.metallib / universal_linear.metal");
    }
    return lib;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline void barrier_if_concurrent(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

inline uint64_t kat_splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline uint16_t kat_f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float kat_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t kat_f32_to_f16(float f) noexcept {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

inline float kat_f16_to_f32(uint16_t u) noexcept {
    _Float16 h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

bool run_m4_nax_kat_quick(MetalContext& ctx, std::string& detail_out) {
    // Lightweight in-process NAX KAT (M=65, N=83, K=128): unaligned M & N, huge-scale group (sc=80),
    // canary guard band beyond N and M, compared against FP64 reference (class H >= 12.0 bits).
    constexpr uint32_t M = 65u, N = 83u, K = 128u;
    constexpr uint32_t KW = (K + 7u) >> 3;
    constexpr uint32_t KG = (K + 63u) >> 6;
    constexpr uint32_t kCanaryElems = 64u;
    constexpr float kCanaryVal = -98765.25f;

    try {
        @autoreleasepool {
            id<MTLComputePipelineState> pso = ctx.pipeline("m4_matmul", "qmm_q4_g64_tiled_f16x_m4");
            if (!pso) {
                detail_out = "failed to resolve qmm_q4_g64_tiled_f16x_m4 pipeline";
                return false;
            }
            uint64_t rng = 0x4E41584B41543031ull;
            std::vector<uint32_t> W(static_cast<size_t>(N) * KW, 0u);
            std::vector<uint16_t> S(static_cast<size_t>(N) * KG, 0u);
            std::vector<uint16_t> B(static_cast<size_t>(N) * KG, 0u);
            std::vector<double> W_f64(static_cast<size_t>(N) * K, 0.0);

            for (uint32_t n = 0u; n < N; ++n) {
                for (uint32_t g = 0u; g < KG; ++g) {
                    const bool huge = (g == KG - 1u) && ((n & 3u) == 0u);
                    const float sc = huge ? 80.0f : (0.04f + 0.02f * static_cast<float>(n % 5u));
                    const float bi = huge ? -600.0f : (-7.5f * sc);
                    const uint16_t sb = kat_f32_to_bf16(sc);
                    const uint16_t bb = kat_f32_to_bf16(bi);
                    S[static_cast<size_t>(n) * KG + g] = sb;
                    B[static_cast<size_t>(n) * KG + g] = bb;
                    const double sc_d = static_cast<double>(kat_bf16_to_f32(sb));
                    const double bi_d = static_cast<double>(kat_bf16_to_f32(bb));
                    for (uint32_t kk = 0u; kk < 64u; ++kk) {
                        const uint32_t k = g * 64u + kk;
                        const uint32_t qv = static_cast<uint32_t>(kat_splitmix64(rng) & 15u);
                        W[static_cast<size_t>(n) * KW + (k >> 3)] |= (qv << ((k & 7u) * 4u));
                        W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(qv) * sc_d + bi_d;
                    }
                }
            }

            std::vector<uint16_t> X(static_cast<size_t>(M) * K);
            std::vector<double> X_f64(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < X.size(); ++i) {
                const float u = static_cast<float>(kat_splitmix64(rng) & 0xFFFFu) / 32768.0f - 1.0f;
                const uint16_t h = kat_f32_to_f16(u * 0.5f);
                X[i] = h;
                X_f64[i] = static_cast<double>(kat_f16_to_f32(h));
            }

            std::vector<float> Y_init(static_cast<size_t>(M) * N + kCanaryElems, kCanaryVal);
            id<MTLBuffer> buf_w = ctx.alloc_shared_copy(W.data(), W.size() * sizeof(uint32_t));
            id<MTLBuffer> buf_s = ctx.alloc_shared_copy(S.data(), S.size() * sizeof(uint16_t));
            id<MTLBuffer> buf_b = ctx.alloc_shared_copy(B.data(), B.size() * sizeof(uint16_t));
            id<MTLBuffer> buf_x = ctx.alloc_shared_copy(X.data(), X.size() * sizeof(uint16_t));
            id<MTLBuffer> buf_y = ctx.alloc_shared_copy(Y_init.data(), Y_init.size() * sizeof(float));

            const QmmParamsHost p{M, N, K, 0u};
            id<MTLCommandBuffer> cb = ctx.new_command_buffer(/*retained_references=*/true);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_w offset:0 atIndex:0];
            [enc setBuffer:buf_s offset:0 atIndex:1];
            [enc setBuffer:buf_b offset:0 atIndex:2];
            [enc setBuffer:buf_x offset:0 atIndex:3];
            [enc setBuffer:buf_y offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "nax_kat_quick");

            const float* Y = static_cast<const float*>([buf_y contents]);
            for (uint32_t c = 0u; c < kCanaryElems; ++c) {
                if (Y[static_cast<size_t>(M) * N + c] != kCanaryVal) {
                    detail_out = "NAX KAT canary clobbered at tail index " + std::to_string(c);
                    return false;
                }
            }
            double err_sq = 0.0, ref_sq = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    const float got = Y[static_cast<size_t>(m) * N + n];
                    if (!std::isfinite(got)) {
                        detail_out = "NAX KAT non-finite output";
                        return false;
                    }
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        acc += X_f64[static_cast<size_t>(m) * K + k] * W_f64[static_cast<size_t>(n) * K + k];
                    }
                    const double d = static_cast<double>(got) - acc;
                    err_sq += d * d;
                    ref_sq += acc * acc;
                }
            }
            const double rel_rms = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
            const double eff_bits = (rel_rms > 0.0) ? -std::log2(rel_rms) : 53.0;
            if (eff_bits < 12.0) {
                detail_out = "NAX KAT effective bits below class-H floor (12.0): " + std::to_string(eff_bits);
                return false;
            }
            detail_out = "NAX KAT passed (eff_bits=" + std::to_string(eff_bits) + ", 0 canary faults)";
            return true;
        }
    } catch (const std::exception& e) {
        detail_out = std::string("NAX KAT exception: ") + e.what();
        return false;
    } catch (...) {
        detail_out = "NAX KAT unknown exception";
        return false;
    }
}

// Safe fast-path thresholds for single-FMA (1 + q/16) 64-row tiled dequantization:
//   |sc| < 2048.0  (BF16 abs bits < 0x4500 -> max 2040.0 -> |16*sc| <= 32640)
//   |bi| < 32768.0 (BF16 abs bits < 0x4700 -> max 32640  -> |bi - 16*sc| <= 65280 <= 65504 FP16 max)
// Also flags Inf/NaN (>= 0x7F80) as overflow so they route to the safe row-scaled PSO.
constexpr uint16_t kBf16MaxSafeScaleBits = 0x4500u; // 2048.0f
constexpr uint16_t kBf16MaxSafeBiasBits  = 0x4700u; // 32768.0f

bool resolve_cpu_view(const TensorView& tv, const uint8_t*& out_ptr, size_t& out_avail) noexcept {
    out_ptr = nullptr;
    out_avail = 0u;
    if (tv.host_ptr != nullptr && tv.nbytes > 0u) {
        out_ptr = tv.host_ptr;
        out_avail = tv.nbytes;
        return true;
    }
    if (tv.buffer != nil) {
        id<MTLBuffer> buf = (id<MTLBuffer>)tv.buffer;
        if ([buf storageMode] != MTLStorageModePrivate) {
            const void* base = [buf contents];
            const size_t blen = static_cast<size_t>([buf length]);
            if (base != nullptr && tv.offset <= blen) {
                out_ptr = static_cast<const uint8_t*>(base) + tv.offset;
                out_avail = blen - tv.offset;
                return true;
            }
        }
    }
    return false;
}

bool scan_bf16_array_ge(const uint8_t* bytes, size_t count, uint16_t limit_bits) noexcept {
    constexpr size_t kChunk = 1024u;
    size_t i = 0u;
    while (i < count) {
        const size_t n = std::min(kChunk, count - i);
        uint16_t mx = 0u;
        for (size_t j = 0u; j < n; ++j) {
            uint16_t v = 0u;
            std::memcpy(&v, bytes + (i + j) * 2u, 2u);
            const uint16_t av = static_cast<uint16_t>(v & 0x7FFFu);
            if (av > mx) mx = av;
        }
        if (mx >= limit_bits) return true;
        i += n;
    }
    return false;
}

bool scan_tile_sb_overflow(const uint8_t* base, size_t n_tiles,
                           size_t tile_stride, size_t sb_off, size_t n_pairs) noexcept {
    constexpr size_t kChunkTiles = 256u;
    size_t ti = 0u;
    while (ti < n_tiles) {
        const size_t batch = std::min(kChunkTiles, n_tiles - ti);
        uint16_t max_s = 0u;
        uint16_t max_b = 0u;
        for (size_t b = 0u; b < batch; ++b) {
            const uint8_t* p = base + (ti + b) * tile_stride + sb_off;
            for (size_t j = 0u; j < n_pairs; ++j) {
                uint16_t sv = 0u, bv = 0u;
                std::memcpy(&sv, p + j * 4u + 0u, 2u);
                std::memcpy(&bv, p + j * 4u + 2u, 2u);
                const uint16_t as = static_cast<uint16_t>(sv & 0x7FFFu);
                const uint16_t ab = static_cast<uint16_t>(bv & 0x7FFFu);
                if (as > max_s) max_s = as;
                if (ab > max_b) max_b = ab;
            }
        }
        if (max_s >= kBf16MaxSafeScaleBits || max_b >= kBf16MaxSafeBiasBits) return true;
        ti += batch;
    }
    return false;
}

bool scan_tile_psb_overflow(const uint8_t* base, size_t n_tiles,
                            size_t tile_stride, size_t psb_off, uint32_t exp_base) noexcept {
    constexpr size_t kChunkTiles = 256u;
    size_t ti = 0u;
    while (ti < n_tiles) {
        const size_t batch = std::min(kChunkTiles, n_tiles - ti);
        uint16_t max_s = 0u;
        uint16_t max_b = 0u;
        for (size_t b = 0u; b < batch; ++b) {
            const uint8_t* p = base + (ti + b) * tile_stride + psb_off;
            for (size_t j = 0u; j < 8u; ++j) {
                uint16_t pv = 0u, sv = 0u, bv = 0u;
                std::memcpy(&pv, p + j * 2u, 2u);
                TileQ4Cache::unpack_psb_bits(pv, exp_base, sv, bv);
                const uint16_t as = static_cast<uint16_t>(sv & 0x7FFFu);
                const uint16_t ab = static_cast<uint16_t>(bv & 0x7FFFu);
                if (as > max_s) max_s = as;
                if (ab > max_b) max_b = ab;
            }
        }
        if (max_s >= kBf16MaxSafeScaleBits || max_b >= kBf16MaxSafeBiasBits) return true;
        ti += batch;
    }
    return false;
}

constexpr uint32_t kPsbMaxExpBase = 223u;

bool resolve_tile272_exp_noexcept(const Q4MatRef& w, uint32_t& out_exp) noexcept {
    out_exp = 0u;
    if (w.tile.buffer == nil) return false;
    if (w.tile_kind == TileKind::TILE272 && w.tile_exp_base0 >= 1u && w.tile_exp_base0 <= kPsbMaxExpBase) {
        out_exp = w.tile_exp_base0;
        return true;
    }
    TileMeta tm{};
    if (TileQ4Cache::lookup_view_meta(w.tile, tm) &&
        tm.kind == TileKind::TILE272 && tm.exp_base0 >= 1u && tm.exp_base0 <= kPsbMaxExpBase) {
        out_exp = tm.exp_base0;
        return true;
    }
    return false;
}

bool resolve_tile272_exp(const Q4MatRef& w, uint32_t& out_exp) {
    if (resolve_tile272_exp_noexcept(w, out_exp)) return true;
    if (w.is_tile272()) {
        throw std::runtime_error("LinearExec: TILE272 weight missing valid exp_base metadata");
    }
    return false;
}

bool resolve_tile544_exp_noexcept(const Q4MatRef& g, uint32_t& out_exp_pack) noexcept {
    out_exp_pack = 0u;
    if (g.tile.buffer == nil) return false;
    if (g.tile_kind == TileKind::TILE544 &&
        g.tile_exp_base0 >= 1u && g.tile_exp_base0 <= kPsbMaxExpBase &&
        g.tile_exp_base1 >= 1u && g.tile_exp_base1 <= kPsbMaxExpBase) {
        out_exp_pack = static_cast<uint32_t>(g.tile_exp_base0) |
                       (static_cast<uint32_t>(g.tile_exp_base1) << 8u);
        return true;
    }
    TileMeta tm{};
    if (TileQ4Cache::lookup_view_meta(g.tile, tm) &&
        tm.kind == TileKind::TILE544 &&
        tm.exp_base0 >= 1u && tm.exp_base0 <= kPsbMaxExpBase &&
        tm.exp_base1 >= 1u && tm.exp_base1 <= kPsbMaxExpBase) {
        out_exp_pack = static_cast<uint32_t>(tm.exp_base0) |
                       (static_cast<uint32_t>(tm.exp_base1) << 8u);
        return true;
    }
    return false;
}

bool resolve_tile544_exp(const Q4MatRef& g, uint32_t& out_exp_pack) {
    if (resolve_tile544_exp_noexcept(g, out_exp_pack)) return true;
    if (g.is_tile544()) {
        throw std::runtime_error("LinearExec: TILE544 weight missing valid exp_base0/exp_base1 metadata");
    }
    return false;
}

inline size_t hash_combine(size_t h, uint64_t v) noexcept {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    v *= 0xc4ceb9fe1a85ec53ull;
    v ^= v >> 33;
    return h ^ (static_cast<size_t>(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

struct ScanKey {
    uint8_t   kind = 0u; // 0 = raw (s,b), 1 = tile288, 2 = tile576, 3 = tile272, 4 = tile544
    uintptr_t buf0 = 0u;
    size_t    off0 = 0u;
    uintptr_t buf1 = 0u;
    size_t    off1 = 0u;
    uint32_t  n    = 0u;
    uint32_t  k    = 0u;

    bool operator==(const ScanKey& o) const noexcept {
        return kind == o.kind && buf0 == o.buf0 && off0 == o.off0 &&
               buf1 == o.buf1 && off1 == o.off1 && n == o.n && k == o.k;
    }
};

struct ScanKeyHash {
    size_t operator()(const ScanKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.kind);
        h = hash_combine(h, static_cast<uint64_t>(k.buf0));
        h = hash_combine(h, static_cast<uint64_t>(k.off0));
        h = hash_combine(h, static_cast<uint64_t>(k.buf1));
        h = hash_combine(h, static_cast<uint64_t>(k.off1));
        h = hash_combine(h, (static_cast<uint64_t>(k.n) << 32) | static_cast<uint64_t>(k.k));
        return h;
    }
};

struct ScanEntry {
    __weak id buf0_weak = nil;
    __weak id buf1_weak = nil;
    bool has_ovf = true;
};

struct OvfPsoKey {
    uint8_t  kind  = 0u; // 0 = raw lin, 1 = tile288, 2 = raw sw, 3 = tile576, 4 = tile272, 5 = tile544
    uint8_t  flags = 0u; // bit0 = a16, bit1 = add_res
    uint32_t n     = 0u;
    uint32_t k     = 0u;

    bool operator==(const OvfPsoKey& o) const noexcept {
        return kind == o.kind && flags == o.flags && n == o.n && k == o.k;
    }
};

struct OvfPsoKeyHash {
    size_t operator()(const OvfPsoKey& k) const noexcept {
        size_t h = (static_cast<size_t>(k.kind) << 8) | static_cast<size_t>(k.flags);
        h = hash_combine(h, (static_cast<uint64_t>(k.n) << 32) | static_cast<uint64_t>(k.k));
        return h;
    }
};

} // namespace

struct LinearExec::UnivPsoSet {
    std::atomic<bool> ready{false};
    std::atomic<bool> matmul_ready{false};
    id<MTLComputePipelineState> gemv1 = nil;
    id<MTLComputePipelineState> gemv1_sk = nil;
    id<MTLComputePipelineState> mma8 = nil;
    id<MTLComputePipelineState> tiled = nil;
    id<MTLComputePipelineState> swiglu1 = nil;
    id<MTLComputePipelineState> swiglu_mma8 = nil;
    id<MTLComputePipelineState> swiglu_tiled = nil;
    id<MTLComputePipelineState> head_argmax1 = nil;
    id<MTLComputePipelineState> s2_gather = nil;
    id<MTLComputePipelineState> ane_stage_mat = nil;
    id<MTLComputePipelineState> ane_stage_gateup = nil;
};

struct LinearExec::UnivCache {
    id<MTLDevice>  dev = nil;
    id<MTLLibrary> lib = nil;
    id<MTLBuffer>  dummy_buf = nil;
    std::string    cache_tag;
    std::mutex     mtx;
    id<MTLComputePipelineState> pso_sk_reduce1 = nil;
    id<MTLComputePipelineState> pso_silu_mul   = nil;
    std::array<UnivPsoSet, static_cast<size_t>(QuantKind::COUNT)> sets{};
};

struct LinearExec::OvfCache {
    id<MTLDevice>  dev = nil;
    id<MTLLibrary> lib = nil;
    std::string    cache_tag;
    PipelineHints  lin_hints{};
    PipelineHints  sw_hints{};
    PipelineHints  tile_hints{};
    std::mutex     mtx;
    std::unordered_map<ScanKey, ScanEntry, ScanKeyHash> scan_memo;
    std::unordered_map<OvfPsoKey, id<MTLComputePipelineState>, OvfPsoKeyHash> ovf_psos;
};

bool LinearExec::check_raw_scale_overflow(const Q4MatRef& w) noexcept {
    if (w.out_dim == 0u || w.in_dim == 0u || (w.in_dim & 63u) != 0u) return true;
    if ((w.s.dtype != DType::BF16 && w.s.dtype != DType::UNKNOWN) ||
        (w.b.dtype != DType::BF16 && w.b.dtype != DType::UNKNOWN)) {
        return true;
    }
    const size_t n_sb = static_cast<size_t>(w.out_dim) * static_cast<size_t>(w.in_dim >> 6u);
    const size_t need_bytes = n_sb * sizeof(uint16_t);
    const uint8_t* s_ptr = nullptr;
    const uint8_t* b_ptr = nullptr;
    size_t s_avail = 0u, b_avail = 0u;
    if (!resolve_cpu_view(w.s, s_ptr, s_avail) || s_avail < need_bytes) return true;
    if (!resolve_cpu_view(w.b, b_ptr, b_avail) || b_avail < need_bytes) return true;
    if (scan_bf16_array_ge(s_ptr, n_sb, kBf16MaxSafeScaleBits)) return true;
    if (scan_bf16_array_ge(b_ptr, n_sb, kBf16MaxSafeBiasBits))  return true;
    return false;
}

bool LinearExec::check_tile288_scale_overflow(const Q4MatRef& w) noexcept {
    if (w.out_dim == 0u || w.in_dim == 0u || (w.in_dim & 63u) != 0u) return true;
    const size_t n_slabs = (static_cast<size_t>(w.out_dim) + 31u) >> 5u;
    const size_t g_cnt   = static_cast<size_t>(w.in_dim) >> 6u;
    const size_t n_tiles = n_slabs * g_cnt * 4u;
    const size_t need_bytes = n_tiles * 288u;
    const uint8_t* ptr = nullptr;
    size_t avail = 0u;
    if (!resolve_cpu_view(w.tile, ptr, avail) || avail < need_bytes) return true;
    return scan_tile_sb_overflow(ptr, n_tiles, 288u, 256u, 8u);
}

bool LinearExec::check_tile576_scale_overflow(const Q4MatRef& g) noexcept {
    if (g.out_dim == 0u || g.in_dim == 0u || (g.out_dim & 31u) != 0u || (g.in_dim & 63u) != 0u) return true;
    const size_t n_slabs = static_cast<size_t>(g.out_dim) >> 5u;
    const size_t g_cnt   = static_cast<size_t>(g.in_dim) >> 6u;
    const size_t n_tiles = n_slabs * g_cnt * 4u;
    const size_t need_bytes = n_tiles * 576u;
    const uint8_t* ptr = nullptr;
    size_t avail = 0u;
    if (!resolve_cpu_view(g.tile, ptr, avail) || avail < need_bytes) return true;
    return scan_tile_sb_overflow(ptr, n_tiles, 576u, 512u, 16u);
}

bool LinearExec::check_tile272_scale_overflow(const Q4MatRef& w) noexcept {
    if (w.out_dim == 0u || w.in_dim == 0u || (w.in_dim & 63u) != 0u) return true;
    uint32_t exp_base = 0u;
    if (!resolve_tile272_exp_noexcept(w, exp_base)) return true;
    // O(1) mathematical guarantee: exp_base <= 130 => s_exp <= 137 (|sc| <= 2040 < 2048)
    // and |bi| <= 16 * 2040 = 32640 < 32768 for every packed 16-bit code.
    if (exp_base <= 130u) return false;
    const size_t n_slabs = (static_cast<size_t>(w.out_dim) + 31u) >> 5u;
    const size_t g_cnt   = static_cast<size_t>(w.in_dim) >> 6u;
    const size_t n_tiles = n_slabs * g_cnt * 4u;
    const size_t need_bytes = n_tiles * 272u;
    const uint8_t* ptr = nullptr;
    size_t avail = 0u;
    if (!resolve_cpu_view(w.tile, ptr, avail) || avail < need_bytes) return true;
    return scan_tile_psb_overflow(ptr, n_tiles, 272u, 256u, exp_base);
}

bool LinearExec::check_tile544_scale_overflow(const Q4MatRef& g) noexcept {
    if (g.out_dim == 0u || g.in_dim == 0u || (g.out_dim & 31u) != 0u || (g.in_dim & 63u) != 0u) return true;
    uint32_t exp_pack = 0u;
    if (!resolve_tile544_exp_noexcept(g, exp_pack)) return true;
    const uint32_t exp0 = exp_pack & 0xFFu;
    const uint32_t exp1 = (exp_pack >> 8u) & 0xFFu;
    if (exp0 <= 130u && exp1 <= 130u) return false;
    const size_t n_slabs = static_cast<size_t>(g.out_dim) >> 5u;
    const size_t g_cnt   = static_cast<size_t>(g.in_dim) >> 6u;
    const size_t n_tiles = n_slabs * g_cnt * 4u;
    const size_t need_bytes = n_tiles * 544u;
    const uint8_t* ptr = nullptr;
    size_t avail = 0u;
    if (!resolve_cpu_view(g.tile, ptr, avail) || avail < need_bytes) return true;
    if (exp0 > 130u && scan_tile_psb_overflow(ptr, n_tiles, 544u, 512u, exp0)) return true;
    if (exp1 > 130u && scan_tile_psb_overflow(ptr, n_tiles, 544u, 528u, exp1)) return true;
    return false;
}

bool LinearExec::probe_metal4_nax(MetalContext& ctx) {
    const bool force_m4   = options::get_bool(options::OptionId::ForceMetal4, false);
    const bool disable_m4 = options::get_bool(options::OptionId::DisableMetal4, false);
    NaxKatResult kat{};
    kat.emulated = !ctx.supports_apple10();
    if (!should_enable_metal4_nax(ctx.supports_metal4(), ctx.supports_apple10(), force_m4, disable_m4)) {
        kat.attempted = false;
        kat.active = false;
        kat.detail = "Metal 4 NAX disabled by policy or unsupported";
        ctx.set_nax_kat_result(kat);
        return false;
    }
    kat.attempted = true;
    if (ctx.force_nax_kat_fail()) {
        kat.passed = false;
        kat.forced_fail = true;
        kat.active = false;
        kat.detail = "forced-fail mode: Metal 4 NAX left off";
        ctx.set_nax_kat_result(kat);
        return false;
    }
#ifdef MOMETAL_SHADER_DIR
    const std::string m4_shader_path = std::string(MOMETAL_SHADER_DIR) + "/m4_matmul.metal";
#else
    const std::string m4_shader_path = "shaders/m4_matmul.metal";
#endif
    if (!ctx.load_library_metal4("m4_matmul", m4_shader_path)) {
        kat.passed = false;
        kat.active = false;
        kat.detail = "failed to load m4_matmul library";
        ctx.set_nax_kat_result(kat);
        return false;
    }
    kat.passed = run_m4_nax_kat_quick(ctx, kat.detail);
    kat.active = kat.passed;
    ctx.set_nax_kat_result(kat);
    return kat.active;
}

void LinearExec::init(MetalContext& ctx,
                      const std::vector<mi::LinearShape>& lin_shapes,
                      const std::vector<std::pair<uint32_t, uint32_t>>& sw_shapes,
                      const LinearExecConfig& cfg) {
    init(ctx.device(), lin_shapes, sw_shapes, cfg, &ctx);
}

void LinearExec::init(id dev_id,
                      const std::vector<mi::LinearShape>& lin_shapes,
                      const std::vector<std::pair<uint32_t, uint32_t>>& sw_shapes,
                      const LinearExecConfig& cfg,
                      MetalContext* opt_ctx) {
    lins_.clear();
    sws_.clear();
    ovf_cache_.reset();
    univ_cache_.reset();
    n_psos_ = 0;
    enable_q4d_gemv1_ = cfg.enable_q4d_gemv1;
    metal4_nax_active_ = false;
    lane_layout_ok_    = (opt_ctx == nullptr) || opt_ctx->supports_register_direct_lane();
    const bool allow_tile_q4 = cfg.enable_tile_q4 && lane_layout_ok_;
    pso_smalln_ = nil;
    pso_m4_tiled_ = nil;
    pso_m4_tiled_a16_ = nil;
    pso_m4_sw_ = nil;
    pso_m4_sw_a16_ = nil;

    for (const auto& [N, K] : sw_shapes) {
        std::string why;
        if (!mi::swiglu_supported(N, K, &why)) {
            throw std::runtime_error("LinearExec: " + why);
        }
    }

    bool need_m4_lin_base = false;
    bool need_m4_lin_a16  = false;
    for (const auto& ls : lin_shapes) {
        if (ls.a16) need_m4_lin_a16 = true;
        else        need_m4_lin_base = true;
    }
    const bool need_m4_sw = !sw_shapes.empty();

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)dev_id;
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("LinearExec: embedded tfc_linear_m30.metallib unavailable");
        }
        id<MTLLibrary> q4d_lib = nil;
        if (cfg.enable_q4d_gemv1) {
            q4d_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
            if (q4d_lib == nil) {
                throw std::runtime_error("LinearExec: embedded tfc_q4dec_m30.metallib unavailable");
            }
        }

        const PipelineHints sw_hints   = PipelineHints::immutable_buffers(0x3Fu, cfg.tg_mult32);
        const PipelineHints lin_hints  = PipelineHints::immutable_buffers(cfg.imm_mask ? cfg.imm_mask : 0x7u, cfg.tg_mult32);
        const PipelineHints tile_hints = PipelineHints::immutable_buffers(0x1u, cfg.tg_mult32);
        const PipelineHints red_hints  = PipelineHints::immutable_buffers(0x0u, cfg.tg_mult32);
        ovf_cache_ = std::make_shared<OvfCache>();
        ovf_cache_->dev        = dev;
        ovf_cache_->lib        = lib;
        ovf_cache_->cache_tag  = cfg.cache_tag;
        ovf_cache_->lin_hints  = lin_hints;
        ovf_cache_->sw_hints   = sw_hints;
        ovf_cache_->tile_hints = tile_hints;

        univ_cache_ = std::make_shared<UnivCache>();
        univ_cache_->dev       = dev;
        univ_cache_->cache_tag = cfg.cache_tag + "_univ";
        univ_cache_->dummy_buf = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        if (univ_cache_->dummy_buf != nil) {
            std::memset([univ_cache_->dummy_buf contents], 0, 64u);
        }
        for (QuantKind qk : cfg.quant_kinds) {
            if (qk != QuantKind::Q4_G64_MLX && qk < QuantKind::COUNT) {
                (void)resolve_univ_psos(qk);
            }
        }
        auto make_fc = [&](id<MTLLibrary> target_lib, const char* fn,
                           const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                           const std::vector<std::pair<uint32_t, bool>>& bs,
                           const PipelineHints& h) -> id {
            ++n_psos_;
            return MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, target_lib, fn, u32s, bs, h);
        };

        sws_.reserve(sw_shapes.size());
        for (const auto& [N, K] : sw_shapes) {
            SwSet s;
            s.n = N;
            s.k = K;
            for (int r = 0; r < mi::SW_COUNT; ++r) {
                const mi::TfcLinearArgs a = mi::swiglu_tfc_args(r, N, K, /*has_scale_ovf=*/false);
                s.pso[r] = make_fc(lib, a.fn, a.u32, a.b, sw_hints);
            }
            if (allow_tile_q4 && (N % 32u) == 0u && (K % 64u) == 0u) {
                const std::vector<std::pair<uint32_t, uint32_t>> nk = {
                    {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}
                };
                const std::vector<std::pair<uint32_t, uint32_t>> nk_p = {
                    {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_QUANT_SCHEME, 1u}
                };
                s.t576_gemv1 = make_fc(lib, "tfc_sw_t576_gemv1", nk,   {}, tile_hints);
                s.t576_nb1   = make_fc(lib, "tfc_sw_t576_nb1",   nk,   {}, tile_hints);
                s.t576_m9    = make_fc(lib, "tfc_sw_t576_m9",    nk,   {}, tile_hints);
                s.t576_m10   = make_fc(lib, "tfc_sw_t576_m10",   nk,   {}, tile_hints);
                s.t576_nb2   = make_fc(lib, "tfc_sw_t576_nb2",   nk,   {}, tile_hints);
                s.t576_nb3   = make_fc(lib, "tfc_sw_t576_nb3",   nk,   {}, tile_hints);
                s.t576_tiled = make_fc(lib, "tfc_sw_t576_tiled", nk,   {{mi::fc::FC_HAS_SCALE_OVF, false}}, tile_hints);
                s.t544_gemv1 = make_fc(lib, "tfc_sw_t576_gemv1", nk_p, {}, tile_hints);
                s.t544_nb1   = make_fc(lib, "tfc_sw_t576_nb1",   nk_p, {}, tile_hints);
                s.t544_m9    = make_fc(lib, "tfc_sw_t576_m9",    nk_p, {}, tile_hints);
                s.t544_m10   = make_fc(lib, "tfc_sw_t576_m10",   nk_p, {}, tile_hints);
                s.t544_nb2   = make_fc(lib, "tfc_sw_t576_nb2",   nk_p, {}, tile_hints);
                s.t544_nb3   = make_fc(lib, "tfc_sw_t576_nb3",   nk_p, {}, tile_hints);
                s.t544_tiled = make_fc(lib, "tfc_sw_t576_tiled", nk_p, {{mi::fc::FC_HAS_SCALE_OVF, false}}, tile_hints);
            }
            sws_.push_back(s);
        }

        std::unordered_map<uint64_t, uint32_t> tile_roles_by_nk;
        if (allow_tile_q4) {
            for (const auto& ls : lin_shapes) {
                if (ls.N > 0u && ls.K > 0u && (ls.N % 64u) == 0u && (ls.K % 64u) == 0u) {
                    const uint64_t nk_key = (static_cast<uint64_t>(ls.N) << 32u) | static_cast<uint64_t>(ls.K);
                    tile_roles_by_nk[nk_key] |= ls.roles;
                }
            }
        }

        lins_.reserve(lin_shapes.size());
        for (const auto& ls : lin_shapes) {
            LinSet s;
            s.n = ls.N;
            s.k = ls.K;
            s.a16 = ls.a16;
            for (int r = 0; r < mi::LIN_COUNT; ++r) {
                const bool need_layout_free = !lane_layout_ok_ &&
                    (r == mi::LIN1_ST || r == mi::LIN1_RES || r == mi::LIN2_ST || r == mi::LIN2_RES ||
                     r == mi::LIN3_ST || r == mi::LIN3_RES);
                if (((ls.roles >> r) & 1u) || need_layout_free) {
                    const mi::TfcLinearArgs a = mi::linear_tfc_args(r, ls.N, ls.K, ls.a16, /*has_scale_ovf=*/false);
                    const bool is_red = (r == mi::LIN_RED || r == mi::LIN_RED1 || r == mi::LIN_RED8);
                    s.pso[r] = make_fc(lib, a.fn, a.u32, a.b, is_red ? red_hints : lin_hints);
                }
            }
            const uint64_t nk_key = (static_cast<uint64_t>(ls.N) << 32u) | static_cast<uint64_t>(ls.K);
            auto tr_it = tile_roles_by_nk.find(nk_key);
            if (allow_tile_q4 && tr_it != tile_roles_by_nk.end()) {
                const uint32_t tile_roles = tr_it->second;
                tile_roles_by_nk.erase(tr_it);
                for (int r : {mi::LIN_RED, mi::LIN_RED1, mi::LIN_RED8}) {
                    if (((tile_roles >> r) & 1u) && s.pso[r] == nil) {
                        const mi::TfcLinearArgs a = mi::linear_tfc_args(r, ls.N, ls.K, ls.a16, /*has_scale_ovf=*/false);
                        s.pso[r] = make_fc(lib, a.fn, a.u32, a.b, red_hints);
                    }
                }
                const std::vector<std::pair<uint32_t, uint32_t>> nk = {
                    {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}
                };
                const std::vector<std::pair<uint32_t, uint32_t>> nk_p = {
                    {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_QUANT_SCHEME, 1u}
                };
                s.t288_gemv1 = make_fc(lib, "tfc_lin_t288_gemv1", nk,   {}, tile_hints);
                s.t288_nb1   = make_fc(lib, "tfc_lin_t288_nb1",   nk,   {}, tile_hints);
                s.t288_m9    = make_fc(lib, "tfc_lin_t288_m9",    nk,   {}, tile_hints);
                s.t288_m10   = make_fc(lib, "tfc_lin_t288_m10",   nk,   {}, tile_hints);
                s.t288_nb2   = make_fc(lib, "tfc_lin_t288_nb2",   nk,   {}, tile_hints);
                s.t288_nb3   = make_fc(lib, "tfc_lin_t288_nb3",   nk,   {}, tile_hints);
                s.t288_tiled = make_fc(lib, "tfc_lin_t288_tiled", nk,   {{mi::fc::FC_HAS_SCALE_OVF, false}}, tile_hints);
                s.t272_gemv1 = make_fc(lib, "tfc_lin_t288_gemv1", nk_p, {}, tile_hints);
                s.t272_nb1   = make_fc(lib, "tfc_lin_t288_nb1",   nk_p, {}, tile_hints);
                s.t272_m9    = make_fc(lib, "tfc_lin_t288_m9",    nk_p, {}, tile_hints);
                s.t272_m10   = make_fc(lib, "tfc_lin_t288_m10",   nk_p, {}, tile_hints);
                s.t272_nb2   = make_fc(lib, "tfc_lin_t288_nb2",   nk_p, {}, tile_hints);
                s.t272_nb3   = make_fc(lib, "tfc_lin_t288_nb3",   nk_p, {}, tile_hints);
                s.t272_tiled = make_fc(lib, "tfc_lin_t288_tiled", nk_p, {{mi::fc::FC_HAS_SCALE_OVF, false}}, tile_hints);
                if ((tile_roles >> mi::LIN1_P) & 1u) {
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk2 = {
                        {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, 2u}
                    };
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk2_p = {
                        {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, 2u}, {mi::fc::FC_QUANT_SCHEME, 1u}
                    };
                    s.t288_gemv1_p = make_fc(lib, "tfc_lin_t288_gemv1_part", nksk2,   {}, tile_hints);
                    s.t272_gemv1_p = make_fc(lib, "tfc_lin_t288_gemv1_part", nksk2_p, {}, tile_hints);
                }
                if ((tile_roles >> mi::LIN8_P) & 1u) {
                    const uint32_t sk = mi::linear_sk(ls.K);
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk = {
                        {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, sk}
                    };
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk_p = {
                        {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, sk}, {mi::fc::FC_QUANT_SCHEME, 1u}
                    };
                    s.t288_nb1_p = make_fc(lib, "tfc_lin_t288_nb1", nksk,   {}, tile_hints);
                    s.t288_m9_p  = make_fc(lib, "tfc_lin_t288_m9",  nksk,   {}, tile_hints);
                    s.t288_m10_p = make_fc(lib, "tfc_lin_t288_m10", nksk,   {}, tile_hints);
                    s.t288_nb2_p = make_fc(lib, "tfc_lin_t288_nb2", nksk,   {}, tile_hints);
                    s.t272_nb1_p = make_fc(lib, "tfc_lin_t288_nb1", nksk_p, {}, tile_hints);
                    s.t272_m9_p  = make_fc(lib, "tfc_lin_t288_m9",  nksk_p, {}, tile_hints);
                    s.t272_m10_p = make_fc(lib, "tfc_lin_t288_m10", nksk_p, {}, tile_hints);
                    s.t272_nb2_p = make_fc(lib, "tfc_lin_t288_nb2", nksk_p, {}, tile_hints);
                }
                if ((tile_roles >> mi::LIN8_P8) & 1u) {
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk8 = {
                        {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, 8u}
                    };
                    const std::vector<std::pair<uint32_t, uint32_t>> nksk8_p = {
                        {mi::fc::FC_DIM_N, ls.N}, {mi::fc::FC_DIM_K, ls.K}, {mi::fc::FC_SPLIT_K, 8u}, {mi::fc::FC_QUANT_SCHEME, 1u}
                    };
                    s.t288_nb1_p8 = make_fc(lib, "tfc_lin_t288_nb1", nksk8,   {}, tile_hints);
                    s.t288_m9_p8  = make_fc(lib, "tfc_lin_t288_m9",  nksk8,   {}, tile_hints);
                    s.t288_m10_p8 = make_fc(lib, "tfc_lin_t288_m10", nksk8,   {}, tile_hints);
                    s.t288_nb2_p8 = make_fc(lib, "tfc_lin_t288_nb2", nksk8,   {}, tile_hints);
                    s.t272_nb1_p8 = make_fc(lib, "tfc_lin_t288_nb1", nksk8_p, {}, tile_hints);
                    s.t272_m9_p8  = make_fc(lib, "tfc_lin_t288_m9",  nksk8_p, {}, tile_hints);
                    s.t272_m10_p8 = make_fc(lib, "tfc_lin_t288_m10", nksk8_p, {}, tile_hints);
                    s.t272_nb2_p8 = make_fc(lib, "tfc_lin_t288_nb2", nksk8_p, {}, tile_hints);
                }
            }
            if (q4d_lib != nil) {
                s.g1 = make_fc(q4d_lib, "tfc_q4d_gemv", {{mi::fc::FC_DIM_K, ls.K}}, {},
                               PipelineHints::immutable_buffers(0x7u, cfg.tg_mult32));
            }
            lins_.push_back(s);
        }

        if (cfg.enable_smalln_fallback) {
            id<MTLLibrary> common_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "common_m30.metallib");
            if (common_lib == nil) {
                throw std::runtime_error("LinearExec: embedded common_m30.metallib unavailable for smalln fallback");
            }
            pso_smalln_ = MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, common_lib, "qmm_q4_g64_smalln_f16x", {}, {});
            ++n_psos_;
        }

        if (cfg.enable_metal4_nax && lane_layout_ok_ && opt_ctx != nullptr && probe_metal4_nax(*opt_ctx)) {
            MetalContext& ctx = *opt_ctx;
            auto pso_m4_a16 = [&](const std::string& fn, bool is_swiglu = false) -> id {
                PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, cfg.tg_mult32)
                                            : PipelineHints::q4_weights(cfg.tg_mult32);
                return ctx.pipeline_u32_constants("m4_matmul", fn, fn + "_a16", {}, {{30u, true}}, h);
            };
            try {
                id m4_t_base   = need_m4_lin_base ? ctx.pipeline("m4_matmul", "qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_t_a16    = need_m4_lin_a16  ? pso_m4_a16("qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_sw_base  = need_m4_sw       ? ctx.pipeline("m4_matmul", "qmm_q4_g64_swiglu_f16x_m4") : nil;
                id m4_sw_a16   = need_m4_sw       ? pso_m4_a16("qmm_q4_g64_swiglu_f16x_m4", true) : nil;
                const bool ok =
                    (!need_m4_lin_base || m4_t_base  != nil) &&
                    (!need_m4_lin_a16  || m4_t_a16   != nil) &&
                    (!need_m4_sw       || (m4_sw_base != nil && m4_sw_a16 != nil));
                if (ok) {
                    pso_m4_tiled_     = m4_t_base;
                    pso_m4_tiled_a16_ = m4_t_a16;
                    pso_m4_sw_        = m4_sw_base;
                    pso_m4_sw_a16_    = m4_sw_a16;
                    metal4_nax_active_ = true;
                } else {
                    std::fprintf(stderr, "[metal4] Failed to resolve m4_matmul PSO(s); falling back to Metal 3.0\n");
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed (%s); falling back to Metal 3.0\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed; falling back to Metal 3.0\n");
            }
        }
    }
}

const LinearExec::LinSet* LinearExec::find_lin(uint32_t n, uint32_t k, bool a16) const noexcept {
    for (const auto& s : lins_) {
        if (s.n == n && s.k == k && s.a16 == a16) return &s;
    }
    return nullptr;
}

const LinearExec::LinSet* LinearExec::find_lin_tile(uint32_t n, uint32_t k) const noexcept {
    for (const auto& s : lins_) {
        if (s.n == n && s.k == k && s.t288_nb1 != nil) return &s;
    }
    return nullptr;
}

const LinearExec::SwSet* LinearExec::find_sw(uint32_t n, uint32_t k) const noexcept {
    for (const auto& s : sws_) {
        if (s.n == n && s.k == k) return &s;
    }
    return nullptr;
}

bool LinearExec::has_scale_ovf_raw(const Q4MatRef& w) const {
    if (!ovf_cache_ || w.s.buffer == nil || w.b.buffer == nil) {
        return check_raw_scale_overflow(w);
    }
    const ScanKey key{
        0u,
        reinterpret_cast<uintptr_t>((__bridge const void*)w.s.buffer), w.s.offset,
        reinterpret_cast<uintptr_t>((__bridge const void*)w.b.buffer), w.b.offset,
        w.out_dim, w.in_dim
    };
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->scan_memo.find(key);
        if (it != ovf_cache_->scan_memo.end()) {
            id live0 = it->second.buf0_weak;
            id live1 = it->second.buf1_weak;
            if (live0 == w.s.buffer && live1 == w.b.buffer) {
                return it->second.has_ovf;
            }
        }
    }
    const bool ovf = check_raw_scale_overflow(w);
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        ScanEntry e;
        e.buf0_weak = w.s.buffer;
        e.buf1_weak = w.b.buffer;
        e.has_ovf   = ovf;
        ovf_cache_->scan_memo[key] = e;
    }
    return ovf;
}

bool LinearExec::has_scale_ovf_tile288(const Q4MatRef& w) const {
    if (!ovf_cache_ || w.tile.buffer == nil) {
        return check_tile288_scale_overflow(w);
    }
    const ScanKey key{
        1u,
        reinterpret_cast<uintptr_t>((__bridge const void*)w.tile.buffer), w.tile.offset,
        0u, 0u,
        w.out_dim, w.in_dim
    };
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->scan_memo.find(key);
        if (it != ovf_cache_->scan_memo.end()) {
            id live0 = it->second.buf0_weak;
            if (live0 == w.tile.buffer) {
                return it->second.has_ovf;
            }
        }
    }
    const bool ovf = check_tile288_scale_overflow(w);
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        ScanEntry e;
        e.buf0_weak = w.tile.buffer;
        e.has_ovf   = ovf;
        ovf_cache_->scan_memo[key] = e;
    }
    return ovf;
}

bool LinearExec::has_scale_ovf_tile576(const Q4MatRef& g) const {
    if (!ovf_cache_ || g.tile.buffer == nil) {
        return check_tile576_scale_overflow(g);
    }
    const ScanKey key{
        2u,
        reinterpret_cast<uintptr_t>((__bridge const void*)g.tile.buffer), g.tile.offset,
        0u, 0u,
        g.out_dim, g.in_dim
    };
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->scan_memo.find(key);
        if (it != ovf_cache_->scan_memo.end()) {
            id live0 = it->second.buf0_weak;
            if (live0 == g.tile.buffer) {
                return it->second.has_ovf;
            }
        }
    }
    const bool ovf = check_tile576_scale_overflow(g);
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        ScanEntry e;
        e.buf0_weak = g.tile.buffer;
        e.has_ovf   = ovf;
        ovf_cache_->scan_memo[key] = e;
    }
    return ovf;
}

bool LinearExec::has_scale_ovf_tile272(const Q4MatRef& w, uint32_t exp_base) const {
    if (exp_base >= 1u && exp_base <= 130u) return false;
    if (!ovf_cache_ || w.tile.buffer == nil) {
        return check_tile272_scale_overflow(w);
    }
    const ScanKey key{
        3u,
        reinterpret_cast<uintptr_t>((__bridge const void*)w.tile.buffer), w.tile.offset,
        0u, static_cast<size_t>(exp_base),
        w.out_dim, w.in_dim
    };
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->scan_memo.find(key);
        if (it != ovf_cache_->scan_memo.end()) {
            id live0 = it->second.buf0_weak;
            if (live0 == w.tile.buffer) {
                return it->second.has_ovf;
            }
        }
    }
    const bool ovf = check_tile272_scale_overflow(w);
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        ScanEntry e;
        e.buf0_weak = w.tile.buffer;
        e.has_ovf   = ovf;
        ovf_cache_->scan_memo[key] = e;
    }
    return ovf;
}

bool LinearExec::has_scale_ovf_tile544(const Q4MatRef& g, uint32_t exp_pack) const {
    const uint32_t exp0 = exp_pack & 0xFFu;
    const uint32_t exp1 = (exp_pack >> 8u) & 0xFFu;
    if (exp0 >= 1u && exp0 <= 130u && exp1 >= 1u && exp1 <= 130u) return false;
    if (!ovf_cache_ || g.tile.buffer == nil) {
        return check_tile544_scale_overflow(g);
    }
    const ScanKey key{
        4u,
        reinterpret_cast<uintptr_t>((__bridge const void*)g.tile.buffer), g.tile.offset,
        0u, static_cast<size_t>(exp_pack),
        g.out_dim, g.in_dim
    };
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->scan_memo.find(key);
        if (it != ovf_cache_->scan_memo.end()) {
            id live0 = it->second.buf0_weak;
            if (live0 == g.tile.buffer) {
                return it->second.has_ovf;
            }
        }
    }
    const bool ovf = check_tile544_scale_overflow(g);
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        ScanEntry e;
        e.buf0_weak = g.tile.buffer;
        e.has_ovf   = ovf;
        ovf_cache_->scan_memo[key] = e;
    }
    return ovf;
}

id LinearExec::pso_linear_tiled_ovf(const Q4MatRef& w, bool add_res) const {
    const bool a16 = w.aligned16();
    const OvfPsoKey key{0u, static_cast<uint8_t>((add_res ? 2u : 0u) | (a16 ? 1u : 0u)), w.out_dim, w.in_dim};
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->ovf_psos.find(key);
        if (it != ovf_cache_->ovf_psos.end() && it->second != nil) return it->second;
    }
    const mi::TfcLinearArgs a = mi::linear_tfc_args(add_res ? mi::LINT_RES : mi::LINT_ST,
                                                    w.out_dim, w.in_dim, a16, /*has_scale_ovf=*/true);
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
        ovf_cache_->dev, ovf_cache_->cache_tag, ovf_cache_->lib, a.fn, a.u32, a.b, ovf_cache_->lin_hints);
    std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
    return ovf_cache_->ovf_psos.emplace(key, pso).first->second;
}

id LinearExec::pso_t288_tiled_ovf(const LinSet& s) const {
    const OvfPsoKey key{1u, 0u, s.n, s.k};
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->ovf_psos.find(key);
        if (it != ovf_cache_->ovf_psos.end() && it->second != nil) return it->second;
    }
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
        ovf_cache_->dev, ovf_cache_->cache_tag, ovf_cache_->lib, "tfc_lin_t288_tiled",
        {{mi::fc::FC_DIM_N, s.n}, {mi::fc::FC_DIM_K, s.k}},
        {{mi::fc::FC_HAS_SCALE_OVF, true}},
        ovf_cache_->tile_hints);
    std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
    return ovf_cache_->ovf_psos.emplace(key, pso).first->second;
}

id LinearExec::pso_t272_tiled_ovf(const LinSet& s) const {
    const OvfPsoKey key{4u, 0u, s.n, s.k};
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->ovf_psos.find(key);
        if (it != ovf_cache_->ovf_psos.end() && it->second != nil) return it->second;
    }
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
        ovf_cache_->dev, ovf_cache_->cache_tag, ovf_cache_->lib, "tfc_lin_t288_tiled",
        {{mi::fc::FC_DIM_N, s.n}, {mi::fc::FC_DIM_K, s.k}, {mi::fc::FC_QUANT_SCHEME, 1u}},
        {{mi::fc::FC_HAS_SCALE_OVF, true}},
        ovf_cache_->tile_hints);
    std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
    return ovf_cache_->ovf_psos.emplace(key, pso).first->second;
}

id LinearExec::pso_sw_tiled_ovf(const SwSet& s, bool a16) const {
    const OvfPsoKey key{2u, static_cast<uint8_t>(a16 ? 1u : 0u), s.n, s.k};
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->ovf_psos.find(key);
        if (it != ovf_cache_->ovf_psos.end() && it->second != nil) return it->second;
    }
    const mi::TfcLinearArgs a = mi::swiglu_tfc_args(a16 ? mi::SWT_A16 : mi::SWT_U, s.n, s.k, /*has_scale_ovf=*/true);
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
        ovf_cache_->dev, ovf_cache_->cache_tag, ovf_cache_->lib, a.fn, a.u32, a.b, ovf_cache_->sw_hints);
    std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
    return ovf_cache_->ovf_psos.emplace(key, pso).first->second;
}

id LinearExec::pso_t576_tiled_ovf(const SwSet& s) const {
    const OvfPsoKey key{3u, 0u, s.n, s.k};
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->ovf_psos.find(key);
        if (it != ovf_cache_->ovf_psos.end() && it->second != nil) return it->second;
    }
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
        ovf_cache_->dev, ovf_cache_->cache_tag, ovf_cache_->lib, "tfc_sw_t576_tiled",
        {{mi::fc::FC_DIM_N, s.n}, {mi::fc::FC_DIM_K, s.k}},
        {{mi::fc::FC_HAS_SCALE_OVF, true}},
        ovf_cache_->tile_hints);
    std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
    return ovf_cache_->ovf_psos.emplace(key, pso).first->second;
}

id LinearExec::pso_t544_tiled_ovf(const SwSet& s) const {
    const OvfPsoKey key{5u, 0u, s.n, s.k};
    {
        std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
        auto it = ovf_cache_->ovf_psos.find(key);
        if (it != ovf_cache_->ovf_psos.end() && it->second != nil) return it->second;
    }
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
        ovf_cache_->dev, ovf_cache_->cache_tag, ovf_cache_->lib, "tfc_sw_t576_tiled",
        {{mi::fc::FC_DIM_N, s.n}, {mi::fc::FC_DIM_K, s.k}, {mi::fc::FC_QUANT_SCHEME, 1u}},
        {{mi::fc::FC_HAS_SCALE_OVF, true}},
        ovf_cache_->tile_hints);
    std::lock_guard<std::mutex> lk(ovf_cache_->mtx);
    return ovf_cache_->ovf_psos.emplace(key, pso).first->second;
}

id LinearExec::pso_linear(const Q4MatRef& w, int role) const {
    const bool a16 = w.aligned16();
    const LinSet* s = find_lin(w.out_dim, w.in_dim, a16);
    if (s == nullptr || role < 0 || role >= mi::LIN_COUNT || s->pso[role] == nil) {
        const std::string msg = "LinearExec: missing linear PSO " + mi::linear_label(role, w.out_dim, w.in_dim, a16);
        std::fprintf(stderr, "[tfc] fatal: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
    if ((role == mi::LINT_ST || role == mi::LINT_RES) && has_scale_ovf_raw(w)) {
        return pso_linear_tiled_ovf(w, role == mi::LINT_RES);
    }
    return s->pso[role];
}

const LinearExec::UnivPsoSet& LinearExec::resolve_univ_psos(QuantKind qk, bool need_matmul) const {
    if (!univ_cache_ || univ_cache_->dev == nil) {
        throw std::runtime_error("LinearExec: universal linear cache not initialized (call init() first)");
    }
    const size_t idx = static_cast<size_t>(qk);
    if (idx >= univ_cache_->sets.size()) {
        throw std::runtime_error(std::string("LinearExec: invalid universal QuantKind: ") + quant_kind_name(qk));
    }
    UnivPsoSet& slot = univ_cache_->sets[idx];
    const bool want_mm = need_matmul || (qk != QuantKind::Q4_G64_MLX);
    if (slot.ready.load(std::memory_order_acquire) &&
        (!want_mm || slot.matmul_ready.load(std::memory_order_acquire))) {
        return slot;
    }

    std::lock_guard<std::mutex> lk(univ_cache_->mtx);
    const bool base_done = slot.ready.load(std::memory_order_relaxed);
    const bool mm_done   = slot.matmul_ready.load(std::memory_order_relaxed);
    if (base_done && (!want_mm || mm_done)) return slot;

    @autoreleasepool {
        if (univ_cache_->lib == nil) {
            id<MTLLibrary> lib = load_universal_library(univ_cache_->dev);
            const PipelineHints plain = PipelineHints::immutable_buffers(0x0u, true);
            id<MTLComputePipelineState> pso_sk_red = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
                univ_cache_->dev, univ_cache_->cache_tag, lib,
                "univ_sk_reduce1", {}, {}, plain);
            id<MTLComputePipelineState> pso_silu = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
                univ_cache_->dev, univ_cache_->cache_tag, lib,
                "univ_silu_mul_f32_to_f16", {}, {}, plain);
            univ_cache_->pso_sk_reduce1 = pso_sk_red;
            univ_cache_->pso_silu_mul   = pso_silu;
            univ_cache_->lib            = lib;
        }
        const std::vector<std::pair<uint32_t, uint32_t>> fc_q = {{0u, static_cast<uint32_t>(qk)}};
        const PipelineHints h_lin = PipelineHints::immutable_buffers(0x7u, true);
        const PipelineHints h_sw  = PipelineHints::immutable_buffers(0x3Fu, true);
        auto build = [&](const char* fn, const PipelineHints& h) -> id<MTLComputePipelineState> {
            return (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
                univ_cache_->dev, univ_cache_->cache_tag, univ_cache_->lib, fn, fc_q, {}, h);
        };
        if (want_mm && !mm_done) {
            slot.gemv1        = build("univ_gemv1",        h_lin);
            slot.gemv1_sk     = build("univ_gemv1_sk",     h_lin);
            slot.mma8         = build("univ_mma8",         h_lin);
            slot.tiled        = build("univ_tiled",        h_lin);
            slot.swiglu1      = build("univ_swiglu1",      h_sw);
            slot.swiglu_mma8  = build("univ_swiglu_mma8",  h_sw);
            slot.swiglu_tiled = build("univ_swiglu_tiled", h_sw);
            slot.head_argmax1 = build("univ_head_argmax1", h_lin);
            slot.matmul_ready.store(true, std::memory_order_release);
        }
        if (!base_done) {
            slot.s2_gather        = build("univ_s2_gather_per_tok",   h_lin);
            slot.ane_stage_mat    = build("univ_ane_stage_mat_i8",    h_lin);
            slot.ane_stage_gateup = build("univ_ane_stage_gateup_i8", h_sw);
            slot.ready.store(true, std::memory_order_release);
        }
    }
    return slot;
}

bool LinearExec::encode_universal_linear(id enc_id, const MatRef& w,
                                         id x_buf, size_t x_off,
                                         id y_buf, size_t y_off,
                                         uint32_t M, bool add_res,
                                         id buf_sk_part, uint32_t hidden_for_sk) const {
    if (M == 0u) return false;
    const uint32_t rb = w.effective_row_bytes();
    if (rb == 0u || w.w.buffer == nil) {
        throw std::runtime_error(std::string("LinearExec: invalid MatRef for ") + quant_kind_name(w.quant) +
                                 " (N=" + std::to_string(w.out_dim) + ", K=" + std::to_string(w.in_dim) + ")");
    }
    const UnivPsoSet& ps = resolve_univ_psos(w.quant);
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim;
    const uint32_t K = w.in_dim;
    const TensorView s_view = view_or_dummy(w.s, univ_cache_->dummy_buf);
    const TensorView b_view = view_or_dummy(w.b, univ_cache_->dummy_buf);

    UnivLinParamsHost p = make_univ_params(w, M, add_res ? 1u : 0u, 1u, 0.0f);

    if (M == 1u && buf_sk_part != nil && hidden_for_sk > 0u && N <= hidden_for_sk && K >= 6144u) {
        const uint32_t sk = (K >= 12288u && N <= 2048u) ? 4u : 2u;
        if (static_cast<size_t>(sk) * N * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part length]) {
            p.num_splits = sk;
            [enc setComputePipelineState:ps.gemv1_sk];
            bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off}, buf_sk_part});
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 8u), 1, sk)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier_if_concurrent(enc);
            [enc setComputePipelineState:univ_cache_->pso_sk_reduce1];
            bind_buffers(enc, {buf_sk_part, {y_buf, y_off}});
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier_if_concurrent(enc);
            return true;
        }
    }

    if (M == 1u) {
        [enc setComputePipelineState:ps.gemv1];
        bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return false;
    }
    if (M <= 8u) {
        [enc setComputePipelineState:ps.mma8];
        bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return false;
    }
    [enc setComputePipelineState:ps.tiled];
    bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return false;
}

void LinearExec::encode_universal_swiglu(id enc_id, const MatRef& g, const MatRef& u,
                                         id x_buf, size_t x_off,
                                         id y_buf, uint32_t M,
                                         id scratch_gate_f32, id scratch_up_f32) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = g.out_dim;

    const bool homogeneous =
        g.w.buffer != nil && u.w.buffer != nil &&
        g.out_dim == u.out_dim &&
        g.in_dim == u.in_dim &&
        g.quant == u.quant &&
        g.group_size == u.group_size &&
        g.scale_block_n == u.scale_block_n &&
        g.scale_dtype == u.scale_dtype &&
        g.k_blocks_override == u.k_blocks_override &&
        g.effective_row_bytes() == u.effective_row_bytes();

    if (homogeneous) {
        const uint32_t rb = g.effective_row_bytes();
        if (rb == 0u || g.w.buffer == nil || u.w.buffer == nil) {
            throw std::runtime_error("LinearExec: invalid universal SwiGLU MatRef");
        }
        const UnivPsoSet& ps = resolve_univ_psos(g.quant);
        const TensorView sg_view = view_or_dummy(g.s, univ_cache_->dummy_buf);
        const TensorView bg_view = view_or_dummy(g.b, univ_cache_->dummy_buf);
        const TensorView su_view = view_or_dummy(u.s, univ_cache_->dummy_buf);
        const TensorView bu_view = view_or_dummy(u.b, univ_cache_->dummy_buf);

        const UnivLinParamsHost p = make_univ_params(g, M, 0u, 1u, 0.0f);

        if (M == 1u) {
            [enc setComputePipelineState:ps.swiglu1];
            bind_buffers(enc, {g.w, sg_view, bg_view, u.w, su_view, bu_view, {x_buf, x_off}, y_buf});
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
        if (M <= 8u) {
            [enc setComputePipelineState:ps.swiglu_mma8];
            bind_buffers(enc, {g.w, sg_view, bg_view, u.w, su_view, bu_view, {x_buf, x_off}, y_buf});
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:ps.swiglu_tiled];
        bind_buffers(enc, {g.w, sg_view, bg_view, u.w, su_view, bu_view, {x_buf, x_off}, y_buf});
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Heterogeneous gate/up pair (e.g. mixed-quant GGUF where gate != up): compute separately + SiLU*mul.
    if (g.out_dim != u.out_dim || g.in_dim != u.in_dim) {
        throw std::runtime_error(
            "LinearExec::encode_universal_swiglu: gate/up shape mismatch (" +
            std::to_string(g.out_dim) + "x" + std::to_string(g.in_dim) + " vs " +
            std::to_string(u.out_dim) + "x" + std::to_string(u.in_dim) + ")");
    }
    if (scratch_gate_f32 == nil || scratch_up_f32 == nil) {
        throw std::runtime_error(std::string("LinearExec: heterogeneous SwiGLU pair (") +
                                 quant_kind_name(g.quant) + " vs " + quant_kind_name(u.quant) +
                                 ") requires FP32 scratch buffers");
    }
    const QuantKind prime_qk = !g.is_q4_native() ? g.quant : u.quant;
    (void)resolve_univ_psos(prime_qk);
    encode_linear(enc, g, x_buf, x_off, scratch_gate_f32, 0u, M, false);
    encode_linear(enc, u, x_buf, x_off, scratch_up_f32,   0u, M, false);
    barrier_if_concurrent(enc);
    const uint32_t numel = M * N;
    [enc setComputePipelineState:univ_cache_->pso_silu_mul];
    bind_buffers(enc, {scratch_gate_f32, scratch_up_f32, y_buf});
    [enc setBytes:&numel length:sizeof(numel) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(numel, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void LinearExec::encode_head_argmax1(id enc_id, const MatRef& w,
                                     id x_buf, size_t x_off,
                                     id logits_buf, id parts_buf,
                                     bool skip_logits, float softcap) const {
    if (w.is_q4_native()) {
        throw std::runtime_error("LinearExec::encode_head_argmax1 is for non-Q4 native weights");
    }
    const uint32_t rb = w.effective_row_bytes();
    if (rb == 0u || w.w.buffer == nil) {
        throw std::runtime_error("LinearExec::encode_head_argmax1: invalid weight MatRef");
    }
    const UnivPsoSet& ps = resolve_univ_psos(w.quant);
    id<MTLComputeCommandEncoder> enc = enc_id;
    const TensorView s_view = view_or_dummy(w.s, univ_cache_->dummy_buf);
    const TensorView b_view = view_or_dummy(w.b, univ_cache_->dummy_buf);
    id logits_bind = (logits_buf != nil) ? logits_buf : (id)univ_cache_->dummy_buf;

    const UnivLinParamsHost p = make_univ_params(w, 1u, skip_logits ? 1u : 0u, 1u, softcap);

    [enc setComputePipelineState:ps.head_argmax1];
    bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off}, logits_bind, parts_buf});
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 8u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void LinearExec::encode_s2_gather(id enc_id, const MatRef& w,
                                  id x_buf, size_t x_off,
                                  uint32_t M,
                                  id cand_ids_u32, size_t cand_ids_off,
                                  id out_vals_f32, size_t out_vals_off,
                                  uint32_t K_sh, float softcap) const {
    if (M == 0u || K_sh == 0u) return;
    if (w.w.buffer == nil || w.effective_row_bytes() == 0u) {
        throw std::runtime_error("LinearExec::encode_s2_gather: invalid weight MatRef");
    }
    const UnivPsoSet& ps = resolve_univ_psos(w.quant, /*need_matmul=*/false);
    id<MTLComputeCommandEncoder> enc = enc_id;
    const TensorView s_view = view_or_dummy(w.s, univ_cache_->dummy_buf);
    const TensorView b_view = view_or_dummy(w.b, univ_cache_->dummy_buf);
    UnivS2GatherParamsHost sp{};
    sp.lin  = make_univ_params(w, M, 0u, 1u, softcap);
    sp.K_sh = K_sh;

    [enc setComputePipelineState:ps.s2_gather];
    bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off},
                       {cand_ids_u32, cand_ids_off}, {out_vals_f32, out_vals_off}});
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(K_sh, 4u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void LinearExec::encode_ane_stage_mat_i8(id enc_id, const MatRef& w,
                                         uint32_t row_start, uint32_t row_count,
                                         uint32_t col_start, uint32_t col_count,
                                         id dst_i8, uint32_t dst_stride_i8,
                                         id scale_f16,
                                         uint32_t fwht_blk, float fwht_scale) const {
    if (row_count == 0u || col_count == 0u) return;
    if ((row_count % 16u) != 0u || (dst_stride_i8 % 16u) != 0u) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_mat_i8: row_count (" + std::to_string(row_count) +
            ") and dst_stride_i8 (" + std::to_string(dst_stride_i8) + ") must be multiples of 16");
    }
    if (dst_stride_i8 < row_count) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_mat_i8: dst_stride_i8 (" + std::to_string(dst_stride_i8) +
            ") must be >= row_count (" + std::to_string(row_count) + ")");
    }
    if ((col_start & 7u) != 0u || (col_count & 7u) != 0u) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_mat_i8: col_start (" + std::to_string(col_start) +
            ") and col_count (" + std::to_string(col_count) + ") must be multiples of 8");
    }
    if (fwht_blk == 64u && (col_count % 64u) != 0u) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_mat_i8: col_count (" + std::to_string(col_count) +
            ") must be a multiple of 64 when fwht_blk=64");
    }
    if (w.w.buffer == nil || w.effective_row_bytes() == 0u) {
        throw std::runtime_error("LinearExec::encode_ane_stage_mat_i8: invalid weight MatRef");
    }
    if (row_start > w.out_dim || row_count > w.out_dim - row_start) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_mat_i8: row range [" + std::to_string(row_start) +
            ", +" + std::to_string(row_count) + ") exceeds out_dim=" + std::to_string(w.out_dim));
    }
    if (col_start > w.in_dim || col_count > w.in_dim - col_start) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_mat_i8: col range [" + std::to_string(col_start) +
            ", +" + std::to_string(col_count) + ") exceeds in_dim=" + std::to_string(w.in_dim));
    }
    const UnivPsoSet& ps = resolve_univ_psos(w.quant, /*need_matmul=*/false);
    id<MTLComputeCommandEncoder> enc = enc_id;
    const TensorView s_view = view_or_dummy(w.s, univ_cache_->dummy_buf);
    const TensorView b_view = view_or_dummy(w.b, univ_cache_->dummy_buf);
    UnivAneStageParamsHost sp{};
    sp.lin           = make_univ_params(w, 1u, 0u, 1u, 0.0f);
    sp.row_start     = row_start;
    sp.row_count     = row_count;
    sp.col_start     = col_start;
    sp.col_count     = col_count;
    sp.dst_stride_i8 = dst_stride_i8;
    sp.fwht_blk      = fwht_blk;
    sp.fwht_scale    = fwht_scale;

    [enc setComputePipelineState:ps.ane_stage_mat];
    bind_buffers(enc, {w.w, s_view, b_view, dst_i8, scale_f16});
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(row_count, 16u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void LinearExec::encode_ane_stage_gateup_i8(id enc_id, const MatRef& gate, const MatRef& up,
                                            uint32_t row_start, uint32_t row_count,
                                            uint32_t col_start, uint32_t col_count,
                                            id dst_g_i8, uint32_t dst_g_stride_i8, id scale_g_f16,
                                            id dst_u_i8, uint32_t dst_u_stride_i8, id scale_u_f16,
                                            uint32_t fwht_blk, float fwht_scale) const {
    if (row_count == 0u || col_count == 0u) return;
    const bool homogeneous =
        gate.w.buffer != nil && up.w.buffer != nil &&
        gate.out_dim == up.out_dim &&
        gate.in_dim == up.in_dim &&
        gate.quant == up.quant &&
        gate.group_size == up.group_size &&
        gate.scale_block_n == up.scale_block_n &&
        gate.scale_dtype == up.scale_dtype &&
        gate.k_blocks_override == up.k_blocks_override &&
        gate.effective_row_bytes() == up.effective_row_bytes() &&
        dst_g_stride_i8 == dst_u_stride_i8;
    if (!homogeneous) {
        encode_ane_stage_mat_i8(enc_id, gate, row_start, row_count, col_start, col_count,
                                dst_g_i8, dst_g_stride_i8, scale_g_f16, fwht_blk, fwht_scale);
        encode_ane_stage_mat_i8(enc_id, up, row_start, row_count, col_start, col_count,
                                dst_u_i8, dst_u_stride_i8, scale_u_f16, fwht_blk, fwht_scale);
        return;
    }
    if ((row_count % 16u) != 0u || (dst_g_stride_i8 % 16u) != 0u) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_gateup_i8: row_count (" + std::to_string(row_count) +
            ") and dst_stride_i8 (" + std::to_string(dst_g_stride_i8) + ") must be multiples of 16");
    }
    if (dst_g_stride_i8 < row_count) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_gateup_i8: dst_stride_i8 (" + std::to_string(dst_g_stride_i8) +
            ") must be >= row_count (" + std::to_string(row_count) + ")");
    }
    if ((col_start & 7u) != 0u || (col_count & 7u) != 0u) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_gateup_i8: col_start (" + std::to_string(col_start) +
            ") and col_count (" + std::to_string(col_count) + ") must be multiples of 8");
    }
    if (fwht_blk == 64u && (col_count % 64u) != 0u) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_gateup_i8: col_count (" + std::to_string(col_count) +
            ") must be a multiple of 64 when fwht_blk=64");
    }
    if (gate.effective_row_bytes() == 0u) {
        throw std::runtime_error("LinearExec::encode_ane_stage_gateup_i8: invalid weight MatRef");
    }
    if (row_start > gate.out_dim || row_count > gate.out_dim - row_start) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_gateup_i8: row range [" + std::to_string(row_start) +
            ", +" + std::to_string(row_count) + ") exceeds out_dim=" + std::to_string(gate.out_dim));
    }
    if (col_start > gate.in_dim || col_count > gate.in_dim - col_start) {
        throw std::runtime_error(
            "LinearExec::encode_ane_stage_gateup_i8: col range [" + std::to_string(col_start) +
            ", +" + std::to_string(col_count) + ") exceeds in_dim=" + std::to_string(gate.in_dim));
    }
    const UnivPsoSet& ps = resolve_univ_psos(gate.quant, /*need_matmul=*/false);
    id<MTLComputeCommandEncoder> enc = enc_id;
    const TensorView sg_view = view_or_dummy(gate.s, univ_cache_->dummy_buf);
    const TensorView bg_view = view_or_dummy(gate.b, univ_cache_->dummy_buf);
    const TensorView su_view = view_or_dummy(up.s,   univ_cache_->dummy_buf);
    const TensorView bu_view = view_or_dummy(up.b,   univ_cache_->dummy_buf);
    UnivAneStageParamsHost sp{};
    sp.lin           = make_univ_params(gate, 1u, 0u, 1u, 0.0f);
    sp.row_start     = row_start;
    sp.row_count     = row_count;
    sp.col_start     = col_start;
    sp.col_count     = col_count;
    sp.dst_stride_i8 = dst_g_stride_i8;
    sp.fwht_blk      = fwht_blk;
    sp.fwht_scale    = fwht_scale;

    [enc setComputePipelineState:ps.ane_stage_gateup];
    bind_buffers(enc, {gate.w, sg_view, bg_view, up.w, su_view, bu_view,
                       dst_g_i8, scale_g_f16, dst_u_i8, scale_u_f16});
    [enc setBytes:&sp length:sizeof(sp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(row_count, 16u), 2, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool LinearExec::encode_tile_swiglu_prefix(id enc_id, const MatRef& gate,
                                           id x_buf, size_t x_off,
                                           id mid_f16_buf,
                                           uint32_t M, uint32_t I_gpu) const {
    if (M == 0u || I_gpu == 0u || (I_gpu & 63u) != 0u || !lane_layout_ok_) return false;
    if (!gate.has_tile576() || I_gpu > gate.out_dim) return false;
    const SwSet* sw = find_sw(gate.out_dim, gate.in_dim);
    if (sw == nullptr) return false;

    uint32_t exp_pack = 0u;
    const bool is544 = resolve_tile544_exp(gate, exp_pack);
    id sw_base = is544 ? sw->t544_tiled : sw->t576_tiled;
    if (sw_base == nil) return false;
    id sw_pso = is544
        ? (has_scale_ovf_tile544(gate, exp_pack) ? pso_t544_tiled_ovf(*sw) : sw_base)
        : (has_scale_ovf_tile576(gate) ? pso_t576_tiled_ovf(*sw) : sw_base);

    id<MTLComputeCommandEncoder> enc = enc_id;
    const QmmParamsHost qp{M, I_gpu, gate.in_dim, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)sw_pso];
    bind_buffers(enc, {gate.tile, {x_buf, x_off}, mid_f16_buf});
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    if (is544) [enc setBytes:&exp_pack length:sizeof(exp_pack) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(I_gpu / 32u, ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool LinearExec::encode_tile_linear_row_prefix(id enc_id, const MatRef& w,
                                               id x_buf, size_t x_off,
                                               id y_buf, size_t y_off,
                                               uint32_t M, uint32_t N_prefix,
                                               bool add_res) const {
    if (M == 0u || N_prefix == 0u || (N_prefix & 63u) != 0u || !lane_layout_ok_) return false;
    if (!w.has_tile288() || N_prefix > w.out_dim) return false;
    const LinSet* ln = find_lin_tile(w.out_dim, w.in_dim);
    if (ln == nullptr) return false;

    uint32_t exp_base = 0u;
    const bool is272 = resolve_tile272_exp(w, exp_base);
    id ln_base = is272 ? ln->t272_tiled : ln->t288_tiled;
    if (ln_base == nil) return false;
    id ln_pso = is272
        ? (has_scale_ovf_tile272(w, exp_base) ? pso_t272_tiled_ovf(*ln) : ln_base)
        : (has_scale_ovf_tile288(w) ? pso_t288_tiled_ovf(*ln) : ln_base);

    id<MTLComputeCommandEncoder> enc = enc_id;
    const QmmParamsHost qp{M, N_prefix, w.in_dim, add_res ? 1u : 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)ln_pso];
    bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N_prefix, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool LinearExec::encode_tile_down_prefix(id enc_id, const MatRef& down,
                                         id mid_f16_buf,
                                         id y_buf, size_t y_off,
                                         uint32_t M, uint32_t I_gpu,
                                         bool add_res) const {
    if (M == 0u || I_gpu == 0u || (I_gpu & 63u) != 0u || !lane_layout_ok_) return false;
    if (!down.has_tile288() || I_gpu > down.in_dim) return false;
    const LinSet* dn = find_lin_tile(down.out_dim, down.in_dim);
    if (dn == nullptr) return false;

    uint32_t exp_base = 0u;
    const bool is272 = resolve_tile272_exp(down, exp_base);
    id dn_base = is272 ? dn->t272_tiled : dn->t288_tiled;
    if (dn_base == nil) return false;
    id dn_pso = is272
        ? (has_scale_ovf_tile272(down, exp_base) ? pso_t272_tiled_ovf(*dn) : dn_base)
        : (has_scale_ovf_tile288(down) ? pso_t288_tiled_ovf(*dn) : dn_base);

    id<MTLComputeCommandEncoder> enc = enc_id;
    const QmmParamsHost qp{M, down.out_dim, I_gpu, add_res ? 1u : 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)dn_pso];
    bind_buffers(enc, {down.tile, mid_f16_buf, {y_buf, y_off}});
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(down.out_dim, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool LinearExec::encode_tile_mlp_prefix(id enc_id, const MatRef& gate, const MatRef& down,
                                        id x_buf, size_t x_off,
                                        id mid_f16_buf,
                                        id y_buf, size_t y_off,
                                        uint32_t M, uint32_t I_gpu,
                                        bool add_res) const {
    if (M == 0u || I_gpu == 0u || (I_gpu & 63u) != 0u || !lane_layout_ok_) return false;
    if (gate.out_dim != down.in_dim) return false;
    if (!down.has_tile288() || I_gpu > down.in_dim) return false;
    const LinSet* dn = find_lin_tile(down.out_dim, down.in_dim);
    if (dn == nullptr) return false;
    uint32_t dn_exp_base = 0u;
    const bool dn_is272 = resolve_tile272_exp(down, dn_exp_base);
    id dn_base = dn_is272 ? dn->t272_tiled : dn->t288_tiled;
    if (dn_base == nil) return false;

    if (!encode_tile_swiglu_prefix(enc_id, gate, x_buf, x_off, mid_f16_buf, M, I_gpu)) return false;
    barrier_if_concurrent(enc_id);
    return encode_tile_down_prefix(enc_id, down, mid_f16_buf, y_buf, y_off, M, I_gpu, add_res);
}

void LinearExec::encode_partials(id enc_id, const Q4MatRef& w,
                                 id x_buf, size_t x_off,
                                 id buf_sk_part,
                                 uint32_t M, uint32_t sk) const {
    if (!w.is_q4_native() || w.k_blocks_override > 0u) {
        if (M != 1u) {
            throw std::runtime_error("LinearExec::encode_partials: universal split-K partials only supported for M=1");
        }
        if (w.w.buffer == nil || w.effective_row_bytes() == 0u) {
            throw std::runtime_error("LinearExec::encode_partials: invalid weight MatRef (missing raw weight buffer)");
        }
        const UnivPsoSet& ps = resolve_univ_psos(w.quant);
        id<MTLComputeCommandEncoder> enc = enc_id;
        const TensorView s_view = view_or_dummy(w.s, univ_cache_->dummy_buf);
        const TensorView b_view = view_or_dummy(w.b, univ_cache_->dummy_buf);
        const UnivLinParamsHost p = make_univ_params(w, 1u, 0u, sk, 0.0f);
        [enc setComputePipelineState:ps.gemv1_sk];
        bind_buffers(enc, {w.w, s_view, b_view, {x_buf, x_off}, buf_sk_part});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 8u), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim, K = w.in_dim;
    const uint32_t default_sk = mi::linear_sk(K);
    const QmmSkParamsHost sp{M, N, K, 1u, sk};
    if (w.has_tile288() && lane_layout_ok_) {
        const LinSet* s = find_lin_tile(N, K);
        if (s != nullptr) {
            uint32_t exp_base = 0u;
            const bool is272 = resolve_tile272_exp(w, exp_base);
            id pso_g1 = is272 ? s->t272_gemv1_p : s->t288_gemv1_p;
            if (M == 1u && sk == 2u && pso_g1 != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g1];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, buf_sk_part});
                if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            if (sk == 8u || sk == default_sk) {
                id pso = nil;
                if (M >= 1u && M <= 8u) {
                    pso = (sk == 8u) ? (is272 ? s->t272_nb1_p8 : s->t288_nb1_p8)
                                     : (is272 ? s->t272_nb1_p  : s->t288_nb1_p);
                } else if (M == 9u) {
                    pso = (sk == 8u) ? (is272 ? s->t272_m9_p8  : s->t288_m9_p8)
                                     : (is272 ? s->t272_m9_p   : s->t288_m9_p);
                } else if (M == 10u) {
                    pso = (sk == 8u) ? (is272 ? s->t272_m10_p8 : s->t288_m10_p8)
                                     : (is272 ? s->t272_m10_p  : s->t288_m10_p);
                } else if (M >= 11u && M <= 16u) {
                    pso = (sk == 8u) ? (is272 ? s->t272_nb2_p8 : s->t288_nb2_p8)
                                     : (is272 ? s->t272_nb2_p  : s->t288_nb2_p);
                }
                if (pso != nil) {
                    const QmmParamsHost qp{M, N, K, 0u};
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                    bind_buffers(enc, {w.tile, {x_buf, x_off}, buf_sk_part});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
            }
        }
    }
    if (w.w.buffer == nil || w.s.buffer == nil || w.b.buffer == nil) {
        throw std::runtime_error(
            "LinearExec::encode_partials: tile-only MatRef (N=" + std::to_string(N) +
            ", K=" + std::to_string(K) + ", M=" + std::to_string(M) +
            ", sk=" + std::to_string(sk) + ") has no matching tile partial PSO and no raw Q4 weights");
    }
    int role;
    MTLSize grid, tg;
    if (M == 1u && sk == 2u) {
        role = mi::LIN1_P;
        grid = MTLSizeMake(ceil_div(N, 8u), 1, sk);
        tg   = MTLSizeMake(32, 4, 1);
    } else if ((M == 2u || M == 3u) && sk == default_sk && (K & 63u) == 0u && (x_off & 15u) == 0u) {
        role = (M == 2u) ? mi::LIN2_P : mi::LIN3_P;
        grid = MTLSizeMake(ceil_div(N, 16u), 1, sk);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (sk == 8u || sk == default_sk) {
        role = (sk == 8u) ? mi::LIN8_P8 : mi::LIN8_P;
        grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 8u), sk);
        tg   = MTLSizeMake(256, 1, 1);
    } else {
        throw std::runtime_error(
            "LinearExec::encode_partials: unsupported split-K factor sk=" + std::to_string(sk) +
            " for M=" + std::to_string(M) + ", K=" + std::to_string(K));
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, buf_sk_part});
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

bool LinearExec::encode_linear(id enc_id, const Q4MatRef& w,
                               id x_buf, size_t x_off,
                               id y_buf, size_t y_off,
                               uint32_t M,
                               bool add_res,
                               id buf_sk_part,
                               uint32_t hidden_for_sk) const {
    if (M == 0u) return false;
    const bool has_raw_q4 = (w.w.buffer != nil && w.s.buffer != nil && w.b.buffer != nil);
    const LinSet* raw_set  = has_raw_q4 ? find_lin(w.out_dim, w.in_dim, w.aligned16()) : nullptr;
    const LinSet* tile_set = (lane_layout_ok_ && w.has_tile288()) ? find_lin_tile(w.out_dim, w.in_dim) : nullptr;
    if (!w.is_q4_native() || w.k_blocks_override > 0u || (raw_set == nullptr && tile_set == nullptr)) {
        if (w.is_q4_native() && !has_raw_q4) {
            throw std::runtime_error(
                "LinearExec::encode_linear: tile-only MatRef (N=" + std::to_string(w.out_dim) +
                ", K=" + std::to_string(w.in_dim) + ", M=" + std::to_string(M) +
                ") has no matching tile PSO and no raw Q4 weights");
        }
        return encode_universal_linear(enc_id, w, x_buf, x_off, y_buf, y_off, M, add_res, buf_sk_part, hidden_for_sk);
    }
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t N = w.out_dim, K = w.in_dim;
    const int st = add_res ? 1 : 0; // LINx_ST + 1 == LINx_RES
    const QmmParamsHost p{M, N, K, add_res ? 1u : 0u};

    if (!lane_layout_ok_) {
        // M1 LANE fail-safe tier: 100% layout-free scalar SIMD GEMV kernels (zero .thread_elements()).
        const LinSet* s = find_lin(N, K, w.aligned16());
        for (uint32_t r = 0u; r < M; ) {
            const uint32_t rem = M - r;
            const size_t xo = x_off + static_cast<size_t>(r) * K * sizeof(uint16_t);
            const size_t yo = y_off + static_cast<size_t>(r) * N * sizeof(float);
            uint32_t chunk = 1u;
            int role = mi::LIN1_ST + st;
            MTLSize grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
            MTLSize tg   = MTLSizeMake(32, 4, 1);
            if (rem >= 3u && (K & 63u) == 0u && (xo & 15u) == 0u && s != nullptr && s->pso[mi::LIN3_ST + st] != nil) {
                chunk = 3u;
                role  = mi::LIN3_ST + st;
                grid  = MTLSizeMake(ceil_div(N, 16u), 1, 1);
                tg    = MTLSizeMake(128, 1, 1);
            } else if (rem >= 2u && (K & 63u) == 0u && (xo & 15u) == 0u && s != nullptr && s->pso[mi::LIN2_ST + st] != nil) {
                chunk = 2u;
                role  = mi::LIN2_ST + st;
                grid  = MTLSizeMake(ceil_div(N, 16u), 1, 1);
                tg    = MTLSizeMake(128, 1, 1);
            }
            const QmmParamsHost pr{chunk, N, K, add_res ? 1u : 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
            bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
            [enc setBytes:&pr length:sizeof(pr) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            r += chunk;
        }
        return false;
    }

    if (buf_sk_part != nil && hidden_for_sk > 0u &&
        M <= 16u && ((M == 1u && N <= hidden_for_sk) || N == hidden_for_sk) && K >= 6144u) {
        const uint32_t sk = (M == 1u) ? 2u : mi::linear_sk(K);
        const LinSet* red_set = (raw_set != nullptr) ? raw_set : tile_set;
        id red_pso = (red_set != nullptr) ? red_set->pso[M == 1u ? mi::LIN_RED1 : mi::LIN_RED] : nil;
        bool can_part_tile = false;
        if (tile_set != nullptr) {
            uint32_t exp_base_sk = 0u;
            const bool is272_sk = resolve_tile272_exp(w, exp_base_sk);
            if (M == 1u && sk == 2u) {
                can_part_tile = ((is272_sk ? tile_set->t272_gemv1_p : tile_set->t288_gemv1_p) != nil);
            } else if (M >= 1u && M <= 8u) {
                can_part_tile = ((is272_sk ? tile_set->t272_nb1_p : tile_set->t288_nb1_p) != nil);
            } else if (M == 9u) {
                can_part_tile = ((is272_sk ? tile_set->t272_m9_p : tile_set->t288_m9_p) != nil);
            } else if (M == 10u) {
                can_part_tile = ((is272_sk ? tile_set->t272_m10_p : tile_set->t288_m10_p) != nil);
            } else if (M >= 11u && M <= 16u) {
                can_part_tile = ((is272_sk ? tile_set->t272_nb2_p : tile_set->t288_nb2_p) != nil);
            }
        }
        if (red_pso != nil && (raw_set != nullptr || can_part_tile) &&
            static_cast<size_t>(sk) * M * N * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part length]) {
            encode_partials(enc, w, x_buf, x_off, buf_sk_part, M, sk);
            const QmmSkParamsHost sp{M, N, K, add_res ? 1u : 0u, sk};
            barrier_if_concurrent(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)red_pso];
            bind_buffers(enc, {buf_sk_part, {y_buf, y_off}});
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(M * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier_if_concurrent(enc);
            return true;
        }
    }

    if (w.has_tile288()) {
        const LinSet* ts = find_lin_tile(N, K);
        if (ts != nullptr) {
            uint32_t exp_base = 0u;
            const bool is272 = resolve_tile272_exp(w, exp_base);
            id pso_gemv1 = is272 ? ts->t272_gemv1 : ts->t288_gemv1;
            id pso_nb1   = is272 ? ts->t272_nb1   : ts->t288_nb1;
            id pso_m9    = is272 ? ts->t272_m9    : ts->t288_m9;
            id pso_m10   = is272 ? ts->t272_m10   : ts->t288_m10;
            id pso_nb2   = is272 ? ts->t272_nb2   : ts->t288_nb2;
            id pso_nb3   = is272 ? ts->t272_nb3   : ts->t288_nb3;
            id pso_tiled_base = is272 ? ts->t272_tiled : ts->t288_tiled;
            if (M == 1u && pso_gemv1 != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gemv1];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return false;
            }
            if (M <= 8u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_nb1];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return false;
            }
            auto tblock = [&](uint32_t m, size_t xo, size_t yo) {
                const QmmParamsHost pb{m, N, K, add_res ? 1u : 0u};
                id pso = nil;
                MTLSize grid;
                if (m <= 8u) {
                    pso  = pso_nb1;
                    grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
                } else if (m == 9u && pso_m9 != nil) {
                    pso  = pso_m9;
                    grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
                } else if (m == 10u && pso_m10 != nil) {
                    pso  = pso_m10;
                    grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
                } else if (m <= 16u || (m >= 25u && m <= 32u)) {
                    pso  = pso_nb2;
                    grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(m, 16u), 1);
                } else {
                    pso  = pso_nb3;
                    grid = MTLSizeMake(ceil_div(N, 16u), ceil_div(m, 24u), 1);
                }
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                bind_buffers(enc, {w.tile, {x_buf, xo}, {y_buf, yo}});
                [enc setBytes:&pb length:sizeof(pb) atIndex:3];
                if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto resolve_tile_tiled = [&]() -> id {
                if (is272) {
                    return has_scale_ovf_tile272(w, exp_base) ? pso_t272_tiled_ovf(*ts) : pso_tiled_base;
                }
                return has_scale_ovf_tile288(w) ? pso_t288_tiled_ovf(*ts) : pso_tiled_base;
            };
            if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u && pso_tiled_base != nil) {
                const uint32_t main_m = M & ~63u;
                const QmmParamsHost pm{main_m, N, K, add_res ? 1u : 0u};
                id tiled_pso = resolve_tile_tiled();
                [enc setComputePipelineState:(id<MTLComputePipelineState>)tiled_pso];
                bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
                [enc setBytes:&pm length:sizeof(pm) atIndex:3];
                if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), main_m / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                tblock(M - main_m,
                       x_off + static_cast<size_t>(main_m) * K * sizeof(uint16_t),
                       y_off + static_cast<size_t>(main_m) * N * sizeof(float));
                return false;
            }
            const bool large_w = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 32ull * 1024ull * 1024ull);
            if (M <= 48u || (M <= 64u && !large_w) || pso_tiled_base == nil) {
                tblock(M, x_off, y_off);
                return false;
            }
            id tiled_pso = resolve_tile_tiled();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)tiled_pso];
            bind_buffers(enc, {w.tile, {x_buf, x_off}, {y_buf, y_off}});
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            if (is272) [enc setBytes:&exp_base length:sizeof(exp_base) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return false;
        }
    }

    if (!has_raw_q4) {
        throw std::runtime_error(
            "LinearExec::encode_linear: tile-only MatRef (N=" + std::to_string(N) +
            ", K=" + std::to_string(K) + ", M=" + std::to_string(M) +
            ") has no matching tile PSO and no raw Q4 weights");
    }

    if (M == 1u && !add_res && enable_q4d_gemv1_ && (N & 3u) == 0u) {
        const LinSet* s = find_lin(N, K, w.aligned16());
        if (s != nullptr && s->g1 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)s->g1];
            bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 4u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return false;
        }
    }

    if (M <= 8u) {
        const LinSet* s = find_lin(N, K, w.aligned16());
        int role;
        MTLSize grid, tg;
        if (M == 1u) {
            role = mi::LIN1_ST + st;
            grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
            tg   = MTLSizeMake(32, 4, 1);
        } else if (M == 2u && (K & 63u) == 0u && (x_off & 15u) == 0u && s != nullptr && s->pso[mi::LIN2_ST + st] != nil) {
            role = mi::LIN2_ST + st;
            grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
            tg   = MTLSizeMake(128, 1, 1);
        } else if (M == 3u && (K & 63u) == 0u && (x_off & 15u) == 0u && s != nullptr && s->pso[mi::LIN3_ST + st] != nil) {
            role = mi::LIN3_ST + st;
            grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
            tg   = MTLSizeMake(128, 1, 1);
        } else {
            role = mi::LIN8_ST + st;
            grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
            tg   = MTLSizeMake(256, 1, 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return false;
    }

    if (N <= 64u && pso_smalln_ != nil && !has_scale_ovf_raw(w)) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_smalln_];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 16u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return false;
    }

    const bool a16 = w.aligned16();
    auto resolve_tiled = [&]() -> id {
        if (metal4_nax_active_ && !has_scale_ovf_raw(w)) {
            id m4 = a16 ? pso_m4_tiled_a16_ : pso_m4_tiled_;
            if (m4 != nil) return m4;
        }
        return pso_linear(w, mi::LINT_ST + st);
    };

    auto block = [&](uint32_t m, size_t xo, size_t yo) {
        const QmmParamsHost pb{m, N, K, add_res ? 1u : 0u};
        int role;
        MTLSize grid;
        if (m <= 8u) {
            role = mi::LIN8_ST + st;
            grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
        } else if (m <= 16u || (m >= 25u && m <= 32u)) {
            role = mi::LIN16_ST + st;
            grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(m, 16u), 1);
        } else {
            role = mi::LIN24_ST + st;
            grid = MTLSizeMake(ceil_div(N, 16u), ceil_div(m, 24u), 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_linear(w, role)];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
        [enc setBytes:&pb length:sizeof(pb) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        const QmmParamsHost pm{main_m, N, K, add_res ? 1u : 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)resolve_tiled()];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
        [enc setBytes:&pm length:sizeof(pm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), main_m / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        block(M - main_m,
              x_off + static_cast<size_t>(main_m) * K * sizeof(uint16_t),
              y_off + static_cast<size_t>(main_m) * N * sizeof(float));
        return false;
    }

    const bool large_w = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 32ull * 1024ull * 1024ull);
    if (M <= 48u || (M <= 64u && !large_w)) {
        block(M, x_off, y_off);
        return false;
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)resolve_tiled()];
    bind_buffers(enc, {w.w, w.s, w.b, {x_buf, x_off}, {y_buf, y_off}});
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return false;
}

void LinearExec::encode_swiglu(id enc_id, const MatRef& g, const MatRef& u,
                               id x_buf, size_t x_off,
                               id y_buf,
                               uint32_t M, bool rows8,
                               id scratch_gate_f32,
                               id scratch_up_f32) const {
    if (M == 0u) return;
    const bool g_tile576 = g.has_tile576() && g.k_blocks_override == 0u;
    if (!g_tile576 &&
        (!g.is_q4_native() || !u.is_q4_native() ||
         g.k_blocks_override > 0u || u.k_blocks_override > 0u)) {
        encode_universal_swiglu(enc_id, g, u, x_buf, x_off, y_buf, M, scratch_gate_f32, scratch_up_f32);
        return;
    }
    const bool has_raw_q4 = (g.w.buffer != nil && g.s.buffer != nil && g.b.buffer != nil &&
                             u.w.buffer != nil && u.s.buffer != nil && u.b.buffer != nil);
    id<MTLComputeCommandEncoder> enc = enc_id;
    const SwSet* set = find_sw(g.out_dim, g.in_dim);
    if (set == nullptr) {
        if (has_raw_q4) {
            encode_universal_swiglu(enc_id, g, u, x_buf, x_off, y_buf, M, scratch_gate_f32, scratch_up_f32);
            return;
        }
        throw std::runtime_error(
            "LinearExec::encode_swiglu: tile-only MatRef (N=" + std::to_string(g.out_dim) +
            ", K=" + std::to_string(g.in_dim) + ", M=" + std::to_string(M) +
            ") has no matching Tile576/544 PSO and no raw Q4 weights");
    }
    const uint32_t N = g.out_dim;
    if (!lane_layout_ok_) {
        if (!has_raw_q4) {
            throw std::runtime_error(
                "LinearExec::encode_swiglu: tile-only MatRef (N=" + std::to_string(N) +
                ", K=" + std::to_string(g.in_dim) + ", M=" + std::to_string(M) +
                ") requires register-direct lane layout and has no raw Q4 weights");
        }
        // M1 LANE fail-safe tier: 100% layout-free scalar SIMD SwiGLU GEMV kernels.
        for (uint32_t r = 0u; r < M; ) {
            const uint32_t rem = M - r;
            const uint32_t chunk = (rem >= 4u) ? 4u : rem;
            const size_t xo = x_off + static_cast<size_t>(r) * g.in_dim * sizeof(uint16_t);
            const size_t yo = static_cast<size_t>(r) * N * sizeof(uint16_t);
            int role = mi::SW1;
            MTLSize grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
            MTLSize tg   = MTLSizeMake(32, 4, 1);
            if (chunk == 4u) {
                role = mi::SW4;
                grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
                tg   = MTLSizeMake(128, 1, 1);
            } else if (chunk >= 2u) {
                role = mi::SW1 + static_cast<int>(chunk) - 1;
                grid = MTLSizeMake(ceil_div(N, 4u), 1, 1);
                tg   = MTLSizeMake(128, 1, 1);
            }
            const QmmParamsHost qp{chunk, N, g.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)set->pso[role]];
            bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, {x_buf, xo}, {y_buf, yo}});
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            r += chunk;
        }
        return;
    }
    if (g.has_tile576() && set->t576_nb1 != nil) {
        uint32_t exp_pack = 0u;
        const bool is544 = resolve_tile544_exp(g, exp_pack);
        const QmmParamsHost qp{M, N, g.in_dim, 0u};
        id pso_gemv1 = is544 ? set->t544_gemv1 : set->t576_gemv1;
        id pso_nb1   = is544 ? set->t544_nb1   : set->t576_nb1;
        id pso_m9    = is544 ? set->t544_m9    : set->t576_m9;
        id pso_m10   = is544 ? set->t544_m10   : set->t576_m10;
        id pso_nb2   = is544 ? set->t544_nb2   : set->t576_nb2;
        id pso_nb3   = is544 ? set->t544_nb3   : set->t576_nb3;
        id pso_tiled_base = is544 ? set->t544_tiled : set->t576_tiled;
        if (M == 1u && pso_gemv1 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gemv1];
            bind_buffers(enc, {g.tile, {x_buf, x_off}, y_buf});
            if (is544) [enc setBytes:&exp_pack length:sizeof(exp_pack) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        id pso = nil;
        MTLSize grid, tg = MTLSizeMake(256, 1, 1);
        if (M <= 8u) {
            pso  = pso_nb1;
            grid = MTLSizeMake(ceil_div(N, 32u), 1, 1);
        } else if (M == 9u && pso_m9 != nil) {
            pso  = pso_m9;
            grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
        } else if (M == 10u && pso_m10 != nil) {
            pso  = pso_m10;
            grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
        } else if (M <= 16u || (M >= 25u && M <= 32u)) {
            pso  = pso_nb2;
            grid = MTLSizeMake(ceil_div(N, 16u), ceil_div(M, 16u), 1);
        } else if (M <= 48u || pso_tiled_base == nil) {
            pso  = pso_nb3;
            grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 24u), 1);
        } else {
            pso  = is544 ? (has_scale_ovf_tile544(g, exp_pack) ? pso_t544_tiled_ovf(*set) : pso_tiled_base)
                         : (has_scale_ovf_tile576(g) ? pso_t576_tiled_ovf(*set) : pso_tiled_base);
            grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 64u), 1);
            tg   = MTLSizeMake(128, 1, 1);
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {g.tile, {x_buf, x_off}, y_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
        if (is544) [enc setBytes:&exp_pack length:sizeof(exp_pack) atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return;
    }
    if (!has_raw_q4) {
        throw std::runtime_error(
            "LinearExec::encode_swiglu: tile-only MatRef (N=" + std::to_string(N) +
            ", K=" + std::to_string(g.in_dim) + ", M=" + std::to_string(M) +
            ") has no matching Tile576/544 PSO and no raw Q4 weights");
    }
    const bool a16 = Q4MatRef::pair_aligned16(g, u);
    int role;
    MTLSize grid, tg;
    if (M == 1u) {
        role = mi::SW1;
        grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
        tg   = MTLSizeMake(32, 4, 1);
    } else if (M <= 3u && !rows8) {
        role = mi::SW1 + static_cast<int>(M) - 1;
        grid = MTLSizeMake(ceil_div(N, 4u), 1, 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (M == 4u && !rows8) {
        role = mi::SW4;
        grid = MTLSizeMake(ceil_div(N, 8u), 1, 1);
        tg   = MTLSizeMake(128, 1, 1);
    } else if (M <= 8u) {
        role = a16 ? mi::SW8_A16 : mi::SW8_U;
        grid = MTLSizeMake(ceil_div(N, 16u), 1, 1);
        tg   = MTLSizeMake(256, 1, 1);
    } else if (M <= 16u || (M >= 25u && M <= 32u)) {
        role = a16 ? mi::SW16_A16 : mi::SW16_U;
        grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 16u), 1);
        tg   = MTLSizeMake(256, 1, 1);
    } else if (M <= 48u) {
        role = a16 ? mi::SW24_A16 : mi::SW24_U;
        grid = MTLSizeMake(ceil_div(N, 8u), ceil_div(M, 24u), 1);
        tg   = MTLSizeMake(256, 1, 1);
    } else {
        role = a16 ? mi::SWT_A16 : mi::SWT_U;
        grid = MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 64u), 1);
        tg   = MTLSizeMake(128, 1, 1);
    }
    id pso = set->pso[role];
    if (role == mi::SWT_A16 || role == mi::SWT_U) {
        const bool ovf = has_scale_ovf_raw(g) || has_scale_ovf_raw(u);
        id m4 = (metal4_nax_active_ && !ovf) ? (a16 ? pso_m4_sw_a16_ : pso_m4_sw_) : nil;
        if (m4 != nil) {
            pso = m4;
        } else if (ovf) {
            pso = pso_sw_tiled_ovf(*set, a16);
        }
    }
    const QmmParamsHost qp{M, N, g.in_dim, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {g.w, g.s, g.b, u.w, u.s, u.b, {x_buf, x_off}, y_buf});
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

} // namespace mi::blocks
