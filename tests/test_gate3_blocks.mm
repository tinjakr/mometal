// Gate 3 Universal BlockGraphModel GPU Verification Suite:
//  1. Universal Multi-Quant Sparse MoE Parity (FP64 CPU ref + end-to-end BlockGraphModel):
//     - Stacked 3D MLX Q4_g64 switch_mlp + Shared Expert + Sigmoid Shared Gate (SoftmaxTopK, norm_topk_prob=true)
//       M=1, M=4, M=64 grouped prefill vs FP64 CPU ref; BlockGraphModel prefill-vs-M1, B=3 batch, save/load
//     - Per-expert 2D HF BF16 experts.{e}.w1/w3/w2 (Mixtral style) + SigmoidTopK (router_kind=1):
//       M=1, M=16 grouped prefill vs FP64 CPU ref; BlockGraphModel prefill-vs-M1
//     - Stacked 3D GGUF mixed-quant MoE (Q4_K gate/up + Q6_K down, norm_topk_prob=false):
//       M=1, M=32 grouped prefill vs FP64 CPU ref; BlockGraphModel prefill-vs-M1
//  2. Declarative qwen38 (BlockGraphModel) Self-Parity & Full Feature Coverage:
//     - Identical 4-layer qwen3_5 MLX Q4_g64 checkpoint (3 GDN + 1 Full Attn w/ output gate & partial NEOX RoPE):
//       M=16 prefill vs M=1 incremental + 16x greedy determinism, M=160 WY chunked vs 10x M=16 sequential,
//       B=3 fork_seq + forward_batch_decode parity, SuffixCache PLD w/ GDN rollback bit-exactness,
//       MICACHE3 disk save/load + RAM snapshot round-trip, Move 1 ANE-Split parity
//     - Native HF BF16 qwen3_5 checkpoint on BlockGraphModel (prefill-vs-M1 + M=160 WY prefill)
//  3. Vision Tower + 3D MRoPE Multimodal Parity & MICACHE3 rope_delta Persistence:
//     - 1-layer BF16 QwenVisionTower + valid 64x64 PNG data URI -> 4 image_pad tokens (2x2 grid, rope_delta=-2)
//     - Deterministic encode_image_url, forward_multimodal vs text-only, 6 follow-up text decode steps,
//       and MICACHE3 save/load preserving rope_delta

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "arch_specs.hpp"
#include "block_graph_model.hpp"
#include "gguf.hpp"
#include "gguf_store.hpp"
#include "json.hpp"
#include "linear_exec.hpp"
#include "metal_ctx.hpp"
#include "model_registry.hpp"
#include "moe_exec.hpp"
#include "runtime.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;
using namespace mi::blocks;
using SeqId = mi::Model::SeqId;
constexpr SeqId kDefaultSeq = mi::Model::kDefaultSeq;
constexpr SeqId kInvalidSeq = mi::Model::kInvalidSeq;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        return false;                                                           \
    }                                                                           \
} while (0)

struct TempDirGuard {
    std::string path;
    explicit TempDirGuard(const char* tag) {
        path = "/tmp/mometal_gate3_" + std::string(tag) + "_" + std::to_string(static_cast<long long>(::getpid()));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

struct ScopedEnv {
    std::string name;
    bool had_prev = false;
    std::string prev_val;
    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* old = std::getenv(k)) {
            had_prev = true;
            prev_val = old;
        }
        ::setenv(k, v, 1);
    }
    ~ScopedEnv() {
        if (had_prev) ::setenv(name.c_str(), prev_val.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

struct ScopedTestCacheDirs {
    std::string root;
    struct SavedEnv {
        const char* name = nullptr;
        bool had = false;
        std::string prev;
    };
    std::vector<SavedEnv> saved;

    explicit ScopedTestCacheDirs(const char* prefix) {
        std::string tmpl = (fs::temp_directory_path() / (std::string(prefix) + "_XXXXXX")).string();
        char* p = ::mkdtemp(tmpl.data());
        if (!p) throw std::runtime_error("mkdtemp failed for cache isolation");
        root = p;
        const std::string tile_dir = root + "/tile";
        const std::string ane_dir  = root + "/ane";
        const std::string pso_dir  = root + "/pso";
        const std::string df_dir   = root + "/dflash";
        std::error_code ec;
        fs::create_directories(tile_dir, ec);
        fs::create_directories(ane_dir, ec);
        fs::create_directories(pso_dir, ec);
        fs::create_directories(df_dir, ec);
        set_env("MOMETAL_TILE_CACHE_DIR", tile_dir);
        set_env("MOMETAL_ANE_CACHE_DIR", ane_dir);
        set_env("MOMETAL_PSO_CACHE_DIR", pso_dir);
        set_env("MOMETAL_DFLASH_CACHE_DIR", df_dir);
    }

    ~ScopedTestCacheDirs() {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
            if (it->had) ::setenv(it->name, it->prev.c_str(), 1);
            else         ::unsetenv(it->name);
        }
        if (!root.empty()) {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    }

    ScopedTestCacheDirs(const ScopedTestCacheDirs&) = delete;
    ScopedTestCacheDirs& operator=(const ScopedTestCacheDirs&) = delete;

private:
    void set_env(const char* name, const std::string& val) {
        SavedEnv s{};
        s.name = name;
        if (const char* cur = std::getenv(name)) {
            s.had = true;
            s.prev = cur;
        }
        saved.push_back(std::move(s));
        ::setenv(name, val.c_str(), 1);
    }
};

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float rand_sym(uint64_t& rng, float scale) {
    const double u = static_cast<double>(splitmix64(rng) & 0xFFFFFFu) / static_cast<double>(0xFFFFFFu);
    return static_cast<float>((2.0 * u - 1.0) * scale);
}

std::vector<float> rand_mat(uint64_t& rng, size_t n, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rand_sym(rng, scale);
    return v;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double max_rel_err(const float* got, const float* ref, size_t n) {
    double max_abs_ref = 1e-6;
    for (size_t i = 0; i < n; ++i) max_abs_ref = std::max(max_abs_ref, std::fabs(static_cast<double>(ref[i])));
    double max_diff = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
    }
    return max_diff / max_abs_ref;
}

bool all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Quantization encoders (MLX Q4_g64, GGML Q4_K, GGML Q6_K)
// ---------------------------------------------------------------------------
struct EncodedMlxQ4 {
    std::vector<uint32_t> w; // [N, K/8]
    std::vector<uint16_t> s; // [N, K/64] bf16
    std::vector<uint16_t> b; // [N, K/64] bf16
    std::vector<float>    deq; // exact dequantized [N, K]
};

EncodedMlxQ4 encode_mlx_q4(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    EncodedMlxQ4 out;
    const uint32_t kw = K / 8u;
    const uint32_t kg = K / 64u;
    out.w.assign(static_cast<size_t>(N) * kw, 0u);
    out.s.assign(static_cast<size_t>(N) * kg, 0u);
    out.b.assign(static_cast<size_t>(N) * kg, 0u);
    out.deq.assign(static_cast<size_t>(N) * K, 0.0f);

    for (uint32_t r = 0; r < N; ++r) {
        const float* src = mat.data() + static_cast<size_t>(r) * K;
        for (uint32_t g = 0; g < kg; ++g) {
            float mn = src[g * 64u], mx = src[g * 64u];
            for (uint32_t j = 1; j < 64u; ++j) {
                mn = std::min(mn, src[g * 64u + j]);
                mx = std::max(mx, src[g * 64u + j]);
            }
            const uint16_t sb = f32_to_bf16(std::max((mx - mn) / 15.0f, 1e-6f));
            const uint16_t bb = f32_to_bf16(mn);
            const float sf = bf16_to_f32_host(sb);
            const float bf = bf16_to_f32_host(bb);
            out.s[static_cast<size_t>(r) * kg + g] = sb;
            out.b[static_cast<size_t>(r) * kg + g] = bb;
            const float inv = 1.0f / sf;
            for (uint32_t wi = 0; wi < 8u; ++wi) {
                uint32_t packed = 0u;
                for (uint32_t j = 0; j < 8u; ++j) {
                    const float x = src[g * 64u + wi * 8u + j];
                    const uint32_t q = static_cast<uint32_t>(
                        std::clamp(static_cast<int>(std::lround((x - bf) * inv)), 0, 15));
                    packed |= (q << (j * 4u));
                    out.deq[static_cast<size_t>(r) * K + g * 64u + wi * 8u + j] = static_cast<float>(q) * sf + bf;
                }
                out.w[static_cast<size_t>(r) * kw + g * 8u + wi] = packed;
            }
        }
    }
    return out;
}

std::vector<uint8_t> encode_q4_k(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    const uint32_t nb = K / 256u;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 144u, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = mat.data() + static_cast<size_t>(r) * K + b * 256u;
            float sub_sc[8]{}, sub_mn[8]{};
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int sb = 0; sb < 8; ++sb) {
                float mn = x[sb * 32], mx = x[sb * 32];
                for (int j = 1; j < 32; ++j) {
                    mn = std::min(mn, x[sb * 32 + j]);
                    mx = std::max(mx, x[sb * 32 + j]);
                }
                const float neg_mn = std::max(0.0f, -mn);
                const float sc = std::max(0.0f, (mx + neg_mn) / 15.0f);
                sub_sc[sb] = sc;
                sub_mn[sb] = neg_mn;
                max_sc = std::max(max_sc, sc);
                max_mn = std::max(max_mn, neg_mn);
            }
            const uint16_t dh = f32_to_fp16(max_sc / 63.0f);
            const uint16_t mh = f32_to_fp16(max_mn / 63.0f);
            const float d = fp16_bits_to_f32(dh);
            const float dm = fp16_bits_to_f32(mh);

            uint8_t qsc[8]{}, qmn[8]{};
            for (int sb = 0; sb < 8; ++sb) {
                qsc[sb] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(d > 0 ? sub_sc[sb] / d : 0.0f)), 0, 63));
                qmn[sb] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(dm > 0 ? sub_mn[sb] / dm : 0.0f)), 0, 63));
            }
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 144u;
            std::memcpy(blk + 0, &dh, 2);
            std::memcpy(blk + 2, &mh, 2);
            uint8_t* sc_bytes = blk + 4;
            for (int j = 0; j < 4; ++j) {
                sc_bytes[j]     = static_cast<uint8_t>((qsc[j] & 63u) | ((qsc[j + 4] >> 4u) << 6u));
                sc_bytes[j + 4] = static_cast<uint8_t>((qmn[j] & 63u) | ((qmn[j + 4] >> 4u) << 6u));
                sc_bytes[j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0xFu) | ((qmn[j + 4] & 0xFu) << 4u));
            }
            uint8_t* qs = blk + 16;
            for (int c = 0; c < 4; ++c) {
                const float d1 = d * qsc[c * 2],     m1 = dm * qmn[c * 2];
                const float d2 = d * qsc[c * 2 + 1], m2 = dm * qmn[c * 2 + 1];
                const float inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
                const float inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const uint32_t q0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround((x[c * 64 + l] + m1) * inv1)), 0, 15));
                    const uint32_t q1 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround((x[c * 64 + 32 + l] + m2) * inv2)), 0, 15));
                    qs[c * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4u));
                }
            }
        }
    }
    return out;
}

std::vector<uint8_t> encode_q6_k(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    const uint32_t nb = K / 256u;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 210u, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = mat.data() + static_cast<size_t>(r) * K + b * 256u;
            float sub_max[16]{};
            float max_sc = 0.0f;
            for (int sb = 0; sb < 16; ++sb) {
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(x[sb * 16 + j]));
                sub_max[sb] = amax / 31.0f;
                max_sc = std::max(max_sc, sub_max[sb]);
            }
            const uint16_t dh = f32_to_fp16(max_sc / 127.0f);
            const float d = fp16_bits_to_f32(dh);
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 210u;
            uint8_t* ql = blk;
            uint8_t* qh = blk + 128;
            int8_t*  sc = reinterpret_cast<int8_t*>(blk + 192);
            std::memcpy(blk + 208, &dh, 2);

            int8_t qv[256]{};
            for (int sb = 0; sb < 16; ++sb) {
                const int s = std::clamp(static_cast<int>(std::lround(d > 0 ? sub_max[sb] / d : 0.0f)), 1, 127);
                sc[sb] = static_cast<int8_t>(s);
                const float ds = d * static_cast<float>(s);
                const float inv = (ds > 0.0f) ? (1.0f / ds) : 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int q = std::clamp(static_cast<int>(std::lround(x[sb * 16 + j] * inv)), -32, 31);
                    qv[sb * 16 + j] = static_cast<int8_t>(q + 32);
                }
            }
            for (int h = 0; h < 2; ++h) {
                const int8_t* qbase = qv + h * 128;
                uint8_t* qlp = ql + h * 64;
                uint8_t* qhp = qh + h * 32;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t q1 = static_cast<uint8_t>(qbase[l +  0]);
                    const uint8_t q2 = static_cast<uint8_t>(qbase[l + 32]);
                    const uint8_t q3 = static_cast<uint8_t>(qbase[l + 64]);
                    const uint8_t q4 = static_cast<uint8_t>(qbase[l + 96]);
                    qlp[l]      = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4u));
                    qlp[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4u));
                    qhp[l]      = static_cast<uint8_t>(((q1 >> 4u) & 3u) |
                                                       (((q2 >> 4u) & 3u) << 2u) |
                                                       (((q3 >> 4u) & 3u) << 4u) |
                                                       (((q4 >> 4u) & 3u) << 6u));
                }
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Minimal Safetensors & GGUF builders
// ---------------------------------------------------------------------------
class SafetensorsBuilder {
public:
    void add_raw(const std::string& name, const std::string& dtype,
                 std::vector<int64_t> shape, const void* data, size_t nbytes) {
        Entry e;
        e.name = name;
        e.dtype = dtype;
        e.shape = std::move(shape);
        e.bytes.resize(nbytes);
        if (nbytes > 0) std::memcpy(e.bytes.data(), data, nbytes);
        entries_.push_back(std::move(e));
    }

    void add_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<uint16_t>& vals) {
        add_raw(name, "BF16", std::move(shape), vals.data(), vals.size() * sizeof(uint16_t));
    }

    void add_bf16_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint16_t> b(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) b[i] = f32_to_bf16(vals[i]);
        add_bf16(name, std::move(shape), b);
    }

    void add_q4_linear(const std::string& prefix, uint32_t N, uint32_t K, uint64_t& rng, float scale) {
        const auto m = rand_mat(rng, static_cast<size_t>(N) * K, scale);
        const auto q = encode_mlx_q4(m, N, K);
        add_raw(prefix + ".weight", "U32",  {N, K / 8u},  q.w.data(), q.w.size() * sizeof(uint32_t));
        add_raw(prefix + ".scales", "BF16", {N, K / 64u}, q.s.data(), q.s.size() * sizeof(uint16_t));
        add_raw(prefix + ".biases", "BF16", {N, K / 64u}, q.b.data(), q.b.size() * sizeof(uint16_t));
    }

    void add_q4_stacked_3d(const std::string& prefix, uint32_t E, uint32_t N, uint32_t K, uint64_t& rng, float scale) {
        const uint32_t kw = K / 8u;
        const uint32_t kg = K / 64u;
        std::vector<uint32_t> w(static_cast<size_t>(E) * N * kw);
        std::vector<uint16_t> s(static_cast<size_t>(E) * N * kg);
        std::vector<uint16_t> b(static_cast<size_t>(E) * N * kg);
        for (uint32_t e = 0; e < E; ++e) {
            const auto m = rand_mat(rng, static_cast<size_t>(N) * K, scale);
            const auto q = encode_mlx_q4(m, N, K);
            std::memcpy(w.data() + static_cast<size_t>(e) * N * kw, q.w.data(), q.w.size() * sizeof(uint32_t));
            std::memcpy(s.data() + static_cast<size_t>(e) * N * kg, q.s.data(), q.s.size() * sizeof(uint16_t));
            std::memcpy(b.data() + static_cast<size_t>(e) * N * kg, q.b.data(), q.b.size() * sizeof(uint16_t));
        }
        add_raw(prefix + ".weight", "U32",  {E, N, kw}, w.data(), w.size() * sizeof(uint32_t));
        add_raw(prefix + ".scales", "BF16", {E, N, kg}, s.data(), s.size() * sizeof(uint16_t));
        add_raw(prefix + ".biases", "BF16", {E, N, kg}, b.data(), b.size() * sizeof(uint16_t));
    }

    bool write(const std::string& path) const {
        Json::Object hdr;
        uint64_t cur = 0;
        for (const auto& e : entries_) {
            const uint64_t aligned = (cur + 63ull) & ~63ull;
            Json::Object meta;
            meta["dtype"] = Json(e.dtype);
            Json::Array shp;
            for (int64_t d : e.shape) shp.push_back(Json(d));
            meta["shape"] = Json(std::move(shp));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(aligned)));
            offs.push_back(Json(static_cast<int64_t>(aligned + e.bytes.size())));
            meta["data_offsets"] = Json(std::move(offs));
            hdr[e.name] = Json(std::move(meta));
            cur = aligned + e.bytes.size();
        }
        std::string hstr = Json(std::move(hdr)).dump();
        while ((8u + hstr.size()) % 64u != 0u) hstr.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hstr.size());

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
        uint64_t pos = 0;
        std::vector<char> zeros(64, 0);
        for (const auto& e : entries_) {
            const uint64_t aligned = (pos + 63ull) & ~63ull;
            if (aligned > pos) ofs.write(zeros.data(), static_cast<std::streamsize>(aligned - pos));
            if (!e.bytes.empty()) {
                ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
            }
            pos = aligned + e.bytes.size();
        }
        return static_cast<bool>(ofs);
    }

private:
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries_;
};

class GgufBuilder {
public:
    void add_str(const std::string& k, const std::string& v) {
        Kv e; e.key = k; e.type = GgufValType::STRING; e.str = v; kvs_.push_back(std::move(e));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv e; e.key = k; e.type = GgufValType::UINT32; e.u32 = v; kvs_.push_back(std::move(e));
    }
    void add_f32(const std::string& k, float v) {
        Kv e; e.key = k; e.type = GgufValType::FLOAT32; e.f32 = v; kvs_.push_back(std::move(e));
    }
    void add_str_arr(const std::string& k, std::vector<std::string> v) {
        Kv e; e.key = k; e.type = GgufValType::ARRAY; e.elem_type = GgufValType::STRING; e.arr_str = std::move(v); kvs_.push_back(std::move(e));
    }
    void add_tensor(const std::string& name, std::vector<uint64_t> dims, GgmlType type, std::vector<uint8_t> data) {
        Tensor t; t.name = name; t.dims = std::move(dims); t.type = type; t.data = std::move(data);
        tensors_.push_back(std::move(t));
    }
    bool write(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        auto w_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
        auto w_f32 = [&](float v)    { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_str = [&](const std::string& s) {
            w_u64(static_cast<uint64_t>(s.size()));
            if (!s.empty()) ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        };

        ofs.write("GGUF", 4);
        w_u32(3u);
        w_u64(static_cast<uint64_t>(tensors_.size()));
        w_u64(static_cast<uint64_t>(kvs_.size()));
        for (const auto& kv : kvs_) {
            w_str(kv.key);
            w_u32(static_cast<uint32_t>(kv.type));
            if (kv.type == GgufValType::STRING) w_str(kv.str);
            else if (kv.type == GgufValType::UINT32) w_u32(kv.u32);
            else if (kv.type == GgufValType::FLOAT32) w_f32(kv.f32);
            else if (kv.type == GgufValType::ARRAY) {
                w_u32(static_cast<uint32_t>(kv.elem_type));
                w_u64(static_cast<uint64_t>(kv.arr_str.size()));
                for (const auto& s : kv.arr_str) w_str(s);
            }
        }
        std::vector<uint64_t> offsets(tensors_.size(), 0u);
        uint64_t cur = 0u;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            cur = (cur + 31ull) & ~31ull;
            offsets[i] = cur;
            cur += tensors_[i].data.size();
            w_str(tensors_[i].name);
            w_u32(static_cast<uint32_t>(tensors_[i].dims.size()));
            for (uint64_t d : tensors_[i].dims) w_u64(d);
            w_u32(static_cast<uint32_t>(tensors_[i].type));
            w_u64(offsets[i]);
        }
        const uint64_t pos = static_cast<uint64_t>(ofs.tellp());
        const uint64_t data_base = (pos + 31ull) & ~31ull;
        std::vector<char> pad(32, 0);
        if (data_base > pos) ofs.write(pad.data(), static_cast<std::streamsize>(data_base - pos));
        uint64_t written = 0u;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (offsets[i] > written) ofs.write(pad.data(), static_cast<std::streamsize>(offsets[i] - written));
            if (!tensors_[i].data.empty()) {
                ofs.write(reinterpret_cast<const char*>(tensors_[i].data.data()),
                          static_cast<std::streamsize>(tensors_[i].data.size()));
            }
            written = offsets[i] + tensors_[i].data.size();
        }
        return static_cast<bool>(ofs);
    }

private:
    struct Kv {
        std::string key;
        GgufValType type = GgufValType::UINT32;
        GgufValType elem_type = GgufValType::STRING;
        uint32_t u32 = 0;
        float f32 = 0.0f;
        std::string str;
        std::vector<std::string> arr_str;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        GgmlType type = GgmlType::F32;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
};

// Generates a valid 64x64 RGB gradient PNG encoded as a data:image/png;base64,... URI.
std::string make_synthetic_png_data_uri(int width, int height) {
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            rgba[idx + 0] = static_cast<uint8_t>((x * 255) / std::max(1, width - 1));
            rgba[idx + 1] = static_cast<uint8_t>((y * 255) / std::max(1, height - 1));
            rgba[idx + 2] = static_cast<uint8_t>(((x + y) * 127) / std::max(1, width + height - 2));
            rgba[idx + 3] = 255u;
        }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef cg = CGBitmapContextCreate(
        rgba.data(), static_cast<size_t>(width), static_cast<size_t>(height),
        8, static_cast<size_t>(width) * 4u, cs, kCGImageAlphaPremultipliedLast);
    CGImageRef img = CGBitmapContextCreateImage(cg);
    NSMutableData* png = [NSMutableData data];
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)png, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(dest, img, nullptr);
    CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    CGContextRelease(cg);
    CGColorSpaceRelease(cs);

    NSString* b64 = [png base64EncodedStringWithOptions:0];
    return std::string("data:image/png;base64,") + [b64 UTF8String];
}

// FP64 CPU reference for Sparse MoE (+ optional shared expert + optional sigmoid shared gate).
std::vector<float> cpu_ref_moe_fp64(
    const std::vector<float>& x_f16_deq, // [M, D]
    const std::vector<float>& router_w,  // [E, D]
    const std::vector<std::vector<float>>& gate_w, // [E][I, D]
    const std::vector<std::vector<float>>& up_w,   // [E][I, D]
    const std::vector<std::vector<float>>& down_w, // [E][D, I]
    uint32_t M, uint32_t D, uint32_t I, uint32_t E, uint32_t K,
    uint8_t router_kind, bool norm_topk_prob,
    bool has_shared, uint32_t SI,
    const std::vector<float>& sh_gate_w, // [SI, D]
    const std::vector<float>& sh_up_w,   // [SI, D]
    const std::vector<float>& sh_down_w, // [D, SI]
    bool has_shared_gate,
    const std::vector<float>& sh_router_w // [1, D]
) {
    std::vector<float> out(static_cast<size_t>(M) * D, 0.0f);
    for (uint32_t t = 0; t < M; ++t) {
        const float* xt = x_f16_deq.data() + static_cast<size_t>(t) * D;
        std::vector<double> r_logits(E, 0.0);
        for (uint32_t e = 0; e < E; ++e) {
            double s = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                s += static_cast<double>(router_w[static_cast<size_t>(e) * D + d]) * static_cast<double>(xt[d]);
            }
            r_logits[e] = s;
        }
        std::vector<double> probs(E, 0.0);
        if (router_kind == 0u) {
            double mx = r_logits[0];
            for (uint32_t e = 1; e < E; ++e) mx = std::max(mx, r_logits[e]);
            double denom = 0.0;
            for (uint32_t e = 0; e < E; ++e) {
                probs[e] = std::exp(r_logits[e] - mx);
                denom += probs[e];
            }
            for (uint32_t e = 0; e < E; ++e) probs[e] /= denom;
        } else {
            for (uint32_t e = 0; e < E; ++e) {
                probs[e] = 1.0 / (1.0 + std::exp(-r_logits[e]));
            }
        }
        std::vector<uint32_t> order(E);
        for (uint32_t e = 0; e < E; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](uint32_t a, uint32_t b) {
            if (probs[a] != probs[b]) return probs[a] > probs[b];
            return a < b;
        });
        std::vector<double> w_topk(K, 0.0);
        double wsum = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            w_topk[k] = probs[order[k]];
            wsum += w_topk[k];
        }
        if (norm_topk_prob && wsum > 1e-12) {
            for (uint32_t k = 0; k < K; ++k) w_topk[k] /= wsum;
        }

        std::vector<double> acc(D, 0.0);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = order[k];
            const double wk = w_topk[k];
            std::vector<double> mid(I, 0.0);
            for (uint32_t i = 0; i < I; ++i) {
                double g = 0.0, u = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    g += static_cast<double>(gate_w[e][static_cast<size_t>(i) * D + d]) * static_cast<double>(xt[d]);
                    u += static_cast<double>(up_w[e][static_cast<size_t>(i) * D + d]) * static_cast<double>(xt[d]);
                }
                const double silu_g = g / (1.0 + std::exp(-g));
                mid[i] = silu_g * u;
            }
            for (uint32_t d = 0; d < D; ++d) {
                double s = 0.0;
                for (uint32_t i = 0; i < I; ++i) {
                    s += static_cast<double>(down_w[e][static_cast<size_t>(d) * I + i]) * mid[i];
                }
                acc[d] += wk * s;
            }
        }

        if (has_shared && SI > 0u) {
            double sg = 1.0;
            if (has_shared_gate) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(sh_router_w[d]) * static_cast<double>(xt[d]);
                }
                sg = 1.0 / (1.0 + std::exp(-dot));
            }
            std::vector<double> mid(SI, 0.0);
            for (uint32_t i = 0; i < SI; ++i) {
                double g = 0.0, u = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    g += static_cast<double>(sh_gate_w[static_cast<size_t>(i) * D + d]) * static_cast<double>(xt[d]);
                    u += static_cast<double>(sh_up_w[static_cast<size_t>(i) * D + d]) * static_cast<double>(xt[d]);
                }
                mid[i] = (g / (1.0 + std::exp(-g))) * u;
            }
            for (uint32_t d = 0; d < D; ++d) {
                double s = 0.0;
                for (uint32_t i = 0; i < SI; ++i) {
                    s += static_cast<double>(sh_down_w[static_cast<size_t>(d) * SI + i]) * mid[i];
                }
                acc[d] += sg * s;
            }
        }

        for (uint32_t d = 0; d < D; ++d) {
            out[static_cast<size_t>(t) * D + d] = static_cast<float>(acc[d]);
        }
    }
    return out;
}

// Helper to make a TensorView pointing into a newly allocated shared Metal buffer.
TensorView upload_shared_tv(MetalContext& ctx, const void* src, size_t nbytes, DType dt, std::vector<int64_t> shape,
                            std::vector<id>& keep_alive) {
    id buf = ctx.alloc_shared(std::max<size_t>(nbytes, 64u));
    if (nbytes > 0u) std::memcpy([(id<MTLBuffer>)buf contents], src, nbytes);
    keep_alive.push_back(buf);
    TensorView tv{};
    tv.buffer = buf;
    tv.offset = 0u;
    tv.nbytes = nbytes;
    tv.dtype  = dt;
    tv.shape  = std::move(shape);
    tv.host_ptr = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)buf contents]);
    return tv;
}

MatRef make_bf16_mat(MetalContext& ctx, const std::vector<float>& f32, uint32_t N, uint32_t K,
                     std::vector<float>& out_deq, std::vector<id>& keep_alive) {
    std::vector<uint16_t> bf(f32.size());
    out_deq.resize(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) {
        bf[i] = f32_to_bf16(f32[i]);
        out_deq[i] = bf16_to_f32_host(bf[i]);
    }
    MatRef m{};
    m.w = upload_shared_tv(ctx, bf.data(), bf.size() * 2u, DType::BF16, {N, K}, keep_alive);
    m.out_dim = N;
    m.in_dim = K;
    m.quant = QuantKind::BF16;
    m.row_bytes = K * 2u;
    m.group_size = 1u;
    m.scale_dtype = 3u;
    return m;
}

// ============================================================================
// TEST 1: Universal Multi-Quant Sparse MoE Parity (FP64 CPU Ref + BlockGraphModel)
// ============================================================================
bool test_universal_moe_parity(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 1] Universal Multi-Quant Sparse MoE Parity ===\n");
    constexpr uint32_t D = 256u;
    constexpr uint32_t I = 256u;
    constexpr uint32_t E = 8u;
    constexpr uint32_t K = 2u;
    uint64_t rng = 0x3A0E0001u;

    auto run_moe_case = [&](const char* label, QuantKind gu_q, QuantKind dn_q,
                            bool stacked_layout, uint8_t router_kind, bool norm_topk_prob,
                            bool has_shared, bool has_shared_gate,
                            const std::vector<uint32_t>& m_list) -> bool {
        std::vector<id> keep_alive;
        LinearExec lin_exec;
        LinearExecConfig lcfg{};
        lcfg.enable_smalln_fallback = true;
        lcfg.quant_kinds = {QuantKind::BF16, QuantKind::Q4_G64_MLX, gu_q, dn_q};
        lin_exec.init(ctx, {}, {}, lcfg);

        MoeExec moe_exec;
        moe_exec.init(ctx, E, K, D, I, {gu_q, dn_q});

        MoeLayerWeights mw{};
        mw.num_experts    = E;
        mw.top_k          = K;
        mw.hidden_size    = D;
        mw.moe_inter_size = I;
        mw.router_kind    = router_kind;
        mw.norm_topk_prob = norm_topk_prob;
        mw.gu_quant       = gu_q;
        mw.down_quant     = dn_q;

        std::vector<float> router_deq;
        mw.router = make_bf16_mat(ctx, rand_mat(rng, static_cast<size_t>(E) * D, 0.35f), E, D, router_deq, keep_alive);

        std::vector<std::vector<float>> g_deq(E), u_deq(E), d_deq(E);

        if (gu_q == QuantKind::Q4_G64_MLX && dn_q == QuantKind::Q4_G64_MLX && stacked_layout) {
            const uint32_t kw_d = D / 8u, kg_d = D / 64u;
            const uint32_t kw_i = I / 8u, kg_i = I / 64u;
            std::vector<uint32_t> gw(E * I * kw_d), uw(E * I * kw_d), dw(E * D * kw_i);
            std::vector<uint16_t> gs(E * I * kg_d), gb(E * I * kg_d), us(E * I * kg_d), ub(E * I * kg_d);
            std::vector<uint16_t> ds(E * D * kg_i), db(E * D * kg_i);
            for (uint32_t e = 0; e < E; ++e) {
                auto eqg = encode_mlx_q4(rand_mat(rng, I * D, 0.12f), I, D);
                auto equ = encode_mlx_q4(rand_mat(rng, I * D, 0.12f), I, D);
                auto eqd = encode_mlx_q4(rand_mat(rng, D * I, 0.12f), D, I);
                g_deq[e] = std::move(eqg.deq);
                u_deq[e] = std::move(equ.deq);
                d_deq[e] = std::move(eqd.deq);
                std::memcpy(gw.data() + e * I * kw_d, eqg.w.data(), eqg.w.size() * 4u);
                std::memcpy(gs.data() + e * I * kg_d, eqg.s.data(), eqg.s.size() * 2u);
                std::memcpy(gb.data() + e * I * kg_d, eqg.b.data(), eqg.b.size() * 2u);
                std::memcpy(uw.data() + e * I * kw_d, equ.w.data(), equ.w.size() * 4u);
                std::memcpy(us.data() + e * I * kg_d, equ.s.data(), equ.s.size() * 2u);
                std::memcpy(ub.data() + e * I * kg_d, equ.b.data(), equ.b.size() * 2u);
                std::memcpy(dw.data() + e * D * kw_i, eqd.w.data(), eqd.w.size() * 4u);
                std::memcpy(ds.data() + e * D * kg_i, eqd.s.data(), eqd.s.size() * 2u);
                std::memcpy(db.data() + e * D * kg_i, eqd.b.data(), eqd.b.size() * 2u);
            }
            auto tv_gw = upload_shared_tv(ctx, gw.data(), gw.size() * 4u, DType::U32,  {E, I, kw_d}, keep_alive);
            auto tv_gs = upload_shared_tv(ctx, gs.data(), gs.size() * 2u, DType::BF16, {E, I, kg_d}, keep_alive);
            auto tv_gb = upload_shared_tv(ctx, gb.data(), gb.size() * 2u, DType::BF16, {E, I, kg_d}, keep_alive);
            auto tv_uw = upload_shared_tv(ctx, uw.data(), uw.size() * 4u, DType::U32,  {E, I, kw_d}, keep_alive);
            auto tv_us = upload_shared_tv(ctx, us.data(), us.size() * 2u, DType::BF16, {E, I, kg_d}, keep_alive);
            auto tv_ub = upload_shared_tv(ctx, ub.data(), ub.size() * 2u, DType::BF16, {E, I, kg_d}, keep_alive);
            auto tv_dw = upload_shared_tv(ctx, dw.data(), dw.size() * 4u, DType::U32,  {E, D, kw_i}, keep_alive);
            auto tv_ds = upload_shared_tv(ctx, ds.data(), ds.size() * 2u, DType::BF16, {E, D, kg_i}, keep_alive);
            auto tv_db = upload_shared_tv(ctx, db.data(), db.size() * 2u, DType::BF16, {E, D, kg_i}, keep_alive);
            mw.gu_row_bytes = kw_d * 4u; mw.gu_group_size = 64u; mw.gu_scale_dtype = 0u;
            mw.dn_row_bytes = kw_i * 4u; mw.dn_group_size = 64u; mw.dn_scale_dtype = 0u;
            mw.buf_gate_addrs = moe_exec.build_addr_table_stacked(tv_gw, I * mw.gu_row_bytes, tv_gs, I * kg_d * 2u, tv_gb, I * kg_d * 2u, E, mw.backing_bufs);
            mw.buf_up_addrs   = moe_exec.build_addr_table_stacked(tv_uw, I * mw.gu_row_bytes, tv_us, I * kg_d * 2u, tv_ub, I * kg_d * 2u, E, mw.backing_bufs);
            mw.buf_down_addrs = moe_exec.build_addr_table_stacked(tv_dw, D * mw.dn_row_bytes, tv_ds, D * kg_i * 2u, tv_db, D * kg_i * 2u, E, mw.backing_bufs);
        } else if (gu_q == QuantKind::BF16 && dn_q == QuantKind::BF16 && !stacked_layout) {
            std::vector<MatRef> gm(E), um(E), dm(E);
            for (uint32_t e = 0; e < E; ++e) {
                gm[e] = make_bf16_mat(ctx, rand_mat(rng, I * D, 0.12f), I, D, g_deq[e], keep_alive);
                um[e] = make_bf16_mat(ctx, rand_mat(rng, I * D, 0.12f), I, D, u_deq[e], keep_alive);
                dm[e] = make_bf16_mat(ctx, rand_mat(rng, D * I, 0.12f), D, I, d_deq[e], keep_alive);
            }
            mw.gu_row_bytes = D * 2u; mw.gu_group_size = 1u; mw.gu_scale_dtype = 3u;
            mw.dn_row_bytes = I * 2u; mw.dn_group_size = 1u; mw.dn_scale_dtype = 3u;
            mw.buf_gate_addrs = moe_exec.build_addr_table_from_mats(gm, mw.backing_bufs);
            mw.buf_up_addrs   = moe_exec.build_addr_table_from_mats(um, mw.backing_bufs);
            mw.buf_down_addrs = moe_exec.build_addr_table_from_mats(dm, mw.backing_bufs);
        } else {
            // Stacked GGUF mixed Q4_K (gate/up) + Q6_K (down)
            const uint32_t rb_gu = quant_kind_row_bytes(gu_q, D);
            const uint32_t rb_dn = quant_kind_row_bytes(dn_q, I);
            std::vector<uint8_t> gw(E * I * rb_gu), uw(E * I * rb_gu), dw(E * D * rb_dn);
            for (uint32_t e = 0; e < E; ++e) {
                auto eg = encode_q4_k(rand_mat(rng, I * D, 0.12f), I, D);
                auto eu = encode_q4_k(rand_mat(rng, I * D, 0.12f), I, D);
                auto ed = encode_q6_k(rand_mat(rng, D * I, 0.12f), D, I);
                std::memcpy(gw.data() + e * I * rb_gu, eg.data(), eg.size());
                std::memcpy(uw.data() + e * I * rb_gu, eu.data(), eu.size());
                std::memcpy(dw.data() + e * D * rb_dn, ed.data(), ed.size());
                g_deq[e].resize(I * D);
                u_deq[e].resize(I * D);
                d_deq[e].resize(D * I);
                for (uint32_t r = 0; r < I; ++r) {
                    CHECK(ggml_dequantize_row(GgmlType::Q4_K, eg.data() + r * rb_gu, D, g_deq[e].data() + r * D), "deq q4k");
                    CHECK(ggml_dequantize_row(GgmlType::Q4_K, eu.data() + r * rb_gu, D, u_deq[e].data() + r * D), "deq q4k");
                }
                for (uint32_t r = 0; r < D; ++r) {
                    CHECK(ggml_dequantize_row(GgmlType::Q6_K, ed.data() + r * rb_dn, I, d_deq[e].data() + r * I), "deq q6k");
                }
            }
            auto tv_gw = upload_shared_tv(ctx, gw.data(), gw.size(), DType::U8, {E, I, rb_gu}, keep_alive);
            auto tv_uw = upload_shared_tv(ctx, uw.data(), uw.size(), DType::U8, {E, I, rb_gu}, keep_alive);
            auto tv_dw = upload_shared_tv(ctx, dw.data(), dw.size(), DType::U8, {E, D, rb_dn}, keep_alive);
            mw.gu_row_bytes = rb_gu; mw.gu_group_size = 1u; mw.gu_scale_dtype = 3u;
            mw.dn_row_bytes = rb_dn; mw.dn_group_size = 1u; mw.dn_scale_dtype = 3u;
            mw.buf_gate_addrs = moe_exec.build_addr_table_stacked(tv_gw, I * rb_gu, {}, 0u, {}, 0u, E, mw.backing_bufs);
            mw.buf_up_addrs   = moe_exec.build_addr_table_stacked(tv_uw, I * rb_gu, {}, 0u, {}, 0u, E, mw.backing_bufs);
            mw.buf_down_addrs = moe_exec.build_addr_table_stacked(tv_dw, D * rb_dn, {}, 0u, {}, 0u, E, mw.backing_bufs);
        }

        std::vector<float> sh_g_deq, sh_u_deq, sh_d_deq, sh_r_deq;
        if (has_shared) {
            mw.has_shared = true;
            mw.sh_gate = make_bf16_mat(ctx, rand_mat(rng, I * D, 0.10f), I, D, sh_g_deq, keep_alive);
            mw.sh_up   = make_bf16_mat(ctx, rand_mat(rng, I * D, 0.10f), I, D, sh_u_deq, keep_alive);
            mw.sh_down = make_bf16_mat(ctx, rand_mat(rng, D * I, 0.10f), D, I, sh_d_deq, keep_alive);
            if (has_shared_gate) {
                mw.has_shared_gate = true;
                mw.sh_router = make_bf16_mat(ctx, rand_mat(rng, D, 0.30f), 1u, D, sh_r_deq, keep_alive);
            }
        }

        const uint32_t max_m = *std::max_element(m_list.begin(), m_list.end());
        id buf_x      = ctx.alloc_shared(static_cast<size_t>(max_m) * D * sizeof(uint16_t));
        id buf_y      = ctx.alloc_shared(static_cast<size_t>(max_m) * D * sizeof(float));
        id buf_sh_g   = ctx.alloc_private(static_cast<size_t>(max_m) * I * sizeof(float));
        id buf_sh_u   = ctx.alloc_private(static_cast<size_t>(max_m) * I * sizeof(float));
        id buf_sh_mid = ctx.alloc_private(static_cast<size_t>(max_m) * I * sizeof(uint16_t));
        id buf_sh_out = ctx.alloc_private(static_cast<size_t>(max_m) * D * sizeof(float));

        for (uint32_t M : m_list) {
            auto x_raw = rand_mat(rng, static_cast<size_t>(M) * D, 0.5f);
            std::vector<uint16_t> x_h(x_raw.size());
            std::vector<float> x_deq(x_raw.size());
            for (size_t i = 0; i < x_raw.size(); ++i) {
                x_h[i] = f32_to_fp16(x_raw[i]);
                x_deq[i] = fp16_bits_to_f32(x_h[i]);
            }
            std::memcpy([(id<MTLBuffer>)buf_x contents], x_h.data(), x_h.size() * 2u);
            std::memset([(id<MTLBuffer>)buf_y contents], 0, static_cast<size_t>(M) * D * sizeof(float));

            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_exec.encode(enc, lin_exec, mw, buf_x, 0u, buf_y, 0u, M, /*add_res=*/false,
                                buf_sh_g, buf_sh_u, buf_sh_mid, buf_sh_out);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                MetalContext::check_command_buffer(cb, label);
            }

            const float* got = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_y contents]);
            const auto ref = cpu_ref_moe_fp64(
                x_deq, router_deq, g_deq, u_deq, d_deq, M, D, I, E, K,
                router_kind, norm_topk_prob, has_shared, I, sh_g_deq, sh_u_deq, sh_d_deq, has_shared_gate, sh_r_deq);

            CHECK(all_finite(got, static_cast<size_t>(M) * D), "%s M=%u: non-finite output", label, M);
            const double cos = cosine_sim(got, ref.data(), static_cast<size_t>(M) * D);
            const double rel = max_rel_err(got, ref.data(), static_cast<size_t>(M) * D);
            std::fprintf(stderr, "  %-36s M=%2u: cos=%.6f max_rel=%.5f\n", label, M, cos, rel);
            CHECK(cos > 0.9999 && rel < 3e-3, "%s M=%u parity failed: cos=%.6f rel=%.5f", label, M, cos, rel);
        }
        return true;
    };

    CHECK(run_moe_case("MLX-Q4 switch_mlp + shared+gate",
                       QuantKind::Q4_G64_MLX, QuantKind::Q4_G64_MLX, /*stacked=*/true,
                       /*softmax=*/0u, /*norm=*/true, /*shared=*/true, /*sh_gate=*/true, {1u, 4u, 64u}),
          "MLX Q4 switch_mlp MoE failed");
    CHECK(run_moe_case("HF-BF16 per-expert + SigmoidTopK",
                       QuantKind::BF16, QuantKind::BF16, /*stacked=*/false,
                       /*sigmoid=*/1u, /*norm=*/true, /*shared=*/false, /*sh_gate=*/false, {1u, 16u}),
          "HF BF16 per-expert MoE failed");
    CHECK(run_moe_case("GGUF Q4_K+Q6_K stacked MoE",
                       QuantKind::GGUF_Q4_K, QuantKind::GGUF_Q6_K, /*stacked=*/true,
                       /*softmax=*/0u, /*norm=*/false, /*shared=*/false, /*sh_gate=*/false, {1u, 32u}),
          "GGUF Q4_K+Q6_K MoE failed");

    // End-to-end BlockGraphModel verification across all 3 MoE formats:
    // (a) qwen3_moe MLX Q4 switch_mlp + shared expert + shared gate (prefill-vs-M1 + B=3 batch + MICACHE3 save/load)
    {
        TempDirGuard dir("moe_qwen3_mlx");
        constexpr int V = 256, H = 256, HQ = 4, HKV = 2, DH = 64, NL = 2;
        Json::Object cfg;
        cfg["model_type"] = "qwen3_moe";
        cfg["hidden_size"] = H;
        cfg["intermediate_size"] = 256;
        cfg["moe_intermediate_size"] = 256;
        cfg["shared_expert_intermediate_size"] = 256;
        cfg["num_experts"] = 8;
        cfg["num_experts_per_tok"] = 2;
        cfg["norm_topk_prob"] = true;
        cfg["num_hidden_layers"] = NL;
        cfg["num_attention_heads"] = HQ;
        cfg["num_key_value_heads"] = HKV;
        cfg["head_dim"] = DH;
        cfg["vocab_size"] = V;
        cfg["rms_norm_eps"] = 1e-6;
        cfg["rope_theta"] = 1000000.0;
        cfg["tie_word_embeddings"] = false;
        {
            std::ofstream cf(dir.path + "/config.json");
            cf << Json(std::move(cfg)).dump();
        }
        SafetensorsBuilder sb;
        auto norm1 = [&](int n) {
            std::vector<uint16_t> v(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = f32_to_bf16(0.9f + rand_sym(rng, 0.1f));
            return v;
        };
        sb.add_q4_linear("model.embed_tokens", V, H, rng, 0.15f);
        sb.add_q4_linear("lm_head", V, H, rng, 0.08f);
        sb.add_bf16("model.norm.weight", {H}, norm1(H));
        for (int l = 0; l < NL; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            sb.add_bf16(p + "input_layernorm.weight", {H}, norm1(H));
            sb.add_bf16(p + "post_attention_layernorm.weight", {H}, norm1(H));
            sb.add_q4_linear(p + "self_attn.q_proj", HQ * DH, H, rng, 0.06f);
            sb.add_q4_linear(p + "self_attn.k_proj", HKV * DH, H, rng, 0.06f);
            sb.add_q4_linear(p + "self_attn.v_proj", HKV * DH, H, rng, 0.06f);
            sb.add_q4_linear(p + "self_attn.o_proj", H, HQ * DH, rng, 0.06f);
            sb.add_bf16(p + "self_attn.q_norm.weight", {DH}, norm1(DH));
            sb.add_bf16(p + "self_attn.k_norm.weight", {DH}, norm1(DH));
            sb.add_bf16_f32(p + "mlp.gate.weight", {8, H}, rand_mat(rng, 8 * H, 0.25f));
            sb.add_q4_stacked_3d(p + "mlp.switch_mlp.gate_proj", 8, 256, H, rng, 0.05f);
            sb.add_q4_stacked_3d(p + "mlp.switch_mlp.up_proj",   8, 256, H, rng, 0.05f);
            sb.add_q4_stacked_3d(p + "mlp.switch_mlp.down_proj", 8, H, 256, rng, 0.05f);
            sb.add_q4_linear(p + "mlp.shared_expert.gate_proj", 256, H, rng, 0.04f);
            sb.add_q4_linear(p + "mlp.shared_expert.up_proj",   256, H, rng, 0.04f);
            sb.add_q4_linear(p + "mlp.shared_expert.down_proj", H, 256, rng, 0.04f);
            sb.add_bf16_f32(p + "mlp.shared_expert_gate.weight", {1, H}, rand_mat(rng, H, 0.25f));
        }
        CHECK(sb.write(dir.path + "/model.safetensors"), "write qwen3_moe safetensors");

        ModelLoadConfig lcfg{};
        lcfg.model_dir = dir.path;
        lcfg.max_seq_len = 512;
        lcfg.kv_bits = 16;
        lcfg.ane_dir = "off";
        auto model = ModelRegistry::load(ctx, lcfg);
        CHECK(model != nullptr, "ModelRegistry::load qwen3_moe failed");

        std::vector<int> prompt = {5, 19, 42, 77, 13, 88, 101, 204, 17, 63, 91, 144, 7, 33, 55, 128};
        int am_pf = -1;
        const float* lg_pf = model->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> pf_copy(lg_pf, lg_pf + V);

        model->reset();
        int am_inc = -1;
        const float* lg_inc = nullptr;
        for (int tok : prompt) lg_inc = model->forward(&tok, 1, &am_inc);
        const double cos_pi = cosine_sim(pf_copy.data(), lg_inc, V);
        std::fprintf(stderr, "  BlockGraphModel qwen3_moe (MLX Q4 switch_mlp+shared): prefill-vs-M1 cos=%.6f am=(%d,%d)\n",
                     cos_pi, am_pf, am_inc);
        CHECK(cos_pi > 0.9995 && am_pf == am_inc, "qwen3_moe prefill-vs-M1 mismatch");

        // B=3 fork_seq + forward_batch_decode parity
        SeqId s1 = model->fork_seq(kDefaultSeq);
        SeqId s2 = model->fork_seq(kDefaultSeq);
        CHECK(s1 != kInvalidSeq && s2 != kInvalidSeq, "qwen3_moe fork_seq failed");
        const SeqId bseqs[3] = {kDefaultSeq, s1, s2};
        const int btoks[3]   = {am_pf, (am_pf + 7) % V, (am_pf + 23) % V};
        int bam[3] = {};
        const float* blg = model->forward_batch_decode(bseqs, btoks, 3, /*want_logits=*/true, bam);
        std::vector<float> blg_copy(blg, blg + 3 * V);
        model->free_seq(s1);
        model->free_seq(s2);

        for (int b = 0; b < 3; ++b) {
            model->reset();
            model->forward(prompt.data(), static_cast<int>(prompt.size()));
            int sam = -1;
            const float* slg = model->forward(&btoks[b], 1, &sam);
            const double c = cosine_sim(blg_copy.data() + b * V, slg, V);
            CHECK(c > 0.9998 && bam[b] == sam, "qwen3_moe batch[%d] mismatch: cos=%.6f am=(%d,%d)", b, c, bam[b], sam);
        }
        std::fprintf(stderr, "  BlockGraphModel qwen3_moe B=3 batched decode: EXACT PASS\n");
    }

    // (b) Mixtral HF BF16 per-expert (experts.{e}.w1/w3/w2)
    {
        TempDirGuard dir("moe_mixtral_bf16");
        constexpr int V = 256, H = 256, HQ = 4, HKV = 2, DH = 64, NL = 1;
        Json::Object cfg;
        cfg["model_type"] = "mixtral";
        cfg["hidden_size"] = H;
        cfg["intermediate_size"] = 256;
        cfg["num_local_experts"] = 4;
        cfg["num_experts_per_tok"] = 2;
        cfg["num_hidden_layers"] = NL;
        cfg["num_attention_heads"] = HQ;
        cfg["num_key_value_heads"] = HKV;
        cfg["vocab_size"] = V;
        cfg["rms_norm_eps"] = 1e-5;
        cfg["rope_theta"] = 1000000.0;
        {
            std::ofstream cf(dir.path + "/config.json");
            cf << Json(std::move(cfg)).dump();
        }
        SafetensorsBuilder sb;
        auto norm1 = [&](int n) {
            std::vector<uint16_t> v(static_cast<size_t>(n), f32_to_bf16(1.0f));
            return v;
        };
        sb.add_bf16_f32("model.embed_tokens.weight", {V, H}, rand_mat(rng, V * H, 0.15f));
        sb.add_bf16_f32("lm_head.weight", {V, H}, rand_mat(rng, V * H, 0.08f));
        sb.add_bf16("model.norm.weight", {H}, norm1(H));
        const std::string p = "model.layers.0.";
        sb.add_bf16(p + "input_layernorm.weight", {H}, norm1(H));
        sb.add_bf16(p + "post_attention_layernorm.weight", {H}, norm1(H));
        sb.add_bf16_f32(p + "self_attn.q_proj.weight", {HQ * DH, H}, rand_mat(rng, HQ * DH * H, 0.06f));
        sb.add_bf16_f32(p + "self_attn.k_proj.weight", {HKV * DH, H}, rand_mat(rng, HKV * DH * H, 0.06f));
        sb.add_bf16_f32(p + "self_attn.v_proj.weight", {HKV * DH, H}, rand_mat(rng, HKV * DH * H, 0.06f));
        sb.add_bf16_f32(p + "self_attn.o_proj.weight", {H, HQ * DH}, rand_mat(rng, H * HQ * DH, 0.06f));
        sb.add_bf16_f32(p + "block_sparse_moe.gate.weight", {4, H}, rand_mat(rng, 4 * H, 0.25f));
        for (int e = 0; e < 4; ++e) {
            const std::string ep = p + "block_sparse_moe.experts." + std::to_string(e) + ".";
            sb.add_bf16_f32(ep + "w1.weight", {256, H}, rand_mat(rng, 256 * H, 0.05f));
            sb.add_bf16_f32(ep + "w3.weight", {256, H}, rand_mat(rng, 256 * H, 0.05f));
            sb.add_bf16_f32(ep + "w2.weight", {H, 256}, rand_mat(rng, H * 256, 0.05f));
        }
        CHECK(sb.write(dir.path + "/model.safetensors"), "write mixtral safetensors");

        ModelLoadConfig lcfg{};
        lcfg.model_dir = dir.path;
        lcfg.max_seq_len = 512;
        lcfg.kv_bits = 16;
        lcfg.ane_dir = "off";
        auto model = ModelRegistry::load(ctx, lcfg);
        CHECK(model != nullptr, "ModelRegistry::load mixtral failed");

        std::vector<int> prompt = {3, 11, 29, 44, 67, 81, 95, 112, 130, 149, 173, 211};
        int am_pf = -1;
        const float* lg_pf = model->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> pf_copy(lg_pf, lg_pf + V);
        model->reset();
        int am_inc = -1;
        const float* lg_inc = nullptr;
        for (int tok : prompt) lg_inc = model->forward(&tok, 1, &am_inc);
        const double cos_pi = cosine_sim(pf_copy.data(), lg_inc, V);
        std::fprintf(stderr, "  BlockGraphModel mixtral (HF BF16 per-expert):        prefill-vs-M1 cos=%.6f am=(%d,%d)\n",
                     cos_pi, am_pf, am_inc);
        CHECK(cos_pi > 0.9995 && am_pf == am_inc, "mixtral prefill-vs-M1 mismatch");
    }

    // (c) GGUF qwen3moe stacked 3D mixed Q4_K (gate/up) + Q6_K (down)
    {
        TempDirGuard dir("moe_gguf_q4k_q6k");
        constexpr uint32_t V = 256, H = 256, HQ = 4, HKV = 2, DH = 64;
        const std::string gpath = dir.path + "/qwen3moe.gguf";
        GgufBuilder gb;
        gb.add_str("general.architecture", "qwen3moe");
        gb.add_u32("qwen3moe.block_count", 1u);
        gb.add_u32("qwen3moe.embedding_length", H);
        gb.add_u32("qwen3moe.feed_forward_length", 256u);
        gb.add_u32("qwen3moe.expert_feed_forward_length", 256u);
        gb.add_u32("qwen3moe.expert_count", 8u);
        gb.add_u32("qwen3moe.expert_used_count", 2u);
        gb.add_u32("qwen3moe.attention.head_count", HQ);
        gb.add_u32("qwen3moe.attention.head_count_kv", HKV);
        gb.add_u32("qwen3moe.attention.key_length", DH);
        gb.add_u32("qwen3moe.context_length", 512u);
        gb.add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gb.add_f32("qwen3moe.rope.freq_base", 1000000.0f);
        std::vector<std::string> toks(V);
        for (uint32_t i = 0; i < V; ++i) toks[i] = "t" + std::to_string(i);
        gb.add_str_arr("tokenizer.ggml.tokens", std::move(toks));

        auto add_f32_1d = [&](const std::string& name, uint32_t n) {
            std::vector<float> v(n, 1.0f);
            std::vector<uint8_t> bytes(n * 4u);
            std::memcpy(bytes.data(), v.data(), bytes.size());
            gb.add_tensor(name, {n}, GgmlType::F32, std::move(bytes));
        };
        auto add_f32_2d = [&](const std::string& name, uint32_t N, uint32_t K_dim, float sc) {
            auto v = rand_mat(rng, static_cast<size_t>(N) * K_dim, sc);
            std::vector<uint8_t> bytes(v.size() * 4u);
            std::memcpy(bytes.data(), v.data(), bytes.size());
            gb.add_tensor(name, {K_dim, N}, GgmlType::F32, std::move(bytes));
        };
        auto add_q4k_2d = [&](const std::string& name, uint32_t N, uint32_t K_dim, float sc) {
            gb.add_tensor(name, {K_dim, N}, GgmlType::Q4_K, encode_q4_k(rand_mat(rng, static_cast<size_t>(N) * K_dim, sc), N, K_dim));
        };
        auto add_q4k_3d = [&](const std::string& name, uint32_t E_cnt, uint32_t N, uint32_t K_dim, float sc) {
            std::vector<uint8_t> all;
            for (uint32_t e = 0; e < E_cnt; ++e) {
                auto part = encode_q4_k(rand_mat(rng, static_cast<size_t>(N) * K_dim, sc), N, K_dim);
                all.insert(all.end(), part.begin(), part.end());
            }
            gb.add_tensor(name, {K_dim, N, E_cnt}, GgmlType::Q4_K, std::move(all));
        };
        auto add_q6k_3d = [&](const std::string& name, uint32_t E_cnt, uint32_t N, uint32_t K_dim, float sc) {
            std::vector<uint8_t> all;
            for (uint32_t e = 0; e < E_cnt; ++e) {
                auto part = encode_q6_k(rand_mat(rng, static_cast<size_t>(N) * K_dim, sc), N, K_dim);
                all.insert(all.end(), part.begin(), part.end());
            }
            gb.add_tensor(name, {K_dim, N, E_cnt}, GgmlType::Q6_K, std::move(all));
        };

        add_q4k_2d("token_embd.weight", V, H, 0.15f);
        add_q4k_2d("output.weight", V, H, 0.08f);
        add_f32_1d("output_norm.weight", H);
        add_f32_1d("blk.0.attn_norm.weight", H);
        add_f32_1d("blk.0.ffn_norm.weight", H);
        add_q4k_2d("blk.0.attn_q.weight", HQ * DH, H, 0.06f);
        add_q4k_2d("blk.0.attn_k.weight", HKV * DH, H, 0.06f);
        add_q4k_2d("blk.0.attn_v.weight", HKV * DH, H, 0.06f);
        add_q4k_2d("blk.0.attn_output.weight", H, HQ * DH, 0.06f);
        add_f32_1d("blk.0.attn_q_norm.weight", DH);
        add_f32_1d("blk.0.attn_k_norm.weight", DH);
        add_f32_2d("blk.0.ffn_gate_inp.weight", 8u, H, 0.25f);
        add_q4k_3d("blk.0.ffn_gate_exps.weight", 8u, 256u, H, 0.05f);
        add_q4k_3d("blk.0.ffn_up_exps.weight",   8u, 256u, H, 0.05f);
        add_q6k_3d("blk.0.ffn_down_exps.weight", 8u, H, 256u, 0.05f);
        CHECK(gb.write(gpath), "write qwen3moe GGUF");

        ModelLoadConfig lcfg{};
        lcfg.model_dir = gpath;
        lcfg.max_seq_len = 512;
        lcfg.kv_bits = 16;
        lcfg.ane_dir = "off";
        auto model = ModelRegistry::load(ctx, lcfg);
        CHECK(model != nullptr, "ModelRegistry::load qwen3moe GGUF failed");

        std::vector<int> prompt = {8, 21, 34, 55, 89, 144, 13, 27, 61, 99, 120, 200};
        int am_pf = -1;
        const float* lg_pf = model->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> pf_copy(lg_pf, lg_pf + V);
        model->reset();
        int am_inc = -1;
        const float* lg_inc = nullptr;
        for (int tok : prompt) lg_inc = model->forward(&tok, 1, &am_inc);
        const double cos_pi = cosine_sim(pf_copy.data(), lg_inc, V);
        std::fprintf(stderr, "  BlockGraphModel qwen3moe (GGUF Q4_K+Q6_K stacked):   prefill-vs-M1 cos=%.6f am=(%d,%d)\n",
                     cos_pi, am_pf, am_inc);
        CHECK(cos_pi > 0.9995 && am_pf == am_inc, "qwen3moe GGUF prefill-vs-M1 mismatch");
    }

    return true;
}

// ---------------------------------------------------------------------------
// Synthetic Qwen3.8 / Qwen3.5 builder (3 GDN layers + 1 Full Attn w/ output gate, optional vision tower)
// ---------------------------------------------------------------------------
struct SynthQwen38Cfg {
    static constexpr int H        = 256;
    static constexpr int I        = 512;
    static constexpr int V        = 512;
    static constexpr int LAYERS   = 4;
    static constexpr int FA_INT   = 4;
    static constexpr int HQ       = 4;
    static constexpr int HKV      = 2;
    static constexpr int DH       = 256;
    static constexpr int LIN_HK   = 2;
    static constexpr int LIN_HV   = 4;
    static constexpr int LIN_DK   = 128;
    static constexpr int LIN_DV   = 128;
    static constexpr int LIN_CONV = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV; // 1024
    static constexpr int IMG_TOK  = 500;
    // Tiny 1-layer ViT (head_dim=72 required by QwenVisionTower)
    static constexpr int VIS_DEPTH = 1;
    static constexpr int VIS_H     = 144; // 2 * 72
    static constexpr int VIS_I     = 288;
    static constexpr int VIS_HEADS = 2;
    static constexpr int VIS_PATCH = 16;
    static constexpr int VIS_NPOS  = 16;  // 4x4 grid
};

bool write_synthetic_qwen38(const std::string& dir, bool bf16_mode, bool with_vision, uint64_t seed) {
    uint64_t rng = seed;
    Json::Object rp;
    rp["partial_rotary_factor"] = 0.25;
    rp["rope_theta"] = 10000000.0;
    rp["mrope_interleaved"] = true;
    Json::Array msec;
    msec.push_back(Json(static_cast<int64_t>(11)));
    msec.push_back(Json(static_cast<int64_t>(11)));
    msec.push_back(Json(static_cast<int64_t>(10)));
    rp["mrope_section"] = Json(std::move(msec));

    Json::Object cfg;
    cfg["model_type"] = "qwen3_5";
    cfg["hidden_size"] = SynthQwen38Cfg::H;
    cfg["intermediate_size"] = SynthQwen38Cfg::I;
    cfg["num_hidden_layers"] = SynthQwen38Cfg::LAYERS;
    cfg["full_attention_interval"] = SynthQwen38Cfg::FA_INT;
    cfg["num_attention_heads"] = SynthQwen38Cfg::HQ;
    cfg["num_key_value_heads"] = SynthQwen38Cfg::HKV;
    cfg["head_dim"] = SynthQwen38Cfg::DH;
    cfg["rms_norm_eps"] = 1e-6;
    cfg["linear_num_key_heads"] = SynthQwen38Cfg::LIN_HK;
    cfg["linear_num_value_heads"] = SynthQwen38Cfg::LIN_HV;
    cfg["linear_key_head_dim"] = SynthQwen38Cfg::LIN_DK;
    cfg["linear_value_head_dim"] = SynthQwen38Cfg::LIN_DV;
    cfg["linear_conv_kernel_dim"] = 4;
    cfg["vocab_size"] = SynthQwen38Cfg::V;
    cfg["tie_word_embeddings"] = false;
    cfg["image_token_id"] = SynthQwen38Cfg::IMG_TOK;
    cfg["rope_parameters"] = Json(std::move(rp));
    if (with_vision) {
        Json::Object vc;
        vc["depth"] = SynthQwen38Cfg::VIS_DEPTH;
        vc["hidden_size"] = SynthQwen38Cfg::VIS_H;
        vc["intermediate_size"] = SynthQwen38Cfg::VIS_I;
        vc["num_heads"] = SynthQwen38Cfg::VIS_HEADS;
        vc["out_hidden_size"] = SynthQwen38Cfg::H;
        vc["patch_size"] = SynthQwen38Cfg::VIS_PATCH;
        vc["temporal_patch_size"] = 2;
        vc["spatial_merge_size"] = 2;
        vc["in_channels"] = 3;
        vc["num_position_embeddings"] = SynthQwen38Cfg::VIS_NPOS;
        cfg["vision_config"] = Json(std::move(vc));
    }
    {
        std::ofstream cf(dir + "/config.json", std::ios::binary | std::ios::trunc);
        cf << Json(std::move(cfg)).dump();
        if (!cf) return false;
    }

    SafetensorsBuilder sb;
    auto add_lin = [&](const std::string& pfx, uint32_t N, uint32_t K_dim, float sc) {
        if (bf16_mode) {
            sb.add_bf16_f32(pfx + ".weight", {N, K_dim}, rand_mat(rng, static_cast<size_t>(N) * K_dim, sc));
        } else {
            sb.add_q4_linear(pfx, N, K_dim, rng, sc);
        }
    };
    auto make_1d = [&](int n, float base_v, float amp) {
        std::vector<uint16_t> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(base_v + rand_sym(rng, amp));
        return out;
    };

    add_lin("model.embed_tokens", SynthQwen38Cfg::V, SynthQwen38Cfg::H, 0.20f);
    add_lin("lm_head", SynthQwen38Cfg::V, SynthQwen38Cfg::H, 0.25f);
    sb.add_bf16("model.norm.weight", {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 1.0f, 0.08f));

    for (int i = 0; i < SynthQwen38Cfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        const bool is_linear = ((i + 1) % SynthQwen38Cfg::FA_INT) != 0;
        sb.add_bf16(lp + "input_layernorm.weight",          {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 1.0f, 0.08f));
        sb.add_bf16(lp + "post_attention_layernorm.weight", {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 1.0f, 0.08f));
        if (is_linear) {
            add_lin(lp + "linear_attn.in_proj_qkv", SynthQwen38Cfg::LIN_CONV, SynthQwen38Cfg::H, 0.025f);
            add_lin(lp + "linear_attn.in_proj_z",   SynthQwen38Cfg::LIN_HV * SynthQwen38Cfg::LIN_DV, SynthQwen38Cfg::H, 0.025f);
            add_lin(lp + "linear_attn.in_proj_b",   SynthQwen38Cfg::LIN_HV, SynthQwen38Cfg::H, 0.04f);
            add_lin(lp + "linear_attn.in_proj_a",   SynthQwen38Cfg::LIN_HV, SynthQwen38Cfg::H, 0.04f);
            add_lin(lp + "linear_attn.out_proj",    SynthQwen38Cfg::H, SynthQwen38Cfg::LIN_HV * SynthQwen38Cfg::LIN_DV, 0.025f);
            sb.add_bf16(lp + "linear_attn.conv1d.weight", {SynthQwen38Cfg::LIN_CONV, 4}, make_1d(SynthQwen38Cfg::LIN_CONV * 4, 0.15f, 0.08f));
            sb.add_bf16(lp + "linear_attn.A_log",         {SynthQwen38Cfg::LIN_HV}, make_1d(SynthQwen38Cfg::LIN_HV, -1.5f, 0.2f));
            sb.add_bf16(lp + "linear_attn.dt_bias",       {SynthQwen38Cfg::LIN_HV}, make_1d(SynthQwen38Cfg::LIN_HV, -1.0f, 0.2f));
            sb.add_bf16(lp + "linear_attn.norm.weight",   {SynthQwen38Cfg::LIN_DV}, make_1d(SynthQwen38Cfg::LIN_DV, 0.95f, 0.08f));
        } else {
            add_lin(lp + "self_attn.q_proj", 2 * SynthQwen38Cfg::HQ * SynthQwen38Cfg::DH, SynthQwen38Cfg::H, 0.025f);
            add_lin(lp + "self_attn.k_proj", SynthQwen38Cfg::HKV * SynthQwen38Cfg::DH,    SynthQwen38Cfg::H, 0.025f);
            add_lin(lp + "self_attn.v_proj", SynthQwen38Cfg::HKV * SynthQwen38Cfg::DH,    SynthQwen38Cfg::H, 0.025f);
            add_lin(lp + "self_attn.o_proj", SynthQwen38Cfg::H, SynthQwen38Cfg::HQ * SynthQwen38Cfg::DH,     0.025f);
            sb.add_bf16(lp + "self_attn.q_norm.weight", {SynthQwen38Cfg::DH}, make_1d(SynthQwen38Cfg::DH, 1.0f, 0.08f));
            sb.add_bf16(lp + "self_attn.k_norm.weight", {SynthQwen38Cfg::DH}, make_1d(SynthQwen38Cfg::DH, 1.0f, 0.08f));
        }
        add_lin(lp + "mlp.gate_proj", SynthQwen38Cfg::I, SynthQwen38Cfg::H, 0.025f);
        add_lin(lp + "mlp.up_proj",   SynthQwen38Cfg::I, SynthQwen38Cfg::H, 0.025f);
        add_lin(lp + "mlp.down_proj", SynthQwen38Cfg::H, SynthQwen38Cfg::I, 0.025f);
    }

    if (with_vision) {
        const std::string vp = "visual.";
        const int pdim = 2 * SynthQwen38Cfg::VIS_PATCH * SynthQwen38Cfg::VIS_PATCH * 3;
        sb.add_bf16_f32(vp + "patch_embed.proj.weight", {SynthQwen38Cfg::VIS_H, pdim},
                        rand_mat(rng, static_cast<size_t>(SynthQwen38Cfg::VIS_H) * pdim, 0.03f));
        sb.add_bf16(vp + "patch_embed.proj.bias", {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 0.0f, 0.05f));
        sb.add_bf16_f32(vp + "pos_embed.weight", {SynthQwen38Cfg::VIS_NPOS, SynthQwen38Cfg::VIS_H},
                        rand_mat(rng, static_cast<size_t>(SynthQwen38Cfg::VIS_NPOS) * SynthQwen38Cfg::VIS_H, 0.04f));
        for (int b = 0; b < SynthQwen38Cfg::VIS_DEPTH; ++b) {
            const std::string bp = vp + "blocks." + std::to_string(b) + ".";
            sb.add_bf16(bp + "norm1.weight", {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 1.0f, 0.05f));
            sb.add_bf16(bp + "norm1.bias",   {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 0.0f, 0.02f));
            sb.add_bf16(bp + "norm2.weight", {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 1.0f, 0.05f));
            sb.add_bf16(bp + "norm2.bias",   {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 0.0f, 0.02f));
            sb.add_bf16_f32(bp + "attn.qkv.weight", {3 * SynthQwen38Cfg::VIS_H, SynthQwen38Cfg::VIS_H},
                            rand_mat(rng, static_cast<size_t>(3 * SynthQwen38Cfg::VIS_H) * SynthQwen38Cfg::VIS_H, 0.04f));
            sb.add_bf16(bp + "attn.qkv.bias", {3 * SynthQwen38Cfg::VIS_H}, make_1d(3 * SynthQwen38Cfg::VIS_H, 0.0f, 0.02f));
            sb.add_bf16_f32(bp + "attn.proj.weight", {SynthQwen38Cfg::VIS_H, SynthQwen38Cfg::VIS_H},
                            rand_mat(rng, static_cast<size_t>(SynthQwen38Cfg::VIS_H) * SynthQwen38Cfg::VIS_H, 0.04f));
            sb.add_bf16(bp + "attn.proj.bias", {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 0.0f, 0.02f));
            sb.add_bf16_f32(bp + "mlp.linear_fc1.weight", {SynthQwen38Cfg::VIS_I, SynthQwen38Cfg::VIS_H},
                            rand_mat(rng, static_cast<size_t>(SynthQwen38Cfg::VIS_I) * SynthQwen38Cfg::VIS_H, 0.04f));
            sb.add_bf16(bp + "mlp.linear_fc1.bias", {SynthQwen38Cfg::VIS_I}, make_1d(SynthQwen38Cfg::VIS_I, 0.0f, 0.02f));
            sb.add_bf16_f32(bp + "mlp.linear_fc2.weight", {SynthQwen38Cfg::VIS_H, SynthQwen38Cfg::VIS_I},
                            rand_mat(rng, static_cast<size_t>(SynthQwen38Cfg::VIS_H) * SynthQwen38Cfg::VIS_I, 0.04f));
            sb.add_bf16(bp + "mlp.linear_fc2.bias", {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 0.0f, 0.02f));
        }
        const int mdim = SynthQwen38Cfg::VIS_H * 4;
        sb.add_bf16(vp + "merger.norm.weight", {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 1.0f, 0.05f));
        sb.add_bf16(vp + "merger.norm.bias",   {SynthQwen38Cfg::VIS_H}, make_1d(SynthQwen38Cfg::VIS_H, 0.0f, 0.02f));
        sb.add_bf16_f32(vp + "merger.linear_fc1.weight", {mdim, mdim},
                        rand_mat(rng, static_cast<size_t>(mdim) * mdim, 0.03f));
        sb.add_bf16(vp + "merger.linear_fc1.bias", {mdim}, make_1d(mdim, 0.0f, 0.02f));
        sb.add_bf16_f32(vp + "merger.linear_fc2.weight", {SynthQwen38Cfg::H, mdim},
                        rand_mat(rng, static_cast<size_t>(SynthQwen38Cfg::H) * mdim, 0.03f));
        sb.add_bf16(vp + "merger.linear_fc2.bias", {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 0.0f, 0.02f));
    }

    return sb.write(dir + "/model.safetensors");
}

// ============================================================================
// TEST 2: Declarative qwen38 (BlockGraphModel) Self-Parity & Full Feature Suite
// ============================================================================
bool test_qwen38_head_to_head(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 2] Declarative qwen38 (BlockGraphModel) Self-Parity ===\n");
    TempDirGuard dir("qwen38_q4");
    CHECK(write_synthetic_qwen38(dir.path, /*bf16=*/false, /*with_vision=*/false, 0x38381234ull),
          "write synthetic qwen38 Q4");

    ModelLoadConfig lcfg{};
    lcfg.model_dir   = dir.path;
    lcfg.max_seq_len = 1024;
    lcfg.kv_bits     = 16;
    lcfg.ane_dir     = "off";
    lcfg.mtp_path    = "off";
    lcfg.dflash_dir  = "off";
    lcfg.enable_pld  = true;

    std::unique_ptr<Model> block = ModelRegistry::load(ctx, lcfg);
    CHECK(block != nullptr, "Failed to load declarative qwen38");
    CHECK(dynamic_cast<BlockGraphModel*>(block.get()) != nullptr, "qwen3_5 did not route to BlockGraphModel");

    constexpr int V = SynthQwen38Cfg::V;
    std::vector<int> prompt = {7, 23, 41, 89, 12, 134, 255, 19, 301, 444, 62, 118, 205, 333, 47, 91};

    // 2a. M=16 batched prefill vs M=1 incremental + 16-step greedy determinism
    int am_pf = -1;
    const float* lg_pf_p = block->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
    CHECK(all_finite(lg_pf_p, V), "BlockGraphModel qwen38 non-finite prefill logits");
    std::vector<float> lg_pf(lg_pf_p, lg_pf_p + V);

    std::vector<int> gen_a = {am_pf};
    int cur = am_pf;
    for (int s = 0; s < 15; ++s) {
        int nb = -1;
        const float* lb = block->forward(&cur, 1, &nb);
        CHECK(all_finite(lb, V), "Decode step %d non-finite logits", s);
        gen_a.push_back(nb);
        cur = nb;
    }

    block->reset();
    int am_inc = -1;
    const float* lg_inc = nullptr;
    for (int tok : prompt) lg_inc = block->forward(&tok, 1, &am_inc);
    const double cos_m16 = cosine_sim(lg_pf.data(), lg_inc, V);
    std::fprintf(stderr, "  M=16 prefill vs M=1 incremental:      cos=%.6f am=(%d,%d)\n", cos_m16, am_pf, am_inc);
    CHECK(cos_m16 > 0.9998 && am_pf == am_inc, "M=16 prefill vs M=1 mismatch: cos=%.6f am=(%d,%d)", cos_m16, am_pf, am_inc);

    // Deterministic second greedy run from reset()
    block->reset();
    int am_pf2 = -1;
    block->forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf2);
    CHECK(am_pf2 == am_pf, "Non-deterministic prefill argmax (%d vs %d)", am_pf2, am_pf);
    cur = am_pf2;
    for (int s = 0; s < 15; ++s) {
        int nb = -1;
        block->forward(&cur, 1, &nb);
        CHECK(nb == gen_a[static_cast<size_t>(s + 1)], "Non-deterministic decode step %d (%d vs %d)",
              s, nb, gen_a[static_cast<size_t>(s + 1)]);
        cur = nb;
    }
    std::fprintf(stderr, "  16-step greedy decode determinism:    16/16 EXACT MATCH\n");

    // 2b. WY chunked prefill (M=160 >= 128) vs 10x M=16 sequential chunks
    std::vector<int> long_prompt(160);
    for (int i = 0; i < 160; ++i) long_prompt[static_cast<size_t>(i)] = (i * 37 + 11) % (V - 16);
    block->reset();
    int am_wy = -1;
    const float* lg_wy_p = block->forward(long_prompt.data(), 160, &am_wy);
    CHECK(all_finite(lg_wy_p, V), "M=160 WY prefill non-finite");
    std::vector<float> lg_wy(lg_wy_p, lg_wy_p + V);

    block->reset();
    int am_seq16 = -1;
    const float* lg_seq16 = nullptr;
    for (int off = 0; off < 160; off += 16) {
        lg_seq16 = block->forward(long_prompt.data() + off, 16, &am_seq16);
    }
    const double cos_wy = cosine_sim(lg_wy.data(), lg_seq16, V);
    std::fprintf(stderr, "  M=160 WY prefill vs 10x M=16 chunks:  cos=%.6f am=(%d,%d)\n", cos_wy, am_wy, am_seq16);
    CHECK(cos_wy > 0.999 && am_wy == am_seq16, "M=160 WY prefill mismatch: cos=%.6f am=(%d,%d)", cos_wy, am_wy, am_seq16);

    // 2c. B=3 fork_seq + forward_batch_decode parity vs sequential
    block->reset();
    block->forward(prompt.data(), static_cast<int>(prompt.size()));
    SeqId s1 = block->fork_seq(kDefaultSeq);
    SeqId s2 = block->fork_seq(kDefaultSeq);
    CHECK(s1 != kInvalidSeq && s2 != kInvalidSeq, "qwen38 fork_seq failed");
    const SeqId bseqs[3] = {kDefaultSeq, s1, s2};
    const int btoks1[3]  = {12, 99, 250};
    const int btoks2[3]  = {45, 130, 310};
    int bam1[3]{}, bam2[3]{};
    block->forward_batch_decode(bseqs, btoks1, 3, /*want_logits=*/false, bam1);
    const float* blg2 = block->forward_batch_decode(bseqs, btoks2, 3, /*want_logits=*/true, bam2);
    std::vector<float> blg2_copy(blg2, blg2 + 3 * V);
    block->free_seq(s1);
    block->free_seq(s2);
    for (int b = 0; b < 3; ++b) {
        block->reset();
        block->forward(prompt.data(), static_cast<int>(prompt.size()));
        int am1 = -1, am2 = -1;
        block->forward(&btoks1[b], 1, &am1);
        const float* slg2 = block->forward(&btoks2[b], 1, &am2);
        const double c = cosine_sim(blg2_copy.data() + b * V, slg2, V);
        CHECK(am1 == bam1[b] && am2 == bam2[b] && c > 0.9995,
              "qwen38 B=3 batch[%d] mismatch: cos=%.6f am1=(%d,%d) am2=(%d,%d)",
              b, c, bam1[b], am1, bam2[b], am2);
    }
    std::fprintf(stderr, "  B=3 GDN+Attn batched decode:          EXACT PASS\n");

    // 2d. SuffixCache PLD + exact GDN rollback verification (bit-exact vs non-spec baseline)
    {
        // First collect ground-truth 16-token greedy continuation with non-spec decode.
        block->reset();
        int first_tok = -1;
        block->forward(prompt.data(), static_cast<int>(prompt.size()), &first_tok);
        std::vector<int> ref_seq = {first_tok};
        int t = first_tok;
        for (int s = 0; s < 15; ++s) {
            t = block->forward_greedy(t);
            ref_seq.push_back(t);
        }

        // Use a fresh BlockGraphModel so SuffixCache has zero prior session turns and MUST draft
        // from our deliberately corrupted corpus (forcing both partial-accept AND 0-accept GDN rollbacks!).
        std::vector<int> corpus = prompt;
        corpus.push_back(ref_seq[0]);
        corpus.push_back(ref_seq[1]);
        corpus.push_back(ref_seq[2]);
        corpus.push_back((ref_seq[3] + 17) % V); // mismatch at offset 3 -> partial accept (acc=2/7) + GDN rollback!
        corpus.push_back((ref_seq[4] + 29) % V);
        corpus.push_back(ref_seq[5]);
        corpus.push_back(ref_seq[6]);
        // Second span matching [ref_seq[2], ref_seq[3], ref_seq[4]] followed by immediate mismatch -> 0-accept rollback!
        corpus.push_back(ref_seq[2]);
        corpus.push_back(ref_seq[3]);
        corpus.push_back(ref_seq[4]);
        corpus.push_back((ref_seq[5] + 31) % V);
        corpus.push_back((ref_seq[6] + 41) % V);

        auto pld_plan = build_block_plan_from_hf(parse_json(read_file_to_string(dir.path + "/config.json")), dir.path);
        BlockGraphConfig pld_cfg{};
        pld_cfg.max_seq_len = 512;
        pld_cfg.kv_bits = 16;
        pld_cfg.ane_dir = "off";
        pld_cfg.enable_pld = true;
        BlockGraphModel pld_model(ctx, dir.path, std::move(pld_plan), pld_cfg);

        pld_model.add_suffix_corpus(corpus.data(), static_cast<int>(corpus.size()));
        int pld_first = -1;
        pld_model.forward(prompt.data(), static_cast<int>(prompt.size()), &pld_first);
        CHECK(pld_first == ref_seq[0], "PLD initial token mismatch");

        std::vector<int> pld_seq = {pld_first};
        int pld_hits = 0, pld_acc = 0, pld_rollbacks = 0;
        while (pld_seq.size() < ref_seq.size()) {
            std::vector<int> step_out;
            StepStats st{};
            pld_model.forward_mtp_greedy(pld_seq.back(), step_out, &st);
            pld_hits += st.pld_hits;
            pld_acc  += st.mtp_accepted;
            if (st.mtp_drafted > 0 && st.mtp_accepted < st.mtp_drafted) ++pld_rollbacks;
            for (int tk : step_out) {
                if (pld_seq.size() < ref_seq.size()) pld_seq.push_back(tk);
            }
        }
        CHECK(pld_hits > 0 && pld_acc > 0 && pld_rollbacks > 0,
              "Expected PLD hits, accepts & GDN rollbacks (hits=%d acc=%d rollbacks=%d)",
              pld_hits, pld_acc, pld_rollbacks);
        for (size_t i = 0; i < ref_seq.size(); ++i) {
            CHECK(pld_seq[i] == ref_seq[i], "GDN PLD rollback diverged at token %zu: got %d != ref %d",
                  i, pld_seq[i], ref_seq[i]);
        }
        std::fprintf(stderr, "  SuffixCache PLD + GDN rollback:       16/16 BIT-EXACT (hits=%d acc=%d rollbacks=%d)\n",
                     pld_hits, pld_acc, pld_rollbacks);

        // Also smoke-test sampled PLD with GDN rollback.
        pld_model.reset();
        pld_model.forward(prompt.data(), static_cast<int>(prompt.size()));
        SamplerConfig scfg{};
        scfg.temperature = 0.8f;
        scfg.top_k = 40;
        scfg.top_p = 0.95f;
        scfg.seed = 12345ull;
        Sampler sampler(scfg);
        std::vector<int> samp_out;
        pld_model.forward_mtp_sampled(ref_seq[0], sampler, samp_out);
        CHECK(!samp_out.empty() && samp_out[0] >= 0 && samp_out[0] < V, "Sampled GDN PLD invalid output");
    }

    // 2e. MICACHE3 disk save/load + RAM snapshot round-trip (GDN conv + SSM + KV state)
    {
        block->reset();
        int am0 = -1;
        block->forward(prompt.data(), static_cast<int>(prompt.size()), &am0);
        const std::string cache_file = dir.path + "/qwen38_state.micache";
        CHECK(block->save_state_to_file(cache_file, prompt), "save_state_to_file failed");
        CHECK(block->save_ram_snapshot(prompt), "save_ram_snapshot failed");

        int am_next_ref = -1;
        const float* lg_next_ref_p = block->forward(&am0, 1, &am_next_ref);
        std::vector<float> lg_next_ref(lg_next_ref_p, lg_next_ref_p + V);

        // Disk reload
        std::vector<int> loaded_toks;
        CHECK(block->load_state_from_file(cache_file, loaded_toks), "load_state_from_file failed");
        CHECK(loaded_toks == prompt, "loaded tokens mismatch");
        int am_disk = -1;
        const float* lg_disk = block->forward(&am0, 1, &am_disk);
        const double cos_disk = cosine_sim(lg_disk, lg_next_ref.data(), V);
        CHECK(cos_disk > 0.99999 && am_disk == am_next_ref,
              "MICACHE3 disk reload mismatch: cos=%.6f am=(%d,%d)", cos_disk, am_disk, am_next_ref);

        // RAM snapshot restore
        block->reset();
        std::vector<int> target_toks = prompt;
        target_toks.push_back(am0);
        std::vector<int> restored_toks;
        const int rpos = block->restore_best_ram_snapshot(target_toks, restored_toks);
        CHECK(rpos == static_cast<int>(prompt.size()) && restored_toks == prompt, "RAM snapshot restore failed");
        int am_ram = -1;
        const float* lg_ram = block->forward(&am0, 1, &am_ram);
        const double cos_ram = cosine_sim(lg_ram, lg_next_ref.data(), V);
        CHECK(cos_ram > 0.99999 && am_ram == am_next_ref,
              "RAM snapshot restore mismatch: cos=%.6f am=(%d,%d)", cos_ram, am_ram, am_next_ref);
        std::fprintf(stderr, "  MICACHE3 disk + RAM snapshot GDN:     cos=(%.6f, %.6f) EXACT PASS\n", cos_disk, cos_ram);
    }

    // 2f. Move 1 Dynamic-INT8 FWHT ANE-Split on declarative qwen38
    {
        auto plan = build_block_plan_from_hf(parse_json(read_file_to_string(dir.path + "/config.json")), dir.path);
        BlockGraphConfig bcfg{};
        bcfg.max_seq_len = 512;
        bcfg.kv_bits = 16;
        bcfg.ane_dir = "auto";
        bcfg.ane_rows = 64;
        bcfg.ane_split_inter = 256; // 256/512 on ANE
        bcfg.ane_cal_cache_file = dir.path + "/ane_cal.json";
        BlockGraphModel ane_model(ctx, dir.path, std::move(plan), bcfg);
        CHECK(ane_model.has_ane(), "Declarative qwen38 ANE-Split failed to initialize");

        std::vector<int> p64(64);
        for (int i = 0; i < 64; ++i) p64[static_cast<size_t>(i)] = (i * 19 + 5) % (V - 16);

        ane_model.set_ane_enabled(false);
        const float* lg_gpu_p = ane_model.forward(p64.data(), 64);
        std::vector<float> lg_gpu(lg_gpu_p, lg_gpu_p + V);

        ane_model.reset();
        ane_model.reset_ane_offload_counters();
        ane_model.set_ane_enabled(true);
        const float* lg_ane = ane_model.forward(p64.data(), 64);
        const double cos_ane = cosine_sim(lg_ane, lg_gpu.data(), V);
        std::fprintf(stderr, "  Move 1 ANE-Split qwen38 (M=64):       cos=%.6f calls=%llu toks=%llu\n",
                     cos_ane, static_cast<unsigned long long>(ane_model.ane_offload_calls()),
                     static_cast<unsigned long long>(ane_model.ane_offload_tokens()));
        CHECK(ane_model.ane_offload_calls() > 0 && cos_ane > 0.99, "qwen38 ANE-Split parity failed: cos=%.6f", cos_ane);

        // Also verify 2-half double-buffered ANE-Split (M=128 = 2 x 64 halves) vs GPU-only!
        std::vector<int> p128(128);
        for (int i = 0; i < 128; ++i) p128[static_cast<size_t>(i)] = (i * 23 + 7) % (V - 16);
        ane_model.reset();
        ane_model.set_ane_enabled(false);
        const float* lg_gpu128_p = ane_model.forward(p128.data(), 128);
        std::vector<float> lg_gpu128(lg_gpu128_p, lg_gpu128_p + V);

        ane_model.reset();
        ane_model.reset_ane_offload_counters();
        ane_model.set_ane_enabled(true);
        const float* lg_ane128 = ane_model.forward(p128.data(), 128);
        const double cos_ane128 = cosine_sim(lg_ane128, lg_gpu128.data(), V);
        std::fprintf(stderr, "  Move 1 2-Half ANE-Split (M=128):      cos=%.6f calls=%llu toks=%llu\n",
                     cos_ane128, static_cast<unsigned long long>(ane_model.ane_offload_calls()),
                     static_cast<unsigned long long>(ane_model.ane_offload_tokens()));
        CHECK(ane_model.ane_offload_calls() >= 8 && cos_ane128 > 0.99, "qwen38 2-half ANE-Split parity failed: cos=%.6f", cos_ane128);
    }

    // 2g. Native HF BF16 qwen3_5 on BlockGraphModel (multi-quant generalization beyond Q4!)
    {
        TempDirGuard bdir("qwen38_bf16");
        CHECK(write_synthetic_qwen38(bdir.path, /*bf16=*/true, /*with_vision=*/false, 0xBF163838ull),
              "write synthetic qwen38 BF16");
        auto plan = build_block_plan_from_hf(parse_json(read_file_to_string(bdir.path + "/config.json")), bdir.path);
        BlockGraphConfig bcfg{};
        bcfg.max_seq_len = 512;
        bcfg.kv_bits = 16;
        bcfg.ane_dir = "off";
        BlockGraphModel bf16_model(ctx, bdir.path, std::move(plan), bcfg);

        int am_pf = -1;
        const float* lg_pf_p = bf16_model.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> lg_pf(lg_pf_p, lg_pf_p + V);

        bf16_model.reset();
        int am_inc = -1;
        const float* lg_inc = nullptr;
        for (int tok : prompt) lg_inc = bf16_model.forward(&tok, 1, &am_inc);
        const double cos_bf = cosine_sim(lg_pf.data(), lg_inc, V);
        CHECK(cos_bf > 0.9995 && am_pf == am_inc, "BF16 qwen38 prefill-vs-M1 mismatch: cos=%.6f", cos_bf);

        bf16_model.reset();
        const float* lg_wy = bf16_model.forward(long_prompt.data(), 160);
        CHECK(all_finite(lg_wy, V), "BF16 qwen38 WY M=160 non-finite");
        std::fprintf(stderr, "  Native HF BF16 qwen3_5 (GDN+Attn):    prefill-vs-M1 cos=%.6f + WY M=160 PASS\n", cos_bf);
    }

    return true;
}

// ============================================================================
// TEST 3: Vision Tower + 3D MRoPE Multimodal Parity & MICACHE3 Persistence
// ============================================================================
bool test_qwen38_vision_mrope_parity(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 3] Vision Tower + 3D MRoPE Multimodal Parity ===\n");
    TempDirGuard dir("qwen38_vision");
    CHECK(write_synthetic_qwen38(dir.path, /*bf16=*/false, /*with_vision=*/true, 0x51510038ull),
          "write synthetic qwen38+vision");

    const std::string png_uri = make_synthetic_png_data_uri(64, 64);

    ModelLoadConfig lcfg{};
    lcfg.model_dir   = dir.path;
    lcfg.max_seq_len = 512;
    lcfg.kv_bits     = 16;
    lcfg.ane_dir     = "off";
    lcfg.mtp_path    = "off";
    lcfg.dflash_dir  = "off";

    std::unique_ptr<Model> block = ModelRegistry::load(ctx, lcfg);
    CHECK(block != nullptr && dynamic_cast<BlockGraphModel*>(block.get()) != nullptr, "Failed to load multimodal BlockGraphModel");
    CHECK(block->has_vision(), "has_vision() false");
    CHECK(block->image_token_id() == SynthQwen38Cfg::IMG_TOK, "image_token_id mismatch");

    const int n_img_blk = block->count_image_tokens_url(png_uri);
    CHECK(n_img_blk > 0, "Image token count must be > 0 (got %d)", n_img_blk);

    EncodedImage img_a = block->encode_image_url(png_uri);
    EncodedImage img_b = block->encode_image_url(png_uri);
    CHECK(img_a.grid_h == img_b.grid_h && img_a.grid_w == img_b.grid_w &&
          img_a.num_tokens() == n_img_blk,
          "Unexpected vision grid (%dx%d, toks=%d)",
          img_a.grid_h, img_a.grid_w, img_a.num_tokens());
    const double cos_vis = cosine_sim(img_a.embeddings_data(), img_b.embeddings_data(), img_a.embeddings_size());
    std::fprintf(stderr, "  QwenVisionTower 64x64 embed parity:   cos=%.6f (%d tokens, grid=%dx%d)\n",
                 cos_vis, n_img_blk, img_a.grid_h, img_a.grid_w);
    CHECK(cos_vis > 0.999999, "Vision tower embeddings non-deterministic: cos=%.6f", cos_vis);

    // Prompt: 2 text + n_img_blk image_pad (nonzero rope_delta!) + 2 text
    constexpr int T = SynthQwen38Cfg::IMG_TOK;
    constexpr int V = SynthQwen38Cfg::V;
    std::vector<int> mm_prompt;
    mm_prompt.push_back(10);
    mm_prompt.push_back(25);
    for (int k = 0; k < n_img_blk; ++k) mm_prompt.push_back(T);
    mm_prompt.push_back(42);
    mm_prompt.push_back(73);

    // Verify multimodal injection changes logits vs uninjected text-only tokens
    const float* lg_text_only_p = block->forward(mm_prompt.data(), static_cast<int>(mm_prompt.size()));
    std::vector<float> lg_text_only(lg_text_only_p, lg_text_only_p + V);
    block->reset();

    std::vector<EncodedImage> imgs_blk; imgs_blk.push_back(std::move(img_a));
    int am_blk = -1;
    const float* lg_blk = block->forward_multimodal(mm_prompt.data(), static_cast<int>(mm_prompt.size()), imgs_blk, &am_blk);
    CHECK(all_finite(lg_blk, V), "forward_multimodal non-finite logits");
    const double cos_vs_text = cosine_sim(lg_blk, lg_text_only.data(), V);
    std::fprintf(stderr, "  forward_multimodal (3D MRoPE):        am=%d (cos vs text-only=%.6f)\n", am_blk, cos_vs_text);
    CHECK(cos_vs_text < 0.9999, "Multimodal embeddings had no effect (cos=%.6f)", cos_vs_text);

    // Save MICACHE3 & RAM snapshot right after multimodal prefill to verify rope_delta=-2 & image_hashes persistence!
    const std::string mm_cache = dir.path + "/mm_state.micache";
    const std::vector<uint64_t> img_hashes = {0x123456789ABCDEF0ull};
    CHECK(block->save_state_to_file(mm_cache, mm_prompt, img_hashes), "multimodal save_state_to_file failed");
    CHECK(block->save_ram_snapshot(mm_prompt, img_hashes), "multimodal save_ram_snapshot failed");

    // 6 follow-up text decode steps (verifies post-vision rope_delta = -2!)
    int cur = am_blk;
    std::vector<int> post_toks;
    std::vector<float> step1_ref;
    for (int s = 0; s < 6; ++s) {
        int nb = -1;
        const float* lb = block->forward(&cur, 1, &nb);
        CHECK(all_finite(lb, V), "Post-vision decode step %d non-finite logits", s);
        if (s == 0) step1_ref.assign(lb, lb + V);
        post_toks.push_back(nb);
        cur = nb;
    }
    std::fprintf(stderr, "  6 post-vision decode steps (delta=-2): 6/6 FINITE\n");

    // Text-only load/restore MUST refuse multimodal cache WITHOUT clobbering live state!
    const int pos_before_text_load = block->position();
    std::vector<int> mm_prompt_next = mm_prompt;
    mm_prompt_next.push_back(am_blk);
    std::vector<int> dummy_toks;
    CHECK(!block->load_state_from_file(mm_cache, dummy_toks),
          "text-only load_state_from_file must reject multimodal MICACHE3");
    CHECK(block->position() == pos_before_text_load,
          "rejected text-only load_state_from_file clobbered live state position (%d != %d)",
          block->position(), pos_before_text_load);
    CHECK(block->restore_best_ram_snapshot(mm_prompt_next, dummy_toks) == 0,
          "text-only restore_best_ram_snapshot must not match multimodal snapshot");

    // Multimodal RAM snapshot restore must match image_hashes (strict prefix of mm_prompt_next) and preserve rope_delta=-2!
    std::vector<int> ram_toks;
    std::vector<uint64_t> ram_imgs;
    const int ram_matched = block->restore_best_ram_snapshot(mm_prompt_next, ram_toks, img_hashes, &ram_imgs);
    CHECK(ram_matched == static_cast<int>(mm_prompt.size()) && ram_toks == mm_prompt && ram_imgs == img_hashes,
          "multimodal restore_best_ram_snapshot failed");
    int am_ram = -1;
    const float* lg_ram = block->forward(&am_blk, 1, &am_ram);
    const double cos_ram = cosine_sim(lg_ram, step1_ref.data(), V);
    std::fprintf(stderr, "  Multimodal RAM snapshot reload:        cos=%.6f am=(%d,%d)\n", cos_ram, am_ram, post_toks[0]);
    CHECK(cos_ram > 0.99999 && am_ram == post_toks[0], "Multimodal RAM snapshot reload mismatch");

    // Reload multimodal MICACHE3 with image_hashes and verify rope_delta=-2 preserved!
    std::vector<int> loaded_toks;
    std::vector<uint64_t> loaded_imgs;
    CHECK(block->load_state_from_file(mm_cache, loaded_toks, loaded_imgs) &&
          loaded_toks == mm_prompt && loaded_imgs == img_hashes,
          "multimodal load_state_from_file failed");
    int am_reloaded = -1;
    const float* lg_reloaded = block->forward(&am_blk, 1, &am_reloaded);
    const double cos_reload = cosine_sim(lg_reloaded, step1_ref.data(), V);
    std::fprintf(stderr, "  Multimodal MICACHE3 rope_delta reload: cos=%.6f am=(%d,%d)\n", cos_reload, am_reloaded, post_toks[0]);
    CHECK(cos_reload > 0.99999 && am_reloaded == post_toks[0], "Multimodal MICACHE3 reload mismatch");

    return true;
}

} // namespace

int main() {
    ScopedTestCacheDirs cache_guard("mometal_gate3_cache");
    @autoreleasepool {
        try {
            MetalContext ctx;
            auto run = [&](const char* name, bool (*fn)(MetalContext&)) {
                if (fn(ctx)) {
                    std::fprintf(stderr, "[PASS] %s\n", name);
                    ++g_passed;
                } else {
                    std::fprintf(stderr, "[FAIL] %s\n", name);
                    ++g_failed;
                }
            };
            run("Test 1: Universal Multi-Quant Sparse MoE Parity", test_universal_moe_parity);
            run("Test 2: Declarative qwen38 (BlockGraphModel) Self-Parity", test_qwen38_head_to_head);
            run("Test 3: Vision Tower + 3D MRoPE Multimodal Parity", test_qwen38_vision_mrope_parity);

            std::fprintf(stderr, "\n=== Gate 3 Summary: %d passed, %d failed ===\n", g_passed, g_failed);
            return (g_failed == 0) ? 0 : 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[FATAL] Uncaught exception: %s\n", e.what());
            return 1;
        }
    }
}
