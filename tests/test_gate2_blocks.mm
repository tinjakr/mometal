// Gate 2 Universal BlockGraphModel GPU Verification Suite:
//  1. Universal Quest Query-Aware Block-Sparse Decode (Dh=64 & Dh=128, KV16/KV8/KV4,
//     COW fork_seq + rewind_seq + MICACHE3 save/load round-trip)
//  2. Universal Multi-Quant FastLmHead (MLX Q4 Tile288, Raw MLX Q4, Native HF BF16,
//     Native GGUF Q4_K+Q6_K — slc_q2 & slc_q4 100% greedy argmax parity on M=1 and B=3 batch)
//  3. Universal SuffixCache + Adaptive Chain & 2-Branch Wide-DAG Speculative Decoding:
//     - Pure-attention Llama (GGUF Q4_K + BF16): linear chain, 2-branch Wide-DAG tree,
//       bit-identical greedy sequence vs --no-pld, sampled verification, max_spec_tokens, forked seq
//     - Hybrid SHORT_CONV + FULL_ATTENTION LFM3 (MLX Q4): partial accept, full accept, and
//       0-accept rollback exactness vs --no-pld baseline
//  4. Move 1 Universal Zero-Wire Dynamic-INT8 FWHT ANE-Split + <0.5s Auto-Calibration:
//     - Multi-quant parity vs GPU-only (MLX Q4 Tile576/288, Raw MLX Q4, Native BF16, GGUF Q4_K)
//     - set_ane_enabled(false) runtime toggle
//     - Cold & warm-cache AneSplitEngine::calibrate_optimal_ane_inter roofline solver

#include "ane_split.hpp"
#include "arch_specs.hpp"
#include "block_graph_model.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "tile_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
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
        path = "/tmp/mometal_gate2_" + std::string(tag) + "_" + std::to_string(static_cast<long long>(::getpid()));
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

uint16_t f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23u) & 0xFFu) - 127 + 15;
    const uint32_t mant = (u >> 13u) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
}

// Encodes [N, K] FP32 into GGML Q4_K superblocks (K multiple of 256).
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

// Encodes [N, K] FP32 into GGML Q6_K superblocks (K multiple of 256, 210 bytes/block).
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
    void add_tensor(const std::string& name, std::vector<uint64_t> ne, GgmlType t, std::vector<uint8_t> data) {
        tens_.push_back(Ten{name, std::move(ne), t, std::move(data)});
    }
    void add_f32_1d(const std::string& name, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        add_tensor(name, {v.size()}, GgmlType::F32, std::move(b));
    }
    void write(const std::string& path) const {
        std::vector<uint8_t> out;
        auto push = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto push_u32 = [&](uint32_t v) { push(&v, 4); };
        auto push_u64 = [&](uint64_t v) { push(&v, 8); };
        auto push_str = [&](const std::string& s) { push_u64(s.size()); push(s.data(), s.size()); };

        push_u32(0x46554747u);
        push_u32(3u);
        push_u64(tens_.size());
        push_u64(kvs_.size());
        for (const auto& kv : kvs_) {
            push_str(kv.key);
            push_u32(static_cast<uint32_t>(kv.type));
            if (kv.type == GgufValType::STRING) push_str(kv.str);
            else if (kv.type == GgufValType::UINT32) push_u32(kv.u32);
            else if (kv.type == GgufValType::FLOAT32) push(&kv.f32, 4);
            else if (kv.type == GgufValType::ARRAY) {
                push_u32(static_cast<uint32_t>(kv.elem_type));
                push_u64(kv.arr_str.size());
                for (const auto& s : kv.arr_str) push_str(s);
            }
        }
        uint64_t rel = 0u;
        std::vector<uint64_t> rels;
        for (const auto& t : tens_) {
            rels.push_back(rel);
            rel = (rel + t.data.size() + 31ull) & ~31ull;
        }
        for (size_t i = 0; i < tens_.size(); ++i) {
            push_str(tens_[i].name);
            push_u32(static_cast<uint32_t>(tens_[i].ne.size()));
            for (uint64_t d : tens_[i].ne) push_u64(d);
            push_u32(static_cast<uint32_t>(tens_[i].type));
            push_u64(rels[i]);
        }
        while ((out.size() & 31u) != 0u) out.push_back(0u);
        const size_t base = out.size();
        for (size_t i = 0; i < tens_.size(); ++i) {
            while (out.size() < base + rels[i]) out.push_back(0u);
            push(tens_[i].data.data(), tens_[i].data.size());
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
private:
    struct Kv {
        std::string key;
        GgufValType type = GgufValType::UINT32;
        GgufValType elem_type = GgufValType::STRING;
        uint32_t u32 = 0u;
        float f32 = 0.0f;
        std::string str;
        std::vector<std::string> arr_str;
    };
    struct Ten {
        std::string name;
        std::vector<uint64_t> ne;
        GgmlType type = GgmlType::F32;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs_;
    std::vector<Ten> tens_;
};

class SafetensorsBuilder {
public:
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& vals) {
        std::vector<uint16_t> b(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) b[i] = f32_to_bf16_bits(vals[i]);
        append(name, "BF16", shape, b.data(), b.size() * 2u);
    }
    void add_mlx_q4(const std::string& prefix, uint32_t N, uint32_t K, const std::vector<float>& vals) {
        const uint32_t KW = K >> 3u;
        const uint32_t G  = K >> 6u;
        std::vector<uint32_t> qw(static_cast<size_t>(N) * KW);
        std::vector<uint16_t> qs(static_cast<size_t>(N) * G);
        std::vector<uint16_t> qb(static_cast<size_t>(N) * G);
        for (uint32_t r = 0; r < N; ++r) {
            quantize_row_f32_to_q4_g64(vals.data() + static_cast<size_t>(r) * K, K,
                                       qw.data() + static_cast<size_t>(r) * KW,
                                       qs.data() + static_cast<size_t>(r) * G,
                                       qb.data() + static_cast<size_t>(r) * G);
        }
        append(prefix + ".weight", "U32",  {static_cast<int64_t>(N), static_cast<int64_t>(KW)}, qw.data(), qw.size() * 4u);
        append(prefix + ".scales", "BF16", {static_cast<int64_t>(N), static_cast<int64_t>(G)},  qs.data(), qs.size() * 2u);
        append(prefix + ".biases", "BF16", {static_cast<int64_t>(N), static_cast<int64_t>(G)},  qb.data(), qb.size() * 2u);
    }
    void write(const std::string& path) const {
        Json::Object hdr;
        for (const auto& e : entries_) {
            Json::Object o;
            o["dtype"] = e.dtype;
            Json::Array sh;
            for (int64_t d : e.shape) sh.push_back(Json(d));
            o["shape"] = Json(std::move(sh));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(e.b0)));
            offs.push_back(Json(static_cast<int64_t>(e.b1)));
            o["data_offsets"] = Json(std::move(offs));
            hdr[e.name] = Json(std::move(o));
        }
        std::string hj = Json(std::move(hdr)).dump();
        while (((8u + hj.size()) & 63u) != 0u) hj.push_back(' ');
        const uint64_t hlen = hj.size();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hj.data(), static_cast<std::streamsize>(hj.size()));
        ofs.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
    }
private:
    struct Entry { std::string name, dtype; std::vector<int64_t> shape; size_t b0, b1; };
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;
    void append(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                const void* p, size_t n) {
        while ((blob_.size() & 15u) != 0u) blob_.push_back(0u);
        const size_t b0 = blob_.size();
        const auto* u = static_cast<const uint8_t*>(p);
        blob_.insert(blob_.end(), u, u + n);
        entries_.push_back(Entry{name, dtype, shape, b0, blob_.size()});
    }
};

void write_text_file(const std::string& path, const std::string& text) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void write_synthetic_llama_st(const std::string& dir, bool mlx_q4,
                              int V, int D, int I, int Hq, int Hkv, int Dh, int L, uint64_t seed) {
    fs::create_directories(dir);
    Json::Object cfg;
    cfg["model_type"] = "llama";
    cfg["vocab_size"] = V;
    cfg["hidden_size"] = D;
    cfg["intermediate_size"] = I;
    cfg["num_hidden_layers"] = L;
    cfg["num_attention_heads"] = Hq;
    cfg["num_key_value_heads"] = Hkv;
    cfg["head_dim"] = Dh;
    cfg["rms_norm_eps"] = 1e-5;
    cfg["rope_theta"] = 10000.0;
    cfg["tie_word_embeddings"] = false;
    write_text_file(dir + "/config.json", Json(std::move(cfg)).dump());

    uint64_t rng = seed;
    SafetensorsBuilder sb;
    auto add_mat = [&](const std::string& pfx, uint32_t N, uint32_t K, float sc) {
        auto m = rand_mat(rng, static_cast<size_t>(N) * K, sc);
        if (mlx_q4) sb.add_mlx_q4(pfx, N, K, m);
        else        sb.add_bf16(pfx + ".weight", {static_cast<int64_t>(N), static_cast<int64_t>(K)}, m);
    };
    const float sc_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float sc_i = 1.0f / std::sqrt(static_cast<float>(I));
    add_mat("model.embed_tokens", static_cast<uint32_t>(V), static_cast<uint32_t>(D), 0.35f);
    add_mat("lm_head", static_cast<uint32_t>(V), static_cast<uint32_t>(D), sc_d * 2.0f);
    std::vector<float> ones(static_cast<size_t>(D), 1.0f);
    sb.add_bf16("model.norm.weight", {D}, ones);
    for (int l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sb.add_bf16(p + "input_layernorm.weight", {D}, ones);
        sb.add_bf16(p + "post_attention_layernorm.weight", {D}, ones);
        add_mat(p + "self_attn.q_proj", static_cast<uint32_t>(Hq * Dh), static_cast<uint32_t>(D), sc_d);
        add_mat(p + "self_attn.k_proj", static_cast<uint32_t>(Hkv * Dh), static_cast<uint32_t>(D), sc_d);
        add_mat(p + "self_attn.v_proj", static_cast<uint32_t>(Hkv * Dh), static_cast<uint32_t>(D), sc_d);
        add_mat(p + "self_attn.o_proj", static_cast<uint32_t>(D), static_cast<uint32_t>(Hq * Dh), sc_d);
        add_mat(p + "mlp.gate_proj", static_cast<uint32_t>(I), static_cast<uint32_t>(D), sc_d);
        add_mat(p + "mlp.up_proj",   static_cast<uint32_t>(I), static_cast<uint32_t>(D), sc_d);
        add_mat(p + "mlp.down_proj", static_cast<uint32_t>(D), static_cast<uint32_t>(I), sc_i);
    }
    sb.write(dir + "/model.safetensors");
}

void write_synthetic_llama_gguf(const std::string& path,
                                int V, int D, int I, int Hq, int Hkv, int Dh, int L,
                                bool q6k_head, uint64_t seed) {
    uint64_t rng = seed;
    GgufBuilder gb;
    gb.add_str("general.architecture", "llama");
    gb.add_u32("llama.block_count", static_cast<uint32_t>(L));
    gb.add_u32("llama.embedding_length", static_cast<uint32_t>(D));
    gb.add_u32("llama.feed_forward_length", static_cast<uint32_t>(I));
    gb.add_u32("llama.attention.head_count", static_cast<uint32_t>(Hq));
    gb.add_u32("llama.attention.head_count_kv", static_cast<uint32_t>(Hkv));
    gb.add_u32("llama.attention.key_length", static_cast<uint32_t>(Dh));
    gb.add_u32("llama.attention.value_length", static_cast<uint32_t>(Dh));
    gb.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gb.add_f32("llama.rope.freq_base", 10000.0f);
    gb.add_u32("llama.context_length", 2048u);
    std::vector<std::string> toks;
    for (int v = 0; v < V; ++v) toks.push_back("t" + std::to_string(v));
    gb.add_str_arr("tokenizer.ggml.tokens", std::move(toks));

    auto add_q4k = [&](const std::string& name, uint32_t N, uint32_t K, float sc) {
        auto m = rand_mat(rng, static_cast<size_t>(N) * K, sc);
        gb.add_tensor(name, {K, N}, GgmlType::Q4_K, encode_q4_k(m, N, K));
    };
    auto add_q6k = [&](const std::string& name, uint32_t N, uint32_t K, float sc) {
        auto m = rand_mat(rng, static_cast<size_t>(N) * K, sc);
        gb.add_tensor(name, {K, N}, GgmlType::Q6_K, encode_q6_k(m, N, K));
    };

    const float sc_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float sc_i = 1.0f / std::sqrt(static_cast<float>(I));
    add_q4k("token_embd.weight", static_cast<uint32_t>(V), static_cast<uint32_t>(D), 0.35f);
    if (q6k_head) add_q6k("output.weight", static_cast<uint32_t>(V), static_cast<uint32_t>(D), sc_d * 2.0f);
    else          add_q4k("output.weight", static_cast<uint32_t>(V), static_cast<uint32_t>(D), sc_d * 2.0f);

    std::vector<float> ones(static_cast<size_t>(D), 1.0f);
    gb.add_f32_1d("output_norm.weight", ones);
    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gb.add_f32_1d(p + "attn_norm.weight", ones);
        gb.add_f32_1d(p + "ffn_norm.weight", ones);
        add_q4k(p + "attn_q.weight", static_cast<uint32_t>(Hq * Dh), static_cast<uint32_t>(D), sc_d);
        add_q4k(p + "attn_k.weight", static_cast<uint32_t>(Hkv * Dh), static_cast<uint32_t>(D), sc_d);
        add_q4k(p + "attn_v.weight", static_cast<uint32_t>(Hkv * Dh), static_cast<uint32_t>(D), sc_d);
        add_q4k(p + "attn_output.weight", static_cast<uint32_t>(D), static_cast<uint32_t>(Hq * Dh), sc_d);
        add_q4k(p + "ffn_gate.weight", static_cast<uint32_t>(I), static_cast<uint32_t>(D), sc_d);
        add_q4k(p + "ffn_up.weight",   static_cast<uint32_t>(I), static_cast<uint32_t>(D), sc_d);
        add_q4k(p + "ffn_down.weight", static_cast<uint32_t>(D), static_cast<uint32_t>(I), sc_i);
    }
    gb.write(path);
}

void write_synthetic_lfm3_mlx4(const std::string& dir, int V, int D, int I, int Hq, int Hkv, int Dh, uint64_t seed) {
    fs::create_directories(dir);
    Json::Object cfg;
    cfg["model_type"] = "lfm3";
    cfg["vocab_size"] = V;
    cfg["hidden_size"] = D;
    cfg["intermediate_size"] = I;
    cfg["num_hidden_layers"] = 3;
    cfg["num_attention_heads"] = Hq;
    cfg["num_key_value_heads"] = Hkv;
    cfg["head_dim"] = Dh;
    cfg["norm_eps"] = 1e-5;
    cfg["use_sandwich_norm"] = true;
    cfg["conv_L_cache"] = 4;
    cfg["conv_bias"] = false;
    cfg["tie_word_embeddings"] = false;
    Json::Array ltypes;
    ltypes.push_back(Json("conv"));
    ltypes.push_back(Json("full_attention"));
    ltypes.push_back(Json("conv"));
    cfg["layer_types"] = Json(std::move(ltypes));
    write_text_file(dir + "/config.json", Json(std::move(cfg)).dump());

    uint64_t rng = seed;
    SafetensorsBuilder sb;
    const float sc_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float sc_i = 1.0f / std::sqrt(static_cast<float>(I));
    sb.add_mlx_q4("model.embed_tokens", static_cast<uint32_t>(V), static_cast<uint32_t>(D),
                  rand_mat(rng, static_cast<size_t>(V) * D, 0.35f));
    sb.add_mlx_q4("lm_head", static_cast<uint32_t>(V), static_cast<uint32_t>(D),
                  rand_mat(rng, static_cast<size_t>(V) * D, sc_d * 2.0f));
    std::vector<float> ones(static_cast<size_t>(D), 1.0f);
    std::vector<float> ones_dh(static_cast<size_t>(Dh), 1.0f);
    sb.add_bf16("model.embedding_norm.weight", {D}, ones);

    for (int l = 0; l < 3; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sb.add_bf16(p + "operator_norm.weight", {D}, ones);
        sb.add_bf16(p + "post_operator_norm.weight", {D}, ones);
        sb.add_bf16(p + "ffn_norm.weight", {D}, ones);
        sb.add_bf16(p + "post_ffn_norm.weight", {D}, ones);
        if (l == 1) {
            sb.add_mlx_q4(p + "self_attn.q_proj", static_cast<uint32_t>(Hq * Dh), static_cast<uint32_t>(D),
                          rand_mat(rng, static_cast<size_t>(Hq * Dh) * D, sc_d));
            sb.add_mlx_q4(p + "self_attn.k_proj", static_cast<uint32_t>(Hkv * Dh), static_cast<uint32_t>(D),
                          rand_mat(rng, static_cast<size_t>(Hkv * Dh) * D, sc_d));
            sb.add_mlx_q4(p + "self_attn.v_proj", static_cast<uint32_t>(Hkv * Dh), static_cast<uint32_t>(D),
                          rand_mat(rng, static_cast<size_t>(Hkv * Dh) * D, sc_d));
            sb.add_mlx_q4(p + "self_attn.o_proj", static_cast<uint32_t>(D), static_cast<uint32_t>(Hq * Dh),
                          rand_mat(rng, static_cast<size_t>(D) * (Hq * Dh), sc_d));
            sb.add_mlx_q4(p + "self_attn.gate_proj", static_cast<uint32_t>(Hq), static_cast<uint32_t>(D),
                          rand_mat(rng, static_cast<size_t>(Hq) * D, sc_d));
            sb.add_bf16(p + "self_attn.q_norm.weight", {Dh}, ones_dh);
            sb.add_bf16(p + "self_attn.k_norm.weight", {Dh}, ones_dh);
        } else {
            sb.add_mlx_q4(p + "conv.in_proj", static_cast<uint32_t>(3 * D), static_cast<uint32_t>(D),
                          rand_mat(rng, static_cast<size_t>(3 * D) * D, sc_d));
            sb.add_mlx_q4(p + "conv.out_proj", static_cast<uint32_t>(D), static_cast<uint32_t>(D),
                          rand_mat(rng, static_cast<size_t>(D) * D, sc_d));
            sb.add_bf16(p + "conv.conv.weight", {D, 1, 4}, rand_mat(rng, static_cast<size_t>(D) * 4u, 0.4f));
        }
        sb.add_mlx_q4(p + "feed_forward.w1", static_cast<uint32_t>(I), static_cast<uint32_t>(D),
                      rand_mat(rng, static_cast<size_t>(I) * D, sc_d));
        sb.add_mlx_q4(p + "feed_forward.w3", static_cast<uint32_t>(I), static_cast<uint32_t>(D),
                      rand_mat(rng, static_cast<size_t>(I) * D, sc_d));
        sb.add_mlx_q4(p + "feed_forward.w2", static_cast<uint32_t>(D), static_cast<uint32_t>(I),
                      rand_mat(rng, static_cast<size_t>(D) * I, sc_i));
    }
    sb.write(dir + "/model.safetensors");
}

std::unique_ptr<BlockGraphModel> load_block_st(MetalContext& ctx, const std::string& dir, const BlockGraphConfig& cfg) {
    std::ifstream ifs(dir + "/config.json");
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    Json j = parse_json(raw);
    BlockPlan plan = build_block_plan_from_hf(j, dir, "model.", "", /*has_separate_lm_head=*/true);
    return std::make_unique<BlockGraphModel>(ctx, dir, std::move(plan), cfg);
}

std::unique_ptr<BlockGraphModel> load_block_gguf(MetalContext& ctx, const std::string& path, BlockGraphConfig cfg) {
    GgufFile gf;
    gf.open(path);
    BlockPlan plan = build_block_plan_from_gguf(gf);
    cfg.preloaded_gguf = &gf;
    return std::make_unique<BlockGraphModel>(ctx, path, std::move(plan), cfg);
}

double cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

double rel_rms(const float* got, const float* ref, int n) {
    double e2 = 0.0, r2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(ref[i]);
        e2 += d * d;
        r2 += double(ref[i]) * double(ref[i]);
    }
    return (r2 > 0.0) ? std::sqrt(e2 / r2) : std::sqrt(e2);
}

// ============================================================================
// TEST 1: Universal Quest Query-Aware Block-Sparse Decode
// ============================================================================
bool test_universal_quest_sparse_decode(MetalContext& ctx) {
    std::printf("[TEST 1] Universal Quest Block-Sparse Decode (Dh=64/128, KV16/KV8/KV4, COW/Rewind/Save)...\n");
    TempDirGuard tmp("quest");

    const std::string dir64  = tmp.path + "/llama_dh64";
    const std::string dir128 = tmp.path + "/llama_dh128";
    const int V = 256;
    write_synthetic_llama_st(dir64,  /*mlx_q4=*/false, V, 512, 1024, 8, 2,  64, 2, 0x11111111ull);
    write_synthetic_llama_st(dir128, /*mlx_q4=*/false, V, 512, 1024, 4, 2, 128, 1, 0x22222222ull);

    std::vector<int> prompt(512);
    for (int i = 0; i < 512; ++i) prompt[i] = (i * 17 + 3) % V;

    // 1A: Dh=64 across KV16, KV8, KV4
    for (int kv_bits : {16, 8, 4}) {
        BlockGraphConfig dense_cfg;
        dense_cfg.max_seq_len = 1024;
        dense_cfg.kv_bits = kv_bits;
        dense_cfg.sparse_kv_budget = 0;
        dense_cfg.fast_lmhead_mode = "off";
        dense_cfg.ane_dir = "off";

        BlockGraphConfig quest_cfg = dense_cfg;
        quest_cfg.sparse_kv_budget = 256; // 8 pages (+4 margin = 12 < 16 pages at 512 tokens)

        auto m_dense = load_block_st(ctx, dir64, dense_cfg);
        auto m_quest = load_block_st(ctx, dir64, quest_cfg);

        int am_d = -1, am_q = -1;
        m_dense->forward(prompt.data(), static_cast<int>(prompt.size()), &am_d);
        m_quest->forward(prompt.data(), static_cast<int>(prompt.size()), &am_q);
        CHECK(m_quest->quest_sparse_dispatches() == 0u,
              "Quest should not trigger on M=512 prefill (got %llu)",
              static_cast<unsigned long long>(m_quest->quest_sparse_dispatches()));

        double min_cos = 1.0;
        int tok = am_d;
        for (int step = 0; step < 8; ++step) {
            const float* ld = m_dense->forward(&tok, 1, &am_d);
            const float* lq = m_quest->forward(&tok, 1, &am_q);
            for (int v = 0; v < V; ++v) {
                CHECK(std::isfinite(lq[v]), "Quest KV%d produced non-finite logit at step %d", kv_bits, step);
            }
            min_cos = std::min(min_cos, cosine_sim(ld, lq, V));
            tok = am_d;
        }
        CHECK(m_quest->quest_sparse_dispatches() >= 16u,
              "KV%d expected >=16 Quest dispatches (8 steps x 2 layers), got %llu",
              kv_bits, static_cast<unsigned long long>(m_quest->quest_sparse_dispatches()));
        // On uniform random weights (flat softmax across all 16 pages), keeping 8/16 pages yields ~0.98+ cosine.
        CHECK(min_cos > 0.97, "Quest KV%d min logit cosine %.5f <= 0.97", kv_bits, min_cos);
        std::printf("  [OK] Dh=64 KV%d: %llu Quest dispatches, min_cos=%.6f\n",
                    kv_bits, static_cast<unsigned long long>(m_quest->quest_sparse_dispatches()), min_cos);

        if (kv_bits == 8) {
            // COW fork_seq + rewind_seq + save_state_to_file / load_state_from_file consistency
            const int pos_before = m_quest->position();
            int next_tok = (tok + 7) % V;
            std::vector<float> ref_after_fork(V);
            {
                SeqId fork_id = m_quest->fork_seq(kDefaultSeq);
                CHECK(fork_id != kInvalidSeq, "fork_seq failed");
                const float* lf = m_quest->prefill_seq_chunk(fork_id, &next_tok, 1, true);
                std::memcpy(ref_after_fork.data(), lf, static_cast<size_t>(V) * sizeof(float));
                m_quest->free_seq(fork_id);
            }
            const std::string ckpt = tmp.path + "/quest_state.micache";
            std::vector<int> full_toks = prompt;
            for (int s = 0; s < 8; ++s) full_toks.push_back((s + 1) % V);
            CHECK(m_quest->save_state_to_file(ckpt, full_toks), "save_state_to_file failed");

            // Advance then rewind back to pos_before; next decode must match fork_id exactly.
            int extra = (next_tok + 1) % V;
            m_quest->forward(&next_tok, 1);
            m_quest->forward(&extra, 1);
            CHECK(m_quest->rewind_to(pos_before), "rewind_to failed");
            const float* l_rew = m_quest->forward(&next_tok, 1);
            const double rr_rew = rel_rms(l_rew, ref_after_fork.data(), V);
            CHECK(rr_rew < 1e-4, "Post-rewind Quest decode mismatch: rel_rms=%.6f", rr_rew);

            // Load from disk and verify identical decode.
            std::vector<int> loaded_toks;
            CHECK(m_quest->load_state_from_file(ckpt, loaded_toks), "load_state_from_file failed");
            CHECK(m_quest->position() == pos_before, "Loaded position mismatch");
            const float* l_load = m_quest->forward(&next_tok, 1);
            const double rr_load = rel_rms(l_load, ref_after_fork.data(), V);
            CHECK(rr_load < 1e-4, "Post-load Quest decode mismatch: rel_rms=%.6f", rr_load);
            std::printf("  [OK] Quest COW fork + rewind (rel_rms=%.2e) + disk checkpoint (rel_rms=%.2e)\n",
                        rr_rew, rr_load);
        }
    }

    // 1B: Dh=128 KV8
    {
        BlockGraphConfig dcfg;
        dcfg.max_seq_len = 1024;
        dcfg.kv_bits = 8;
        dcfg.sparse_kv_budget = 0;
        dcfg.fast_lmhead_mode = "off";
        dcfg.ane_dir = "off";
        BlockGraphConfig qcfg = dcfg;
        qcfg.sparse_kv_budget = 256;

        auto md = load_block_st(ctx, dir128, dcfg);
        auto mq = load_block_st(ctx, dir128, qcfg);
        int am = 0;
        md->forward(prompt.data(), static_cast<int>(prompt.size()), &am);
        mq->forward(prompt.data(), static_cast<int>(prompt.size()), &am);
        const float* ld = md->forward(&am, 1);
        const float* lq = mq->forward(&am, 1);
        const double cos128 = cosine_sim(ld, lq, V);
        CHECK(mq->quest_sparse_dispatches() == 1u, "Expected 1 Quest dispatch on Dh=128 1-layer");
        CHECK(cos128 > 0.97, "Quest Dh=128 cosine %.5f <= 0.97", cos128);
        std::printf("  [OK] Dh=128 KV8: %llu Quest dispatches, cos=%.6f\n",
                    static_cast<unsigned long long>(mq->quest_sparse_dispatches()), cos128);
    }

    // 1C: Needle-in-a-haystack middle-page recall (proves Quest selects the high-attention middle page out of 24 pages!)
    {
        const std::string dir_ndl = tmp.path + "/llama_needle";
        fs::create_directories(dir_ndl);
        const int D = 128, I = 256, Hq = 2, Hkv = 2, Dh = 64;
        Json::Object cfg;
        cfg["model_type"] = "llama";
        cfg["vocab_size"] = V;
        cfg["hidden_size"] = D;
        cfg["intermediate_size"] = I;
        cfg["num_hidden_layers"] = 1;
        cfg["num_attention_heads"] = Hq;
        cfg["num_key_value_heads"] = Hkv;
        cfg["head_dim"] = Dh;
        cfg["rms_norm_eps"] = 1e-5;
        cfg["rope_theta"] = 1e9; // near-identity RoPE so needle dot product stays peaked at any position
        cfg["tie_word_embeddings"] = false;
        write_text_file(dir_ndl + "/config.json", Json(std::move(cfg)).dump());

        uint64_t rng = 0xDEADBEEFull;
        SafetensorsBuilder sb;
        auto emb = rand_mat(rng, static_cast<size_t>(V) * D, 0.25f);
        // Make token 250 (needle) strictly concentrated on dims 0..3 (head 0) & 64..67 (head 1)
        for (int d = 0; d < D; ++d) {
            const bool ndl_dim = (d < 4) || (d >= 64 && d < 68);
            emb[250u * D + d] = ndl_dim ? 5.0f : 0.0f;
        }
        // Make haystack tokens have 0 in needle dims so only the needle peaks Q.K on both KV heads!
        for (int v = 0; v < V; ++v) {
            if (v == 250) continue;
            for (int d = 0; d < 4; ++d) {
                emb[static_cast<size_t>(v) * D + d] = 0.0f;
                emb[static_cast<size_t>(v) * D + 64 + d] = 0.0f;
            }
        }
        sb.add_bf16("model.embed_tokens.weight", {V, D}, emb);
        sb.add_bf16("lm_head.weight", {V, D}, rand_mat(rng, static_cast<size_t>(V) * D, 0.25f));
        std::vector<float> ones(D, 1.0f);
        sb.add_bf16("model.norm.weight", {D}, ones);
        sb.add_bf16("model.layers.0.input_layernorm.weight", {D}, ones);
        sb.add_bf16("model.layers.0.post_attention_layernorm.weight", {D}, ones);

        // Identity Q/K scaled by 3.0 so Q.K on needle token is massive (~9*128 / 8 = 144 -> softmax ~1.0!)
        std::vector<float> eye3(static_cast<size_t>(D) * D, 0.0f);
        for (int d = 0; d < D; ++d) eye3[static_cast<size_t>(d) * D + d] = 3.0f;
        sb.add_bf16("model.layers.0.self_attn.q_proj.weight", {D, D}, eye3);
        sb.add_bf16("model.layers.0.self_attn.k_proj.weight", {D, D}, eye3);
        sb.add_bf16("model.layers.0.self_attn.v_proj.weight", {D, D}, rand_mat(rng, static_cast<size_t>(D) * D, 0.3f));
        sb.add_bf16("model.layers.0.self_attn.o_proj.weight", {D, D}, rand_mat(rng, static_cast<size_t>(D) * D, 0.3f));
        sb.add_bf16("model.layers.0.mlp.gate_proj.weight", {I, D}, rand_mat(rng, static_cast<size_t>(I) * D, 0.1f));
        sb.add_bf16("model.layers.0.mlp.up_proj.weight",   {I, D}, rand_mat(rng, static_cast<size_t>(I) * D, 0.1f));
        sb.add_bf16("model.layers.0.mlp.down_proj.weight", {D, I}, rand_mat(rng, static_cast<size_t>(D) * I, 0.1f));
        sb.write(dir_ndl + "/model.safetensors");

        BlockGraphConfig dcfg;
        dcfg.max_seq_len = 1024;
        dcfg.kv_bits = 8;
        dcfg.sparse_kv_budget = 0;
        dcfg.fast_lmhead_mode = "off";
        dcfg.ane_dir = "off";
        BlockGraphConfig qcfg = dcfg;
        qcfg.sparse_kv_budget = 256; // 8/24 pages kept!

        auto md = load_block_st(ctx, dir_ndl, dcfg);
        auto mq = load_block_st(ctx, dir_ndl, qcfg);
        std::vector<int> hay(768); // 24 pages
        for (int i = 0; i < 768; ++i) hay[i] = i % 249;
        hay[205] = 250; // Plant needle in middle page 6 (outside sink [0..0] and recent [22..23])!
        md->forward(hay.data(), static_cast<int>(hay.size()));
        mq->forward(hay.data(), static_cast<int>(hay.size()));

        int query_tok = 250;
        int am_d = -1, am_q = -1;
        const float* ld = md->forward(&query_tok, 1, &am_d);
        const float* lq = mq->forward(&query_tok, 1, &am_q);
        const double cos_ndl = cosine_sim(ld, lq, V);
        CHECK(mq->quest_sparse_dispatches() == 1u, "Expected 1 Quest dispatch on needle test");
        CHECK(cos_ndl > 0.9999 && am_d == am_q,
              "Quest needle-in-a-haystack recall failed! cos=%.6f, top1=%d vs %d", cos_ndl, am_q, am_d);
        std::printf("  [OK] Quest Needle-in-a-Haystack (page 6/24, budget 8/24): cos=%.6f, exact top1=%d\n",
                    cos_ndl, am_q);
    }
    return true;
}

// ============================================================================
// TEST 2: Universal Multi-Quant FastLmHead
// ============================================================================
bool test_universal_multi_quant_fast_lmhead(MetalContext& ctx) {
    std::printf("[TEST 2] Universal Multi-Quant FastLmHead (Tile288, Raw Q4, BF16, GGUF Q4_K+Q6_K)...\n");
    TempDirGuard tmp("fastlmh");

    const int V = 256;
    const std::string dir_q4   = tmp.path + "/mlx_q4";
    const std::string dir_bf16 = tmp.path + "/hf_bf16";
    const std::string gguf_p   = tmp.path + "/gguf_q4k_q6k.gguf";
    write_synthetic_llama_st(dir_q4,   /*mlx_q4=*/true,  V, 128, 256, 2, 2, 64, 1, 0x33333333ull);
    write_synthetic_llama_st(dir_bf16, /*mlx_q4=*/false, V, 128, 256, 2, 2, 64, 1, 0x44444444ull);
    write_synthetic_llama_gguf(gguf_p, V, 256, 512, 4, 2, 64, 1, /*q6k_head=*/true, 0x55555555ull);

    struct Case {
        const char* label;
        std::string path;
        bool is_gguf;
        bool disable_tile;
    };
    const std::array<Case, 4> cases = {{
        {"MLX-Q4 (Tile288)", dir_q4,   false, false},
        {"MLX-Q4 (Raw)",     dir_q4,   false, true},
        {"HF-BF16",          dir_bf16, false, false},
        {"GGUF Q4_K+Q6_K",   gguf_p,   true,  false},
    }};

    const std::vector<int> prompt = {1, 7, 13, 29, 42, 63, 100, 155};
    for (const auto& c : cases) {
        std::unique_ptr<ScopedEnv> no_tile;
        if (c.disable_tile) no_tile = std::make_unique<ScopedEnv>("MOMETAL_NO_TILE_CACHE", "1");

        BlockGraphConfig ref_cfg;
        ref_cfg.max_seq_len = 256;
        ref_cfg.kv_bits = 16;
        ref_cfg.fast_lmhead_mode = "off";
        ref_cfg.ane_dir = "off";

        auto m_ref = c.is_gguf ? load_block_gguf(ctx, c.path, ref_cfg) : load_block_st(ctx, c.path, ref_cfg);
        int ref_tok = -1;
        m_ref->forward(prompt.data(), static_cast<int>(prompt.size()), &ref_tok);
        std::vector<int> ref_greedy;
        int cur = ref_tok;
        for (int s = 0; s < 8; ++s) {
            cur = m_ref->forward_greedy(cur);
            ref_greedy.push_back(cur);
        }

        // Batched decode reference (B=3)
        m_ref->reset();
        m_ref->forward(prompt.data(), static_cast<int>(prompt.size()));
        SeqId rs1 = m_ref->fork_seq(kDefaultSeq);
        SeqId rs2 = m_ref->fork_seq(kDefaultSeq);
        const SeqId rseqs[3] = {kDefaultSeq, rs1, rs2};
        const int btoks[3] = {3, 19, 77};
        int ref_bam[3] = {-1, -1, -1};
        m_ref->forward_batch_decode(rseqs, btoks, 3, /*want_logits=*/false, ref_bam);
        m_ref->free_seq(rs1);
        m_ref->free_seq(rs2);

        for (const char* mode : {"slc_q2", "slc_q4"}) {
            BlockGraphConfig fl_cfg = ref_cfg;
            fl_cfg.fast_lmhead_mode = mode;
            fl_cfg.fast_lmhead_cache_dir = tmp.path + "/fl_cache_" + std::string(mode);
            auto m_fl = c.is_gguf ? load_block_gguf(ctx, c.path, fl_cfg) : load_block_st(ctx, c.path, fl_cfg);
            CHECK(m_fl->has_fast_lmhead(), "%s (%s): has_fast_lmhead() was false", c.label, mode);

            int fl_tok = -1;
            m_fl->forward(prompt.data(), static_cast<int>(prompt.size()), &fl_tok);
            CHECK(fl_tok == ref_tok, "%s (%s): prefill argmax mismatch (%d vs %d)", c.label, mode, fl_tok, ref_tok);

            m_fl->reset_fast_lmhead_calls();
            int fcur = fl_tok;
            for (int s = 0; s < 8; ++s) {
                fcur = m_fl->forward_greedy(fcur);
                CHECK(fcur == ref_greedy[static_cast<size_t>(s)],
                      "%s (%s): step %d greedy mismatch (%d vs %d)",
                      c.label, mode, s, fcur, ref_greedy[static_cast<size_t>(s)]);
            }
            CHECK(m_fl->fast_lmhead_calls() >= 8u,
                  "%s (%s): expected >=8 FastLmHead calls, got %llu",
                  c.label, mode, static_cast<unsigned long long>(m_fl->fast_lmhead_calls()));

            // Batched decode (B=3) parity via FastLmHead
            m_fl->reset();
            m_fl->forward(prompt.data(), static_cast<int>(prompt.size()));
            SeqId fs1 = m_fl->fork_seq(kDefaultSeq);
            SeqId fs2 = m_fl->fork_seq(kDefaultSeq);
            const SeqId fseqs[3] = {kDefaultSeq, fs1, fs2};
            int fl_bam[3] = {-1, -1, -1};
            const uint64_t before_b = m_fl->fast_lmhead_calls();
            m_fl->forward_batch_decode(fseqs, btoks, 3, /*want_logits=*/false, fl_bam);
            CHECK(m_fl->fast_lmhead_calls() > before_b, "%s (%s): batch decode did not call FastLmHead", c.label, mode);
            for (int b = 0; b < 3; ++b) {
                CHECK(fl_bam[b] == ref_bam[b], "%s (%s): batch[%d] mismatch (%d vs %d)",
                      c.label, mode, b, fl_bam[b], ref_bam[b]);
            }
            m_fl->free_seq(fs1);
            m_fl->free_seq(fs2);
        }
        std::printf("  [OK] %s: slc_q2 + slc_q4 100%% argmax parity (M=1 x 8 + B=3 batch)\n", c.label);
    }
    return true;
}

// ============================================================================
// TEST 3: Universal SuffixCache + Adaptive Chain & 2-Branch Wide-DAG Speculation
// ============================================================================
bool test_universal_suffix_and_wide_dag_speculation(MetalContext& ctx) {
    std::printf("[TEST 3] Universal SuffixCache + Chain & 2-Branch Wide-DAG Speculation (GGUF Q4_K + Hybrid LFM3)...\n");
    TempDirGuard tmp("spec");

    const int V = 256;
    const std::string gguf_p = tmp.path + "/llama_q4k.gguf";
    const std::string lfm3_d = tmp.path + "/lfm3_mlx4";
    write_synthetic_llama_gguf(gguf_p, V, 256, 512, 4, 2, 64, 2, /*q6k_head=*/false, 0x66666666ull);
    write_synthetic_lfm3_mlx4(lfm3_d, V, 128, 256, 2, 2, 64, 0x77777777ull);

    const std::vector<int> prompt = {5, 11, 23, 47, 91, 13, 27, 53};

    // 3A: Pure-attention GGUF Q4_K — Chain PLD + 2-Branch Wide-DAG + Sampled + Forked Seq
    {
        BlockGraphConfig base_cfg;
        base_cfg.max_seq_len = 512;
        base_cfg.kv_bits = 8;
        base_cfg.enable_pld = false;
        base_cfg.fast_lmhead_mode = "off";
        base_cfg.ane_dir = "off";

        auto m_base = load_block_gguf(ctx, gguf_p, base_cfg);
        int anchor = -1;
        m_base->forward(prompt.data(), static_cast<int>(prompt.size()), &anchor);
        std::vector<int> ref_gen;
        int cur = anchor;
        for (int i = 0; i < 24; ++i) {
            cur = m_base->forward_greedy(cur);
            ref_gen.push_back(cur);
        }

        // Linear chain PLD test
        BlockGraphConfig pld_cfg = base_cfg;
        pld_cfg.enable_pld = true;
        auto m_pld = load_block_gguf(ctx, gguf_p, pld_cfg);
        CHECK(m_pld->has_mtp() && m_pld->supports_mtp_sampled(), "PLD should report has_mtp/sampled");

        std::vector<int> corpus = prompt;
        corpus.push_back(anchor);
        corpus.insert(corpus.end(), ref_gen.begin(), ref_gen.end());
        m_pld->add_suffix_corpus(corpus.data(), static_cast<int>(corpus.size()));

        int p_anchor = -1;
        m_pld->forward(prompt.data(), static_cast<int>(prompt.size()), &p_anchor);
        CHECK(p_anchor == anchor, "Prefill anchor mismatch");
        std::vector<int> got_chain;
        int tot_hits = 0, tot_acc = 0;
        int tok = p_anchor;
        while (static_cast<int>(got_chain.size()) < 24) {
            std::vector<int> step_out;
            StepStats st{};
            m_pld->forward_mtp_greedy(tok, step_out, &st);
            CHECK(!step_out.empty(), "forward_mtp_greedy returned 0 tokens");
            tot_hits += st.pld_hits;
            tot_acc  += st.mtp_accepted;
            for (int t : step_out) {
                if (static_cast<int>(got_chain.size()) < 24) got_chain.push_back(t);
            }
            tok = step_out.back();
        }
        CHECK(tot_hits > 0 && tot_acc > 0, "Expected linear chain PLD hits (%d) & accepts (%d)", tot_hits, tot_acc);
        CHECK(got_chain == ref_gen, "Linear chain PLD output diverged from --no-pld baseline!");

        // 2-Branch Wide-DAG test: feed TWO divergent continuations after exact 3-token context [prompt[-2], prompt[-1], anchor]
        auto m_dag = load_block_gguf(ctx, gguf_p, pld_cfg);
        std::vector<int> alt_branch = {prompt[prompt.size() - 2], prompt[prompt.size() - 1], anchor};
        for (int k = 0; k < 10; ++k) alt_branch.push_back((ref_gen[static_cast<size_t>(k)] + 1 + k) % V);
        // Push alt_branch twice and exact branch twice so both branches have balanced counts in SuffixCache
        for (int rep = 0; rep < 2; ++rep) {
            m_dag->add_suffix_corpus(alt_branch.data(), static_cast<int>(alt_branch.size()));
            m_dag->add_suffix_corpus(corpus.data(), static_cast<int>(corpus.size()));
        }
        int d_anchor = -1;
        m_dag->forward(prompt.data(), static_cast<int>(prompt.size()), &d_anchor);
        std::vector<int> got_dag;
        int dag_acc = 0;
        tok = d_anchor;
        while (static_cast<int>(got_dag.size()) < 24) {
            std::vector<int> step_out;
            StepStats st{};
            m_dag->forward_mtp_greedy(tok, step_out, &st);
            CHECK(!step_out.empty(), "Wide-DAG forward_mtp_greedy returned 0 tokens");
            dag_acc += st.mtp_accepted;
            for (int t : step_out) {
                if (static_cast<int>(got_dag.size()) < 24) got_dag.push_back(t);
            }
            tok = step_out.back();
        }
        CHECK(m_dag->wide_dag_tree_rounds() > 0u, "Expected wide_dag_tree_rounds() > 0 on 2-branch suffix");
        CHECK(dag_acc > 0, "Expected Wide-DAG accepted tokens > 0");
        CHECK(got_dag == ref_gen, "2-Branch Wide-DAG output diverged from --no-pld baseline!");

        // Sampled speculation + set_max_spec_tokens + forked sequence forward_seq_mtp_greedy
        m_pld->reset();
        m_pld->set_max_spec_tokens(4);
        m_pld->forward(prompt.data(), static_cast<int>(prompt.size()), &p_anchor);
        SeqId fseq = m_pld->fork_seq(kDefaultSeq);
        CHECK(m_pld->supports_seq_mtp(fseq) && m_pld->supports_seq_mtp_sampled(fseq), "forked seq MTP unsupported");
        std::vector<int> fork_out;
        int ftok = p_anchor;
        while (static_cast<int>(fork_out.size()) < 12) {
            std::vector<int> so;
            m_pld->forward_seq_mtp_greedy(fseq, ftok, so);
            CHECK(static_cast<int>(so.size()) <= 5, "set_max_spec_tokens(4) cap violated: got %zu", so.size());
            for (int t : so) if (static_cast<int>(fork_out.size()) < 12) fork_out.push_back(t);
            ftok = so.back();
        }
        for (int i = 0; i < 12; ++i) {
            CHECK(fork_out[static_cast<size_t>(i)] == ref_gen[static_cast<size_t>(i)],
                  "fork_seq MTP greedy mismatch at %d", i);
        }
        m_pld->free_seq(fseq);

        SamplerConfig scfg{};
        scfg.temperature = 0.7f;
        scfg.top_k = 40;
        scfg.top_p = 0.9f;
        scfg.seed = 12345ull;
        Sampler sampler(scfg);
        std::vector<int> samp_out;
        m_pld->forward_mtp_sampled(p_anchor, sampler, samp_out);
        CHECK(!samp_out.empty() && static_cast<int>(samp_out.size()) <= 5, "Sampled MTP bad count %zu", samp_out.size());
        for (int t : samp_out) CHECK(t >= 0 && t < V, "Sampled MTP token out of range: %d", t);

        std::printf("  [OK] GGUF Q4_K: Chain PLD (hits=%d, acc=%d) + Wide-DAG (trees=%llu, acc=%d) + Sampled + ForkedSeq bit-exact!\n",
                    tot_hits, tot_acc, static_cast<unsigned long long>(m_dag->wide_dag_tree_rounds()), dag_acc);
    }

    // 3B: Hybrid SHORT_CONV + FULL_ATTENTION LFM3 (partial accept, full accept, and 0-accept rollback exactness!)
    {
        BlockGraphConfig base_cfg;
        base_cfg.max_seq_len = 512;
        base_cfg.kv_bits = 8;
        base_cfg.enable_pld = false;
        base_cfg.fast_lmhead_mode = "off";
        base_cfg.ane_dir = "off";

        auto m_base = load_block_st(ctx, lfm3_d, base_cfg);
        int anchor = -1;
        m_base->forward(prompt.data(), static_cast<int>(prompt.size()), &anchor);
        std::vector<int> ref_lfm;
        int cur = anchor;
        for (int i = 0; i < 20; ++i) {
            cur = m_base->forward_greedy(cur);
            ref_lfm.push_back(cur);
        }

        // Case i: Full match + Case ii: Partial match (matches first 2 tokens then diverges -> tests exact conv rollback!)
        // + Case iii: Full mismatch (0 drafts accepted -> tests 0-accept conv rollback!)
        for (int scenario = 0; scenario < 3; ++scenario) {
            BlockGraphConfig pld_cfg = base_cfg;
            pld_cfg.enable_pld = true;
            auto m_pld = load_block_st(ctx, lfm3_d, pld_cfg);
            std::vector<int> corp = prompt;
            corp.push_back(anchor);
            if (scenario == 0) {
                corp.insert(corp.end(), ref_lfm.begin(), ref_lfm.end());
            } else if (scenario == 1) {
                // Match first 2 tokens, corrupt token 2, then match tokens 5..12
                for (int i = 0; i < 20; ++i) {
                    corp.push_back((i == 2 || i == 9) ? ((ref_lfm[static_cast<size_t>(i)] + 17) % V)
                                                      : ref_lfm[static_cast<size_t>(i)]);
                }
            } else {
                // Deliberately wrong continuation right after anchor -> forces 0-accept full rollback!
                for (int i = 0; i < 12; ++i) corp.push_back((ref_lfm[static_cast<size_t>(i)] + 33) % V);
            }
            m_pld->add_suffix_corpus(corp.data(), static_cast<int>(corp.size()));

            int p_anchor = -1;
            m_pld->forward(prompt.data(), static_cast<int>(prompt.size()), &p_anchor);
            std::vector<int> got;
            int hits = 0, acc = 0;
            int tok = p_anchor;
            while (static_cast<int>(got.size()) < 20) {
                std::vector<int> so;
                StepStats st{};
                m_pld->forward_mtp_greedy(tok, so, &st);
                CHECK(!so.empty(), "LFM3 scenario %d returned 0 tokens", scenario);
                hits += st.pld_hits;
                acc  += st.mtp_accepted;
                for (int t : so) if (static_cast<int>(got.size()) < 20) got.push_back(t);
                tok = so.back();
            }
            CHECK(hits > 0, "LFM3 scenario %d expected pld_hits > 0", scenario);
            if (scenario < 2) {
                CHECK(acc > 0, "LFM3 scenario %d expected mtp_accepted > 0", scenario);
            }
            CHECK(got == ref_lfm, "LFM3 hybrid ShortConv scenario %d diverged from --no-pld baseline!", scenario);
        }
        std::printf("  [OK] Hybrid LFM3 (SHORT_CONV + FULL_ATTN): full/partial/zero-accept rollback 100%% bit-exact!\n");
    }
    return true;
}

// ============================================================================
// TEST 4: Move 1 Universal Dynamic-INT8 FWHT ANE-Split + <0.5s Auto-Calibration
// ============================================================================
bool test_universal_ane_split_and_calibration(MetalContext& ctx) {
    std::printf("[TEST 4] Move 1 Universal Dynamic-INT8 FWHT ANE-Split + <0.5s Auto-Calibration...\n");
    TempDirGuard tmp("anesplit");

    const int V = 128;
    const std::string dir_q4   = tmp.path + "/mlx_q4";
    const std::string dir_bf16 = tmp.path + "/hf_bf16";
    const std::string gguf_p   = tmp.path + "/gguf_q4k.gguf";
    write_synthetic_llama_st(dir_q4,   /*mlx_q4=*/true,  V, 128, 256, 2, 2, 64, 2, 0x88888888ull);
    write_synthetic_llama_st(dir_bf16, /*mlx_q4=*/false, V, 128, 256, 2, 2, 64, 2, 0x99999999ull);
    write_synthetic_llama_gguf(gguf_p, V, 256, 512, 4, 2, 64, 2, /*q6k_head=*/false, 0xAAAAAAAAull);

    struct AneCase {
        const char* label;
        std::string path;
        bool is_gguf;
        bool disable_tile;
        int ane_inter;
    };
    const std::array<AneCase, 4> cases = {{
        {"MLX-Q4 (Tile576/288)", dir_q4,   false, false, 128},
        {"MLX-Q4 (Raw Q4)",      dir_q4,   false, true,  128},
        {"HF-BF16 (Universal)",  dir_bf16, false, false, 128},
        {"GGUF Q4_K (Universal)",gguf_p,   true,  false, 256},
    }};

    std::vector<int> prompt64(64);
    for (int i = 0; i < 64; ++i) prompt64[i] = (i * 11 + 5) % V;

    for (const auto& c : cases) {
        std::unique_ptr<ScopedEnv> no_tile;
        if (c.disable_tile) no_tile = std::make_unique<ScopedEnv>("MOMETAL_NO_TILE_CACHE", "1");

        BlockGraphConfig gpu_cfg;
        gpu_cfg.max_seq_len = 256;
        gpu_cfg.kv_bits = 16;
        gpu_cfg.fast_lmhead_mode = "off";
        gpu_cfg.ane_dir = "off";
        gpu_cfg.ane_split_inter = 0;

        BlockGraphConfig ane_cfg = gpu_cfg;
        ane_cfg.ane_dir = "auto";
        ane_cfg.ane_rows = 64;
        ane_cfg.ane_split_inter = c.ane_inter;

        auto m_gpu = c.is_gguf ? load_block_gguf(ctx, c.path, gpu_cfg) : load_block_st(ctx, c.path, gpu_cfg);
        auto m_ane = c.is_gguf ? load_block_gguf(ctx, c.path, ane_cfg) : load_block_st(ctx, c.path, ane_cfg);
        CHECK(m_ane->has_ane(), "%s: has_ane() was false!", c.label);

        int am_g = -1, am_a = -1;
        const float* lg = m_gpu->forward(prompt64.data(), static_cast<int>(prompt64.size()), &am_g);
        const float* la = m_ane->forward(prompt64.data(), static_cast<int>(prompt64.size()), &am_a);
        for (int v = 0; v < V; ++v) {
            CHECK(std::isfinite(la[v]), "%s: ANE-Split produced non-finite logit[%d]", c.label, v);
        }
        CHECK(m_ane->ane_offload_calls() == 2u,
              "%s: expected 2 ANE offload calls (2 layers), got %llu",
              c.label, static_cast<unsigned long long>(m_ane->ane_offload_calls()));
        CHECK(m_ane->ane_offload_tokens() == 128u,
              "%s: expected 128 ANE offload tokens (64x2), got %llu",
              c.label, static_cast<unsigned long long>(m_ane->ane_offload_tokens()));

        const double cos_v = cosine_sim(lg, la, V);
        const double rr_v  = rel_rms(la, lg, V);
        CHECK(cos_v > 0.995 && rr_v < 0.10,
              "%s: ANE-Split parity failed (cos=%.6f, rel_rms=%.4f, top1=%d vs %d)",
              c.label, cos_v, rr_v, am_a, am_g);

        // Runtime toggle: set_ane_enabled(false) must keep offload calls unchanged on next 64-tok prefill.
        m_ane->reset();
        m_ane->set_ane_enabled(false);
        const uint64_t before_off = m_ane->ane_offload_calls();
        const float* lg2 = m_ane->forward(prompt64.data(), static_cast<int>(prompt64.size()));
        CHECK(m_ane->ane_offload_calls() == before_off, "%s: set_ane_enabled(false) still offloaded to ANE!", c.label);
        CHECK(rel_rms(lg2, lg, V) < 1e-4, "%s: GPU fallback after set_ane_enabled(false) diverged!", c.label);

        std::printf("  [OK] %s: calls=%llu, cos=%.6f, rel_rms=%.4f, top1=%d/%d\n",
                    c.label, static_cast<unsigned long long>(before_off), cos_v, rr_v, am_a, am_g);
    }

    // 4B: Hardware-agnostic <0.5s Auto-Calibration (cold probe + warm cache + tiny-GPU bypass)
    {
        const std::string cal_file = tmp.path + "/split_cal_test.json";
        const AneSplitCalResult cold = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, /*H=*/2048, /*I=*/8192, /*rows=*/256, "TestGate2Q4", /*gpu_full_mlp_ms=*/2.8, cal_file);
        CHECK(!cold.from_cache, "Cold calibration should not report from_cache=true");
        CHECK(cold.ane_probe_ms > 0.0, "Cold calibration ane_probe_ms should be > 0");
        CHECK(cold.ane_inter > 0 && cold.ane_inter < 8192 && (cold.ane_inter % 64) == 0,
              "Cold calibration expected balanced I_ane in (0, 8192) mult 64, got %d (probe=%.2f ms)",
              cold.ane_inter, cold.ane_probe_ms);

        const AneSplitCalResult warm = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 2048, 8192, 256, "TestGate2Q4", 2.8, cal_file);
        CHECK(warm.from_cache, "Warm calibration should hit cache");
        CHECK(warm.ane_inter == cold.ane_inter, "Warm calibration I_ane mismatch (%d vs %d)",
              warm.ane_inter, cold.ane_inter);
        CHECK(warm.cal_ms < 10.0, "Warm calibration too slow: %.2f ms", warm.cal_ms);

        // When GPU is already faster than ANE dispatch overhead (0.05 ms <= 0.25 ms), solver must choose GPU-only (0).
        const AneSplitCalResult tiny = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 128, 256, 64, "TestTinyGpu", /*gpu_full_mlp_ms=*/0.05, cal_file);
        CHECK(tiny.ane_inter == 0, "Tiny GPU MLP should auto-calibrate to I_ane=0, got %d", tiny.ane_inter);

        // Staging-aware roofline guard: when serial staging (1-half) or half-staging (2-half) costs >= GPU MLP,
        // calibration MUST reject ANE-Split (ane_inter == 0) so heavy formats (e.g. F32) never regress!
        const AneSplitCalResult heavy_st_1h = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 2048, 8192, 256, "TestHeavyStage1H", /*gpu_full_mlp_ms=*/2.8, cal_file,
            /*gpu_non_mlp_ms=*/0.0, /*gpu_stage_full_ms=*/3.0);
        CHECK(heavy_st_1h.ane_inter == 0 && heavy_st_1h.gpu_stage_ms == 3.0,
              "Heavy 1-half staging (3.0 >= 2.8 ms) must choose GPU-only (got %d)", heavy_st_1h.ane_inter);

        const AneSplitCalResult heavy_st_2h = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 2048, 8192, 256, "TestHeavyStage2H", /*gpu_full_mlp_ms=*/2.8, cal_file,
            /*gpu_non_mlp_ms=*/1.5, /*gpu_stage_full_ms=*/6.0);
        CHECK(heavy_st_2h.ane_inter == 0,
              "Heavy 2-half staging (0.5*6.0 >= 2.8 ms) must choose GPU-only (got %d)", heavy_st_2h.ane_inter);

        const AneSplitCalResult mod_st = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 2048, 8192, 256, "TestModStage2H", /*gpu_full_mlp_ms=*/4.0, cal_file,
            /*gpu_non_mlp_ms=*/1.5, /*gpu_stage_full_ms=*/0.6);
        CHECK(mod_st.ane_inter > 0 && mod_st.gpu_stage_ms == 0.6,
              "Moderate staging (0.6 ms vs 4.0 ms GPU) should admit ANE-Split (got %d)", mod_st.ane_inter);

        // GeGLU MIL bundle cold probe + warm cache hit (isolated cache key |a1 from SwiGLU).
        const AneSplitCalResult geglu_cold = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 2048, 8192, 256, "TestGeGLU", /*gpu_full_mlp_ms=*/4.0, cal_file,
            /*gpu_non_mlp_ms=*/1.5, /*gpu_stage_full_ms=*/0.4, AneMlpAct::GeGLU);
        CHECK(!geglu_cold.from_cache && geglu_cold.ane_probe_ms > 0.0 && geglu_cold.ane_inter > 0,
              "GeGLU cold calibration failed (probe=%.2f ms, ane_inter=%d)",
              geglu_cold.ane_probe_ms, geglu_cold.ane_inter);
        const AneSplitCalResult geglu_warm = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx, 2048, 8192, 256, "TestGeGLU", /*gpu_full_mlp_ms=*/4.0, cal_file,
            /*gpu_non_mlp_ms=*/1.5, /*gpu_stage_full_ms=*/0.4, AneMlpAct::GeGLU);
        CHECK(geglu_warm.from_cache && geglu_warm.ane_inter == geglu_cold.ane_inter,
              "GeGLU warm calibration cache hit failed");

        std::printf("  [OK] Auto-Calibration: cold I_ane=%d/8192 (probe=%.2f ms, total=%.1f ms), warm=%.3f ms, tiny->%d, stage_guard->0, geglu->%d (probe=%.2f ms)\n",
                    cold.ane_inter, cold.ane_probe_ms, cold.cal_ms, warm.cal_ms, tiny.ane_inter,
                    geglu_cold.ane_inter, geglu_cold.ane_probe_ms);
    }

    return true;
}

} // namespace

int main() {
    ScopedTestCacheDirs cache_guard("mometal_gate2_cache");
    ScopedAutoreleasePool pool;
    MetalContext ctx;
    std::printf("=== Gate 2 Universal BlockGraphModel GPU Verification Suite ===\n");
    std::printf("GPU: %s\n", ctx.device_name().c_str());

    auto run = [&](const char* name, bool (*fn)(MetalContext&)) {
        try {
            if (fn(ctx)) {
                ++g_passed;
            } else {
                std::fprintf(stderr, "[FAILED] %s\n", name);
                ++g_failed;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[EXCEPTION] %s: %s\n", name, e.what());
            ++g_failed;
        }
    };

    run("test_universal_quest_sparse_decode",             test_universal_quest_sparse_decode);
    run("test_universal_multi_quant_fast_lmhead",         test_universal_multi_quant_fast_lmhead);
    run("test_universal_suffix_and_wide_dag_speculation", test_universal_suffix_and_wide_dag_speculation);
    run("test_universal_ane_split_and_calibration",       test_universal_ane_split_and_calibration);

    std::printf("\nGate 2 Summary: %d PASSED, %d FAILED\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
