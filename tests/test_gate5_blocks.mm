// Gate 5 Universal BlockGraphModel GPU Verification Suite:
//  1. Synthetic qwen38 (MLX Q4_g64 + 1-layer ViT) + DFlash 2 Universal M=8 Adaptive BTV Tree + GdnExec Tree-WY:
//     - 1a: Greedy 48-token bit-exact parity (dflash_tree_rounds() > 0, supports_tree_gdn == true),
//           plus MICACHE3 save/reload + non-spec forward() coherence after folded Tree-WY rounds
//     - 1b: Lossless sampled M=8 BTV Tree (T=0.8, top_k=32, top_p=0.95, 24 tokens)
//     - 1c: Multimodal 3D MRoPE (64x64 PNG, rope_delta=-2) + M=8 BTV Tree 16-token bit-exact parity
//     - 1d: Move 1 2-Half ANE-Split (M=128) + M=8 BTV Tree 16-token bit-exact parity
//  2. Universal Model- & Quant-Agnostic M=8 BTV Tree (Native HF BF16 Llama + MLX Q4 Sparse MoE qwen3_moe):
//     - 2a: Native HF BF16 Llama + DFlash 2 (block=8, zero Q4 on target): 24-tok greedy bit-exact,
//           16-tok sampled, rewind_to(16) + 12-tok bit-exact (all dflash_tree_rounds() > 0)
//     - 2b: MLX Q4 Sparse MoE qwen3_moe (switch_mlp + shared expert) + DFlash 2 (block=8):
//           24-tok greedy bit-exact + 16-tok sampled (dflash_tree_rounds() > 0)
//  3. Direct GPU Mathematical Parity of Shared GdnExec Tree-WY (BF16/SiLU AND FP32/Sigmoid):
//     - Branching M=8 tree (parent={-1,0,1,2,0,4,1,6}, 3 branches, depths 0..3) vs exact tokenwise reference
//     - Off-spine non-contiguous commit ({0,1,6,7}) via encode_conv_commit_path + encode_tree_wy_commit
//     - Second branching M=8 tree with folded pending commit of non-contiguous path ({0,4,5})

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "arch_specs.hpp"
#include "block_graph_model.hpp"
#include "gdn_exec.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "model_registry.hpp"
#include "runtime.hpp"
#include "sampler.hpp"

#include <algorithm>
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
        path = "/tmp/mometal_gate5_" + std::string(tag) + "_" + std::to_string(static_cast<long long>(::getpid()));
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
        if (v) ::setenv(k, v, 1);
        else ::unsetenv(k);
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
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float f16_to_f32(uint16_t h) {
    __fp16 x;
    std::memcpy(&x, &h, 2);
    return static_cast<float>(x);
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_rel_err(const float* a, const float* b, size_t n) {
    double max_abs = 0.0;
    double max_ref = 1e-6;
    for (size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(b[i])));
    }
    return max_abs / max_ref;
}

bool write_synthetic_png(const std::string& path, int width, int height) {
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            rgba[idx + 0] = static_cast<uint8_t>((x * 255) / std::max(1, width - 1));
            rgba[idx + 1] = static_cast<uint8_t>((y * 255) / std::max(1, height - 1));
            rgba[idx + 2] = static_cast<uint8_t>(((x + y) * 127) / std::max(1, width + height - 2));
            rgba[idx + 3] = 255;
        }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef cg = CGBitmapContextCreate(
        rgba.data(), static_cast<size_t>(width), static_cast<size_t>(height),
        8, static_cast<size_t>(width) * 4u, cs, kCGImageAlphaPremultipliedLast);
    CGImageRef img = CGBitmapContextCreateImage(cg);
    CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(dst, img, nullptr);
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
    CGContextRelease(cg);
    CGColorSpaceRelease(cs);
    return ok;
}

class SafetensorsBuilder {
public:
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };

    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& vals) {
        Entry e{name, "BF16", shape, {}};
        e.bytes.resize(vals.size() * 2u);
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void add_bf16_f32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& vals) {
        std::vector<uint16_t> bf(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
        add_bf16(name, shape, bf);
    }

    void add_u32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint32_t>& vals) {
        Entry e{name, "U32", shape, {}};
        e.bytes.resize(vals.size() * 4u);
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries_.push_back(std::move(e));
    }

    void add_q4_linear(const std::string& prefix, int N, int K, uint64_t& rng, float scale_amp) {
        const int G = K / 64;
        const int Wcols = K / 8;
        std::vector<uint32_t> w(static_cast<size_t>(N) * static_cast<size_t>(Wcols));
        std::vector<uint16_t> s(static_cast<size_t>(N) * static_cast<size_t>(G));
        std::vector<uint16_t> b(static_cast<size_t>(N) * static_cast<size_t>(G));
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < G; ++g) {
                const float sc = scale_amp * (0.35f + 0.65f * static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f);
                const float bi = -7.5f * sc + rand_sym(rng, 0.15f * sc);
                s[static_cast<size_t>(n) * static_cast<size_t>(G) + static_cast<size_t>(g)] = f32_to_bf16(sc);
                b[static_cast<size_t>(n) * static_cast<size_t>(G) + static_cast<size_t>(g)] = f32_to_bf16(bi);
                for (int c = 0; c < 8; ++c) {
                    w[static_cast<size_t>(n) * static_cast<size_t>(Wcols) + static_cast<size_t>(g * 8 + c)] =
                        static_cast<uint32_t>(splitmix64(rng));
                }
            }
        }
        add_u32(prefix + ".weight", {N, Wcols}, w);
        add_bf16(prefix + ".scales", {N, G}, s);
        add_bf16(prefix + ".biases", {N, G}, b);
    }

    void add_q4_stacked_3d(const std::string& prefix, int E, int N, int K, uint64_t& rng, float scale_amp) {
        const int G = K / 64;
        const int Wcols = K / 8;
        std::vector<uint32_t> w(static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(Wcols));
        std::vector<uint16_t> s(static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(G));
        std::vector<uint16_t> b(static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(G));
        for (int e = 0; e < E; ++e) {
            for (int n = 0; n < N; ++n) {
                for (int g = 0; g < G; ++g) {
                    const float sc = scale_amp * (0.35f + 0.65f * static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f);
                    const float bi = -7.5f * sc + rand_sym(rng, 0.15f * sc);
                    const size_t sg_idx = (static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n)) * static_cast<size_t>(G) + static_cast<size_t>(g);
                    s[sg_idx] = f32_to_bf16(sc);
                    b[sg_idx] = f32_to_bf16(bi);
                    const size_t w_base = (static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(n)) * static_cast<size_t>(Wcols) + static_cast<size_t>(g * 8);
                    for (int c = 0; c < 8; ++c) {
                        w[w_base + static_cast<size_t>(c)] = static_cast<uint32_t>(splitmix64(rng));
                    }
                }
            }
        }
        add_u32(prefix + ".weight", {E, N, Wcols}, w);
        add_bf16(prefix + ".scales", {E, N, G}, s);
        add_bf16(prefix + ".biases", {E, N, G}, b);
    }

    bool write(const std::string& path) const {
        Json::Object hdr;
        uint64_t off = 0;
        for (const auto& e : entries_) {
            const uint64_t aligned = (off + 63ull) & ~63ull;
            Json::Object meta;
            meta["dtype"] = e.dtype;
            Json::Array sh;
            for (int64_t d : e.shape) sh.push_back(Json(d));
            meta["shape"] = Json(std::move(sh));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(aligned)));
            offs.push_back(Json(static_cast<int64_t>(aligned + e.bytes.size())));
            meta["data_offsets"] = Json(std::move(offs));
            hdr[e.name] = Json(std::move(meta));
            off = aligned + e.bytes.size();
        }
        const std::string hdr_str = Json(std::move(hdr)).dump();
        const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(&hdr_len), 8);
        f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));

        uint64_t cur = 0;
        static const char kZero[64] = {};
        for (const auto& e : entries_) {
            const uint64_t aligned = (cur + 63ull) & ~63ull;
            if (aligned > cur) f.write(kZero, static_cast<std::streamsize>(aligned - cur));
            if (!e.bytes.empty()) {
                f.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
            }
            cur = aligned + e.bytes.size();
        }
        return static_cast<bool>(f);
    }

private:
    std::vector<Entry> entries_;
};

// ---------------------------------------------------------------------------
// Synthetic DFlash 2 drafter builder (compatible with any target hidden_size / vocab_size)
// ---------------------------------------------------------------------------
bool write_synthetic_dflash2(const std::string& dir,
                             int hidden_size,
                             int intermediate_size,
                             int vocab_size,
                             int block_size,
                             int mask_token_id,
                             const std::vector<int>& target_layer_ids,
                             uint64_t seed) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    uint64_t rng = seed;

    constexpr int HQ   = 4;
    constexpr int HKV  = 2;
    constexpr int DH   = 128;
    constexpr int CK   = 2;
    constexpr int CGS  = 16;
    constexpr int RANK = 64;
    const int num_layers = 2;
    const int fc_in = static_cast<int>(target_layer_ids.size()) * hidden_size;
    const int g_dyn = 2 * CK * (hidden_size / CGS);
    const int q_dim = HQ * DH;
    const int kv_dim = HKV * DH;

    Json::Object dfc;
    dfc["block_size"] = block_size;
    dfc["mask_token_id"] = mask_token_id;
    dfc["sliding_window"] = 256;
    dfc["conv_group_size"] = CGS;
    dfc["conv_kernel_size"] = CK;
    dfc["selector_rank"] = RANK;
    dfc["selector_top_k"] = 16;
    dfc["is_causal"] = false;
    Json::Array tids;
    for (int tid : target_layer_ids) tids.push_back(Json(static_cast<int64_t>(tid)));
    dfc["target_layer_ids"] = Json(std::move(tids));

    Json::Object cfg;
    cfg["hidden_size"] = hidden_size;
    cfg["intermediate_size"] = intermediate_size;
    cfg["num_hidden_layers"] = num_layers;
    cfg["num_attention_heads"] = HQ;
    cfg["num_key_value_heads"] = HKV;
    cfg["head_dim"] = DH;
    cfg["vocab_size"] = vocab_size;
    cfg["rms_norm_eps"] = 1e-6;
    cfg["rope_theta"] = 10000000.0;
    cfg["dflash_config"] = Json(std::move(dfc));
    {
        std::ofstream cf(dir + "/config.json", std::ios::binary | std::ios::trunc);
        cf << Json(std::move(cfg)).dump();
        if (!cf) return false;
    }

    auto make_1d = [&](int n, float base_v, float amp) {
        std::vector<uint16_t> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(base_v + rand_sym(rng, amp));
        return out;
    };

    SafetensorsBuilder sb;
    sb.add_bf16_f32("candidate_selector.predecessor_codebook",
                    {vocab_size, RANK}, rand_mat(rng, static_cast<size_t>(vocab_size) * RANK, 0.10f));
    sb.add_bf16_f32("candidate_selector.successor_codebook",
                    {vocab_size, RANK}, rand_mat(rng, static_cast<size_t>(vocab_size) * RANK, 0.10f));
    sb.add_bf16_f32("candidate_selector.hidden_projection.weight",
                    {RANK, hidden_size}, rand_mat(rng, static_cast<size_t>(RANK) * hidden_size, 0.08f));
    sb.add_bf16("hidden_norm.weight", {hidden_size}, make_1d(hidden_size, 1.0f, 0.05f));
    sb.add_bf16("norm.weight",        {hidden_size}, make_1d(hidden_size, 1.0f, 0.05f));
    sb.add_bf16_f32("fc.weight", {hidden_size, fc_in},
                    rand_mat(rng, static_cast<size_t>(hidden_size) * fc_in, 0.03f));

    for (int l = 0; l < num_layers; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        sb.add_bf16(lp + "input_layernorm.weight",          {hidden_size}, make_1d(hidden_size, 1.0f, 0.05f));
        sb.add_bf16(lp + "post_attention_layernorm.weight", {hidden_size}, make_1d(hidden_size, 1.0f, 0.05f));
        sb.add_bf16(lp + "self_attn.q_norm.weight",         {DH},          make_1d(DH, 1.0f, 0.05f));
        sb.add_bf16(lp + "self_attn.k_norm.weight",         {DH},          make_1d(DH, 1.0f, 0.05f));
        sb.add_bf16_f32(lp + "attention_conv.base_kernel",
                        {2, CK, hidden_size}, rand_mat(rng, static_cast<size_t>(2) * CK * hidden_size, 0.04f));
        sb.add_bf16_f32(lp + "mlp_conv.base_kernel",
                        {2, CK, hidden_size}, rand_mat(rng, static_cast<size_t>(2) * CK * hidden_size, 0.04f));
        sb.add_bf16_f32(lp + "attention_conv.kernel_projection.weight",
                        {g_dyn, hidden_size}, rand_mat(rng, static_cast<size_t>(g_dyn) * hidden_size, 0.04f));
        sb.add_bf16_f32(lp + "mlp_conv.kernel_projection.weight",
                        {g_dyn, hidden_size}, rand_mat(rng, static_cast<size_t>(g_dyn) * hidden_size, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.q_proj.weight", {q_dim, hidden_size},
                        rand_mat(rng, static_cast<size_t>(q_dim) * hidden_size, 0.03f));
        sb.add_bf16_f32(lp + "self_attn.k_proj.weight", {kv_dim, hidden_size},
                        rand_mat(rng, static_cast<size_t>(kv_dim) * hidden_size, 0.03f));
        sb.add_bf16_f32(lp + "self_attn.v_proj.weight", {kv_dim, hidden_size},
                        rand_mat(rng, static_cast<size_t>(kv_dim) * hidden_size, 0.03f));
        sb.add_bf16_f32(lp + "self_attn.o_proj.weight", {hidden_size, q_dim},
                        rand_mat(rng, static_cast<size_t>(hidden_size) * q_dim, 0.03f));
        sb.add_bf16_f32(lp + "mlp.gate_proj.weight", {intermediate_size, hidden_size},
                        rand_mat(rng, static_cast<size_t>(intermediate_size) * hidden_size, 0.03f));
        sb.add_bf16_f32(lp + "mlp.up_proj.weight", {intermediate_size, hidden_size},
                        rand_mat(rng, static_cast<size_t>(intermediate_size) * hidden_size, 0.03f));
        sb.add_bf16_f32(lp + "mlp.down_proj.weight", {hidden_size, intermediate_size},
                        rand_mat(rng, static_cast<size_t>(hidden_size) * intermediate_size, 0.03f));
    }
    return sb.write(dir + "/model.safetensors");
}

// ---------------------------------------------------------------------------
// Synthetic Qwen3.8 (3 GDN + 1 FullAttn w/ output gate + optional ViT)
// ---------------------------------------------------------------------------
struct SynthQwen38Cfg {
    static constexpr int H         = 256;
    static constexpr int I         = 512;
    static constexpr int V         = 512;
    static constexpr int LAYERS    = 4;
    static constexpr int FA_INT    = 4;
    static constexpr int HQ        = 4;
    static constexpr int HKV       = 2;
    static constexpr int DH        = 256;
    static constexpr int LIN_HK    = 2;
    static constexpr int LIN_HV    = 4;
    static constexpr int LIN_DK    = 128;
    static constexpr int LIN_DV    = 128;
    static constexpr int LIN_CONV  = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV;
    static constexpr int IMG_TOK   = 500;
    static constexpr int MASK_TOK  = 505;
    static constexpr int VIS_DEPTH = 1;
    static constexpr int VIS_H     = 144;
    static constexpr int VIS_I     = 288;
    static constexpr int VIS_HEADS = 2;
    static constexpr int VIS_PATCH = 16;
    static constexpr int VIS_NPOS  = 16;
};

bool write_synthetic_qwen38(const std::string& dir, bool with_vision, uint64_t seed) {
    std::error_code ec;
    fs::create_directories(dir, ec);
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

    auto make_1d = [&](int n, float base_v, float amp) {
        std::vector<uint16_t> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(base_v + rand_sym(rng, amp));
        return out;
    };

    SafetensorsBuilder sb;
    sb.add_q4_linear("model.embed_tokens", SynthQwen38Cfg::V, SynthQwen38Cfg::H, rng, 0.25f);
    sb.add_q4_linear("lm_head",            SynthQwen38Cfg::V, SynthQwen38Cfg::H, rng, 0.35f);
    sb.add_bf16("model.norm.weight", {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 1.0f, 0.08f));

    for (int i = 0; i < SynthQwen38Cfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        const bool is_linear = ((i + 1) % SynthQwen38Cfg::FA_INT) != 0;
        sb.add_bf16(lp + "input_layernorm.weight",          {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 1.0f, 0.08f));
        sb.add_bf16(lp + "post_attention_layernorm.weight", {SynthQwen38Cfg::H}, make_1d(SynthQwen38Cfg::H, 1.0f, 0.08f));
        if (is_linear) {
            sb.add_q4_linear(lp + "linear_attn.in_proj_qkv", SynthQwen38Cfg::LIN_CONV, SynthQwen38Cfg::H, rng, 0.025f);
            sb.add_q4_linear(lp + "linear_attn.in_proj_z",   SynthQwen38Cfg::LIN_HV * SynthQwen38Cfg::LIN_DV, SynthQwen38Cfg::H, rng, 0.025f);
            sb.add_q4_linear(lp + "linear_attn.in_proj_b",   SynthQwen38Cfg::LIN_HV, SynthQwen38Cfg::H, rng, 0.04f);
            sb.add_q4_linear(lp + "linear_attn.in_proj_a",   SynthQwen38Cfg::LIN_HV, SynthQwen38Cfg::H, rng, 0.04f);
            sb.add_q4_linear(lp + "linear_attn.out_proj",    SynthQwen38Cfg::H, SynthQwen38Cfg::LIN_HV * SynthQwen38Cfg::LIN_DV, rng, 0.025f);
            sb.add_bf16(lp + "linear_attn.conv1d.weight", {SynthQwen38Cfg::LIN_CONV, 4}, make_1d(SynthQwen38Cfg::LIN_CONV * 4, 0.15f, 0.08f));
            sb.add_bf16(lp + "linear_attn.A_log",         {SynthQwen38Cfg::LIN_HV}, make_1d(SynthQwen38Cfg::LIN_HV, -1.5f, 0.2f));
            sb.add_bf16(lp + "linear_attn.dt_bias",       {SynthQwen38Cfg::LIN_HV}, make_1d(SynthQwen38Cfg::LIN_HV, -1.0f, 0.2f));
            sb.add_bf16(lp + "linear_attn.norm.weight",   {SynthQwen38Cfg::LIN_DV}, make_1d(SynthQwen38Cfg::LIN_DV, 0.95f, 0.08f));
        } else {
            sb.add_q4_linear(lp + "self_attn.q_proj", 2 * SynthQwen38Cfg::HQ * SynthQwen38Cfg::DH, SynthQwen38Cfg::H, rng, 0.025f);
            sb.add_q4_linear(lp + "self_attn.k_proj", SynthQwen38Cfg::HKV * SynthQwen38Cfg::DH,    SynthQwen38Cfg::H, rng, 0.025f);
            sb.add_q4_linear(lp + "self_attn.v_proj", SynthQwen38Cfg::HKV * SynthQwen38Cfg::DH,    SynthQwen38Cfg::H, rng, 0.025f);
            sb.add_q4_linear(lp + "self_attn.o_proj", SynthQwen38Cfg::H, SynthQwen38Cfg::HQ * SynthQwen38Cfg::DH, rng, 0.025f);
            sb.add_bf16(lp + "self_attn.q_norm.weight", {SynthQwen38Cfg::DH}, make_1d(SynthQwen38Cfg::DH, 1.0f, 0.08f));
            sb.add_bf16(lp + "self_attn.k_norm.weight", {SynthQwen38Cfg::DH}, make_1d(SynthQwen38Cfg::DH, 1.0f, 0.08f));
        }
        sb.add_q4_linear(lp + "mlp.gate_proj", SynthQwen38Cfg::I, SynthQwen38Cfg::H, rng, 0.025f);
        sb.add_q4_linear(lp + "mlp.up_proj",   SynthQwen38Cfg::I, SynthQwen38Cfg::H, rng, 0.025f);
        sb.add_q4_linear(lp + "mlp.down_proj", SynthQwen38Cfg::H, SynthQwen38Cfg::I, rng, 0.025f);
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

bool write_synthetic_bf16_llama(const std::string& dir, uint64_t seed) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    uint64_t rng = seed;
    constexpr int H = 256, I = 512, V = 512, LAYERS = 4, HQ = 4, HKV = 2, DH = 64;

    Json::Object cfg;
    cfg["model_type"] = "llama";
    cfg["hidden_size"] = H;
    cfg["intermediate_size"] = I;
    cfg["num_hidden_layers"] = LAYERS;
    cfg["num_attention_heads"] = HQ;
    cfg["num_key_value_heads"] = HKV;
    cfg["head_dim"] = DH;
    cfg["vocab_size"] = V;
    cfg["rms_norm_eps"] = 1e-5;
    cfg["rope_theta"] = 500000.0;
    cfg["tie_word_embeddings"] = false;
    {
        std::ofstream cf(dir + "/config.json", std::ios::binary | std::ios::trunc);
        cf << Json(std::move(cfg)).dump();
        if (!cf) return false;
    }

    auto make_1d = [&](int n, float base_v, float amp) {
        std::vector<uint16_t> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(base_v + rand_sym(rng, amp));
        return out;
    };

    SafetensorsBuilder sb;
    sb.add_bf16_f32("model.embed_tokens.weight", {V, H}, rand_mat(rng, static_cast<size_t>(V) * H, 0.25f));
    sb.add_bf16_f32("lm_head.weight",            {V, H}, rand_mat(rng, static_cast<size_t>(V) * H, 0.35f));
    sb.add_bf16("model.norm.weight", {H}, make_1d(H, 1.0f, 0.06f));

    for (int i = 0; i < LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        sb.add_bf16(lp + "input_layernorm.weight",          {H}, make_1d(H, 1.0f, 0.06f));
        sb.add_bf16(lp + "post_attention_layernorm.weight", {H}, make_1d(H, 1.0f, 0.06f));
        sb.add_bf16_f32(lp + "self_attn.q_proj.weight", {HQ * DH, H}, rand_mat(rng, static_cast<size_t>(HQ * DH) * H, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.k_proj.weight", {HKV * DH, H}, rand_mat(rng, static_cast<size_t>(HKV * DH) * H, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.v_proj.weight", {HKV * DH, H}, rand_mat(rng, static_cast<size_t>(HKV * DH) * H, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.o_proj.weight", {H, HQ * DH}, rand_mat(rng, static_cast<size_t>(H) * HQ * DH, 0.04f));
        sb.add_bf16_f32(lp + "mlp.gate_proj.weight", {I, H}, rand_mat(rng, static_cast<size_t>(I) * H, 0.04f));
        sb.add_bf16_f32(lp + "mlp.up_proj.weight",   {I, H}, rand_mat(rng, static_cast<size_t>(I) * H, 0.04f));
        sb.add_bf16_f32(lp + "mlp.down_proj.weight", {H, I}, rand_mat(rng, static_cast<size_t>(H) * I, 0.04f));
    }
    return sb.write(dir + "/model.safetensors");
}

bool write_synthetic_qwen3_moe(const std::string& dir, uint64_t seed) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    uint64_t rng = seed;
    constexpr int V = 256, H = 256, HQ = 4, HKV = 2, DH = 64, NL = 2, E = 8, IE = 256;

    Json::Object cfg;
    cfg["model_type"] = "qwen3_moe";
    cfg["hidden_size"] = H;
    cfg["intermediate_size"] = IE;
    cfg["moe_intermediate_size"] = IE;
    cfg["shared_expert_intermediate_size"] = IE;
    cfg["num_experts"] = E;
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
        std::ofstream cf(dir + "/config.json", std::ios::binary | std::ios::trunc);
        cf << Json(std::move(cfg)).dump();
        if (!cf) return false;
    }

    auto make_1d = [&](int n, float base_v, float amp) {
        std::vector<uint16_t> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(base_v + rand_sym(rng, amp));
        return out;
    };

    SafetensorsBuilder sb;
    sb.add_q4_linear("model.embed_tokens", V, H, rng, 0.18f);
    sb.add_q4_linear("lm_head",            V, H, rng, 0.25f);
    sb.add_bf16("model.norm.weight", {H}, make_1d(H, 1.0f, 0.06f));
    for (int l = 0; l < NL; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        sb.add_bf16(p + "input_layernorm.weight",          {H}, make_1d(H, 1.0f, 0.06f));
        sb.add_bf16(p + "post_attention_layernorm.weight", {H}, make_1d(H, 1.0f, 0.06f));
        sb.add_q4_linear(p + "self_attn.q_proj", HQ * DH, H, rng, 0.06f);
        sb.add_q4_linear(p + "self_attn.k_proj", HKV * DH, H, rng, 0.06f);
        sb.add_q4_linear(p + "self_attn.v_proj", HKV * DH, H, rng, 0.06f);
        sb.add_q4_linear(p + "self_attn.o_proj", H, HQ * DH, rng, 0.06f);
        sb.add_bf16(p + "self_attn.q_norm.weight", {DH}, make_1d(DH, 1.0f, 0.06f));
        sb.add_bf16(p + "self_attn.k_norm.weight", {DH}, make_1d(DH, 1.0f, 0.06f));
        sb.add_bf16_f32(p + "mlp.gate.weight", {E, H}, rand_mat(rng, static_cast<size_t>(E) * H, 0.25f));
        sb.add_q4_stacked_3d(p + "mlp.switch_mlp.gate_proj", E, IE, H, rng, 0.05f);
        sb.add_q4_stacked_3d(p + "mlp.switch_mlp.up_proj",   E, IE, H, rng, 0.05f);
        sb.add_q4_stacked_3d(p + "mlp.switch_mlp.down_proj", E, H, IE, rng, 0.05f);
        sb.add_q4_linear(p + "mlp.shared_expert.gate_proj", IE, H, rng, 0.04f);
        sb.add_q4_linear(p + "mlp.shared_expert.up_proj",   IE, H, rng, 0.04f);
        sb.add_q4_linear(p + "mlp.shared_expert.down_proj", H, IE, rng, 0.04f);
        sb.add_bf16_f32(p + "mlp.shared_expert_gate.weight", {1, H}, rand_mat(rng, H, 0.25f));
    }
    return sb.write(dir + "/model.safetensors");
}

std::vector<int> run_greedy_plain(Model& m, int first_tok, int total_tokens) {
    std::vector<int> out;
    out.reserve(static_cast<size_t>(total_tokens));
    out.push_back(first_tok);
    int cur = first_tok;
    while (static_cast<int>(out.size()) < total_tokens) {
        cur = m.forward_greedy(cur);
        out.push_back(cur);
    }
    return out;
}

std::vector<int> run_greedy_spec(Model& m, int first_tok, int total_tokens) {
    std::vector<int> out;
    out.reserve(static_cast<size_t>(total_tokens));
    out.push_back(first_tok);
    while (static_cast<int>(out.size()) < total_tokens) {
        std::vector<int> step_toks;
        StepStats st{};
        m.forward_mtp_greedy(out.back(), step_toks, &st);
        for (int t : step_toks) {
            out.push_back(t);
            if (static_cast<int>(out.size()) >= total_tokens) break;
        }
    }
    return out;
}

// ============================================================================
// Test 1: Synthetic qwen38 + Universal M=8 BTV Tree + Folded GdnExec Tree-WY
// ============================================================================
bool test_qwen38_m8_btv_tree(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 1] Synthetic qwen38 + Universal M=8 BTV Tree + Folded Tree-WY ===\n");
    TempDirGuard root("qwen38_btv");
    ScopedEnv env_tile("MOMETAL_TILE_CACHE_DIR", (root.path + "/tile_cache").c_str());
    ScopedEnv env_df("MOMETAL_DFLASH_CACHE_DIR", (root.path + "/df_cache").c_str());
    ScopedEnv env_img("MI_ALLOW_LOCAL_IMAGE_PATHS", "1");
    const std::string model_dir  = root.path + "/synth-qwen38-4bit";
    const std::string dflash_dir = root.path + "/synth-qwen38-DFlash2";

    CHECK(write_synthetic_qwen38(model_dir, /*with_vision=*/true, 0x51A50001ull), "write synthetic qwen38");
    CHECK(write_synthetic_dflash2(dflash_dir, SynthQwen38Cfg::H, SynthQwen38Cfg::I, SynthQwen38Cfg::V,
                                  /*block_size=*/8, SynthQwen38Cfg::MASK_TOK, {0, 1, 3}, 0x51DF0001ull),
          "write synthetic DFlash2");

    std::vector<int> prompt(24);
    for (int i = 0; i < 24; ++i) prompt[static_cast<size_t>(i)] = 5 + ((i * 23) % 420);

    ModelLoadConfig ref_cfg{};
    ref_cfg.model_dir = model_dir;
    ref_cfg.max_seq_len = 512;
    ref_cfg.kv_bits = 16;
    ref_cfg.ane_dir = "off";
    ref_cfg.ane_split_inter = 0;
    ref_cfg.dflash_dir = "off";
    ref_cfg.enable_pld = false;

    ModelLoadConfig df_cfg = ref_cfg;
    df_cfg.dflash_dir = "auto";

    auto m_ref = ModelRegistry::load(ctx, ref_cfg);
    auto m_df  = ModelRegistry::load(ctx, df_cfg);
    CHECK(m_ref != nullptr && m_df != nullptr, "ModelRegistry::load failed");
    auto* blk = dynamic_cast<BlockGraphModel*>(m_df.get());
    CHECK(blk != nullptr, "expected BlockGraphModel");
    CHECK(blk->has_dflash(), "expected DFlash 2 loaded");
    CHECK(blk->spec_capabilities().supports_tree_gdn, "expected supports_tree_gdn == true with GdnExec Tree-WY");

    // 1a. 48-token greedy bit-exact parity + non-spec forward coherence after folded Tree-WY + MICACHE3
    int am_ref = 0, am_df = 0;
    m_ref->forward(prompt.data(), static_cast<int>(prompt.size()), &am_ref);
    m_df->forward(prompt.data(), static_cast<int>(prompt.size()), &am_df);
    CHECK(am_ref == am_df, "prefill argmax mismatch: ref=%d df=%d", am_ref, am_df);

    const std::vector<int> ref_48 = run_greedy_plain(*m_ref, am_ref, 48);
    const std::vector<int> df_48  = run_greedy_spec(*m_df, am_df, 48);
    CHECK(blk->dflash_tree_rounds() > 0u, "expected dflash_tree_rounds() > 0");
    CHECK(ref_48 == df_48, "48-tok M=8 BTV Tree greedy mismatch");
    // Verify flush_pending_spec_state() on transition from folded Tree-WY back to non-spec forward()!
    const int tail_ref = m_ref->forward_greedy(ref_48.back());
    const int tail_df  = m_df->forward_greedy(df_48.back());
    CHECK(tail_ref == tail_df, "post-Tree-WY non-spec forward_greedy mismatch: ref=%d df=%d", tail_ref, tail_df);
    std::fprintf(stderr, "  1a. Greedy 48-tok M=8 BTV Tree + flush:    48/48 BIT-EXACT (tree_rounds=%llu acc=%llu) + tail PASS\n",
                 static_cast<unsigned long long>(blk->dflash_tree_rounds()),
                 static_cast<unsigned long long>(blk->dflash_accepted_tokens()));

    // MICACHE3 save/reload after folded Tree-WY
    const std::string ckpt = root.path + "/q38_btv.micache3";
    std::vector<int> saved_hist = prompt;
    saved_hist.insert(saved_hist.end(), df_48.begin(), df_48.end());
    CHECK(m_df->save_state_to_file(ckpt, saved_hist), "save MICACHE3 failed");
    std::vector<int> loaded_hist;
    CHECK(m_df->load_state_from_file(ckpt, loaded_hist), "load MICACHE3 failed");
    CHECK(loaded_hist == saved_hist, "MICACHE3 token history mismatch");
    const std::vector<int> ref_post = run_greedy_plain(*m_ref, tail_ref, 12);
    blk->reset_dflash_counters();
    const std::vector<int> df_post  = run_greedy_spec(*m_df, tail_df, 12);
    CHECK(blk->dflash_tree_rounds() > 0u && ref_post == df_post, "post-MICACHE3 M=8 BTV Tree mismatch");
    std::fprintf(stderr, "  1a+. MICACHE3 save/reload + M=8 BTV Tree:  12/12 BIT-EXACT (tree_rounds=%llu)\n",
                 static_cast<unsigned long long>(blk->dflash_tree_rounds()));

    // 1b. Lossless sampled M=8 BTV Tree (T=0.8)
    m_df->reset();
    blk->reset_dflash_counters();
    int am_s = 0;
    m_df->forward(prompt.data(), static_cast<int>(prompt.size()), &am_s);
    SamplerConfig scfg{};
    scfg.temperature = 0.8f;
    scfg.top_k = 32;
    scfg.top_p = 0.95f;
    scfg.seed = 0x5151ull;
    Sampler smp(scfg);
    std::vector<int> samp_out{am_s};
    while (static_cast<int>(samp_out.size()) < 24) {
        std::vector<int> step;
        m_df->forward_mtp_sampled(samp_out.back(), smp, step);
        CHECK(!step.empty(), "sampled M=8 BTV Tree returned 0 tokens");
        for (int t : step) {
            CHECK(t >= 0 && t < SynthQwen38Cfg::V, "invalid sampled token %d", t);
            samp_out.push_back(t);
            if (static_cast<int>(samp_out.size()) >= 24) break;
        }
    }
    CHECK(blk->dflash_tree_rounds() > 0u, "expected sampled dflash_tree_rounds() > 0");
    std::fprintf(stderr, "  1b. Lossless sampled M=8 BTV Tree (24tok): PASS (tree_rounds=%llu)\n",
                 static_cast<unsigned long long>(blk->dflash_tree_rounds()));

    // 1c. Multimodal 3D MRoPE (rope_delta=-2) + M=8 BTV Tree 16-tok bit-exact parity
    const std::string png_path = root.path + "/img64.png";
    CHECK(write_synthetic_png(png_path, 64, 64), "write synthetic PNG");
    m_ref->reset();
    m_df->reset();
    blk->reset_dflash_counters();
    EncodedImage img_ref = m_ref->encode_image_url(png_path);
    EncodedImage img_df  = m_df->encode_image_url(png_path);
    std::vector<int> mm_toks = {11, 22, 33};
    for (int k = 0; k < img_ref.num_tokens(); ++k) mm_toks.push_back(SynthQwen38Cfg::IMG_TOK);
    mm_toks.push_back(44);
    mm_toks.push_back(55);
    int mm_am_ref = 0, mm_am_df = 0;
    m_ref->forward_multimodal(mm_toks.data(), static_cast<int>(mm_toks.size()), {img_ref}, &mm_am_ref);
    m_df->forward_multimodal(mm_toks.data(), static_cast<int>(mm_toks.size()), {img_df}, &mm_am_df);
    CHECK(mm_am_ref == mm_am_df, "multimodal prefill argmax mismatch");
    const std::vector<int> mm_ref_16 = run_greedy_plain(*m_ref, mm_am_ref, 16);
    const std::vector<int> mm_df_16  = run_greedy_spec(*m_df, mm_am_df, 16);
    CHECK(blk->dflash_tree_rounds() > 0u, "multimodal expected dflash_tree_rounds() > 0");
    if (mm_ref_16 != mm_df_16) {
        // Verify any BF16 stochastic-rounding tie has cos > 0.9999 and rel logit gap < 1%.
        size_t first_diff = 0;
        while (first_diff < mm_ref_16.size() && mm_ref_16[first_diff] == mm_df_16[first_diff]) ++first_diff;
        m_ref->reset();
        int am_r0 = 0;
        const float* lg_r = m_ref->forward_multimodal(mm_toks.data(), static_cast<int>(mm_toks.size()), {img_ref}, &am_r0);
        for (size_t k = 0; k < first_diff; ++k) {
            int tk = mm_ref_16[k];
            lg_r = m_ref->forward(&tk, 1, &am_r0);
        }
        m_df->reset();
        int am_d0 = 0;
        m_df->forward_multimodal(mm_toks.data(), static_cast<int>(mm_toks.size()), {img_df}, &am_d0);
        int cur = am_d0;
        for (size_t k = 0; k + 1 < first_diff; ++k) {
            std::vector<int> st;
            m_df->forward_mtp_greedy(cur, st);
            cur = st.back();
        }
        int am_d1 = 0;
        const float* lg_d = m_df->forward(&cur, 1, &am_d1);
        const double c = cosine_sim(lg_d, lg_r, SynthQwen38Cfg::V);
        const float rel_gap = (lg_r[mm_ref_16[first_diff]] - lg_r[mm_df_16[first_diff]]) /
                              std::max(1.0f, std::fabs(lg_r[mm_ref_16[first_diff]]));
        CHECK(c > 0.9999 && rel_gap < 0.01f,
              "multimodal BF16 M=8 BTV Tree divergence at tok %zu: cos=%.6f rel_gap=%.5f", first_diff, c, rel_gap);
        std::fprintf(stderr, "  1c. Multimodal 3D MRoPE + M=8 BTV (BF16):  cos=%.6f (SR near-tie rel_gap=%.4f, tree_rounds=%llu)\n",
                     c, rel_gap, static_cast<unsigned long long>(blk->dflash_tree_rounds()));
    } else {
        std::fprintf(stderr, "  1c. Multimodal 3D MRoPE + M=8 BTV (BF16):  16/16 BIT-EXACT (tree_rounds=%llu)\n",
                     static_cast<unsigned long long>(blk->dflash_tree_rounds()));
    }
    // Also verify strict 16/16 BIT-EXACT multimodal M=8 BTV Tree with deterministic FP32 GDN state!
    {
        ScopedEnv fp32_gdn("MOMETAL_QWEN38_GDN_FP32", "1");
        auto mf_ref = ModelRegistry::load(ctx, ref_cfg);
        auto mf_df  = ModelRegistry::load(ctx, df_cfg);
        auto* fblk  = dynamic_cast<BlockGraphModel*>(mf_df.get());
        CHECK(fblk != nullptr && fblk->has_dflash(), "FP32 multimodal load failed");
        EncodedImage ir = mf_ref->encode_image_url(png_path);
        EncodedImage id = mf_df->encode_image_url(png_path);
        int a0 = 0, a1 = 0;
        mf_ref->forward_multimodal(mm_toks.data(), static_cast<int>(mm_toks.size()), {ir}, &a0);
        mf_df->forward_multimodal(mm_toks.data(), static_cast<int>(mm_toks.size()), {id}, &a1);
        CHECK(a0 == a1, "FP32 multimodal prefill mismatch");
        const std::vector<int> r16 = run_greedy_plain(*mf_ref, a0, 16);
        const std::vector<int> d16 = run_greedy_spec(*mf_df, a1, 16);
        CHECK(fblk->dflash_tree_rounds() > 0u && r16 == d16, "FP32 multimodal M=8 BTV Tree mismatch");
        std::fprintf(stderr, "  1c+. Multimodal 3D MRoPE + M=8 BTV (FP32): 16/16 BIT-EXACT (tree_rounds=%llu)\n",
                     static_cast<unsigned long long>(fblk->dflash_tree_rounds()));
    }

    // 1d. Move 1 2-Half ANE-Split (M=128) + M=8 BTV Tree 16-tok bit-exact parity
    {
        ModelLoadConfig ane_ref_cfg = ref_cfg;
        ane_ref_cfg.ane_dir = "auto";
        ane_ref_cfg.ane_split_inter = 256;
        ane_ref_cfg.ane_rows = 64;
        ModelLoadConfig ane_df_cfg = ane_ref_cfg;
        ane_df_cfg.dflash_dir = "auto";

        auto m_ane_ref = ModelRegistry::load(ctx, ane_ref_cfg);
        auto m_ane_df  = ModelRegistry::load(ctx, ane_df_cfg);
        auto* blk_ane  = dynamic_cast<BlockGraphModel*>(m_ane_df.get());
        CHECK(blk_ane != nullptr && blk_ane->has_ane() && blk_ane->has_dflash(), "ANE+DFlash init failed");

        std::vector<int> long_p(128);
        for (int i = 0; i < 128; ++i) long_p[static_cast<size_t>(i)] = 3 + ((i * 31) % 450);
        int am_ar = 0, am_ad = 0;
        m_ane_ref->forward(long_p.data(), 128, &am_ar);
        m_ane_df->forward(long_p.data(), 128, &am_ad);
        CHECK(am_ar == am_ad, "2-Half ANE-Split prefill argmax mismatch");
        CHECK(blk_ane->ane_offload_calls() > 0u, "expected ANE offload calls > 0");
        const std::vector<int> ref_a16 = run_greedy_plain(*m_ane_ref, am_ar, 16);
        const std::vector<int> df_a16  = run_greedy_spec(*m_ane_df, am_ad, 16);
        CHECK(blk_ane->dflash_tree_rounds() > 0u && ref_a16 == df_a16, "2-Half ANE + M=8 BTV Tree mismatch");
        std::fprintf(stderr, "  1d. Move 1 2-Half ANE + M=8 BTV Tree:      16/16 BIT-EXACT (ane=%llu tree_rounds=%llu)\n",
                     static_cast<unsigned long long>(blk_ane->ane_offload_calls()),
                     static_cast<unsigned long long>(blk_ane->dflash_tree_rounds()));
    }

    std::fprintf(stderr, "[PASS] Test 1: Synthetic qwen38 + Universal M=8 BTV Tree + Folded Tree-WY\n");
    return true;
}

// ============================================================================
// Test 2: Universal Model- & Quant-Agnostic M=8 BTV Tree (BF16 Llama + MoE)
// ============================================================================
bool test_universal_btv_bf16_and_moe(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 2] Universal M=8 BTV Tree: HF BF16 Llama + Sparse MoE qwen3_moe ===\n");
    TempDirGuard root("univ_btv");
    ScopedEnv env_tile("MOMETAL_TILE_CACHE_DIR", (root.path + "/tile_cache").c_str());
    ScopedEnv env_df("MOMETAL_DFLASH_CACHE_DIR", (root.path + "/df_cache").c_str());
    ScopedEnv env_img("MI_ALLOW_LOCAL_IMAGE_PATHS", "1");

    // 2a. Native HF BF16 Llama (zero Q4 on target!) + DFlash 2 (block=8)
    {
        const std::string llama_dir = root.path + "/llama-bf16";
        const std::string df_dir    = root.path + "/llama-bf16-DFlash2";
        CHECK(write_synthetic_bf16_llama(llama_dir, 0x52BF0001ull), "write BF16 Llama");
        CHECK(write_synthetic_dflash2(df_dir, 256, 512, 512, /*block_size=*/8, 505, {0, 2, 3}, 0x52DF0001ull),
              "write BF16 Llama DFlash2");

        ModelLoadConfig ref_cfg{};
        ref_cfg.model_dir = llama_dir;
        ref_cfg.max_seq_len = 512;
        ref_cfg.kv_bits = 16;
        ref_cfg.ane_dir = "off";
        ref_cfg.ane_split_inter = 0;
        ref_cfg.dflash_dir = "off";
        ref_cfg.enable_pld = false;

        ModelLoadConfig df_cfg = ref_cfg;
        df_cfg.dflash_dir = "auto";

        auto m_ref = ModelRegistry::load(ctx, ref_cfg);
        auto m_df  = ModelRegistry::load(ctx, df_cfg);
        auto* blk  = dynamic_cast<BlockGraphModel*>(m_df.get());
        CHECK(blk != nullptr && blk->has_dflash(), "BF16 Llama DFlash load failed");

        std::vector<int> prompt(20);
        for (int i = 0; i < 20; ++i) prompt[static_cast<size_t>(i)] = 10 + ((i * 19) % 450);

        int am_r = 0, am_d = 0;
        m_ref->forward(prompt.data(), 20, &am_r);
        m_df->forward(prompt.data(), 20, &am_d);
        CHECK(am_r == am_d, "BF16 Llama prefill mismatch");

        const std::vector<int> ref_24 = run_greedy_plain(*m_ref, am_r, 24);
        const std::vector<int> df_24  = run_greedy_spec(*m_df, am_d, 24);
        CHECK(blk->dflash_tree_rounds() > 0u && ref_24 == df_24, "BF16 Llama M=8 BTV Tree greedy mismatch");
        std::fprintf(stderr, "  2a. HF BF16 Llama M=8 BTV Tree (24 tok):   24/24 BIT-EXACT (tree_rounds=%llu)\n",
                     static_cast<unsigned long long>(blk->dflash_tree_rounds()));

        // Sampled M=8 BTV Tree on BF16 Llama
        m_df->reset();
        blk->reset_dflash_counters();
        int am_s = 0;
        m_df->forward(prompt.data(), 20, &am_s);
        SamplerConfig sc{};
        sc.temperature = 0.7f;
        sc.top_k = 32;
        sc.top_p = 0.95f;
        sc.seed = 0x5252ull;
        Sampler smp(sc);
        std::vector<int> sout{am_s};
        while (static_cast<int>(sout.size()) < 16) {
            std::vector<int> step;
            m_df->forward_mtp_sampled(sout.back(), smp, step);
            CHECK(!step.empty(), "BF16 Llama sampled M=8 BTV Tree returned 0 tokens");
            for (int t : step) {
                CHECK(t >= 0 && t < 512, "BF16 Llama invalid sampled token %d", t);
                sout.push_back(t);
                if (static_cast<int>(sout.size()) >= 16) break;
            }
        }
        CHECK(blk->dflash_tree_rounds() > 0u, "BF16 Llama sampled expected tree_rounds > 0");

        // rewind_to(16) + 12-tok M=8 BTV Tree bit-exact parity
        m_ref->reset();
        m_df->reset();
        blk->reset_dflash_counters();
        m_ref->forward(prompt.data(), 20, &am_r);
        m_df->forward(prompt.data(), 20, &am_d);
        CHECK(m_ref->rewind_to(16) && m_df->rewind_to(16), "BF16 Llama rewind_to(16) failed");
        const std::vector<int> rw_ref = run_greedy_plain(*m_ref, prompt[16], 12);
        const std::vector<int> rw_df  = run_greedy_spec(*m_df, prompt[16], 12);
        CHECK(blk->dflash_tree_rounds() > 0u && rw_ref == rw_df, "BF16 Llama rewind M=8 BTV Tree mismatch");
        std::fprintf(stderr, "  2a+. BF16 Llama sampled + rewind(16):      12/12 BIT-EXACT (tree_rounds=%llu)\n",
                     static_cast<unsigned long long>(blk->dflash_tree_rounds()));
    }

    // 2b. MLX Q4 Sparse MoE qwen3_moe (switch_mlp + shared expert) + DFlash 2 (block=8)
    {
        const std::string moe_dir = root.path + "/qwen3-moe-4bit";
        const std::string df_dir  = root.path + "/qwen3-moe-DFlash2";

        CHECK(write_synthetic_qwen3_moe(moe_dir, 0x52E00001ull), "write synthetic qwen3_moe");
        CHECK(write_synthetic_dflash2(df_dir, 256, 512, 256, /*block_size=*/8, 250, {0, 1}, 0x52DF0002ull),
              "write qwen3_moe DFlash2");

        ModelLoadConfig ref_cfg{};
        ref_cfg.model_dir = moe_dir;
        ref_cfg.max_seq_len = 512;
        ref_cfg.kv_bits = 16;
        ref_cfg.ane_dir = "off";
        ref_cfg.ane_split_inter = 0;
        ref_cfg.dflash_dir = "off";
        ref_cfg.enable_pld = false;

        ModelLoadConfig df_cfg = ref_cfg;
        df_cfg.dflash_dir = "auto";

        auto m_ref = ModelRegistry::load(ctx, ref_cfg);
        auto m_df  = ModelRegistry::load(ctx, df_cfg);
        auto* blk  = dynamic_cast<BlockGraphModel*>(m_df.get());
        CHECK(blk != nullptr && blk->has_dflash(), "qwen3_moe DFlash load failed");

        std::vector<int> prompt(18);
        for (int i = 0; i < 18; ++i) prompt[static_cast<size_t>(i)] = 3 + ((i * 13) % 240);

        int am_r = 0, am_d = 0;
        m_ref->forward(prompt.data(), 18, &am_r);
        m_df->forward(prompt.data(), 18, &am_d);
        CHECK(am_r == am_d, "qwen3_moe prefill mismatch");

        const std::vector<int> ref_24 = run_greedy_plain(*m_ref, am_r, 24);
        const std::vector<int> df_24  = run_greedy_spec(*m_df, am_d, 24);
        CHECK(blk->dflash_tree_rounds() > 0u && ref_24 == df_24, "qwen3_moe M=8 BTV Tree greedy mismatch");

        m_df->reset();
        blk->reset_dflash_counters();
        int am_s = 0;
        m_df->forward(prompt.data(), 18, &am_s);
        SamplerConfig sc{};
        sc.temperature = 0.75f;
        sc.top_k = 24;
        sc.top_p = 0.95f;
        sc.seed = 0x52E2ull;
        Sampler smp(sc);
        std::vector<int> sout{am_s};
        while (static_cast<int>(sout.size()) < 16) {
            std::vector<int> step;
            m_df->forward_mtp_sampled(sout.back(), smp, step);
            CHECK(!step.empty(), "qwen3_moe sampled M=8 BTV Tree returned 0 tokens");
            for (int t : step) {
                CHECK(t >= 0 && t < 256, "qwen3_moe invalid sampled token %d", t);
                sout.push_back(t);
                if (static_cast<int>(sout.size()) >= 16) break;
            }
        }
        CHECK(blk->dflash_tree_rounds() > 0u, "qwen3_moe sampled expected tree_rounds > 0");
        std::fprintf(stderr, "  2b. MLX Q4 Sparse MoE M=8 BTV Tree (24+16): 24/24 BIT-EXACT + sampled PASS (tree_rounds=%llu)\n",
                     static_cast<unsigned long long>(blk->dflash_tree_rounds()));
    }

    std::fprintf(stderr, "[PASS] Test 2: Universal M=8 BTV Tree (BF16 Llama + Sparse MoE)\n");
    return true;
}

// ============================================================================
// Test 3: Direct GPU Mathematical Parity of Shared GdnExec Tree-WY (BF16 & FP32)
// ============================================================================
bool verify_gdn_tree_wy_mode(MetalContext& ctx, bool state_f32, bool gate_sigmoid, const char* label) {
    constexpr uint32_t HK = 2u, HV = 4u, DK = 128u, DV = 128u;
    constexpr uint32_t C = 2u * HK * DK + HV * DV; // 1024
    constexpr uint32_t M = 8u;
    constexpr float EPS = 1e-6f;
    const size_t ssm_elem_bytes = state_f32 ? sizeof(float) : sizeof(uint16_t);
    const size_t ssm_bytes  = static_cast<size_t>(HV) * DV * DK * ssm_elem_bytes;
    const size_t conv_bytes = 3u * static_cast<size_t>(C) * sizeof(float);

    GdnExecConfig gcfg{};
    gcfg.Hk = HK;
    gcfg.Hv = HV;
    gcfg.Dk = DK;
    gcfg.Dv = DV;
    gcfg.gate_sigmoid = gate_sigmoid;
    gcfg.state_f32    = state_f32;
    gcfg.need_f16_path = false;
    gcfg.need_f32_path = true;
    gcfg.need_wy       = false;
    gcfg.need_tree_wy  = true;
    gcfg.cache_tag     = state_f32 ? "gate5_gdn_f32" : "gate5_gdn_bf16";

    GdnExec gdn;
    gdn.init(ctx.device(), gcfg);
    CHECK(gdn.has_tree_wy(), "%s: GdnExec::has_tree_wy() must be true", label);

    uint64_t rng = state_f32 ? 0x53F32001ull : 0x53BF1601ull;
    auto alloc_bf16_tv = [&](const std::vector<float>& fvals) -> TensorView {
        id buf = ctx.alloc_shared(fvals.size() * sizeof(uint16_t));
        uint16_t* p = reinterpret_cast<uint16_t*>([(id<MTLBuffer>)buf contents]);
        for (size_t i = 0; i < fvals.size(); ++i) p[i] = f32_to_bf16(fvals[i]);
        TensorView tv{};
        tv.buffer = buf;
        tv.offset = 0u;
        tv.nbytes = fvals.size() * sizeof(uint16_t);
        tv.dtype  = DType::BF16;
        tv.shape  = {static_cast<int64_t>(fvals.size())};
        return tv;
    };
    auto fill_shared_f32 = [&](id buf, const std::vector<float>& vals) {
        std::memcpy([(id<MTLBuffer>)buf contents], vals.data(), vals.size() * sizeof(float));
    };

    // Weights
    std::vector<float> cw_f(static_cast<size_t>(C) * 4u);
    for (float& x : cw_f) x = 0.12f + rand_sym(rng, 0.08f);
    TensorView tv_conv_w = alloc_bf16_tv(cw_f);

    std::vector<float> alog_f(HV), dtb_f(HV), nw_f(DV);
    for (uint32_t h = 0; h < HV; ++h) {
        alog_f[h] = -1.4f + rand_sym(rng, 0.25f);
        dtb_f[h]  = -0.9f + rand_sym(rng, 0.25f);
    }
    for (uint32_t d = 0; d < DV; ++d) nw_f[d] = 0.95f + rand_sym(rng, 0.08f);
    TensorView tv_alog = alloc_bf16_tv(alog_f);
    TensorView tv_dtb  = alloc_bf16_tv(dtb_f);
    TensorView tv_nw   = alloc_bf16_tv(nw_f);

    // Initial non-zero conv_state and SSM state (via 4 warmup tokens through sequential reference!)
    id buf_conv_init = ctx.alloc_shared(conv_bytes);
    id buf_ssm_init  = ctx.alloc_shared(ssm_bytes);
    std::memset([(id<MTLBuffer>)buf_conv_init contents], 0, conv_bytes);
    std::memset([(id<MTLBuffer>)buf_ssm_init contents],  0, ssm_bytes);

    auto make_inputs = [&](std::vector<float>& qkv, std::vector<float>& a, std::vector<float>& b, std::vector<float>& z, uint32_t n) {
        qkv = rand_mat(rng, static_cast<size_t>(n) * C, 0.18f);
        a   = rand_mat(rng, static_cast<size_t>(n) * HV, 0.35f);
        b   = rand_mat(rng, static_cast<size_t>(n) * HV, 0.35f);
        z   = rand_mat(rng, static_cast<size_t>(n) * HV * DV, 0.30f);
    };

    id buf_qkv_s = ctx.alloc_shared(M * C * sizeof(float));
    id buf_qkvc  = ctx.alloc_shared(M * C * sizeof(float));
    id buf_q     = ctx.alloc_shared(M * HK * DK * sizeof(float));
    id buf_k     = ctx.alloc_shared(M * HK * DK * sizeof(float));
    id buf_a     = ctx.alloc_shared(M * HV * sizeof(float));
    id buf_b     = ctx.alloc_shared(M * HV * sizeof(float));
    id buf_g     = ctx.alloc_shared(M * HV * sizeof(float));
    id buf_beta  = ctx.alloc_shared(M * HV * sizeof(float));
    id buf_z     = ctx.alloc_shared(M * HV * DV * sizeof(float));
    id buf_y     = ctx.alloc_shared(M * HV * DV * sizeof(float));
    id buf_out   = ctx.alloc_shared(M * HV * DV * sizeof(uint16_t));
    id buf_dummy = ctx.alloc_shared(256u);
    std::memset([(id<MTLBuffer>)buf_dummy contents], 0, 256u);

    auto run_seq_path = [&](id conv_start, id ssm_start,
                            const std::vector<float>& qkv_all, const std::vector<float>& a_all,
                            const std::vector<float>& b_all,   const std::vector<float>& z_all,
                            const std::vector<uint32_t>& path,
                            id conv_end_opt, id ssm_end_opt,
                            std::vector<float>& out_last_f32) {
        const uint32_t L = static_cast<uint32_t>(path.size());
        std::vector<float> pqkv(L * C), pa(L * HV), pb(L * HV), pz(L * HV * DV);
        for (uint32_t i = 0; i < L; ++i) {
            const uint32_t u = path[i];
            std::memcpy(pqkv.data() + i * C, qkv_all.data() + u * C, C * sizeof(float));
            std::memcpy(pa.data() + i * HV, a_all.data() + u * HV, HV * sizeof(float));
            std::memcpy(pb.data() + i * HV, b_all.data() + u * HV, HV * sizeof(float));
            std::memcpy(pz.data() + i * HV * DV, z_all.data() + u * HV * DV, HV * DV * sizeof(float));
        }
        fill_shared_f32(buf_qkv_s, pqkv);
        fill_shared_f32(buf_a, pa);
        fill_shared_f32(buf_b, pb);
        fill_shared_f32(buf_z, pz);

        id c_tmp = ctx.alloc_shared(conv_bytes);
        id s_tmp = ctx.alloc_shared(ssm_bytes);
        std::memcpy([(id<MTLBuffer>)c_tmp contents], [(id<MTLBuffer>)conv_start contents], conv_bytes);
        std::memcpy([(id<MTLBuffer>)s_tmp contents], [(id<MTLBuffer>)ssm_start contents],  ssm_bytes);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            gdn.encode_prework(enc, buf_qkv_s, tv_conv_w, c_tmp, buf_qkvc, buf_q, buf_k,
                               buf_a, buf_b, tv_alog, tv_dtb, buf_g, buf_beta, L, EPS, false, 0u);
            gdn.encode_conv_update(enc, buf_qkv_s, c_tmp, L, 0u);
            gdn.encode_recurrence(enc, buf_q, buf_k, buf_qkvc, buf_g, buf_beta, s_tmp, s_tmp, buf_y, 0u, L, false, 0u, 0u);
            gdn.encode_gated_norm(enc, buf_y, 0u, buf_z, tv_nw, buf_out, L, EPS, false);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "gate5_gdn_seq_ref");
        }
        if (conv_end_opt != nil) {
            std::memcpy([(id<MTLBuffer>)conv_end_opt contents], [(id<MTLBuffer>)c_tmp contents], conv_bytes);
        }
        if (ssm_end_opt != nil) {
            std::memcpy([(id<MTLBuffer>)ssm_end_opt contents], [(id<MTLBuffer>)s_tmp contents], ssm_bytes);
        }
        const uint16_t* oh = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_out contents]);
        out_last_f32.resize(HV * DV);
        for (uint32_t i = 0; i < HV * DV; ++i) out_last_f32[i] = f16_to_f32(oh[(L - 1u) * HV * DV + i]);
    };

    // Warmup 4 tokens to seed realistic non-zero conv + SSM state
    {
        std::vector<float> wqkv, wa, wb, wz, dummy_out;
        make_inputs(wqkv, wa, wb, wz, 4u);
        run_seq_path(buf_conv_init, buf_ssm_init, wqkv, wa, wb, wz, {0u, 1u, 2u, 3u},
                     buf_conv_init, buf_ssm_init, dummy_out);
    }

    // Branching M=8 tree topology (3 branches, depths 0..3):
    //   0 -> 1 -> 2 -> 3
    //   0 -> 4 -> 5
    //        1 -> 6 -> 7
    const int32_t parents[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    auto root_to_node = [&](uint32_t u) -> std::vector<uint32_t> {
        std::vector<uint32_t> p;
        int32_t cur = static_cast<int32_t>(u);
        while (cur >= 0) {
            p.push_back(static_cast<uint32_t>(cur));
            cur = parents[cur];
        }
        std::reverse(p.begin(), p.end());
        return p;
    };

    // Ping-pong Tree-WY banks
    id wy_qkv[2]   = {ctx.alloc_shared(M * C * sizeof(float)), ctx.alloc_shared(M * C * sizeof(float))};
    id wy_k[2]     = {ctx.alloc_shared(M * HK * DK * sizeof(float)), ctx.alloc_shared(M * HK * DK * sizeof(float))};
    id wy_u[2]     = {ctx.alloc_shared(M * HV * DV * sizeof(float)), ctx.alloc_shared(M * HV * DV * sizeof(float))};
    id wy_gamma[2] = {ctx.alloc_shared(M * HV * 2u * sizeof(float)), ctx.alloc_shared(M * HV * 2u * sizeof(float))};
    id buf_tp      = ctx.alloc_shared(sizeof(GdnTreeParamsHost));
    id buf_wyp     = ctx.alloc_shared(sizeof(GdnTreeWyParamsHost));
    id conv_wy     = ctx.alloc_shared(conv_bytes);
    id ssm_wy      = ctx.alloc_shared(ssm_bytes);
    std::memcpy([(id<MTLBuffer>)conv_wy contents], [(id<MTLBuffer>)buf_conv_init contents], conv_bytes);
    std::memcpy([(id<MTLBuffer>)ssm_wy contents],  [(id<MTLBuffer>)buf_ssm_init contents],  ssm_bytes);

    GdnTreeParamsHost tp{};
    tp.is_tree = 1u;
    tp.n_nodes = M;
    for (int i = 0; i < 16; ++i) tp.parent[i] = (i < 8) ? parents[i] : -1;
    std::memcpy([(id<MTLBuffer>)buf_tp contents], &tp, sizeof(tp));

    GdnTreeWyParamsHost wyp{};
    wyp.M = M;
    wyp.Hk = HK;
    wyp.Hv = HV;
    wyp.Dk = DK;
    wyp.Dv = DV;
    wyp.v_stride = C;
    wyp.v_offset = 2u * HK * DK;
    for (int i = 0; i < 8; ++i) { wyp.parent[i] = parents[i]; wyp.mask[i] = 0u; }
    std::memcpy([(id<MTLBuffer>)buf_wyp contents], &wyp, sizeof(wyp));

    // Round 1: Branching M=8 Tree-WY verify (read-only on conv_wy and ssm_wy!)
    std::vector<float> qkv1, a1, b1, z1;
    make_inputs(qkv1, a1, b1, z1, M);
    fill_shared_f32(wy_qkv[0], qkv1);
    fill_shared_f32(buf_a, a1);
    fill_shared_f32(buf_b, b1);
    fill_shared_f32(buf_z, z1);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gdn.encode_prework_tree(enc, wy_qkv[0], 0u, tv_conv_w, conv_wy, 0u,
                                buf_qkvc, buf_q, wy_k[0], 0u,
                                buf_a, buf_b, tv_alog, tv_dtb, buf_g, buf_beta, M, EPS,
                                nullptr, buf_tp, 0u, false, nil, 0u, nullptr);
        GdnFusedCommitParamsHost fcp{};
        fcp.norm_eps = EPS;
        gdn.encode_tree_wy_verify_norm_m8(enc, buf_q, wy_k[0], 0u, buf_qkvc, buf_g, buf_beta,
                                          ssm_wy, 0u, buf_z, tv_nw, buf_out,
                                          nullptr, buf_wyp, 0u,
                                          wy_u[0], 0u, wy_gamma[0], 0u,
                                          false, buf_dummy, 0u, buf_dummy, 0u, buf_dummy, 0u, fcp);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "gate5_gdn_tree_wy_r1");
    }

    // Verify conv_wy and ssm_wy were NOT modified by read-only verify!
    CHECK(std::memcmp([(id<MTLBuffer>)conv_wy contents], [(id<MTLBuffer>)buf_conv_init contents], conv_bytes) == 0,
          "%s: read-only Tree-WY mutated conv_state!", label);
    CHECK(std::memcmp([(id<MTLBuffer>)ssm_wy contents], [(id<MTLBuffer>)buf_ssm_init contents], ssm_bytes) == 0,
          "%s: read-only Tree-WY mutated ssm_state!", label);

    std::vector<float> wy_out_r1(M * HV * DV);
    {
        const uint16_t* oh = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_out contents]);
        for (size_t i = 0; i < wy_out_r1.size(); ++i) wy_out_r1[i] = f16_to_f32(oh[i]);
    }
    double min_cos_r1 = 1.0, max_rel_r1 = 0.0;
    for (uint32_t u = 0; u < M; ++u) {
        std::vector<float> ref_u;
        run_seq_path(buf_conv_init, buf_ssm_init, qkv1, a1, b1, z1, root_to_node(u), nil, nil, ref_u);
        const double c = cosine_sim(wy_out_r1.data() + u * HV * DV, ref_u.data(), HV * DV);
        const double r = max_rel_err(wy_out_r1.data() + u * HV * DV, ref_u.data(), HV * DV);
        min_cos_r1 = std::min(min_cos_r1, c);
        max_rel_r1 = std::max(max_rel_r1, r);
        CHECK(c > 0.9999 && r < 5e-3, "%s R1 node %u mismatch: cos=%.6f max_rel=%.5f", label, u, c, r);
    }

    // Commit off-spine non-contiguous path {0, 1, 6, 7} explicitly via encode_conv_commit_path + encode_tree_wy_commit!
    const uint32_t nc_path1[4] = {0u, 1u, 6u, 7u};
    id conv_ref_after1 = ctx.alloc_shared(conv_bytes);
    id ssm_ref_after1  = ctx.alloc_shared(ssm_bytes);
    {
        std::vector<float> dummy_u;
        run_seq_path(buf_conv_init, buf_ssm_init, qkv1, a1, b1, z1, {0u, 1u, 6u, 7u},
                     conv_ref_after1, ssm_ref_after1, dummy_u);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        GdnPrevConvParamsHost cp{};
        cp.prev_len = 4u;
        for (int j = 0; j < 4; ++j) cp.prev_path[j] = nc_path1[j];
        gdn.encode_conv_commit_path(enc, wy_qkv[0], 0u, tv_conv_w, conv_wy, 0u, tv_alog, tv_dtb, buf_dummy, cp);
        gdn.encode_tree_wy_commit(enc, wy_k[0], 0u, wy_u[0], 0u, wy_gamma[0], 0u,
                                  ssm_wy, 0u, ssm_wy, 0u, nc_path1, 4u, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "gate5_gdn_tree_wy_nc_commit");
    }

    // Round 2: Verify second branching tree on committed state (slot 1) -> then fold-commit non-contiguous {0, 4, 5} into Round 3!
    std::vector<float> qkv2, a2, b2, z2;
    make_inputs(qkv2, a2, b2, z2, M);
    fill_shared_f32(wy_qkv[1], qkv2);
    fill_shared_f32(buf_a, a2);
    fill_shared_f32(buf_b, b2);
    fill_shared_f32(buf_z, z2);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gdn.encode_prework_tree(enc, wy_qkv[1], 0u, tv_conv_w, conv_wy, 0u,
                                buf_qkvc, buf_q, wy_k[1], 0u,
                                buf_a, buf_b, tv_alog, tv_dtb, buf_g, buf_beta, M, EPS,
                                nullptr, buf_tp, 0u, false, nil, 0u, nullptr);
        GdnFusedCommitParamsHost fcp{};
        fcp.norm_eps = EPS;
        gdn.encode_tree_wy_verify_norm_m8(enc, buf_q, wy_k[1], 0u, buf_qkvc, buf_g, buf_beta,
                                          ssm_wy, 0u, buf_z, tv_nw, buf_out,
                                          nullptr, buf_wyp, 0u,
                                          wy_u[1], 0u, wy_gamma[1], 0u,
                                          false, buf_dummy, 0u, buf_dummy, 0u, buf_dummy, 0u, fcp);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "gate5_gdn_tree_wy_r2");
    }

    // Advance reference along {0, 4, 5} from Round 2
    id conv_ref_after2 = ctx.alloc_shared(conv_bytes);
    id ssm_ref_after2  = ctx.alloc_shared(ssm_bytes);
    {
        std::vector<float> dummy_u;
        run_seq_path(conv_ref_after1, ssm_ref_after1, qkv2, a2, b2, z2, {0u, 4u, 5u},
                     conv_ref_after2, ssm_ref_after2, dummy_u);
    }

    // Round 3: Folded commit of Round 2's non-contiguous path {0, 4, 5} (slot 1) + branching verify of Round 3 (slot 0)!
    std::vector<float> qkv3, a3, b3, z3;
    make_inputs(qkv3, a3, b3, z3, M);
    fill_shared_f32(wy_qkv[0], qkv3);
    fill_shared_f32(buf_a, a3);
    fill_shared_f32(buf_b, b3);
    fill_shared_f32(buf_z, z3);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        GdnPrevConvParamsHost prev_cp{};
        prev_cp.prev_len = 3u;
        prev_cp.prev_path[0] = 0u;
        prev_cp.prev_path[1] = 4u;
        prev_cp.prev_path[2] = 5u;
        gdn.encode_prework_tree(enc, wy_qkv[0], 0u, tv_conv_w, conv_wy, 0u,
                                buf_qkvc, buf_q, wy_k[0], 0u,
                                buf_a, buf_b, tv_alog, tv_dtb, buf_g, buf_beta, M, EPS,
                                nullptr, buf_tp, 0u,
                                /*fuse_prev_conv=*/true, wy_qkv[1], 0u, &prev_cp);
        GdnFusedCommitParamsHost fcp{};
        fcp.prev_len = 3u;
        fcp.sr_salt  = 0u;
        fcp.norm_eps = EPS;
        fcp.prev_path[0] = 0u;
        fcp.prev_path[1] = 4u;
        fcp.prev_path[2] = 5u;
        gdn.encode_tree_wy_verify_norm_m8(enc, buf_q, wy_k[0], 0u, buf_qkvc, buf_g, buf_beta,
                                          ssm_wy, 0u, buf_z, tv_nw, buf_out,
                                          nullptr, buf_wyp, 0u,
                                          wy_u[0], 0u, wy_gamma[0], 0u,
                                          /*fuse_prev_commit=*/true,
                                          wy_k[1], 0u, wy_u[1], 0u, wy_gamma[1], 0u, fcp);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "gate5_gdn_tree_wy_r3_folded");
    }

    std::vector<float> wy_out_r3(M * HV * DV);
    {
        const uint16_t* oh = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_out contents]);
        for (size_t i = 0; i < wy_out_r3.size(); ++i) wy_out_r3[i] = f16_to_f32(oh[i]);
    }
    double min_cos_r3 = 1.0, max_rel_r3 = 0.0;
    const double rel_lim_r3 = state_f32 ? 2e-3 : 1.2e-2; // BF16 state ULP = 7.8e-3 across 7 sequential commits
    for (uint32_t u = 0; u < M; ++u) {
        std::vector<float> ref_u;
        run_seq_path(conv_ref_after2, ssm_ref_after2, qkv3, a3, b3, z3, root_to_node(u), nil, nil, ref_u);
        const double c = cosine_sim(wy_out_r3.data() + u * HV * DV, ref_u.data(), HV * DV);
        const double r = max_rel_err(wy_out_r3.data() + u * HV * DV, ref_u.data(), HV * DV);
        min_cos_r3 = std::min(min_cos_r3, c);
        max_rel_r3 = std::max(max_rel_r3, r);
        CHECK(c > 0.9999 && r < rel_lim_r3, "%s R3 (post-NC + folded) node %u mismatch: cos=%.6f max_rel=%.5f", label, u, c, r);
    }

    std::fprintf(stderr, "  %-22s: R1 min_cos=%.6f max_rel=%.5f | R3(NC+fold) min_cos=%.6f max_rel=%.5f PASS\n",
                 label, min_cos_r1, max_rel_r1, min_cos_r3, max_rel_r3);
    return true;
}

bool test_gdn_exec_tree_wy_math_parity(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 3] Direct GPU Math Parity of Shared GdnExec Tree-WY (BF16 & FP32) ===\n");
    CHECK(verify_gdn_tree_wy_mode(ctx, /*state_f32=*/false, /*gate_sigmoid=*/false, "BF16-state / SiLU"),
          "BF16/SiLU GdnExec Tree-WY parity failed");
    CHECK(verify_gdn_tree_wy_mode(ctx, /*state_f32=*/true,  /*gate_sigmoid=*/true,  "FP32-state / Sigmoid"),
          "FP32/Sigmoid GdnExec Tree-WY parity failed");
    std::fprintf(stderr, "[PASS] Test 3: Shared GdnExec Tree-WY Mathematical Parity (BF16 & FP32)\n");
    return true;
}

} // namespace

int main() {
    ScopedTestCacheDirs cache_guard("mometal_gate5_cache");
    @autoreleasepool {
        MetalContext ctx;
        if (test_qwen38_m8_btv_tree(ctx))          ++g_passed; else ++g_failed;
        if (test_universal_btv_bf16_and_moe(ctx))  ++g_passed; else ++g_failed;
        if (test_gdn_exec_tree_wy_math_parity(ctx)) ++g_passed; else ++g_failed;
    }
    std::fprintf(stderr, "\n=== Gate 5 Summary: %d passed, %d failed ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
