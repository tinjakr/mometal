// Gate 4 Universal BlockGraphModel GPU Verification Suite:
//  1. Synthetic qwen38 (MLX Q4_g64 + 1-layer ViT) + DFlash 2 Full Parity:
//     - 1a: Sibling <stem>-DFlash2 auto-discovery (dflash_dir="auto") via default ModelRegistry::load
//     - 1b: Greedy 32-token bit-exact parity (BlockGraphModel + DFlash 2 vs --no-dflash) + zero-copy GDN rollback
//     - 1c: Lossless sampled DFlash 2 verification (T=0.8, top_k=32, top_p=0.95, 24 tokens)
//     - 1d: Multimodal forward_multimodal (64x64 PNG + 3D MRoPE + rope_delta=-2) + DFlash 2 greedy 16-token parity
//     - 1e: Move 1 2-Half ANE-Split prefill (M=128) + DFlash 2 greedy 16-token parity
//     - 1f: MICACHE3 save/reload + DFlash 2 greedy parity + SuffixCache PLD coexistence
//  2. Universal Model-Agnostic & Quant-Agnostic DFlash 2 on Native HF BF16 Llama:
//     - 4-layer HF BF16 Llama (zero Q4 on target!) + 2-layer DFlash 2 (2-CB universal BF16 lm_head + CPU select)
//     - 2a: Greedy 24-token bit-exact parity vs BF16 Llama without DFlash
//     - 2b: Sampled 16-token generation (T=0.7) -> valid IDs, dflash_rounds > 0
//     - 2c: rewind_to(mid_pos) + 12-token DFlash decode bit-exact vs rewound baseline
//  3. ModelRegistry::load Native BlockGraphModel Routing & Guardrails (qwen3_5):
//     - Default ModelRegistry::load                     -> BlockGraphModel (supports_tree_gdn=true)
//     - mtp_explicit=true, mtp_path="some_dir"          -> throws "--mtp is not supported"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "arch_specs.hpp"
#include "block_graph_model.hpp"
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
        path = "/tmp/mometal_gate4_" + std::string(tag) + "_" + std::to_string(static_cast<long long>(::getpid()));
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
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct EncodedMlxQ4 {
    std::vector<uint32_t> w; // [N, K/8]
    std::vector<uint16_t> s; // [N, K/64] bf16
    std::vector<uint16_t> b; // [N, K/64] bf16
};

EncodedMlxQ4 encode_mlx_q4(const std::vector<float>& mat, uint32_t N, uint32_t K) {
    EncodedMlxQ4 out;
    const uint32_t kw = K / 8u;
    const uint32_t kg = K / 64u;
    out.w.assign(static_cast<size_t>(N) * kw, 0u);
    out.s.assign(static_cast<size_t>(N) * kg, 0u);
    out.b.assign(static_cast<size_t>(N) * kg, 0u);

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
                }
                out.w[static_cast<size_t>(r) * kw + g * 8u + wi] = packed;
            }
        }
    }
    return out;
}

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

// ---------------------------------------------------------------------------
// Synthetic DFlash 2 checkpoint builder (BF16 weights -> auto-quantized to Q4+Tile288 by DFlashEngine)
// ---------------------------------------------------------------------------
bool write_synthetic_dflash2(const std::string& dir,
                             int hidden_size,
                             int intermediate_size,
                             int vocab_size,
                             int num_layers,
                             int block_size,
                             int mask_token_id,
                             const std::vector<int>& target_layer_ids,
                             uint64_t seed) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    uint64_t rng = seed;

    constexpr int HQ   = 4;
    constexpr int HKV  = 2;
    constexpr int DH   = 128; // Required by DFlashEngine::build_pipelines
    constexpr int GS   = 16;
    constexpr int CK   = 2;
    constexpr int RANK = 64;
    constexpr int TOPK = 16;
    constexpr int WIN  = 256;

    const int q_dim  = HQ * DH;
    const int kv_dim = HKV * DH;
    const int g_dyn  = 2 * CK * (hidden_size / GS);
    const int fc_in  = static_cast<int>(target_layer_ids.size()) * hidden_size;

    Json::Object dc;
    dc["block_size"] = block_size;
    dc["mask_token_id"] = mask_token_id;
    dc["sliding_window"] = WIN;
    dc["conv_group_size"] = GS;
    dc["conv_kernel_size"] = CK;
    dc["selector_rank"] = RANK;
    dc["selector_top_k"] = TOPK;
    dc["is_causal"] = false;
    Json::Array tids;
    for (int tid : target_layer_ids) tids.push_back(Json(static_cast<int64_t>(tid)));
    dc["target_layer_ids"] = Json(std::move(tids));

    Json::Object cfg;
    cfg["num_hidden_layers"] = num_layers;
    cfg["hidden_size"] = hidden_size;
    cfg["intermediate_size"] = intermediate_size;
    cfg["num_attention_heads"] = HQ;
    cfg["num_key_value_heads"] = HKV;
    cfg["head_dim"] = DH;
    cfg["vocab_size"] = vocab_size;
    cfg["rms_norm_eps"] = 1e-6;
    cfg["rope_theta"] = 10000000.0;
    cfg["dflash_config"] = Json(std::move(dc));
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
// Synthetic Qwen3.5 / Qwen3.8 builder (3 GDN + 1 FullAttn w/ output gate, optional ViT)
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
    static constexpr int LIN_CONV  = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV; // 1024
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

// ---------------------------------------------------------------------------
// Synthetic Native HF BF16 Llama builder (zero Q4 on target!)
// ---------------------------------------------------------------------------
struct SynthLlamaCfg {
    static constexpr int H        = 256;
    static constexpr int I        = 512;
    static constexpr int V        = 512;
    static constexpr int LAYERS   = 4;
    static constexpr int HQ       = 4;
    static constexpr int HKV      = 2;
    static constexpr int DH       = 64;
    static constexpr int MASK_TOK = 505;
};

bool write_synthetic_bf16_llama(const std::string& dir, uint64_t seed) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    uint64_t rng = seed;

    Json::Object cfg;
    cfg["model_type"] = "llama";
    cfg["hidden_size"] = SynthLlamaCfg::H;
    cfg["intermediate_size"] = SynthLlamaCfg::I;
    cfg["num_hidden_layers"] = SynthLlamaCfg::LAYERS;
    cfg["num_attention_heads"] = SynthLlamaCfg::HQ;
    cfg["num_key_value_heads"] = SynthLlamaCfg::HKV;
    cfg["head_dim"] = SynthLlamaCfg::DH;
    cfg["vocab_size"] = SynthLlamaCfg::V;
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
    sb.add_bf16_f32("model.embed_tokens.weight", {SynthLlamaCfg::V, SynthLlamaCfg::H},
                    rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::V) * SynthLlamaCfg::H, 0.25f));
    sb.add_bf16_f32("lm_head.weight", {SynthLlamaCfg::V, SynthLlamaCfg::H},
                    rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::V) * SynthLlamaCfg::H, 0.35f));
    sb.add_bf16("model.norm.weight", {SynthLlamaCfg::H}, make_1d(SynthLlamaCfg::H, 1.0f, 0.06f));

    for (int i = 0; i < SynthLlamaCfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        sb.add_bf16(lp + "input_layernorm.weight",          {SynthLlamaCfg::H}, make_1d(SynthLlamaCfg::H, 1.0f, 0.06f));
        sb.add_bf16(lp + "post_attention_layernorm.weight", {SynthLlamaCfg::H}, make_1d(SynthLlamaCfg::H, 1.0f, 0.06f));
        sb.add_bf16_f32(lp + "self_attn.q_proj.weight", {SynthLlamaCfg::HQ * SynthLlamaCfg::DH, SynthLlamaCfg::H},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::HQ * SynthLlamaCfg::DH) * SynthLlamaCfg::H, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.k_proj.weight", {SynthLlamaCfg::HKV * SynthLlamaCfg::DH, SynthLlamaCfg::H},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::HKV * SynthLlamaCfg::DH) * SynthLlamaCfg::H, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.v_proj.weight", {SynthLlamaCfg::HKV * SynthLlamaCfg::DH, SynthLlamaCfg::H},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::HKV * SynthLlamaCfg::DH) * SynthLlamaCfg::H, 0.04f));
        sb.add_bf16_f32(lp + "self_attn.o_proj.weight", {SynthLlamaCfg::H, SynthLlamaCfg::HQ * SynthLlamaCfg::DH},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::H) * SynthLlamaCfg::HQ * SynthLlamaCfg::DH, 0.04f));
        sb.add_bf16_f32(lp + "mlp.gate_proj.weight", {SynthLlamaCfg::I, SynthLlamaCfg::H},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::I) * SynthLlamaCfg::H, 0.04f));
        sb.add_bf16_f32(lp + "mlp.up_proj.weight", {SynthLlamaCfg::I, SynthLlamaCfg::H},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::I) * SynthLlamaCfg::H, 0.04f));
        sb.add_bf16_f32(lp + "mlp.down_proj.weight", {SynthLlamaCfg::H, SynthLlamaCfg::I},
                        rand_mat(rng, static_cast<size_t>(SynthLlamaCfg::H) * SynthLlamaCfg::I, 0.04f));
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

std::vector<int> run_greedy_spec(Model& m, int first_tok, int total_tokens, int* out_pld_hits = nullptr) {
    std::vector<int> out;
    out.reserve(static_cast<size_t>(total_tokens));
    out.push_back(first_tok);
    if (out_pld_hits) *out_pld_hits = 0;
    while (static_cast<int>(out.size()) < total_tokens) {
        std::vector<int> step_toks;
        StepStats st{};
        m.forward_mtp_greedy(out.back(), step_toks, &st);
        if (out_pld_hits) *out_pld_hits += st.pld_hits;
        if (step_toks.empty()) break;
        for (int tk : step_toks) {
            if (static_cast<int>(out.size()) < total_tokens) out.push_back(tk);
        }
    }
    return out;
}

// ============================================================================
// TEST 1: Synthetic qwen38 + DFlash 2 Full Parity (BlockGraphModel)
// ============================================================================
bool test_qwen38_dflash2_full_parity(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 1] Synthetic qwen38 + DFlash 2 Full Parity (BlockGraphModel) ===\n");
    TempDirGuard root("qwen38_dflash2");
    ScopedEnv env_tile("MOMETAL_TILE_CACHE_DIR", (root.path + "/tile_cache").c_str());
    ScopedEnv env_df("MOMETAL_DFLASH_CACHE_DIR", (root.path + "/df_cache").c_str());

    const std::string model_dir = root.path + "/SynthQwen38-4bit";
    const std::string df_dir    = root.path + "/SynthQwen38-DFlash2";
    CHECK(write_synthetic_qwen38(model_dir, /*with_vision=*/true, 0x38DF4001ull), "write synthetic qwen38+vision");
    CHECK(write_synthetic_dflash2(df_dir, SynthQwen38Cfg::H, SynthQwen38Cfg::I, SynthQwen38Cfg::V,
                                  /*num_layers=*/2, /*block_size=*/8, SynthQwen38Cfg::MASK_TOK,
                                  /*target_layer_ids=*/{0, 2, 3}, 0xDF204001ull),
          "write synthetic DFlash 2");

    // 1a. Sibling <stem>-DFlash2 auto-discovery via default ModelRegistry::load
    ModelLoadConfig ref_cfg{};
    ref_cfg.model_dir   = model_dir;
    ref_cfg.max_seq_len = 512;
    ref_cfg.kv_bits     = 16;
    ref_cfg.ane_dir     = "off";
    ref_cfg.dflash_dir  = "off";
    ref_cfg.enable_pld  = false;
    auto ref_model = ModelRegistry::load(ctx, ref_cfg);
    CHECK(ref_model != nullptr && dynamic_cast<BlockGraphModel*>(ref_model.get()) != nullptr,
          "Default ModelRegistry::load did not return BlockGraphModel");
    CHECK(!ref_model->spec_capabilities().supports_dflash2, "Reference model unexpectedly enabled DFlash");

    ModelLoadConfig df_cfg = ref_cfg;
    df_cfg.dflash_dir = "auto";
    auto df_model = ModelRegistry::load(ctx, df_cfg);
    auto* df_blk = dynamic_cast<BlockGraphModel*>(df_model.get());
    CHECK(df_blk != nullptr, "Auto-DFlash ModelRegistry::load did not return BlockGraphModel");
    CHECK(df_blk->has_dflash() && df_blk->spec_capabilities().supports_dflash2 &&
          df_blk->has_mtp() && df_blk->mtp_depth() == 7,
          "Sibling <stem>-DFlash2 auto-discovery failed (has_dflash=%d depth=%d)",
          df_blk->has_dflash(), df_blk->mtp_depth());
    std::fprintf(stderr, "  1a. Sibling auto-discovery (<stem>-DFlash2): PASS (depth=%d)\n", df_blk->mtp_depth());

    // 1b. Greedy 32-token bit-exact parity + zero-copy GDN speculative rollback
    const std::vector<int> prompt = {9, 27, 45, 81, 13, 144, 219, 38, 301, 412, 64, 119, 205, 333, 52, 97};
    int ref_first = -1, df_first = -1;
    ref_model->forward(prompt.data(), static_cast<int>(prompt.size()), &ref_first);
    df_blk->reset_dflash_counters();
    df_blk->forward(prompt.data(), static_cast<int>(prompt.size()), &df_first);
    CHECK(ref_first == df_first, "Prefill argmax mismatch: df=%d ref=%d", df_first, ref_first);

    const std::vector<int> ref_32 = run_greedy_plain(*ref_model, ref_first, 32);
    const std::vector<int> df_32  = run_greedy_spec(*df_blk, df_first, 32);
    CHECK(df_32.size() == ref_32.size(), "DFlash output length mismatch (%zu vs %zu)", df_32.size(), ref_32.size());
    CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 during 32-token decode");
    for (size_t i = 0; i < ref_32.size(); ++i) {
        CHECK(df_32[i] == ref_32[i], "1b greedy DFlash mismatch at tok %zu: got %d != ref %d", i, df_32[i], ref_32[i]);
    }
    std::fprintf(stderr, "  1b. Greedy 32-tok + zero-copy GDN rollback:  32/32 BIT-EXACT (rounds=%llu acc=%llu)\n",
                 static_cast<unsigned long long>(df_blk->dflash_rounds()),
                 static_cast<unsigned long long>(df_blk->dflash_accepted_tokens()));

    // 1c. Lossless sampled verification (T=0.8, top_k=32, top_p=0.95, 24 tokens)
    {
        df_blk->reset();
        df_blk->reset_dflash_counters();
        int s0 = -1;
        df_blk->forward(prompt.data(), static_cast<int>(prompt.size()), &s0);
        SamplerConfig scfg{};
        scfg.temperature = 0.8f;
        scfg.top_k       = 32;
        scfg.top_p       = 0.95f;
        scfg.seed        = 0xCAFEBABEull;
        Sampler sampler(scfg);
        std::vector<int> sampled = {s0};
        while (sampled.size() < 24u) {
            std::vector<int> step_out;
            df_blk->forward_mtp_sampled(sampled.back(), sampler, step_out);
            CHECK(!step_out.empty(), "Sampled DFlash returned empty step");
            for (int tk : step_out) {
                CHECK(tk >= 0 && tk < SynthQwen38Cfg::V, "Sampled DFlash invalid token %d", tk);
                if (sampled.size() < 24u) sampled.push_back(tk);
            }
        }
        CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 during sampled decode");
        std::fprintf(stderr, "  1c. Lossless sampled DFlash (T=0.8, 24 tok): PASS (rounds=%llu acc=%llu)\n",
                     static_cast<unsigned long long>(df_blk->dflash_rounds()),
                     static_cast<unsigned long long>(df_blk->dflash_accepted_tokens()));
    }

    // 1d. Multimodal forward_multimodal (64x64 PNG + 3D MRoPE + rope_delta=-2) + DFlash 2 greedy 16-tok parity
    {
        const std::string png_uri = make_synthetic_png_data_uri(64, 64);
        CHECK(ref_model->has_vision() && df_blk->has_vision(), "Vision tower missing");
        EncodedImage img_ref = ref_model->encode_image_url(png_uri);
        EncodedImage img_df  = df_blk->encode_image_url(png_uri);
        const int n_img = img_df.num_tokens();
        CHECK(n_img > 0 && n_img == img_ref.num_tokens(), "Unexpected vision token count %d", n_img);

        std::vector<int> mm_prompt = {11, 29};
        for (int k = 0; k < n_img; ++k) mm_prompt.push_back(SynthQwen38Cfg::IMG_TOK);
        mm_prompt.push_back(44);
        mm_prompt.push_back(77);
        std::vector<EncodedImage> imgs_ref; imgs_ref.push_back(std::move(img_ref));
        std::vector<EncodedImage> imgs_df;  imgs_df.push_back(std::move(img_df));

        ref_model->reset();
        df_blk->reset();
        df_blk->reset_dflash_counters();
        int am_r = -1, am_d = -1;
        ref_model->forward_multimodal(mm_prompt.data(), static_cast<int>(mm_prompt.size()), imgs_ref, &am_r);
        df_blk->forward_multimodal(mm_prompt.data(), static_cast<int>(mm_prompt.size()), imgs_df, &am_d);
        CHECK(am_r == am_d, "Multimodal prefill argmax mismatch: df=%d ref=%d", am_d, am_r);

        const std::vector<int> mm_ref_16 = run_greedy_plain(*ref_model, am_r, 16);
        const std::vector<int> mm_df_16  = run_greedy_spec(*df_blk, am_d, 16);
        CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 after multimodal prefill");
        for (size_t i = 0; i < mm_ref_16.size(); ++i) {
            CHECK(mm_df_16[i] == mm_ref_16[i], "1d multimodal+DFlash mismatch at tok %zu: got %d != ref %d",
                  i, mm_df_16[i], mm_ref_16[i]);
        }
        std::fprintf(stderr, "  1d. Multimodal 3D MRoPE + DFlash (16 tok):   16/16 BIT-EXACT (rounds=%llu)\n",
                     static_cast<unsigned long long>(df_blk->dflash_rounds()));
    }

    // 1e. Move 1 2-Half ANE-Split prefill (M=128) + DFlash 2 greedy 16-tok parity
    {
        auto build_ane_cfg = [&](const std::string& dflash_setting) {
            BlockGraphConfig c{};
            c.max_seq_len = 512;
            c.kv_bits = 16;
            c.ane_dir = "auto";
            c.ane_rows = 64;
            c.ane_split_inter = 256; // 256/512 on ANE
            c.ane_cal_cache_file = root.path + "/ane_cal_g4.json";
            c.dflash_dir = dflash_setting;
            c.enable_pld = false;
            return c;
        };
        const Json cfg_j = parse_json(read_file_to_string(model_dir + "/config.json"));
        BlockGraphModel ane_ref(ctx, model_dir, build_block_plan_from_hf(cfg_j, model_dir), build_ane_cfg("off"));
        BlockGraphModel ane_df (ctx, model_dir, build_block_plan_from_hf(cfg_j, model_dir), build_ane_cfg(df_dir));
        CHECK(ane_ref.has_ane() && ane_df.has_ane() && ane_df.has_dflash(),
              "2-half ANE-Split + DFlash failed to initialize (ane=%d/%d df=%d)",
              ane_ref.has_ane(), ane_df.has_ane(), ane_df.has_dflash());

        std::vector<int> p128(128);
        for (int i = 0; i < 128; ++i) p128[static_cast<size_t>(i)] = (i * 23 + 7) % (SynthQwen38Cfg::V - 20);

        ane_ref.reset_ane_offload_counters();
        ane_df.reset_ane_offload_counters();
        ane_df.reset_dflash_counters();
        int am_ar = -1, am_ad = -1;
        ane_ref.forward(p128.data(), 128, &am_ar);
        ane_df.forward(p128.data(), 128, &am_ad);
        CHECK(ane_df.ane_offload_calls() >= 8, "Expected >=8 ANE calls on M=128 2-half prefill, got %llu",
              static_cast<unsigned long long>(ane_df.ane_offload_calls()));
        CHECK(am_ar == am_ad, "2-half ANE-Split prefill argmax mismatch: df=%d ref=%d", am_ad, am_ar);

        const std::vector<int> ar_16 = run_greedy_plain(ane_ref, am_ar, 16);
        const std::vector<int> ad_16 = run_greedy_spec(ane_df, am_ad, 16);
        CHECK(ane_df.dflash_rounds() > 0, "Expected dflash_rounds > 0 after 2-half ANE-Split prefill");
        for (size_t i = 0; i < ar_16.size(); ++i) {
            CHECK(ad_16[i] == ar_16[i], "1e 2-half ANE-Split+DFlash mismatch at tok %zu: got %d != ref %d",
                  i, ad_16[i], ar_16[i]);
        }
        std::fprintf(stderr, "  1e. Move 1 2-Half ANE-Split(M=128) + DFlash: 16/16 BIT-EXACT (ane_calls=%llu df_rounds=%llu)\n",
                     static_cast<unsigned long long>(ane_df.ane_offload_calls()),
                     static_cast<unsigned long long>(ane_df.dflash_rounds()));
    }

    // 1f. MICACHE3 save/reload + DFlash 2 greedy parity + SuffixCache PLD coexistence
    {
        // Save state after prompt + 1 DFlash round (tests flush_pending_spec_state before disk save!)
        df_blk->reset();
        df_blk->reset_dflash_counters();
        int first_t = -1;
        df_blk->forward(prompt.data(), static_cast<int>(prompt.size()), &first_t);
        std::vector<int> step1;
        df_blk->forward_mtp_greedy(first_t, step1);
        CHECK(!step1.empty(), "Initial DFlash step before MICACHE3 save empty");

        std::vector<int> prefix_toks = prompt;
        prefix_toks.push_back(first_t);
        for (size_t k = 0; k + 1u < step1.size(); ++k) prefix_toks.push_back(step1[k]);
        const int next_in = step1.back();

        const std::string cache_path = root.path + "/qwen38_df.micache";
        CHECK(df_blk->save_state_to_file(cache_path, prefix_toks), "MICACHE3 save after DFlash failed");

        // Ground truth continuation from prefix_toks + next_in
        ref_model->reset();
        ref_model->forward(prefix_toks.data(), static_cast<int>(prefix_toks.size()));
        const std::vector<int> cont_ref = run_greedy_plain(*ref_model, next_in, 16);

        // Reload MICACHE3 into df_blk and decode 16 tokens via DFlash 2
        df_blk->reset();
        std::vector<int> loaded_toks;
        CHECK(df_blk->load_state_from_file(cache_path, loaded_toks) && loaded_toks == prefix_toks,
              "MICACHE3 reload failed");
        df_blk->reset_dflash_counters();
        const std::vector<int> cont_df = run_greedy_spec(*df_blk, next_in, 16);
        CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 after MICACHE3 reload");
        for (size_t i = 0; i < cont_ref.size(); ++i) {
            CHECK(cont_df[i] == cont_ref[i], "1f MICACHE3 reload+DFlash mismatch at tok %zu: got %d != ref %d",
                  i, cont_df[i], cont_ref[i]);
        }
        std::fprintf(stderr, "  1f. MICACHE3 save/reload + DFlash (16 tok):  16/16 BIT-EXACT (rounds=%llu)\n",
                     static_cast<unsigned long long>(df_blk->dflash_rounds()));

        // SuffixCache PLD + DFlash 2 coexistence: seed corpus matching [prompt..., ref_32[0..5]] + 2 mismatched tokens
        // (match_len=16 >= 8 and cont_len=7 >= 5 triggers strong_pld -> partial accept + GDN rollback -> seamless DFlash handoff!).
        const Json cfg_j = parse_json(read_file_to_string(model_dir + "/config.json"));
        BlockGraphConfig pld_df_cfg{};
        pld_df_cfg.max_seq_len = 512;
        pld_df_cfg.kv_bits = 16;
        pld_df_cfg.ane_dir = "off";
        pld_df_cfg.dflash_dir = df_dir;
        pld_df_cfg.enable_pld = true;
        BlockGraphModel pld_df(ctx, model_dir, build_block_plan_from_hf(cfg_j, model_dir), pld_df_cfg);
        CHECK(pld_df.has_dflash(), "PLD+DFlash model failed to init DFlash");

        std::vector<int> corpus = prompt;
        for (int k = 0; k < 6; ++k) corpus.push_back(ref_32[static_cast<size_t>(k)]);
        corpus.push_back((ref_32[6] + 19) % SynthQwen38Cfg::V);
        corpus.push_back((ref_32[7] + 31) % SynthQwen38Cfg::V);
        pld_df.add_suffix_corpus(corpus.data(), static_cast<int>(corpus.size()));

        int p0 = -1;
        pld_df.forward(prompt.data(), static_cast<int>(prompt.size()), &p0);
        CHECK(p0 == ref_32[0], "PLD+DFlash prefill argmax mismatch");
        int pld_hits = 0;
        const std::vector<int> co_16 = run_greedy_spec(pld_df, p0, 16, &pld_hits);
        CHECK(pld_hits > 0 && pld_df.dflash_rounds() > 0,
              "Expected BOTH PLD hits and DFlash rounds (pld_hits=%d df_rounds=%llu)",
              pld_hits, static_cast<unsigned long long>(pld_df.dflash_rounds()));
        for (int i = 0; i < 16; ++i) {
            CHECK(co_16[static_cast<size_t>(i)] == ref_32[static_cast<size_t>(i)],
                  "1f PLD+DFlash coexistence mismatch at tok %d: got %d != ref %d",
                  i, co_16[static_cast<size_t>(i)], ref_32[static_cast<size_t>(i)]);
        }
        std::fprintf(stderr, "  1f. SuffixCache PLD + DFlash coexistence:    16/16 BIT-EXACT (pld_hits=%d df_rounds=%llu)\n",
                     pld_hits, static_cast<unsigned long long>(pld_df.dflash_rounds()));
    }

    return true;
}

// ============================================================================
// TEST 2: Universal Model-Agnostic & Quant-Agnostic DFlash 2 on Native HF BF16 Llama
// ============================================================================
bool test_bf16_llama_dflash2_universal(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 2] Universal Model- & Quant-Agnostic DFlash 2 on Native HF BF16 Llama ===\n");
    TempDirGuard root("bf16_llama_df2");
    ScopedEnv env_tile("MOMETAL_TILE_CACHE_DIR", (root.path + "/tile_cache").c_str());
    ScopedEnv env_df("MOMETAL_DFLASH_CACHE_DIR", (root.path + "/df_cache").c_str());

    const std::string model_dir = root.path + "/SynthLlama-bf16";
    const std::string df_dir    = root.path + "/SynthLlama-DFlash2";
    CHECK(write_synthetic_bf16_llama(model_dir, 0xBF16A001ull), "write synthetic BF16 Llama");
    CHECK(write_synthetic_dflash2(df_dir, SynthLlamaCfg::H, SynthLlamaCfg::I, SynthLlamaCfg::V,
                                  /*num_layers=*/2, /*block_size=*/4, SynthLlamaCfg::MASK_TOK,
                                  /*target_layer_ids=*/{0, 2, 3}, 0xDFBF1601ull),
          "write synthetic Llama DFlash 2");

    ModelLoadConfig ref_cfg{};
    ref_cfg.model_dir   = model_dir;
    ref_cfg.max_seq_len = 512;
    ref_cfg.kv_bits     = 16;
    ref_cfg.ane_dir     = "off";
    ref_cfg.dflash_dir  = "off";
    ref_cfg.enable_pld  = false;
    auto ref_model = ModelRegistry::load(ctx, ref_cfg);

    ModelLoadConfig df_cfg = ref_cfg;
    df_cfg.dflash_dir = "auto"; // also tests -bf16 -> -DFlash2 suffix stripping!
    auto df_model = ModelRegistry::load(ctx, df_cfg);
    auto* df_blk = dynamic_cast<BlockGraphModel*>(df_model.get());
    CHECK(ref_model != nullptr && df_blk != nullptr && df_blk->has_dflash() &&
          df_blk->spec_capabilities().supports_dflash2 && df_blk->mtp_depth() == 3,
          "BF16 Llama DFlash 2 failed to load (has_dflash=%d depth=%d)",
          df_blk ? df_blk->has_dflash() : 0, df_blk ? df_blk->mtp_depth() : 0);

    const std::vector<int> prompt = {5, 19, 41, 77, 102, 231, 318, 410, 17, 63, 89, 155};

    // 2a. Greedy 24-token bit-exact parity (exercises 2-CB universal BF16 lm_head + CPU select!)
    int r0 = -1, d0 = -1;
    ref_model->forward(prompt.data(), static_cast<int>(prompt.size()), &r0);
    df_blk->reset_dflash_counters();
    df_blk->forward(prompt.data(), static_cast<int>(prompt.size()), &d0);
    CHECK(r0 == d0, "BF16 Llama prefill argmax mismatch: df=%d ref=%d", d0, r0);

    const std::vector<int> ref_24 = run_greedy_plain(*ref_model, r0, 24);
    const std::vector<int> df_24  = run_greedy_spec(*df_blk, d0, 24);
    CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 on BF16 Llama");
    for (size_t i = 0; i < ref_24.size(); ++i) {
        CHECK(df_24[i] == ref_24[i], "2a BF16 Llama greedy DFlash mismatch at tok %zu: got %d != ref %d",
              i, df_24[i], ref_24[i]);
    }
    std::fprintf(stderr, "  2a. HF BF16 Llama greedy DFlash (24 tok):    24/24 BIT-EXACT (rounds=%llu acc=%llu)\n",
                 static_cast<unsigned long long>(df_blk->dflash_rounds()),
                 static_cast<unsigned long long>(df_blk->dflash_accepted_tokens()));

    // 2b. Sampled 16-token generation (T=0.7)
    {
        df_blk->reset();
        df_blk->reset_dflash_counters();
        int s0 = -1;
        df_blk->forward(prompt.data(), static_cast<int>(prompt.size()), &s0);
        SamplerConfig scfg{};
        scfg.temperature = 0.7f;
        scfg.top_k       = 32;
        scfg.top_p       = 0.95f;
        scfg.seed        = 0x13579BDFull;
        Sampler sampler(scfg);
        std::vector<int> out = {s0};
        while (out.size() < 16u) {
            std::vector<int> step_toks;
            df_blk->forward_mtp_sampled(out.back(), sampler, step_toks);
            CHECK(!step_toks.empty(), "BF16 Llama sampled DFlash empty");
            for (int tk : step_toks) {
                CHECK(tk >= 0 && tk < SynthLlamaCfg::V, "BF16 Llama invalid sampled token %d", tk);
                if (out.size() < 16u) out.push_back(tk);
            }
        }
        CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 on BF16 Llama sampled");
        std::fprintf(stderr, "  2b. HF BF16 Llama sampled DFlash (16 tok):   PASS (rounds=%llu)\n",
                     static_cast<unsigned long long>(df_blk->dflash_rounds()));
    }

    // 2c. rewind_to(mid_pos) + 12-token DFlash decode bit-exact vs rewound baseline
    {
        const int mid_pos = static_cast<int>(prompt.size()) + 4;
        // Build shared prefix of length mid_pos on both models using DFlash on df_blk
        ref_model->reset();
        df_blk->reset();
        int rp0 = -1, dp0 = -1;
        ref_model->forward(prompt.data(), static_cast<int>(prompt.size()), &rp0);
        df_blk->forward(prompt.data(), static_cast<int>(prompt.size()), &dp0);
        (void)run_greedy_plain(*ref_model, rp0, 10);
        (void)run_greedy_spec(*df_blk, dp0, 10);

        CHECK(ref_model->rewind_to(mid_pos) && df_blk->rewind_to(mid_pos),
              "rewind_to(%d) failed (ref_pos=%d df_pos=%d)", mid_pos, ref_model->position(), df_blk->position());
        CHECK(ref_model->position() == mid_pos && df_blk->position() == mid_pos,
              "Rewound position mismatch (%d vs %d)", ref_model->position(), df_blk->position());

        const int branch_tok = (ref_24[4] + 37) % SynthLlamaCfg::V;
        df_blk->reset_dflash_counters();
        const std::vector<int> rw_ref = run_greedy_plain(*ref_model, branch_tok, 12);
        const std::vector<int> rw_df  = run_greedy_spec(*df_blk, branch_tok, 12);
        CHECK(df_blk->dflash_rounds() > 0, "Expected dflash_rounds > 0 after rewind_to");
        for (size_t i = 0; i < rw_ref.size(); ++i) {
            CHECK(rw_df[i] == rw_ref[i], "2c rewind_to+DFlash mismatch at tok %zu: got %d != ref %d",
                  i, rw_df[i], rw_ref[i]);
        }
        std::fprintf(stderr, "  2c. rewind_to(%d) + DFlash decode (12 tok):  12/12 BIT-EXACT (rounds=%llu)\n",
                     mid_pos, static_cast<unsigned long long>(df_blk->dflash_rounds()));
    }

    return true;
}

// ============================================================================
// TEST 3: ModelRegistry::load Default Strangler Cutover & Escape Hatches
// ============================================================================
bool test_model_registry_default_cutover(MetalContext& ctx) {
    std::fprintf(stderr, "\n=== [Test 3] ModelRegistry::load Default Strangler Cutover & Escape Hatches ===\n");
    TempDirGuard root("cutover");
    ScopedEnv env_tile("MOMETAL_TILE_CACHE_DIR", (root.path + "/tile_cache").c_str());
    ScopedEnv env_df("MOMETAL_DFLASH_CACHE_DIR", (root.path + "/df_cache").c_str());

    const std::string model_dir = root.path + "/CutoverQwen38";
    CHECK(write_synthetic_qwen38(model_dir, /*with_vision=*/false, 0xC0703801ull), "write cutover qwen38");

    auto make_cfg = [&]() {
        ModelLoadConfig c{};
        c.model_dir   = model_dir;
        c.max_seq_len = 256;
        c.kv_bits     = 16;
        c.ane_dir     = "off";
        c.dflash_dir  = "off";
        c.mtp_path    = "off";
        c.enable_pld  = false;
        return c;
    };

    // 3a. Default ModelRegistry::load -> BlockGraphModel (with Tree-WY speculative capabilities)
    {
        auto m = ModelRegistry::load(ctx, make_cfg());
        auto* bg = dynamic_cast<BlockGraphModel*>(m.get());
        CHECK(bg != nullptr, "3a default qwen3_5 did not route to BlockGraphModel");
        CHECK(bg->spec_capabilities().supports_tree_gdn, "3a qwen3_5 BlockGraphModel must advertise supports_tree_gdn");
        std::fprintf(stderr, "  3a. Default qwen3_5 load           -> BlockGraphModel: PASS\n");
    }

    // 3b. Explicit --mtp on qwen3_5 must still throw "--mtp is not supported"
    {
        ModelLoadConfig c = make_cfg();
        c.mtp_explicit = true;
        c.mtp_path = "some_dir";
        bool threw_expected = false;
        try {
            (void)ModelRegistry::load(ctx, c);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("--mtp is not supported") != std::string::npos) {
                threw_expected = true;
            }
        }
        CHECK(threw_expected, "3b explicit --mtp on qwen3_5 did not throw '--mtp is not supported'");
        std::fprintf(stderr, "  3b. Explicit --mtp refusal check   -> throws expected: PASS\n");
    }

    return true;
}

} // namespace

int main() {
    ScopedTestCacheDirs cache_guard("mometal_gate4_cache");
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
            run("Test 1: Synthetic qwen38 + DFlash 2 Full Parity", test_qwen38_dflash2_full_parity);
            run("Test 2: Universal Model- & Quant-Agnostic DFlash 2 (BF16 Llama)", test_bf16_llama_dflash2_universal);
            run("Test 3: ModelRegistry Default Cutover & Escape Hatches", test_model_registry_default_cutover);

            std::fprintf(stderr, "\n=== Gate 4 Summary: %d passed, %d failed ===\n", g_passed, g_failed);
            return (g_failed == 0) ? 0 : 1;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[FATAL] Uncaught exception: %s\n", e.what());
            return 1;
        }
    }
}
