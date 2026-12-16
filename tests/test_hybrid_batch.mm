// End-to-end Metal GPU Hybrid Continuous Batching & Shared-Prefix Tree Decoding Suite:
//  1. Qwen3.8 (GDN + Full-Attn GQA-6) ragged B=6 batched decode across KV16 / KV8 / KV4 + B=10 (>8 rows)
//     vs independent single-stream forward() reference
//  2. Qwen3.8 COW fork_seq() isolation (partial page pos=37 & sealed page pos=64), rewind_seq(),
//     attach_cached_prefix() (live slot + RAM snapshot), and interleaved chunked prefill
//  3. Qwen3.8 BatchScheduler solo B=1 MTP fast-path + dynamic transition to B=3 concurrent + resume B=1 spec
//  (Qwen4 tests added in the next step.)

#include "batch_scheduler.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "model_registry.hpp"
#include "qwen4.hpp"
#include "qwen4_ple_hash.hpp"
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
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

using SeqId = mi::Model::SeqId;
constexpr SeqId INVALID_SEQ = mi::Model::kInvalidSeq;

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
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

class SyntheticSafetensorsWriter {
public:
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& data) {
        append_tensor(name, "BF16", shape, data.data(), data.size() * sizeof(uint16_t));
    }

    void add_q4_linear(const std::string& prefix, int out_dim, int in_dim, uint64_t& rng,
                       float scale_mag = 0.015f, bool hot_cluster = false) {
        const size_t n_words = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 8);
        const size_t n_grps  = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 64);
        const size_t grps_per_row = static_cast<size_t>(in_dim / 64);
        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) w[i] = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> s(n_grps), b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const size_t row = i / grps_per_row;
            const float row_m = (hot_cluster && (row == 7u || row == 19u || row == 43u || row == 89u)) ? 3.5f : 1.0f;
            const float sc = scale_mag * row_m * (0.5f + u);
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(-7.5f * sc);
        }
        append_tensor(prefix + ".weight", "U32",  {out_dim, in_dim / 8},  w.data(), w.size() * sizeof(uint32_t));
        append_tensor(prefix + ".scales", "BF16", {out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append_tensor(prefix + ".biases", "BF16", {out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }

    void add_q4_stacked(const std::string& prefix, int experts, int out_dim, int in_dim, uint64_t& rng, float scale_mag = 0.012f) {
        const size_t n_words = static_cast<size_t>(experts) * static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 8);
        const size_t n_grps  = static_cast<size_t>(experts) * static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 64);
        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) w[i] = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> s(n_grps), b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const float sc = scale_mag * (0.5f + u);
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(-7.5f * sc);
        }
        append_tensor(prefix + ".weight", "U32",  {experts, out_dim, in_dim / 8},  w.data(), w.size() * sizeof(uint32_t));
        append_tensor(prefix + ".scales", "BF16", {experts, out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append_tensor(prefix + ".biases", "BF16", {experts, out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }

    void write_to(const std::string& path) const {
        Json::Object hdr;
        for (const auto& t : entries_) {
            Json::Object to;
            to["dtype"] = t.dtype;
            Json::Array sh;
            for (int64_t d : t.shape) sh.push_back(Json(d));
            to["shape"] = Json(std::move(sh));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(t.off_begin)));
            offs.push_back(Json(static_cast<int64_t>(t.off_end)));
            to["data_offsets"] = Json(std::move(offs));
            hdr[t.name] = Json(std::move(to));
        }
        std::string hdr_json = Json(std::move(hdr)).dump();
        while (((8u + hdr_json.size()) & 63u) != 0u) hdr_json.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr_json.size());
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to create synthetic safetensors: " + path);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
        ofs.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
        if (!ofs.good()) throw std::runtime_error("Failed writing synthetic safetensors: " + path);
    }

private:
    struct Entry {
        std::string name, dtype;
        std::vector<int64_t> shape;
        size_t off_begin = 0, off_end = 0;
    };
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;

    void append_tensor(const std::string& name, const std::string& dtype,
                       const std::vector<int64_t>& shape, const void* ptr, size_t nbytes) {
        while ((blob_.size() & 15u) != 0u) blob_.push_back(0);
        const size_t begin = blob_.size();
        blob_.resize(begin + nbytes);
        if (nbytes > 0) std::memcpy(blob_.data() + begin, ptr, nbytes);
        entries_.push_back(Entry{name, dtype, shape, begin, begin + nbytes});
    }
};

struct TinyQ38Cfg {
    static constexpr int H        = 256;
    static constexpr int INTER    = 512;
    static constexpr int LAYERS   = 4;
    static constexpr int FA_INT   = 4;
    static constexpr int HQ       = 6;
    static constexpr int HKV      = 1;
    static constexpr int D        = 256;
    static constexpr int LIN_HK   = 2;
    static constexpr int LIN_HV   = 4;
    static constexpr int LIN_DK   = 128;
    static constexpr int LIN_DV   = 128;
    static constexpr int LIN_CONV = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV;
    static constexpr int VOCAB    = 2048;
};

void build_synthetic_qwen38(const std::string& dir, bool hot_cluster = false) {
    fs::create_directories(dir);
    Json::Object rp;
    rp["partial_rotary_factor"] = 0.25;
    rp["rope_theta"] = 10000000.0;

    Json::Object cfg;
    cfg["model_type"] = "qwen3_5";
    cfg["hidden_size"] = TinyQ38Cfg::H;
    cfg["intermediate_size"] = TinyQ38Cfg::INTER;
    cfg["num_hidden_layers"] = TinyQ38Cfg::LAYERS;
    cfg["full_attention_interval"] = TinyQ38Cfg::FA_INT;
    cfg["num_attention_heads"] = TinyQ38Cfg::HQ;
    cfg["num_key_value_heads"] = TinyQ38Cfg::HKV;
    cfg["head_dim"] = TinyQ38Cfg::D;
    cfg["rms_norm_eps"] = 1e-6;
    cfg["linear_num_key_heads"] = TinyQ38Cfg::LIN_HK;
    cfg["linear_num_value_heads"] = TinyQ38Cfg::LIN_HV;
    cfg["linear_key_head_dim"] = TinyQ38Cfg::LIN_DK;
    cfg["linear_value_head_dim"] = TinyQ38Cfg::LIN_DV;
    cfg["vocab_size"] = TinyQ38Cfg::VOCAB;
    cfg["tie_word_embeddings"] = false;
    cfg["rope_parameters"] = Json(std::move(rp));
    {
        std::ofstream ofs(dir + "/config.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(cfg)).dump();
    }

    uint64_t rng = 0x51A9E380CAFE1234ull;
    SyntheticSafetensorsWriter sw;
    auto make_norm = [&](int n, float base_val = 0.05f) {
        std::vector<uint16_t> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            float u = static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f;
            v[static_cast<size_t>(i)] = f32_to_bf16(base_val + 0.05f * (u - 0.5f));
        }
        return v;
    };

    sw.add_q4_linear("model.embed_tokens", TinyQ38Cfg::VOCAB, TinyQ38Cfg::H, rng, 0.04f);
    sw.add_q4_linear("lm_head", TinyQ38Cfg::VOCAB, TinyQ38Cfg::H, rng, 0.02f, hot_cluster);
    sw.add_bf16("model.norm.weight", {TinyQ38Cfg::H}, make_norm(TinyQ38Cfg::H, 0.05f));

    for (int i = 0; i < TinyQ38Cfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        const bool is_linear = ((i + 1) % TinyQ38Cfg::FA_INT) != 0;
        sw.add_bf16(lp + "input_layernorm.weight", {TinyQ38Cfg::H}, make_norm(TinyQ38Cfg::H, 0.05f));
        sw.add_bf16(lp + "post_attention_layernorm.weight", {TinyQ38Cfg::H}, make_norm(TinyQ38Cfg::H, 0.05f));
        if (is_linear) {
            sw.add_q4_linear(lp + "linear_attn.in_proj_qkv", TinyQ38Cfg::LIN_CONV, TinyQ38Cfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_z",   TinyQ38Cfg::LIN_HV * TinyQ38Cfg::LIN_DV, TinyQ38Cfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_b",   TinyQ38Cfg::LIN_HV, TinyQ38Cfg::H, rng, 0.02f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_a",   TinyQ38Cfg::LIN_HV, TinyQ38Cfg::H, rng, 0.02f);
            sw.add_q4_linear(lp + "linear_attn.out_proj",    TinyQ38Cfg::H, TinyQ38Cfg::LIN_HV * TinyQ38Cfg::LIN_DV, rng, 0.015f);
            sw.add_bf16(lp + "linear_attn.conv1d.weight", {TinyQ38Cfg::LIN_CONV, 4}, make_norm(TinyQ38Cfg::LIN_CONV * 4, 0.1f));
            sw.add_bf16(lp + "linear_attn.A_log",         {TinyQ38Cfg::LIN_HV}, make_norm(TinyQ38Cfg::LIN_HV, -1.5f));
            sw.add_bf16(lp + "linear_attn.dt_bias",       {TinyQ38Cfg::LIN_HV}, make_norm(TinyQ38Cfg::LIN_HV, -1.0f));
            sw.add_bf16(lp + "linear_attn.norm.weight",   {TinyQ38Cfg::LIN_DV}, make_norm(TinyQ38Cfg::LIN_DV, 0.9f));
        } else {
            sw.add_q4_linear(lp + "self_attn.q_proj", 2 * TinyQ38Cfg::HQ * TinyQ38Cfg::D, TinyQ38Cfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.k_proj", TinyQ38Cfg::HKV * TinyQ38Cfg::D,    TinyQ38Cfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.v_proj", TinyQ38Cfg::HKV * TinyQ38Cfg::D,    TinyQ38Cfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.o_proj", TinyQ38Cfg::H, TinyQ38Cfg::HQ * TinyQ38Cfg::D,     rng, 0.015f);
            sw.add_bf16(lp + "self_attn.q_norm.weight", {TinyQ38Cfg::D}, make_norm(TinyQ38Cfg::D, 0.05f));
            sw.add_bf16(lp + "self_attn.k_norm.weight", {TinyQ38Cfg::D}, make_norm(TinyQ38Cfg::D, 0.05f));
        }
        sw.add_q4_linear(lp + "mlp.gate_proj", TinyQ38Cfg::INTER, TinyQ38Cfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.up_proj",   TinyQ38Cfg::INTER, TinyQ38Cfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.down_proj", TinyQ38Cfg::H, TinyQ38Cfg::INTER, rng, 0.015f);
    }

    sw.write_to(dir + "/model.safetensors");
}

void build_synthetic_dflash2(const std::string& df_dir, int H, int vocab, int conv_gs, uint64_t seed) {
    fs::create_directories(df_dir);
    constexpr int DF_LAYERS = 2;
    constexpr int DF_BLOCK  = 4;
    constexpr int DF_WIN    = 256;
    constexpr int DF_HQ     = 8;
    constexpr int DF_HKV    = 2;
    constexpr int DF_DH     = 128;
    constexpr int DF_RANK   = 64;
    constexpr int DF_TOPK   = 16;
    const int df_mask       = vocab - 3;
    {
        std::ofstream cf(df_dir + "/config.json", std::ios::binary | std::ios::trunc);
        cf << "{\n"
           << "  \"num_hidden_layers\": " << DF_LAYERS << ",\n"
           << "  \"hidden_size\": " << H << ",\n"
           << "  \"intermediate_size\": " << H << ",\n"
           << "  \"num_attention_heads\": " << DF_HQ << ",\n"
           << "  \"num_key_value_heads\": " << DF_HKV << ",\n"
           << "  \"head_dim\": " << DF_DH << ",\n"
           << "  \"vocab_size\": " << vocab << ",\n"
           << "  \"sliding_window\": " << DF_WIN << ",\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"block_size\": " << DF_BLOCK << ",\n"
           << "  \"dflash_config\": {\n"
           << "    \"target_layer_ids\": [1, 2],\n"
           << "    \"mask_token_id\": " << df_mask << ",\n"
           << "    \"is_causal\": true,\n"
           << "    \"conv_kernel_size\": 2,\n"
           << "    \"conv_group_size\": " << conv_gs << ",\n"
           << "    \"selector_rank\": " << DF_RANK << ",\n"
           << "    \"selector_top_k\": " << DF_TOPK << "\n"
           << "  },\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    uint64_t rng = seed;
    auto ones_bf16 = [](int n, float val = 1.0f) {
        return std::vector<uint16_t>(static_cast<size_t>(n), f32_to_bf16(val));
    };
    auto rand_bf16 = [&](int n, float scale) {
        std::vector<uint16_t> out(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            float u = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 32768.0f;
            out[static_cast<size_t>(i)] = f32_to_bf16(u * scale);
        }
        return out;
    };
    SyntheticSafetensorsWriter w;
    const int g_dyn = 2 * 2 * (H / conv_gs);
    w.add_bf16("candidate_selector.predecessor_codebook", {vocab, DF_RANK}, rand_bf16(vocab * DF_RANK, 0.05f));
    w.add_bf16("candidate_selector.successor_codebook",   {vocab, DF_RANK}, rand_bf16(vocab * DF_RANK, 0.05f));
    w.add_bf16("candidate_selector.hidden_projection.weight", {DF_RANK, H}, rand_bf16(DF_RANK * H, 0.05f));
    w.add_bf16("hidden_norm.weight", {H}, ones_bf16(H));
    w.add_bf16("norm.weight",        {H}, ones_bf16(H));
    w.add_q4_linear("fc", H, 2 * H, rng, 0.012f);
    for (int l = 0; l < DF_LAYERS; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        w.add_bf16(lp + "input_layernorm.weight",          {H}, ones_bf16(H));
        w.add_bf16(lp + "post_attention_layernorm.weight", {H}, ones_bf16(H));
        w.add_bf16(lp + "self_attn.q_norm.weight",         {DF_DH}, ones_bf16(DF_DH));
        w.add_bf16(lp + "self_attn.k_norm.weight",         {DF_DH}, ones_bf16(DF_DH));
        w.add_bf16(lp + "attention_conv.base_kernel",      {2, 2, H}, ones_bf16(4 * H, 0.25f));
        w.add_bf16(lp + "mlp_conv.base_kernel",            {2, 2, H}, ones_bf16(4 * H, 0.25f));
        w.add_q4_linear(lp + "attention_conv.kernel_projection", g_dyn, H, rng, 0.012f);
        w.add_q4_linear(lp + "mlp_conv.kernel_projection",       g_dyn, H, rng, 0.012f);
        w.add_q4_linear(lp + "self_attn.q_proj", DF_HQ * DF_DH, H, rng, 0.012f);
        w.add_q4_linear(lp + "self_attn.k_proj", DF_HKV * DF_DH, H, rng, 0.012f);
        w.add_q4_linear(lp + "self_attn.v_proj", DF_HKV * DF_DH, H, rng, 0.012f);
        w.add_q4_linear(lp + "self_attn.o_proj", H, DF_HQ * DF_DH, rng, 0.012f);
        w.add_q4_linear(lp + "mlp.gate_proj",    H, H, rng, 0.012f);
        w.add_q4_linear(lp + "mlp.up_proj",      H, H, rng, 0.012f);
        w.add_q4_linear(lp + "mlp.down_proj",    H, H, rng, 0.012f);
    }
    w.write_to(df_dir + "/model.safetensors");
}

float max_abs_diff(const std::vector<float>& a, const float* b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

double cosine_sim(const std::vector<float>& a, const float* b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

std::unique_ptr<Model> load_qwen38_block(MetalContext& ctx, const std::string& dir,
                                         int max_seq = 512, int kv_bits = 8,
                                         const std::string& dflash_dir = "off") {
    ModelLoadConfig cfg{};
    cfg.model_dir        = dir;
    cfg.max_seq_len      = max_seq;
    cfg.max_seq_explicit = true;
    cfg.kv_bits          = kv_bits;
    cfg.kv_bits_explicit = true;
    cfg.mtp_path         = "off";
    cfg.enable_pld       = false;
    cfg.ane_dir          = "off";
    cfg.ane_split_inter  = 0;
    cfg.dflash_dir       = dflash_dir;
    cfg.dflash_explicit  = (dflash_dir != "off");
    return ModelRegistry::load(ctx, cfg);
}

bool test_qwen38_ragged_batch_parity(MetalContext& ctx, const std::string& dir) {
    const std::vector<int> lens = {5, 19, 32, 37, 73, 145}; // ragged across partial, sealed, and multi-split pages
    constexpr int STEPS = 5;
    std::vector<std::vector<int>> prompts(lens.size());
    for (size_t b = 0; b < lens.size(); ++b) {
        prompts[b].resize(static_cast<size_t>(lens[b]));
        for (int t = 0; t < lens[b]; ++t) {
            prompts[b][static_cast<size_t>(t)] = 10 + static_cast<int>((b * 313 + static_cast<size_t>(t) * 41) % 1900);
        }
    }

    for (int kv_bits : {16, 8, 4}) {
        auto mp = load_qwen38_block(ctx, dir, /*max_seq=*/512, /*kv_bits=*/kv_bits);
        Model& m = *mp;
        CHECK(m.supports_batched_decode(), "BlockGraphModel(qwen38) must support batched decode");
        CHECK(m.max_batch_seqs() >= 8, "BlockGraphModel(qwen38) max_batch_seqs=%d expected >= 8", m.max_batch_seqs());

        // Single-stream reference logits + argmax for each sequence over STEPS greedy steps.
        const int V = m.info().vocab_size;
        std::vector<std::vector<int>> ref_toks(lens.size());
        std::vector<std::vector<std::vector<float>>> ref_logits(lens.size());
        for (size_t b = 0; b < lens.size(); ++b) {
            m.reset();
            int next = -1;
            const float* lg = m.forward(prompts[b].data(), static_cast<int>(prompts[b].size()), &next);
            CHECK(lg != nullptr && next >= 0 && next < V, "ref prefill failed");
            ref_toks[b].push_back(next);
            for (int s = 0; s < STEPS; ++s) {
                int am = -1;
                lg = m.forward(&next, 1, &am);
                CHECK(lg != nullptr && am >= 0 && am < V, "ref decode failed");
                ref_logits[b].emplace_back(lg, lg + V);
                ref_toks[b].push_back(am);
                next = am;
            }
        }

        // Multi-sequence ragged batched run!
        std::vector<SeqId> seqs(lens.size(), INVALID_SEQ);
        std::vector<int> cur_toks(lens.size(), 0);
        for (size_t b = 0; b < lens.size(); ++b) {
            seqs[b] = m.alloc_seq();
            CHECK(seqs[b] != INVALID_SEQ, "alloc_seq failed");
            int first = -1;
            const float* lg = m.prefill_seq_chunk(seqs[b], prompts[b].data(), static_cast<int>(prompts[b].size()), true, &first);
            CHECK(lg != nullptr && first == ref_toks[b][0], "prefill_seq_chunk mismatch b=%zu got=%d ref=%d",
                  b, first, ref_toks[b][0]);
            cur_toks[b] = first;
        }

        float worst_diff = 0.0f;
        int matched = 0, total = 0;
        std::vector<int> out_am(lens.size(), -1);
        for (int s = 0; s < STEPS; ++s) {
            const float* blg = m.forward_batch_decode(seqs.data(), cur_toks.data(),
                                                      static_cast<int>(seqs.size()),
                                                      /*want_logits=*/true, out_am.data());
            CHECK(blg != nullptr, "forward_batch_decode returned null logits");
            for (size_t b = 0; b < lens.size(); ++b) {
                const float* row = blg + b * static_cast<size_t>(V);
                const float d = max_abs_diff(ref_logits[b][static_cast<size_t>(s)], row);
                worst_diff = std::max(worst_diff, d);
                ++total;
                if (out_am[b] == ref_toks[b][static_cast<size_t>(s + 1)]) ++matched;
                CHECK(d < 0.02f, "kv%d b=%zu step=%d max_diff=%.5f exceeded 0.02 (am=%d ref=%d)",
                      kv_bits, b, s, d, out_am[b], ref_toks[b][static_cast<size_t>(s + 1)]);
                CHECK(out_am[b] == ref_toks[b][static_cast<size_t>(s + 1)],
                      "kv%d b=%zu step=%d argmax=%d != ref=%d (diff=%.5f)",
                      kv_bits, b, s, out_am[b], ref_toks[b][static_cast<size_t>(s + 1)], d);
                cur_toks[b] = out_am[b];
            }
        }
        // Also test greedy-only fast path (need_logits=false) for 1 more step & verify >8 rows (B=10) if supported.
        for (SeqId sid : seqs) m.free_seq(sid);
        std::printf("    qwen38 kv%-2d B=6 ragged (5..145 tok): max_diff=%.5f (exact argmax %d/%d)\n",
                    kv_bits, worst_diff, matched, total);
    }

    // Test B = min(10, max_batch_seqs) with need_logits=false to exercise multi-chunk (>8 row) LM head argmax & M>8 linear/SwiGLU!
    {
        auto mp = load_qwen38_block(ctx, dir, 512, 8);
        Model& m = *mp;
        const int B = std::min(10, m.max_batch_seqs());
        if (B > 8) {
            std::vector<std::vector<int>> ps(static_cast<size_t>(B));
            std::vector<int> ref_step1(static_cast<size_t>(B)), ref_step2(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const int len = 8 + b * 7;
                ps[static_cast<size_t>(b)].resize(static_cast<size_t>(len));
                for (int t = 0; t < len; ++t) ps[static_cast<size_t>(b)][static_cast<size_t>(t)] = 30 + (b * 97 + t * 23) % 1800;
                m.reset();
                int t1 = -1;
                m.forward(ps[static_cast<size_t>(b)].data(), len, &t1);
                ref_step1[static_cast<size_t>(b)] = t1;
                ref_step2[static_cast<size_t>(b)] = m.forward_greedy(t1);
            }
            std::vector<SeqId> seqs(static_cast<size_t>(B));
            std::vector<int> cur(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                seqs[static_cast<size_t>(b)] = m.alloc_seq();
                int t1 = -1;
                m.prefill_seq_chunk(seqs[static_cast<size_t>(b)], ps[static_cast<size_t>(b)].data(),
                                    static_cast<int>(ps[static_cast<size_t>(b)].size()), true, &t1);
                CHECK(t1 == ref_step1[static_cast<size_t>(b)], "B=%d prefill mismatch b=%d", B, b);
                cur[static_cast<size_t>(b)] = t1;
            }
            std::vector<int> out(static_cast<size_t>(B), -1);
            const float* nl = m.forward_batch_decode(seqs.data(), cur.data(), B, /*want_logits=*/false, out.data());
            CHECK(nl == nullptr, "need_logits=false should return nullptr");
            for (int b = 0; b < B; ++b) {
                CHECK(out[static_cast<size_t>(b)] == ref_step2[static_cast<size_t>(b)],
                      "B=%d greedy b=%d got=%d ref=%d", B, b, out[static_cast<size_t>(b)], ref_step2[static_cast<size_t>(b)]);
            }
            for (SeqId sid : seqs) m.free_seq(sid);
            std::printf("    qwen38 kv8  B=%d (>8 rows, need_logits=false): exact argmax %d/%d\n", B, B, B);
        }
    }
    return true;
}

bool test_qwen38_cow_fork_prefix_rewind(MetalContext& ctx, const std::string& dir) {
    auto mp = load_qwen38_block(ctx, dir, 512, 8);
    Model& m = *mp;
    const int V = m.info().vocab_size;

    for (int prefix_len : {37, 64}) {
        std::vector<int> prefix(static_cast<size_t>(prefix_len));
        for (int t = 0; t < prefix_len; ++t) prefix[static_cast<size_t>(t)] = 100 + (t * 71) % 1800;

        // 4 diverging continuations (different first tokens after prefix)
        const int fork_toks[4] = {15, 250, 777, 1400};
        std::vector<std::vector<float>> ref_lg(4);
        std::vector<int> ref_am(4, -1);
        for (int b = 0; b < 4; ++b) {
            m.reset();
            m.forward(prefix.data(), prefix_len, nullptr);
            int am = -1;
            const float* lg = m.forward(&fork_toks[b], 1, &am);
            // Step 1 more greedy token to ensure COW page isolation across writes
            int am2 = -1;
            lg = m.forward(&am, 1, &am2);
            ref_lg[static_cast<size_t>(b)].assign(lg, lg + V);
            ref_am[static_cast<size_t>(b)] = am2;
        }

        // Prefill root once, fork 3 children (total 4), decode in one batch
        SeqId root = m.alloc_seq();
        CHECK(root != INVALID_SEQ, "alloc root failed");
        int root_first = -1;
        m.prefill_seq_chunk(root, prefix.data(), prefix_len, true, &root_first);
        CHECK(m.save_seq_ram_snapshot(root, prefix, 1), "save_seq_ram_snapshot failed");

        SeqId ids[4] = {root, m.fork_seq(root), m.fork_seq(root), m.fork_seq(root)};
        for (int b = 1; b < 4; ++b) CHECK(ids[b] != INVALID_SEQ && m.seq_position(ids[b]) == prefix_len, "fork_seq failed");

        int step1_am[4] = {-1, -1, -1, -1};
        m.forward_batch_decode(ids, fork_toks, 4, /*want_logits=*/false, step1_am);
        int step2_am[4] = {-1, -1, -1, -1};
        const float* blg = m.forward_batch_decode(ids, step1_am, 4, /*want_logits=*/true, step2_am);
        CHECK(blg != nullptr, "step2 batch decode failed");
        float md = 0.0f;
        for (int b = 0; b < 4; ++b) {
            md = std::max(md, max_abs_diff(ref_lg[static_cast<size_t>(b)], blg + static_cast<size_t>(b) * static_cast<size_t>(V)));
            CHECK(step2_am[b] == ref_am[b], "cow_fork(prefix=%d) b=%d got=%d ref=%d", prefix_len, b, step2_am[b], ref_am[b]);
        }
        CHECK(md < 0.02f, "cow_fork(prefix=%d) max_diff=%.5f", prefix_len, md);

        // Verify rewind_seq(root, prefix_len) restores exact RAM snapshot!
        CHECK(m.rewind_seq(root, prefix_len), "rewind_seq(prefix=%d) failed", prefix_len);
        CHECK(m.seq_position(root) == prefix_len, "rewind_seq pos mismatch");

        // Verify attach_cached_prefix hits exact prefix from live slot / RAM snapshot!
        SeqId attached = m.alloc_seq();
        CHECK(attached != INVALID_SEQ, "alloc attached failed");
        std::vector<int> extended = prefix;
        extended.push_back(fork_toks[2]);
        const int hit = m.attach_cached_prefix(attached, extended);
        CHECK(hit == prefix_len, "attach_cached_prefix expected %d got %d", prefix_len, hit);

        // Interleave chunked prefill of attached's remaining token, then decode alongside ids[2]
        int att_am1 = -1;
        m.prefill_seq_chunk(attached, &fork_toks[2], 1, true, &att_am1);
        int att_am2 = -1;
        const float* att_lg = m.prefill_seq_chunk(attached, &att_am1, 1, true, &att_am2);
        const float da = max_abs_diff(ref_lg[2], att_lg);
        CHECK(att_am2 == ref_am[2] && da < 0.02f, "attached parity failed am=%d ref=%d da=%.5f", att_am2, ref_am[2], da);

        for (int b = 0; b < 4; ++b) m.free_seq(ids[b]);
        m.free_seq(attached);
        std::printf("    qwen38 cow_fork + rewind + attach (prefix=%d): max_diff=%.5f (exact 4/4 + attach OK)\n",
                    prefix_len, md);
    }
    return true;
}

bool test_qwen38_scheduler_solo_spec_and_batch(MetalContext& ctx, const std::string& dir,
                                               const std::string& df_dir) {
    auto mp = load_qwen38_block(ctx, dir, 512, 8, df_dir);
    Model& m = *mp;
    CHECK(m.has_mtp() && m.supports_batched_decode(), "Qwen38 DFlash 2 + batch must be active");

    std::vector<int> p0(36), p1(36), p2(44);
    for (int i = 0; i < 36; ++i) {
        p0[static_cast<size_t>(i)] = 50 + (i * 29) % 1700;
        p1[static_cast<size_t>(i)] = p0[static_cast<size_t>(i)]; // shared prefix
    }
    p1.push_back(999);
    for (int i = 0; i < 44; ++i) p2[static_cast<size_t>(i)] = 400 + (i * 61) % 1500;

    auto run_ref = [&](const std::vector<int>& pr, int n_gen) {
        m.reset();
        std::vector<int> out;
        int next = -1;
        m.forward(pr.data(), static_cast<int>(pr.size()), &next);
        out.push_back(next);
        for (int i = 1; i < n_gen; ++i) {
            next = m.forward_greedy(next);
            out.push_back(next);
        }
        return out;
    };
    const std::vector<int> ref0 = run_ref(p0, 12);
    const std::vector<int> ref1 = run_ref(p1, 10);
    const std::vector<int> ref2 = run_ref(p2, 10);
    m.reset();

    BatchScheduler sched(m);
    SamplerConfig greedy{};
    greedy.temperature = 0.0f;

    // 1. Solo request -> should use B=1 MTP speculative fast-path!
    std::vector<int> got0;
    bool ok0 = false;
    std::string err0;
    {
        BatchRequestSpec r0;
        r0.prompt_ids = p0;
        r0.max_tokens = 12;
        r0.sampler_cfg = greedy;
        r0.on_token = [&](int, int tok) { got0.push_back(tok); return true; };
        r0.on_request_done = [&](bool ok, const std::string& err) { ok0 = ok; err0 = err; };
        sched.submit(std::move(r0));
        while (sched.step()) {}
        CHECK(ok0 && got0 == ref0, "solo MTP request diverged (ok=%d err=%s got=%zu vs %zu)",
              ok0 ? 1 : 0, err0.c_str(), got0.size(), ref0.size());
    }
    const auto st1 = sched.stats();
    CHECK(st1.spec_rounds > 0 && st1.spec_tokens > 0, "solo request did not use B=1 MTP fast-path (spec_rounds=%llu)",
          static_cast<unsigned long long>(st1.spec_rounds));

    // 2. Concurrent B=2 (p1 sharing prefix with p0 + independent p2) -> batched decode!
    std::vector<int> got1, got2;
    bool ok1 = false, ok2 = false;
    std::string err1, err2;
    {
        BatchRequestSpec r1, r2;
        r1.prompt_ids = p1; r1.max_tokens = 10; r1.sampler_cfg = greedy;
        r1.on_token = [&](int, int tok) { got1.push_back(tok); return true; };
        r1.on_request_done = [&](bool ok, const std::string& err) { ok1 = ok; err1 = err; };
        r2.prompt_ids = p2; r2.max_tokens = 10; r2.sampler_cfg = greedy;
        r2.on_token = [&](int, int tok) { got2.push_back(tok); return true; };
        r2.on_request_done = [&](bool ok, const std::string& err) { ok2 = ok; err2 = err; };
        sched.submit(std::move(r1));
        sched.submit(std::move(r2));
        while (sched.step()) {}
    }
    CHECK(ok1 && ok2, "concurrent batch failed: %s / %s", err1.c_str(), err2.c_str());
    CHECK(got1 == ref1, "concurrent r1 diverged from reference");
    CHECK(got2 == ref2, "concurrent r2 diverged from reference");

    const auto st2 = sched.stats();
    std::printf("    qwen38 BatchScheduler: solo spec_rounds=%llu spec_toks=%llu | concurrent B=2 exact (max_batch=%d)\n",
                static_cast<unsigned long long>(st1.spec_rounds),
                static_cast<unsigned long long>(st1.spec_tokens),
                st2.max_batch_seen);
    return true;
}

// ------------------------------------------------------------------------------------------------
// Qwen4 Synthetic Checkpoint (GDN + PLE + Full-Attn + QSA + Sparse MoE + HyperConn + MTP)
// ------------------------------------------------------------------------------------------------

struct TinyQ4Cfg {
    static constexpr int D           = 2048;
    static constexpr int HC          = 4;
    static constexpr int R           = 256;
    static constexpr int E           = 64;
    static constexpr int K           = 4;
    static constexpr int I           = 128;
    static constexpr int SI          = 128;
    static constexpr int LAYERS      = 4;
    static constexpr int FA_INT      = 4;
    static constexpr int HQ          = 8;
    static constexpr int HKV         = 2;
    static constexpr int DH          = 256;
    static constexpr int LIN_HK      = 8;
    static constexpr int LIN_HV      = 16;
    static constexpr int LIN_DK      = 128;
    static constexpr int LIN_DV      = 128;
    static constexpr int LIN_CONV    = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV;
    static constexpr int IH          = 4;
    static constexpr int ID          = 128;
    static constexpr int CR          = 4;
    static constexpr int QSA_BUDGET  = 64;   // topk = 16 -> sparse kicks in at pos >= 67
    static constexpr int PLE_LAYER_0 = 1;    // 0-based layer index (ple_layer_ids = [2])
    static constexpr int NGRAM_SIZE  = 3;
    static constexpr int HPN         = 4;
    static constexpr int PLE_DIM     = 512;  // 8 heads * 64 row_dim
    static constexpr int PLE_BASE    = 64;
    static constexpr int PLE_CONV_K  = 4;
    static constexpr int VOCAB       = 2048;
    static constexpr int EOS_ID      = 1;
};

void build_synthetic_qwen4(const std::string& dir, bool hot_cluster = false) {
    fs::create_directories(dir);
    Json::Object rp;
    rp["partial_rotary_factor"] = 0.25;
    rp["rope_theta"] = 10000000.0;

    Json::Array ple_ids;
    ple_ids.push_back(Json(static_cast<int64_t>(TinyQ4Cfg::PLE_LAYER_0 + 1))); // 1-based!

    Json::Object tc;
    tc["model_type"] = "qwen4_moe";
    tc["hidden_size"] = TinyQ4Cfg::D;
    tc["hc_count"] = TinyQ4Cfg::HC;
    tc["hc_lowrank"] = TinyQ4Cfg::R;
    tc["num_experts"] = TinyQ4Cfg::E;
    tc["num_experts_per_tok"] = TinyQ4Cfg::K;
    tc["moe_intermediate_size"] = TinyQ4Cfg::I;
    tc["shared_expert_intermediate_size"] = TinyQ4Cfg::SI;
    tc["num_hidden_layers"] = TinyQ4Cfg::LAYERS;
    tc["full_attention_interval"] = TinyQ4Cfg::FA_INT;
    tc["num_attention_heads"] = TinyQ4Cfg::HQ;
    tc["num_key_value_heads"] = TinyQ4Cfg::HKV;
    tc["head_dim"] = TinyQ4Cfg::DH;
    tc["rms_norm_eps"] = 1e-6;
    tc["output_gate_type"] = "sigmoid";
    tc["linear_num_key_heads"] = TinyQ4Cfg::LIN_HK;
    tc["linear_num_value_heads"] = TinyQ4Cfg::LIN_HV;
    tc["linear_key_head_dim"] = TinyQ4Cfg::LIN_DK;
    tc["linear_value_head_dim"] = TinyQ4Cfg::LIN_DV;
    tc["linear_conv_kernel_dim"] = 4;
    tc["indexer_n_heads"] = TinyQ4Cfg::IH;
    tc["indexer_head_dim"] = TinyQ4Cfg::ID;
    tc["indexer_kv_heads"] = 1;
    tc["indexer_compress_ratio"] = TinyQ4Cfg::CR;
    tc["indexer_budget"] = TinyQ4Cfg::QSA_BUDGET;
    tc["ple_layer_ids"] = Json(std::move(ple_ids));
    tc["ngram_size"] = TinyQ4Cfg::NGRAM_SIZE;
    tc["heads_per_ngram"] = TinyQ4Cfg::HPN;
    tc["ngram_vocab_size_base"] = TinyQ4Cfg::PLE_BASE;
    tc["ple_embed_dim"] = TinyQ4Cfg::PLE_DIM;
    tc["ple_conv_kernel_size"] = TinyQ4Cfg::PLE_CONV_K;
    tc["seed"] = 1234;
    tc["vocab_size"] = TinyQ4Cfg::VOCAB;
    tc["eos_token_id"] = TinyQ4Cfg::EOS_ID;
    tc["max_position_embeddings"] = 4096;
    tc["tie_word_embeddings"] = false;
    tc["rope_parameters"] = Json(std::move(rp));

    Json::Object cfg;
    cfg["model_type"] = "qwen4_moe";
    cfg["text_config"] = Json(std::move(tc));
    {
        std::ofstream ofs(dir + "/config.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(cfg)).dump();
    }

    uint64_t rng = 0x94A4B4C4D4E4F401ull;
    SyntheticSafetensorsWriter sw;
    auto make_bf16 = [&](int n, float base_val, float spread = 0.05f) {
        std::vector<uint16_t> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            float u = static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f;
            v[static_cast<size_t>(i)] = f32_to_bf16(base_val + spread * (u - 0.5f));
        }
        return v;
    };
    auto add_hc = [&](SyntheticSafetensorsWriter& w, const std::string& pfx, bool combine) {
        const int K = TinyQ4Cfg::HC * TinyQ4Cfg::D;
        w.add_bf16(pfx + ".hc_norm.weight", {K}, make_bf16(K, 1.0f, 0.04f));
        w.add_q4_linear(pfx + ".input_mix_weight_down", TinyQ4Cfg::R + (combine ? TinyQ4Cfg::HC : 0), K, rng, 0.008f);
        w.add_q4_linear(pfx + ".input_mix_weight_up", K, TinyQ4Cfg::R, rng, 0.008f);
    };
    auto add_moe = [&](SyntheticSafetensorsWriter& w, const std::string& pfx) {
        std::vector<uint16_t> gw = make_bf16(TinyQ4Cfg::E * TinyQ4Cfg::D, 0.0f, 0.08f);
        // Give each expert a distinct 32-dim receptive block so tokens route heterogeneously with realistic top-K margins.
        for (int e = 0; e < TinyQ4Cfg::E; ++e) {
            const int blk = (e * 32) % TinyQ4Cfg::D;
            const float sign = (e & 1) ? 0.4f : -0.4f;
            for (int j = 0; j < 32; ++j) gw[static_cast<size_t>(e) * TinyQ4Cfg::D + static_cast<size_t>(blk + j)] = f32_to_bf16(sign);
        }
        w.add_bf16(pfx + ".gate.weight", {TinyQ4Cfg::E, TinyQ4Cfg::D}, gw);
        w.add_q4_stacked(pfx + ".switch_mlp.gate_proj", TinyQ4Cfg::E, TinyQ4Cfg::I, TinyQ4Cfg::D, rng, 0.004f);
        w.add_q4_stacked(pfx + ".switch_mlp.up_proj",   TinyQ4Cfg::E, TinyQ4Cfg::I, TinyQ4Cfg::D, rng, 0.004f);
        w.add_q4_stacked(pfx + ".switch_mlp.down_proj", TinyQ4Cfg::E, TinyQ4Cfg::D, TinyQ4Cfg::I, rng, 0.004f);
        w.add_q4_linear(pfx + ".shared_expert.gate_proj", TinyQ4Cfg::SI, TinyQ4Cfg::D, rng, 0.01f);
        w.add_q4_linear(pfx + ".shared_expert.up_proj",   TinyQ4Cfg::SI, TinyQ4Cfg::D, rng, 0.01f);
        w.add_q4_linear(pfx + ".shared_expert.down_proj", TinyQ4Cfg::D, TinyQ4Cfg::SI, rng, 0.01f);
        w.add_q4_linear(pfx + ".shared_expert_gate", 1, TinyQ4Cfg::D, rng, 0.01f);
    };
    auto add_attn = [&](SyntheticSafetensorsWriter& w, const std::string& pfx) {
        w.add_q4_linear(pfx + ".q_proj", 2 * TinyQ4Cfg::HQ * TinyQ4Cfg::DH, TinyQ4Cfg::D, rng, 0.01f);
        w.add_q4_linear(pfx + ".k_proj", TinyQ4Cfg::HKV * TinyQ4Cfg::DH,    TinyQ4Cfg::D, rng, 0.01f);
        w.add_q4_linear(pfx + ".v_proj", TinyQ4Cfg::HKV * TinyQ4Cfg::DH,    TinyQ4Cfg::D, rng, 0.01f);
        w.add_q4_linear(pfx + ".o_proj", TinyQ4Cfg::D, TinyQ4Cfg::HQ * TinyQ4Cfg::DH,     rng, 0.01f);
        w.add_bf16(pfx + ".q_norm.weight", {TinyQ4Cfg::DH}, make_bf16(TinyQ4Cfg::DH, 1.0f, 0.04f));
        w.add_bf16(pfx + ".k_norm.weight", {TinyQ4Cfg::DH}, make_bf16(TinyQ4Cfg::DH, 1.0f, 0.04f));
        w.add_q4_linear(pfx + ".indexer.index_qk_proj", (TinyQ4Cfg::IH + 1) * TinyQ4Cfg::ID, TinyQ4Cfg::D, rng, 0.012f);
        w.add_bf16(pfx + ".indexer.q_layernorm.weight", {TinyQ4Cfg::ID}, make_bf16(TinyQ4Cfg::ID, 1.0f, 0.04f));
        w.add_bf16(pfx + ".indexer.k_layernorm.weight", {TinyQ4Cfg::ID}, make_bf16(TinyQ4Cfg::ID, 1.0f, 0.04f));
    };

    sw.add_q4_linear("model.embed_tokens", TinyQ4Cfg::VOCAB, TinyQ4Cfg::D, rng, 0.03f);
    sw.add_q4_linear("lm_head", TinyQ4Cfg::VOCAB, TinyQ4Cfg::D, rng, 0.015f, hot_cluster);
    add_hc(sw, "model.hyper_connection_mixer", /*combine=*/false);

    for (int i = 0; i < TinyQ4Cfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i);
        const bool is_attn = ((i + 1) % TinyQ4Cfg::FA_INT) == 0;
        add_hc(sw, lp + ".attn_hyper_connection", /*combine=*/true);
        add_hc(sw, lp + ".mlp_hyper_connection",  /*combine=*/true);
        add_moe(sw, lp + ".mlp");
        if (is_attn) {
            add_attn(sw, lp + ".self_attn");
        } else {
            sw.add_q4_linear(lp + ".linear_attn.in_proj_qkv", TinyQ4Cfg::LIN_CONV, TinyQ4Cfg::D, rng, 0.01f);
            sw.add_q4_linear(lp + ".linear_attn.in_proj_z",   TinyQ4Cfg::LIN_HV * TinyQ4Cfg::LIN_DV, TinyQ4Cfg::D, rng, 0.01f);
            sw.add_q4_linear(lp + ".linear_attn.in_proj_a",   TinyQ4Cfg::LIN_HV, TinyQ4Cfg::D, rng, 0.015f);
            sw.add_q4_linear(lp + ".linear_attn.in_proj_b",   TinyQ4Cfg::LIN_HV, TinyQ4Cfg::D, rng, 0.015f);
            sw.add_q4_linear(lp + ".linear_attn.out_proj",    TinyQ4Cfg::D, TinyQ4Cfg::LIN_HV * TinyQ4Cfg::LIN_DV, rng, 0.01f);
            sw.add_bf16(lp + ".linear_attn.conv1d.weight", {TinyQ4Cfg::LIN_CONV, 4, 1}, make_bf16(TinyQ4Cfg::LIN_CONV * 4, 0.12f, 0.08f));
            sw.add_bf16(lp + ".linear_attn.A_log",         {TinyQ4Cfg::LIN_HV}, make_bf16(TinyQ4Cfg::LIN_HV, -1.5f, 0.2f));
            sw.add_bf16(lp + ".linear_attn.dt_bias",       {TinyQ4Cfg::LIN_HV}, make_bf16(TinyQ4Cfg::LIN_HV, -1.0f, 0.2f));
            sw.add_bf16(lp + ".linear_attn.norm.weight",   {TinyQ4Cfg::LIN_DV}, make_bf16(TinyQ4Cfg::LIN_DV, 0.9f, 0.05f));
        }
        if (i == TinyQ4Cfg::PLE_LAYER_0) {
            q4m::PleHashConfig phc{};
            phc.vocab_size = TinyQ4Cfg::VOCAB;
            phc.ngram_vocab_size_base = TinyQ4Cfg::PLE_BASE;
            phc.seed = 1234;
            phc.ngram_size = TinyQ4Cfg::NGRAM_SIZE;
            phc.heads_per_ngram = TinyQ4Cfg::HPN;
            phc.ple_index = 0;
            phc.eos = TinyQ4Cfg::EOS_ID;
            q4m::PleHash ph(phc);
            const int row_dim = TinyQ4Cfg::PLE_DIM / static_cast<int>(ph.heads);
            const std::string pp = lp + ".ple";
            for (uint32_t h = 0; h < ph.heads; ++h) {
                sw.add_q4_linear(pp + ".ple_embedding.ngram_embedding." + std::to_string(h),
                                 static_cast<int>(ph.sizes[h]), row_dim, rng, 0.02f);
            }
            const int C = TinyQ4Cfg::HC * TinyQ4Cfg::D;
            sw.add_q4_linear(pp + ".key_proj",   C, TinyQ4Cfg::PLE_DIM, rng, 0.01f);
            sw.add_q4_linear(pp + ".value_proj", TinyQ4Cfg::D, TinyQ4Cfg::PLE_DIM, rng, 0.01f);
            sw.add_bf16(pp + ".norm_key.weight",   {C}, make_bf16(C, 1.0f, 0.04f));
            sw.add_bf16(pp + ".norm_query.weight", {C}, make_bf16(C, 1.0f, 0.04f));
            sw.add_bf16(pp + ".norm_conv.weight",  {C}, make_bf16(C, 1.0f, 0.04f));
            sw.add_bf16(pp + ".conv1d.weight",     {C, TinyQ4Cfg::PLE_CONV_K, 1},
                        make_bf16(C * TinyQ4Cfg::PLE_CONV_K, 0.1f, 0.08f));
        }
    }
    sw.write_to(dir + "/model.safetensors");
}

bool test_qwen4_ragged_batch_parity(MetalContext& ctx, const std::string& dir) {
    // Two ragged regimes:
    //  (A) All dense (< 67 tok): exercises q4b_attn_dec_paged_batch across KV16/8/4 + PLE + GDN
    //  (B) Mixed dense + QSA sparse (5..120 tok, sparse threshold = 67): exercises q4b_qsa_{score,topk,attn} across KV16/8/4
    const std::vector<std::vector<int>> regimes = {
        {5, 13, 21, 32, 37, 50},
        {5, 19, 32, 37, 73, 120},
    };
    const char* regime_names[2] = {"dense", "mixed-QSA"};
    constexpr int STEPS = 4;

    for (int kv_bits : {16, 8, 4}) {
        Qwen4Model m(ctx, dir, /*max_seq_len=*/512, /*ane=*/{}, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                     /*enable_pld=*/false, /*kv_bits=*/kv_bits, /*dflash_dir=*/"off");
        CHECK(m.supports_batched_decode(), "Qwen4Model must support batched decode");
        CHECK(m.max_batch_seqs() >= 8, "Qwen4Model max_batch_seqs=%d expected >= 8", m.max_batch_seqs());
        const int V = m.info().vocab_size;

        for (size_t ri = 0; ri < regimes.size(); ++ri) {
            const auto& lens = regimes[ri];
            std::vector<std::vector<int>> prompts(lens.size());
            for (size_t b = 0; b < lens.size(); ++b) {
                prompts[b].resize(static_cast<size_t>(lens[b]));
                for (int t = 0; t < lens[b]; ++t) {
                    prompts[b][static_cast<size_t>(t)] = 10 + static_cast<int>((ri * 503 + b * 293 + static_cast<size_t>(t) * 37) % 1900);
                }
            }

            std::vector<std::vector<int>> ref_toks(lens.size());
            std::vector<std::vector<std::vector<float>>> ref_logits(lens.size());
            for (size_t b = 0; b < lens.size(); ++b) {
                m.reset();
                int next = -1;
                const float* lg = m.forward(prompts[b].data(), static_cast<int>(prompts[b].size()), &next);
                CHECK(lg != nullptr && next >= 0 && next < V, "qwen4 ref prefill failed");
                ref_toks[b].push_back(next);
                for (int s = 0; s < STEPS; ++s) {
                    int am = -1;
                    lg = m.forward(&next, 1, &am);
                    CHECK(lg != nullptr && am >= 0 && am < V, "qwen4 ref decode failed");
                    ref_logits[b].emplace_back(lg, lg + V);
                    ref_toks[b].push_back(am);
                    next = am;
                }
            }
            m.reset();

            std::vector<SeqId> seqs(lens.size(), INVALID_SEQ);
            std::vector<int> cur_toks(lens.size(), 0);
            for (size_t b = 0; b < lens.size(); ++b) {
                seqs[b] = m.alloc_seq();
                CHECK(seqs[b] != INVALID_SEQ, "qwen4 alloc_seq failed");
                int first = -1;
                const float* lg = m.prefill_seq_chunk(seqs[b], prompts[b].data(), static_cast<int>(prompts[b].size()), true, &first);
                CHECK(lg != nullptr && first == ref_toks[b][0], "qwen4 prefill_seq_chunk mismatch b=%zu got=%d ref=%d",
                      b, first, ref_toks[b][0]);
                cur_toks[b] = first;
            }

            std::vector<float> diffs;
            double worst_cos = 1.0;
            int matched = 0, total = 0;
            std::vector<int> out_am(lens.size(), -1);
            for (int s = 0; s < STEPS; ++s) {
                const float* blg = m.forward_batch_decode(seqs.data(), cur_toks.data(),
                                                          static_cast<int>(seqs.size()),
                                                          /*want_logits=*/true, out_am.data());
                CHECK(blg != nullptr, "qwen4 forward_batch_decode returned null logits");
                for (size_t b = 0; b < lens.size(); ++b) {
                    const float* row = blg + b * static_cast<size_t>(V);
                    const float d = max_abs_diff(ref_logits[b][static_cast<size_t>(s)], row);
                    const double cs = cosine_sim(ref_logits[b][static_cast<size_t>(s)], row);
                    diffs.push_back(d);
                    worst_cos = std::min(worst_cos, cs);
                    ++total;
                    if (out_am[b] == ref_toks[b][static_cast<size_t>(s + 1)]) ++matched;
                    CHECK(cs > 0.999, "qwen4 %s kv%d b=%zu step=%d cos=%.6f <= 0.999 (diff=%.5f am=%d ref=%d)",
                          regime_names[ri], kv_bits, b, s, cs, d, out_am[b], ref_toks[b][static_cast<size_t>(s + 1)]);
                    CHECK(out_am[b] == ref_toks[b][static_cast<size_t>(s + 1)],
                          "qwen4 %s kv%d b=%zu step=%d argmax=%d != ref=%d (diff=%.5f cos=%.6f)",
                          regime_names[ri], kv_bits, b, s, out_am[b], ref_toks[b][static_cast<size_t>(s + 1)], d, cs);
                    cur_toks[b] = out_am[b];
                }
            }
            std::sort(diffs.begin(), diffs.end());
            const float med_diff = diffs[diffs.size() / 2u];
            const float med_tol = (kv_bits == 4) ? 0.05f : 0.015f;
            CHECK(med_diff < med_tol, "qwen4 %s kv%d median max_diff=%.5f >= %.3f",
                  regime_names[ri], kv_bits, med_diff, med_tol);
            for (SeqId sid : seqs) m.free_seq(sid);
            std::printf("    qwen4 kv%-2d %-9s B=6 ragged: med_diff=%.5f min_cos=%.6f (exact argmax %d/%d)\n",
                        kv_bits, regime_names[ri], med_diff, worst_cos, matched, total);
        }
    }

    // Exercise B = min(10, max_batch_seqs) (>8 rows: unfused MoE + multi-chunk LM head + want_logits=false)
    {
        Qwen4Model m(ctx, dir, 512, {}, "off", 0, false, 8, "off");
        const int B = std::min(10, m.max_batch_seqs());
        if (B > 8) {
            std::vector<std::vector<int>> ps(static_cast<size_t>(B));
            std::vector<int> ref1(static_cast<size_t>(B)), ref2(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const int len = 8 + b * 9; // crosses dense (<67) and QSA sparse (>=67) in one B=10 batch!
                ps[static_cast<size_t>(b)].resize(static_cast<size_t>(len));
                for (int t = 0; t < len; ++t) ps[static_cast<size_t>(b)][static_cast<size_t>(t)] = 25 + (b * 101 + t * 19) % 1800;
                m.reset();
                int t1 = -1;
                m.forward(ps[static_cast<size_t>(b)].data(), len, &t1);
                ref1[static_cast<size_t>(b)] = t1;
                ref2[static_cast<size_t>(b)] = m.forward_greedy(t1);
            }
            m.reset();
            std::vector<SeqId> seqs(static_cast<size_t>(B));
            std::vector<int> cur(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                seqs[static_cast<size_t>(b)] = m.alloc_seq();
                int t1 = -1;
                m.prefill_seq_chunk(seqs[static_cast<size_t>(b)], ps[static_cast<size_t>(b)].data(),
                                    static_cast<int>(ps[static_cast<size_t>(b)].size()), true, &t1);
                CHECK(t1 == ref1[static_cast<size_t>(b)], "qwen4 B=%d prefill mismatch b=%d", B, b);
                cur[static_cast<size_t>(b)] = t1;
            }
            std::vector<int> out(static_cast<size_t>(B), -1);
            const float* nl = m.forward_batch_decode(seqs.data(), cur.data(), B, /*want_logits=*/false, out.data());
            CHECK(nl == nullptr, "qwen4 need_logits=false should return nullptr");
            for (int b = 0; b < B; ++b) {
                CHECK(out[static_cast<size_t>(b)] == ref2[static_cast<size_t>(b)],
                      "qwen4 B=%d greedy b=%d got=%d ref=%d", B, b, out[static_cast<size_t>(b)], ref2[static_cast<size_t>(b)]);
            }
            for (SeqId sid : seqs) m.free_seq(sid);
            std::printf("    qwen4 kv8  B=%d (>8 rows, mixed-QSA, need_logits=false): exact argmax %d/%d\n", B, B, B);
        }
    }
    return true;
}

bool test_qwen4_cow_fork_prefix_rewind(MetalContext& ctx, const std::string& dir) {
    Qwen4Model m(ctx, dir, 512, {}, "off", 0, false, 8, "off");
    const int V = m.info().vocab_size;

    // Test partial page (37, non-multiple of CR=4!), sealed page (64), AND post-QSA-sparse boundary (75)!
    for (int prefix_len : {37, 64, 75}) {
        std::vector<int> prefix(static_cast<size_t>(prefix_len));
        for (int t = 0; t < prefix_len; ++t) prefix[static_cast<size_t>(t)] = 100 + (t * 73) % 1800;

        const int fork_toks[4] = {15, 250, 777, 1400};
        std::vector<std::vector<float>> ref_lg(4);
        std::vector<int> ref_am(4, -1);
        for (int b = 0; b < 4; ++b) {
            m.reset();
            m.forward(prefix.data(), prefix_len, nullptr);
            int am = -1;
            const float* lg = m.forward(&fork_toks[b], 1, &am);
            int am2 = -1;
            lg = m.forward(&am, 1, &am2);
            int am3 = -1;
            lg = m.forward(&am2, 1, &am3); // crosses next CR=4 block boundary!
            ref_lg[static_cast<size_t>(b)].assign(lg, lg + V);
            ref_am[static_cast<size_t>(b)] = am3;
        }
        m.reset();

        SeqId root = m.alloc_seq();
        CHECK(root != INVALID_SEQ, "qwen4 alloc root failed");
        int root_first = -1;
        m.prefill_seq_chunk(root, prefix.data(), prefix_len, true, &root_first);
        CHECK(m.save_seq_ram_snapshot(root, prefix, 1), "qwen4 save_seq_ram_snapshot failed");

        SeqId ids[4] = {root, m.fork_seq(root), m.fork_seq(root), m.fork_seq(root)};
        for (int b = 1; b < 4; ++b) CHECK(ids[b] != INVALID_SEQ && m.seq_position(ids[b]) == prefix_len, "qwen4 fork_seq failed");

        int step1_am[4] = {-1, -1, -1, -1};
        m.forward_batch_decode(ids, fork_toks, 4, /*want_logits=*/false, step1_am);
        int step2_am[4] = {-1, -1, -1, -1};
        m.forward_batch_decode(ids, step1_am, 4, /*want_logits=*/false, step2_am);
        int step3_am[4] = {-1, -1, -1, -1};
        const float* blg = m.forward_batch_decode(ids, step2_am, 4, /*want_logits=*/true, step3_am);
        CHECK(blg != nullptr, "qwen4 step3 batch decode failed");

        float md = 0.0f;
        for (int b = 0; b < 4; ++b) {
            md = std::max(md, max_abs_diff(ref_lg[static_cast<size_t>(b)], blg + static_cast<size_t>(b) * static_cast<size_t>(V)));
            CHECK(step3_am[b] == ref_am[b], "qwen4 cow_fork(prefix=%d) b=%d got=%d ref=%d", prefix_len, b, step3_am[b], ref_am[b]);
        }
        CHECK(md < 0.025f, "qwen4 cow_fork(prefix=%d) max_diff=%.5f", prefix_len, md);

        // Verify rewind_seq(root, prefix_len) restores exact RAM snapshot!
        CHECK(m.rewind_seq(root, prefix_len), "qwen4 rewind_seq(prefix=%d) failed", prefix_len);
        CHECK(m.seq_position(root) == prefix_len, "qwen4 rewind_seq pos mismatch");

        // Verify attach_cached_prefix hits exact prefix (tests PLE ring un-rotate + QSA 4-row tail restore!)
        SeqId attached = m.alloc_seq();
        CHECK(attached != INVALID_SEQ, "qwen4 alloc attached failed");
        std::vector<int> extended = prefix;
        extended.push_back(fork_toks[2]);
        const int hit = m.attach_cached_prefix(attached, extended);
        CHECK(hit == prefix_len, "qwen4 attach_cached_prefix expected %d got %d", prefix_len, hit);

        int a1 = -1, a2 = -1, a3 = -1;
        m.prefill_seq_chunk(attached, &fork_toks[2], 1, true, &a1);
        m.prefill_seq_chunk(attached, &a1, 1, true, &a2);
        const float* att_lg = m.prefill_seq_chunk(attached, &a2, 1, true, &a3);
        const float da = max_abs_diff(ref_lg[2], att_lg);
        CHECK(a3 == ref_am[2] && da < 0.025f, "qwen4 attached parity failed am=%d ref=%d da=%.5f", a3, ref_am[2], da);

        for (int b = 0; b < 4; ++b) m.free_seq(ids[b]);
        m.free_seq(attached);
        std::printf("    qwen4 cow_fork + rewind + attach (prefix=%d): max_diff=%.5f (exact 4/4 + attach OK)\n",
                    prefix_len, md);
    }
    return true;
}

bool test_qwen4_scheduler_solo_spec_and_batch(MetalContext& ctx, const std::string& dir,
                                              const std::string& df_dir) {
    Qwen4Model m(ctx, dir, 512, {}, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                 /*enable_pld=*/false, /*kv_bits=*/8, /*dflash_dir=*/df_dir);
    CHECK(m.has_mtp() && m.supports_batched_decode(), "Qwen4 DFlash 2 + batch must be active");

    std::vector<int> p0(36), p1(36), p2(44);
    for (int i = 0; i < 36; ++i) {
        p0[static_cast<size_t>(i)] = 50 + (i * 29) % 1700;
        p1[static_cast<size_t>(i)] = p0[static_cast<size_t>(i)];
    }
    p1.push_back(999);
    for (int i = 0; i < 44; ++i) p2[static_cast<size_t>(i)] = 400 + (i * 61) % 1500;

    auto run_ref = [&](const std::vector<int>& pr, int n_gen) {
        m.reset();
        std::vector<int> out;
        int next = -1;
        m.forward(pr.data(), static_cast<int>(pr.size()), &next);
        out.push_back(next);
        for (int i = 1; i < n_gen; ++i) {
            next = m.forward_greedy(next);
            out.push_back(next);
        }
        return out;
    };
    const std::vector<int> ref0 = run_ref(p0, 12);
    const std::vector<int> ref1 = run_ref(p1, 10);
    const std::vector<int> ref2 = run_ref(p2, 10);
    m.reset();

    BatchScheduler sched(m);
    SamplerConfig greedy{};
    greedy.temperature = 0.0f;

    // 1. Solo request -> uses native B=1 MTP fast-path!
    std::vector<int> got0;
    bool ok0 = false;
    std::string err0;
    {
        BatchRequestSpec r0;
        r0.prompt_ids = p0; r0.max_tokens = 12; r0.sampler_cfg = greedy;
        r0.on_token = [&](int, int tok) { got0.push_back(tok); return true; };
        r0.on_request_done = [&](bool ok, const std::string& err) { ok0 = ok; err0 = err; };
        sched.submit(std::move(r0));
        while (sched.step()) {}
        CHECK(ok0 && got0 == ref0, "qwen4 solo MTP request diverged (ok=%d err=%s got=%zu vs %zu)",
              ok0 ? 1 : 0, err0.c_str(), got0.size(), ref0.size());
    }
    const auto st1 = sched.stats();
    CHECK(st1.spec_rounds > 0 && st1.spec_tokens > 0, "qwen4 solo request did not use B=1 MTP fast-path (spec_rounds=%llu)",
          static_cast<unsigned long long>(st1.spec_rounds));

    // 2. Concurrent B=2 (p1 sharing prefix with p0 + independent p2) -> batched decode!
    std::vector<int> got1, got2;
    bool ok1 = false, ok2 = false;
    std::string err1, err2;
    {
        BatchRequestSpec r1, r2;
        r1.prompt_ids = p1; r1.max_tokens = 10; r1.sampler_cfg = greedy;
        r1.on_token = [&](int, int tok) { got1.push_back(tok); return true; };
        r1.on_request_done = [&](bool ok, const std::string& err) { ok1 = ok; err1 = err; };
        r2.prompt_ids = p2; r2.max_tokens = 10; r2.sampler_cfg = greedy;
        r2.on_token = [&](int, int tok) { got2.push_back(tok); return true; };
        r2.on_request_done = [&](bool ok, const std::string& err) { ok2 = ok; err2 = err; };
        sched.submit(std::move(r1));
        sched.submit(std::move(r2));
        while (sched.step()) {}
    }
    CHECK(ok1 && ok2, "qwen4 concurrent batch failed: %s / %s", err1.c_str(), err2.c_str());
    CHECK(got1 == ref1, "qwen4 concurrent r1 diverged from reference");
    CHECK(got2 == ref2, "qwen4 concurrent r2 diverged from reference");

    const auto st2 = sched.stats();
    CHECK(st2.max_batch_seen >= 2, "qwen4 BatchScheduler never reached batch >= 2");
    std::printf("    qwen4 BatchScheduler: solo spec_rounds=%llu spec_toks=%llu | concurrent B=2 exact (max_batch=%d)\n",
                static_cast<unsigned long long>(st1.spec_rounds),
                static_cast<unsigned long long>(st1.spec_tokens),
                st2.max_batch_seen);
    return true;
}

// ============================================================================
// Stage 3 Tests: Batched Speculative Decoding (B=2..4 DFlash 2) & Auto-LCP Pinning
// ============================================================================

bool run_batch_spec_suite(Model& m, const char* tag, const std::vector<int>& ragged_lens, int sparse_prefix_len) {
    CHECK(m.supports_batch_spec(), "%s: supports_batch_spec must be true", tag);
    CHECK(m.max_batch_spec_seqs() >= 4, "%s: max_batch_spec_seqs=%d expected >= 4", tag, m.max_batch_spec_seqs());
    const int V = m.info().vocab_size;

    auto gen_prompt = [](int seed_id, int len) {
        std::vector<int> p(static_cast<size_t>(len));
        for (int t = 0; t < len; ++t) {
            p[static_cast<size_t>(t)] = 20 + ((seed_id * 173 + t * 47) % 1800);
        }
        return p;
    };
    auto run_solo_ref = [&](const std::vector<int>& pr, int n_gen) {
        m.reset();
        std::vector<int> out;
        out.reserve(static_cast<size_t>(n_gen));
        int next = -1;
        m.forward(pr.data(), static_cast<int>(pr.size()), &next);
        out.push_back(next);
        for (int i = 1; i < n_gen; ++i) {
            next = m.forward_greedy(next);
            out.push_back(next);
        }
        return out;
    };

    // (A) Greedy exact parity across B = 2, 3, 4 with ragged lengths (crossing page & QSA/CR=4 boundaries).
    constexpr int N_GEN = 12;
    for (int B : {2, 3, 4}) {
        std::vector<std::vector<int>> prompts(static_cast<size_t>(B));
        std::vector<std::vector<int>> refs(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            prompts[static_cast<size_t>(b)] = gen_prompt(B * 10 + b, ragged_lens[static_cast<size_t>(b)]);
            refs[static_cast<size_t>(b)] = run_solo_ref(prompts[static_cast<size_t>(b)], N_GEN);
        }
        m.reset();

        std::vector<SeqId> seqs(static_cast<size_t>(B), INVALID_SEQ);
        std::vector<std::vector<int>> got(static_cast<size_t>(B));
        std::vector<int> anchors(static_cast<size_t>(B), 0);
        for (int b = 0; b < B; ++b) {
            seqs[static_cast<size_t>(b)] = m.alloc_seq();
            CHECK(seqs[static_cast<size_t>(b)] != INVALID_SEQ, "%s B=%d alloc_seq failed", tag, B);
            int first = -1;
            m.prefill_seq_chunk(seqs[static_cast<size_t>(b)], prompts[static_cast<size_t>(b)].data(),
                                static_cast<int>(prompts[static_cast<size_t>(b)].size()), true, &first);
            CHECK(first == refs[static_cast<size_t>(b)][0], "%s B=%d prefill mismatch b=%d", tag, B, b);
            got[static_cast<size_t>(b)].push_back(first);
            anchors[static_cast<size_t>(b)] = first;
        }

        int total_drafted = 0, total_accepted = 0, rounds = 0;
        while (true) {
            std::vector<SeqId> act_seqs;
            std::vector<int> act_anchors;
            std::vector<int> act_max_toks;
            std::vector<int> act_idx;
            for (int b = 0; b < B; ++b) {
                const int rem = N_GEN - static_cast<int>(got[static_cast<size_t>(b)].size());
                if (rem <= 0) continue;
                act_seqs.push_back(seqs[static_cast<size_t>(b)]);
                act_anchors.push_back(anchors[static_cast<size_t>(b)]);
                act_max_toks.push_back(rem);
                act_idx.push_back(b);
            }
            if (act_seqs.empty()) break;
            std::vector<std::vector<int>> round_out(act_seqs.size());
            StepStats st{};
            m.forward_batch_spec(act_seqs.data(), act_anchors.data(), nullptr, act_max_toks.data(),
                                 static_cast<int>(act_seqs.size()), round_out.data(), &st);
            total_drafted += st.mtp_drafted;
            total_accepted += st.mtp_accepted;
            ++rounds;
            for (size_t k = 0; k < act_idx.size(); ++k) {
                const int b = act_idx[k];
                CHECK(!round_out[k].empty() && static_cast<int>(round_out[k].size()) <= act_max_toks[k],
                      "%s B=%d bad round_out size=%zu (rem=%d)", tag, B, round_out[k].size(), act_max_toks[k]);
                for (int tok : round_out[k]) got[static_cast<size_t>(b)].push_back(tok);
                anchors[static_cast<size_t>(b)] = round_out[k].back();
            }
        }
        // Defect #14: batched speculation test must verify real accepted drafts (not zero-accept tautology).
        CHECK(total_drafted > 0 && total_accepted > 0,
              "%s B=%d must accept speculative drafts (drafted=%d accepted=%d)", tag, B, total_drafted, total_accepted);
        for (int b = 0; b < B; ++b) {
            CHECK(got[static_cast<size_t>(b)] == refs[static_cast<size_t>(b)],
                  "%s B=%d stream %d diverged from solo greedy ref", tag, B, b);
            CHECK(m.seq_position(seqs[static_cast<size_t>(b)]) ==
                      static_cast<int>(prompts[static_cast<size_t>(b)].size()) + N_GEN - 1,
                  "%s B=%d stream %d seq_position=%d expected %d",
                  tag, B, b, m.seq_position(seqs[static_cast<size_t>(b)]),
                  static_cast<int>(prompts[static_cast<size_t>(b)].size()) + N_GEN - 1);
            m.free_seq(seqs[static_cast<size_t>(b)]);
        }
        std::printf("    %-6s batch_spec B=%d greedy ragged: exact %d/%d toks (drafted=%d acc=%d rounds=%d)\n",
                    tag, B, B * N_GEN, B * N_GEN, total_drafted, total_accepted, rounds);
    }

    // (B) Mid-stream deferred-commit lifecycle interleaving:
    //     forward_batch_spec(B=2) -> fork_seq + save_seq_ram_snapshot -> forward_batch_spec(B=3) -> solo MTP drain!
    {
        const std::vector<int> p0 = gen_prompt(70, 35);
        const std::vector<int> p1 = gen_prompt(71, sparse_prefix_len);
        const std::vector<int> ref0 = run_solo_ref(p0, 12);
        const std::vector<int> ref1 = run_solo_ref(p1, 12);
        m.reset();

        SeqId s0 = m.alloc_seq();
        SeqId s1 = m.alloc_seq();
        int a0 = -1, a1 = -1;
        m.prefill_seq_chunk(s0, p0.data(), static_cast<int>(p0.size()), true, &a0);
        m.prefill_seq_chunk(s1, p1.data(), static_cast<int>(p1.size()), true, &a1);
        std::vector<int> g0 = {a0}, g1 = {a1};

        // Run 2 batched spec rounds (leaving a deferred commit active!).
        for (int r = 0; r < 2; ++r) {
            SeqId pair[2] = {s0, s1};
            int anc[2] = {g0.back(), g1.back()};
            int cap[2] = {12 - static_cast<int>(g0.size()), 12 - static_cast<int>(g1.size())};
            std::vector<int> out[2];
            m.forward_batch_spec(pair, anc, nullptr, cap, 2, out);
            for (int t : out[0]) g0.push_back(t);
            for (int t : out[1]) g1.push_back(t);
        }

        // Fork s1 while deferred batch commit is pending! Also save snapshot of s0!
        SeqId s2 = m.fork_seq(s1);
        CHECK(s2 != INVALID_SEQ && m.seq_position(s2) == m.seq_position(s1),
              "%s mid-spec fork_seq failed", tag);
        std::vector<int> g2 = g1;
        std::vector<int> snap_toks = p0;
        snap_toks.insert(snap_toks.end(), g0.begin(), g0.end() - 1);
        CHECK(static_cast<int>(snap_toks.size()) == m.seq_position(s0), "%s snap token len mismatch", tag);
        CHECK(m.save_seq_ram_snapshot(s0, snap_toks, 2), "%s mid-spec save_seq_ram_snapshot failed", tag);

        // Continue all 3 in B=3 forward_batch_spec for 2 rounds!
        for (int r = 0; r < 2; ++r) {
            const int c0 = 12 - static_cast<int>(g0.size());
            const int c1 = 12 - static_cast<int>(g1.size());
            const int c2 = 12 - static_cast<int>(g2.size());
            if (c0 <= 0 || c1 <= 0 || c2 <= 0) break;
            SeqId tri[3] = {s0, s1, s2};
            int anc[3] = {g0.back(), g1.back(), g2.back()};
            int cap[3] = {c0, c1, c2};
            std::vector<int> out[3];
            m.forward_batch_spec(tri, anc, nullptr, cap, 3, out);
            for (int t : out[0]) g0.push_back(t);
            for (int t : out[1]) g1.push_back(t);
            for (int t : out[2]) g2.push_back(t);
        }

        // Free s1 while deferred commit is pending, then drain s0 & s2 via solo forward_seq_mtp_greedy!
        m.free_seq(s1);
        while (static_cast<int>(g0.size()) < 12) {
            std::vector<int> out;
            m.forward_seq_mtp_greedy(s0, g0.back(), out);
            for (int t : out) {
                if (static_cast<int>(g0.size()) < 12) g0.push_back(t);
            }
        }
        while (static_cast<int>(g2.size()) < 12) {
            std::vector<int> out;
            m.forward_seq_mtp_greedy(s2, g2.back(), out);
            for (int t : out) {
                if (static_cast<int>(g2.size()) < 12) g2.push_back(t);
            }
        }
        CHECK(g0 == ref0, "%s lifecycle interleaved s0 diverged from ref", tag);
        CHECK(g2 == ref1, "%s lifecycle interleaved forked s2 diverged from ref", tag);
        m.free_seq(s0);
        m.free_seq(s2);
        std::printf("    %-6s deferred-commit lifecycle (B=2 -> fork+snap -> B=3 -> free -> solo MTP): exact 100%%\n", tag);
    }

    // (C) Mixed greedy + low-temp compacted sampled (exact lane-1 row_offset parity!) + penalized B=3 batched spec.
    {
        const std::vector<int> p0 = gen_prompt(80, 29);
        const std::vector<int> p1 = gen_prompt(81, sparse_prefix_len);
        const std::vector<int> p2 = gen_prompt(82, 41);
        const std::vector<int> ref0 = run_solo_ref(p0, 10);
        const std::vector<int> ref1 = run_solo_ref(p1, 8);
        m.reset();

        SeqId s[3] = {m.alloc_seq(), m.alloc_seq(), m.alloc_seq()};
        int a[3] = {-1, -1, -1};
        m.prefill_seq_chunk(s[0], p0.data(), static_cast<int>(p0.size()), true, &a[0]);
        m.prefill_seq_chunk(s[1], p1.data(), static_cast<int>(p1.size()), true, &a[1]);
        m.prefill_seq_chunk(s[2], p2.data(), static_cast<int>(p2.size()), true, &a[2]);

        // Lane 1 exercises GPU LogitCompactor with row_offset = S > 0 at near-zero temperature:
        // if row_offset ever aliases stream 0's logits/argmax, lane 1 immediately diverges from ref1!
        SamplerConfig sc1{};
        sc1.temperature = 1e-4f;
        sc1.top_p = 0.9f;
        sc1.top_k = 40;
        sc1.seed = 42u;
        Sampler smp1(sc1);

        SamplerConfig sc2{};
        sc2.temperature = 0.8f;
        sc2.top_p = 0.95f;
        sc2.repeat_penalty = 1.15f;
        sc2.presence_penalty = 0.3f;
        sc2.seed = 99u;
        Sampler smp2(sc2);
        for (int t : p2) smp2.observe(t);

        std::vector<int> got[3] = {{a[0]}, {a[1]}, {a[2]}};
        const int targets[3] = {10, 8, 6};
        for (int iter = 0; iter < 16; ++iter) {
            std::vector<SeqId> act_s;
            std::vector<int> act_a;
            std::vector<Sampler*> act_smp;
            std::vector<int> act_cap;
            std::vector<int> act_idx;
            Sampler* all_smp[3] = {nullptr, &smp1, &smp2};
            for (int b = 0; b < 3; ++b) {
                const int rem = targets[b] - static_cast<int>(got[b].size());
                if (rem <= 0) continue;
                act_s.push_back(s[b]);
                act_a.push_back(got[b].back());
                if (all_smp[b]) all_smp[b]->observe(got[b].back());
                act_smp.push_back(all_smp[b]);
                act_cap.push_back(rem);
                act_idx.push_back(b);
            }
            if (act_s.empty()) break;
            std::vector<std::vector<int>> out(act_s.size());
            m.forward_batch_spec(act_s.data(), act_a.data(), act_smp.data(), act_cap.data(),
                                 static_cast<int>(act_s.size()), out.data());
            for (size_t k = 0; k < act_idx.size(); ++k) {
                const int b = act_idx[k];
                CHECK(!out[k].empty() && static_cast<int>(out[k].size()) <= act_cap[k],
                      "%s mixed bad out size=%zu cap=%d", tag, out[k].size(), act_cap[k]);
                for (int tok : out[k]) {
                    CHECK(tok >= 0 && tok < V, "%s mixed invalid token %d", tag, tok);
                    got[b].push_back(tok);
                }
            }
        }
        CHECK(got[0] == ref0, "%s mixed batch greedy lane 0 diverged from ref", tag);
        CHECK(got[1] == ref1, "%s mixed batch low-temp compacted sampled lane 1 diverged from ref (compactor row_offset bug?)", tag);
        CHECK(static_cast<int>(got[2].size()) == targets[2],
              "%s mixed batch penalized sampled length mismatch (%zu)", tag, got[2].size());
        for (int b = 0; b < 3; ++b) m.free_seq(s[b]);
        std::printf("    %-6s mixed greedy+sampled(compacted row_offset)+penalized B=3: greedy 10/10, lane1 8/8 exact, lane2 valid OK\n", tag);
    }

    // (D) BatchScheduler auto-LCP shared-prefix pinning (NO explicit snapshot_cut_pos!) + B=4 batched spec!
    {
        constexpr int SHARED_LEN = 80;
        constexpr int SUFFIX_LEN = 12;
        constexpr int GEN_LEN    = 10;
        std::vector<int> shared_pfx = gen_prompt(90, SHARED_LEN);
        std::vector<std::vector<int>> prompts(4);
        std::vector<std::vector<int>> refs(4);
        for (int b = 0; b < 4; ++b) {
            prompts[static_cast<size_t>(b)] = shared_pfx;
            for (int t = 0; t < SUFFIX_LEN; ++t) {
                prompts[static_cast<size_t>(b)].push_back(100 + b * 211 + t * 13);
            }
            refs[static_cast<size_t>(b)] = run_solo_ref(prompts[static_cast<size_t>(b)], GEN_LEN);
        }
        m.reset();
        m.clear_ram_snapshots();

        BatchScheduler sched(m);
        SamplerConfig greedy{};
        greedy.temperature = 0.0f;

        std::vector<std::vector<int>> got(4);
        bool done_ok[4] = {};
        std::string done_err[4];
        for (int b = 0; b < 4; ++b) {
            BatchRequestSpec r;
            r.prompt_ids = prompts[static_cast<size_t>(b)];
            r.max_tokens = GEN_LEN;
            r.sampler_cfg = greedy;
            r.prefill_chunk_tokens = 64; // fixed-grid snapshots (Defect #61: no traffic-derived cuts)
            r.snapshot_cut_pos = 0;
            r.on_token = [&, b](int, int tok) { got[static_cast<size_t>(b)].push_back(tok); return true; };
            r.on_request_done = [&, b](bool ok, const std::string& err) { done_ok[b] = ok; done_err[b] = err; };
            sched.submit(std::move(r));
        }
        while (sched.step()) {}

        for (int b = 0; b < 4; ++b) {
            CHECK(done_ok[b], "%s sched B=4 req %d failed: %s", tag, b, done_err[b].c_str());
            CHECK(got[static_cast<size_t>(b)] == refs[static_cast<size_t>(b)],
                  "%s sched B=4 req %d diverged from solo greedy ref", tag, b);
        }
        const auto st = sched.stats();
        CHECK(st.auto_prefix_pins >= 1, "%s expected auto_prefix_pins >= 1, got %llu",
              tag, static_cast<unsigned long long>(st.auto_prefix_pins));
        CHECK(st.prefix_tokens_reused >= static_cast<uint64_t>(3 * 64),
              "%s expected prefix_tokens_reused >= %d, got %llu",
              tag, 3 * 64, static_cast<unsigned long long>(st.prefix_tokens_reused));
        CHECK(st.spec_rounds > 0 && st.spec_drafted > 0,
              "%s expected batched spec rounds/drafted > 0, got rounds=%llu drafted=%llu",
              tag, static_cast<unsigned long long>(st.spec_rounds),
              static_cast<unsigned long long>(st.spec_drafted));
        CHECK(st.max_batch_seen >= 4, "%s expected max_batch_seen >= 4, got %d", tag, st.max_batch_seen);
        std::printf("    %-6s BatchScheduler B=4 fixed-grid + batch_spec: pins=%llu reused=%llu spec_rounds=%llu drafted=%llu exact 4/4\n",
                    tag,
                    static_cast<unsigned long long>(st.auto_prefix_pins),
                    static_cast<unsigned long long>(st.prefix_tokens_reused),
                    static_cast<unsigned long long>(st.spec_rounds),
                    static_cast<unsigned long long>(st.spec_drafted));
    }

    // (E) Stage 3.5 M = 9..16 batched spec parity (B=3 K=2 [M=9], B=3 K=3 [M=12], B=4 K=3 [M=16])
    //     exercising every Qwen3.8 & Qwen4 M=9..16 fast path end-to-end against solo greedy reference.
    {
        const char* prev_env = std::getenv("MOMETAL_BATCH_SPEC_K");
        const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
        struct RestoreEnv {
            bool had;
            std::string val;
            ~RestoreEnv() {
                if (had) setenv("MOMETAL_BATCH_SPEC_K", val.c_str(), 1);
                else     unsetenv("MOMETAL_BATCH_SPEC_K");
            }
        } restore_guard{prev_env != nullptr, saved_env};

        struct Case { int B; int K; };
        const Case cases[] = {{3, 2}, {3, 3}, {4, 3}}; // M = 9, 12, 16
        for (const Case& cs : cases) {
            char kbuf[16];
            std::snprintf(kbuf, sizeof(kbuf), "%d", cs.K);
            setenv("MOMETAL_BATCH_SPEC_K", kbuf, 1);

            constexpr int GEN_M16 = 10;
            std::vector<std::vector<int>> prompts(static_cast<size_t>(cs.B));
            std::vector<std::vector<int>> refs(static_cast<size_t>(cs.B));
            for (int b = 0; b < cs.B; ++b) {
                prompts[static_cast<size_t>(b)] = gen_prompt(120 + cs.B * 10 + cs.K * 3 + b, ragged_lens[static_cast<size_t>(b)]);
                refs[static_cast<size_t>(b)] = run_solo_ref(prompts[static_cast<size_t>(b)], GEN_M16);
            }
            m.reset();

            std::vector<SeqId> seqs(static_cast<size_t>(cs.B), INVALID_SEQ);
            std::vector<std::vector<int>> got(static_cast<size_t>(cs.B));
            std::vector<int> anchors(static_cast<size_t>(cs.B), 0);
            for (int b = 0; b < cs.B; ++b) {
                seqs[static_cast<size_t>(b)] = m.alloc_seq();
                CHECK(seqs[static_cast<size_t>(b)] != INVALID_SEQ, "%s M=%d alloc_seq failed", tag, cs.B * (cs.K + 1));
                int first = -1;
                m.prefill_seq_chunk(seqs[static_cast<size_t>(b)], prompts[static_cast<size_t>(b)].data(),
                                    static_cast<int>(prompts[static_cast<size_t>(b)].size()), true, &first);
                got[static_cast<size_t>(b)].push_back(first);
                anchors[static_cast<size_t>(b)] = first;
            }
            int drafted = 0;
            while (true) {
                std::vector<SeqId> act_s; std::vector<int> act_a, act_cap, act_idx;
                for (int b = 0; b < cs.B; ++b) {
                    const int rem = GEN_M16 - static_cast<int>(got[static_cast<size_t>(b)].size());
                    if (rem <= 0) continue;
                    act_s.push_back(seqs[static_cast<size_t>(b)]);
                    act_a.push_back(anchors[static_cast<size_t>(b)]);
                    act_cap.push_back(rem);
                    act_idx.push_back(b);
                }
                if (act_s.empty()) break;
                std::vector<std::vector<int>> round_out(act_s.size());
                StepStats st{};
                m.forward_batch_spec(act_s.data(), act_a.data(), nullptr, act_cap.data(),
                                     static_cast<int>(act_s.size()), round_out.data(), &st);
                drafted += st.mtp_drafted;
                for (size_t k = 0; k < act_idx.size(); ++k) {
                    const int b = act_idx[k];
                    for (int tok : round_out[k]) got[static_cast<size_t>(b)].push_back(tok);
                    anchors[static_cast<size_t>(b)] = round_out[k].back();
                }
            }
            CHECK(drafted > 0, "%s B=%d K=%d never drafted", tag, cs.B, cs.K);
            for (int b = 0; b < cs.B; ++b) {
                CHECK(got[static_cast<size_t>(b)] == refs[static_cast<size_t>(b)],
                      "%s B=%d K=%d (M=%d) stream %d diverged from solo greedy ref",
                      tag, cs.B, cs.K, cs.B * (cs.K + 1), b);
                m.free_seq(seqs[static_cast<size_t>(b)]);
            }
        }
        std::printf("    %-6s Stage 3.5 M=9,12,16 batch_spec (B=3 K=2/3, B=4 K=3): exact 100%%\n", tag);
    }

    return true;
}

bool test_qwen4_batch_spec_and_auto_pin(MetalContext& ctx, const std::string& dir, const std::string& df_dir) {
    Qwen4Model m(ctx, dir, 512, {}, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                 /*enable_pld=*/false, /*kv_bits=*/8, /*dflash_dir=*/df_dir);
    return run_batch_spec_suite(m, "qwen4", {17, 37, 65, 78}, /*sparse_prefix_len=*/70);
}

} // namespace

int main() {
    MetalContext ctx;
    std::printf("=== Hybrid Continuous Batching & COW Prefix Tree Suite ===\n");
    std::printf("Device: %s\n", ctx.device_name().c_str());

    std::string tmpl = (fs::temp_directory_path() / "mometal_hbatch_XXXXXX").string();
    char* tmp = mkdtemp(tmpl.data());
    if (!tmp) { std::fprintf(stderr, "mkdtemp failed\n"); return 1; }
    TempDirGuard guard{tmp};
    setenv("MOMETAL_TILE_CACHE_DIR", (guard.path + "/tile_cache").c_str(), 1);

    const std::string q38_dir      = guard.path + "/qwen38";
    const std::string q38_df_dir   = guard.path + "/qwen38_dflash";
    const std::string q4_dir       = guard.path + "/qwen4";
    const std::string q4_spec_dir  = guard.path + "/qwen4_spec";
    const std::string q4_df_dir    = guard.path + "/qwen4_dflash";
    build_synthetic_qwen38(q38_dir, /*hot_cluster=*/false);
    build_synthetic_dflash2(q38_df_dir, TinyQ38Cfg::H, TinyQ38Cfg::VOCAB, /*conv_gs=*/16, 0xD71A380011223344ull);
    build_synthetic_qwen4(q4_dir, /*hot_cluster=*/false);
    build_synthetic_qwen4(q4_spec_dir, /*hot_cluster=*/true);
    build_synthetic_dflash2(q4_df_dir, TinyQ4Cfg::D, TinyQ4Cfg::VOCAB, /*conv_gs=*/64, 0xD71A400055667788ull);

    auto run_test = [&](const char* name, auto fn) {
        std::printf("[RUN ] %s\n", name);
        bool ok = false;
        try {
            ok = fn();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  [EXCEPTION] %s\n", e.what());
            ok = false;
        }
        if (ok) {
            ++g_passed;
            std::printf("[PASS] %s\n", name);
        } else {
            ++g_failed;
            std::printf("[FAIL] %s\n", name);
        }
    };

    run_test("1. Qwen3.8 ragged B=6 (KV16/8/4) & B=10 batched decode parity",
             [&]() { return test_qwen38_ragged_batch_parity(ctx, q38_dir); });
    run_test("2. Qwen3.8 COW fork_seq, rewind_seq, & attach_cached_prefix",
             [&]() { return test_qwen38_cow_fork_prefix_rewind(ctx, q38_dir); });
    run_test("3. Qwen3.8 BatchScheduler solo B=1 DFlash 2 fast-path & concurrent B=2",
             [&]() { return test_qwen38_scheduler_solo_spec_and_batch(ctx, q38_dir, q38_df_dir); });
    run_test("4. Qwen4 ragged B=6 (KV16/8/4, dense + mixed-QSA, PLE) & B=10 parity",
             [&]() { return test_qwen4_ragged_batch_parity(ctx, q4_dir); });
    run_test("5. Qwen4 COW fork_seq (partial/sealed/QSA), rewind_seq, & attach_cached_prefix",
             [&]() { return test_qwen4_cow_fork_prefix_rewind(ctx, q4_dir); });
    run_test("6. Qwen4 BatchScheduler solo B=1 DFlash 2 fast-path & concurrent B=2",
             [&]() { return test_qwen4_scheduler_solo_spec_and_batch(ctx, q4_dir, q4_df_dir); });
    setenv("MOMETAL_TILE_CACHE_DIR", (guard.path + "/tile_cache_spec").c_str(), 1);
    run_test("7. Qwen4 Stage 3 batched DFlash 2 (B=2..4 dense+QSA+PLE/mixed/lifecycle) & auto-LCP pinning",
             [&]() { return test_qwen4_batch_spec_and_auto_pin(ctx, q4_spec_dir, q4_df_dir); });

    std::printf("=== Hybrid Continuous Batching Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
