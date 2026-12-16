// End-to-end Metal GPU Continuous Batching & Shared-Prefix Tree Decoding Suite:
//  1. Ragged multi-sequence batched decode parity across KV16 / KV8 / KV4 (full + sliding window +
//     QK-norm + softcap + Dh=64 & Dh=128 + Tile288 & raw Q4 fallback) vs independent single-seq runs
//  2. Hybrid ShortConv + Attention (LFM3-style) ragged batched decode + COW fork_seq() isolation on
//     both partial 32-token pages (pos=37) and full sealed pages (pos=64)
//  3. Zero-copy COW attach_cached_prefix() + chunked prefill interleaved with active batched decode
//  4. Live loopback HTTP server with concurrent streaming/non-streaming clients, OpenAI n=3 tree
//     forking, and mid-stream client disconnect isolation

#include "arch_specs.hpp"
#include "batch_scheduler.hpp"
#include "block_graph_model.hpp"
#include "http_codec.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "model_registry.hpp"
#include "runtime.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <arpa/inet.h>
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
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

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

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

bool write_safetensors(const std::string& path, const std::vector<StEntry>& entries) {
    Json::Object hdr;
    size_t off = 0;
    for (const auto& e : entries) {
        Json::Object meta;
        meta["dtype"] = e.dtype;
        Json::Array sh;
        for (int64_t d : e.shape) sh.push_back(Json(d));
        meta["shape"] = std::move(sh);
        Json::Array offs;
        offs.push_back(Json(static_cast<int64_t>(off)));
        offs.push_back(Json(static_cast<int64_t>(off + e.data.size())));
        meta["data_offsets"] = std::move(offs);
        hdr[e.name] = std::move(meta);
        off += e.data.size();
    }
    std::string hdr_str = Json(std::move(hdr)).dump();
    while ((hdr_str.size() & 7u) != 0u) hdr_str.push_back(' ');
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        f.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
    }
    return f.good();
}

StEntry make_bf16_entry(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
    StEntry e;
    e.name = name;
    e.dtype = "BF16";
    e.shape = std::move(shape);
    e.data.resize(vals.size() * 2u);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t b = f32_to_bf16_bits(vals[i]);
        std::memcpy(e.data.data() + i * 2u, &b, 2);
    }
    return e;
}

std::vector<float> make_mat(uint64_t& rng, uint32_t N, uint32_t K, float scale) {
    std::vector<float> m(static_cast<size_t>(N) * K);
    for (auto& v : m) v = rand_sym(rng, scale);
    return m;
}

std::vector<float> make_norm_w(uint64_t& rng, uint32_t D, float center) {
    std::vector<float> w(D);
    for (auto& v : w) v = center + rand_sym(rng, 0.08f);
    return w;
}

// Writes a minimal synthetic 256-token ByteLevel tokenizer.json (tokens 0..255, EOS=2) into dir.
bool write_synthetic_tokenizer(const std::string& dir) {
    auto append_cp_u8 = [](std::string& s, uint32_t cp) {
        if (cp <= 0x7Fu) s.push_back(static_cast<char>(cp));
        else {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    };
    auto json_esc = [](const std::string& in) {
        std::string out = "\"";
        for (unsigned char c : in) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else out.push_back(static_cast<char>(c));
        }
        out += "\"";
        return out;
    };
    std::string vocab = "{";
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
        std::string sym;
        append_cp_u8(sym, cp);
        if (b > 0) vocab += ",";
        vocab += json_esc(sym) + ":" + std::to_string(b);
    }
    vocab += "}";

    std::ofstream tf(dir + "/tokenizer.json");
    if (!tf) return false;
    tf << "{\"version\":\"1.0\",\"added_tokens\":[{\"id\":2,\"content\":\"<|eos|>\",\"special\":true}],"
       << "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},"
       << "\"decoder\":{\"type\":\"ByteLevel\"},"
       << "\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab << ",\"merges\":[]}}";
    return tf.good();
}

// Writes a synthetic dense-BF16 pure-attention model (Qwen3 or Gemma3) into dir.
bool build_synthetic_attn_model(const std::string& dir, const std::string& model_type,
                                uint32_t D, uint32_t I, uint32_t Hq, uint32_t Hkv, uint32_t Dh,
                                uint32_t V, int L, uint64_t seed) {
    fs::create_directories(dir);
    const bool is_gemma3 = (model_type == "gemma3_text");
    uint64_t rng = seed;
    std::vector<StEntry> st;
    const float w_sc = 0.22f / std::sqrt(static_cast<float>(D));
    const float nc = is_gemma3 ? 0.0f : 1.0f;

    st.push_back(make_bf16_entry("model.embed_tokens.weight", {V, D}, make_mat(rng, V, D, 0.35f)));
    st.push_back(make_bf16_entry("model.norm.weight", {D}, make_norm_w(rng, D, nc)));
    if (!is_gemma3) {
        st.push_back(make_bf16_entry("lm_head.weight", {V, D}, make_mat(rng, V, D, w_sc)));
    }
    for (int l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        st.push_back(make_bf16_entry(p + "input_layernorm.weight", {D}, make_norm_w(rng, D, nc)));
        st.push_back(make_bf16_entry(p + "post_attention_layernorm.weight", {D}, make_norm_w(rng, D, nc)));
        if (is_gemma3) {
            st.push_back(make_bf16_entry(p + "pre_feedforward_layernorm.weight", {D}, make_norm_w(rng, D, nc)));
            st.push_back(make_bf16_entry(p + "post_feedforward_layernorm.weight", {D}, make_norm_w(rng, D, nc)));
        }
        st.push_back(make_bf16_entry(p + "self_attn.q_proj.weight", {Hq * Dh, D}, make_mat(rng, Hq * Dh, D, w_sc)));
        st.push_back(make_bf16_entry(p + "self_attn.k_proj.weight", {Hkv * Dh, D}, make_mat(rng, Hkv * Dh, D, w_sc)));
        st.push_back(make_bf16_entry(p + "self_attn.v_proj.weight", {Hkv * Dh, D}, make_mat(rng, Hkv * Dh, D, w_sc)));
        st.push_back(make_bf16_entry(p + "self_attn.o_proj.weight", {D, Hq * Dh}, make_mat(rng, D, Hq * Dh, w_sc)));
        st.push_back(make_bf16_entry(p + "self_attn.q_norm.weight", {Dh}, make_norm_w(rng, Dh, nc)));
        st.push_back(make_bf16_entry(p + "self_attn.k_norm.weight", {Dh}, make_norm_w(rng, Dh, nc)));
        st.push_back(make_bf16_entry(p + "mlp.gate_proj.weight", {I, D}, make_mat(rng, I, D, w_sc)));
        st.push_back(make_bf16_entry(p + "mlp.up_proj.weight",   {I, D}, make_mat(rng, I, D, w_sc)));
        st.push_back(make_bf16_entry(p + "mlp.down_proj.weight", {D, I}, make_mat(rng, D, I, w_sc)));
    }
    if (!write_safetensors(dir + "/model.safetensors", st)) return false;

    Json::Object cfg;
    cfg["model_type"] = model_type;
    cfg["hidden_size"] = static_cast<int64_t>(D);
    cfg["intermediate_size"] = static_cast<int64_t>(I);
    cfg["num_hidden_layers"] = static_cast<int64_t>(L);
    cfg["vocab_size"] = static_cast<int64_t>(V);
    cfg["num_attention_heads"] = static_cast<int64_t>(Hq);
    cfg["num_key_value_heads"] = static_cast<int64_t>(Hkv);
    cfg["head_dim"] = static_cast<int64_t>(Dh);
    cfg["rms_norm_eps"] = 1e-6;
    cfg["rope_theta"] = 100000.0;
    cfg["eos_token_id"] = static_cast<int64_t>(2);
    cfg["tie_word_embeddings"] = is_gemma3;
    if (is_gemma3) {
        cfg["sliding_window"] = static_cast<int64_t>(24);
        cfg["sliding_window_pattern"] = static_cast<int64_t>(2);
        cfg["final_logit_softcapping"] = 30.0;
    }
    std::ofstream cf(dir + "/config.json");
    cf << Json(std::move(cfg)).dump();
    return cf.good() && write_synthetic_tokenizer(dir);
}

// Writes a synthetic dense-BF16 hybrid ShortConv + Full/Sliding Attention model (LFM3-style) into dir.
bool build_synthetic_lfm3_hybrid(const std::string& dir, uint32_t D, uint32_t I,
                                 uint32_t Hq, uint32_t Hkv, uint32_t Dh, uint32_t V, uint64_t seed) {
    fs::create_directories(dir);
    uint64_t rng = seed;
    std::vector<StEntry> st;
    const float w_sc = 0.22f / std::sqrt(static_cast<float>(D));

    st.push_back(make_bf16_entry("model.embed_tokens.weight", {V, D}, make_mat(rng, V, D, 0.35f)));
    st.push_back(make_bf16_entry("model.embedding_norm.weight", {D}, make_norm_w(rng, D, 1.0f)));
    // 4 layers: conv, full_attention, conv, sliding_attention (window=20)
    const char* ltypes[4] = {"conv", "full_attention", "conv", "sliding_attention"};
    for (int l = 0; l < 4; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        st.push_back(make_bf16_entry(p + "operator_norm.weight", {D}, make_norm_w(rng, D, 1.0f)));
        st.push_back(make_bf16_entry(p + "ffn_norm.weight", {D}, make_norm_w(rng, D, 1.0f)));
        st.push_back(make_bf16_entry(p + "post_operator_norm.weight", {D}, make_norm_w(rng, D, 1.0f)));
        st.push_back(make_bf16_entry(p + "post_ffn_norm.weight", {D}, make_norm_w(rng, D, 1.0f)));
        if (std::string(ltypes[l]) == "conv") {
            st.push_back(make_bf16_entry(p + "conv.in_proj.weight",  {3 * D, D}, make_mat(rng, 3 * D, D, w_sc)));
            st.push_back(make_bf16_entry(p + "conv.out_proj.weight", {D, D},     make_mat(rng, D, D, w_sc)));
            st.push_back(make_bf16_entry(p + "conv.conv.weight",     {D, 1, 7},  make_mat(rng, D, 7, 0.15f)));
        } else {
            st.push_back(make_bf16_entry(p + "self_attn.q_proj.weight", {Hq * Dh, D},  make_mat(rng, Hq * Dh, D, w_sc)));
            st.push_back(make_bf16_entry(p + "self_attn.k_proj.weight", {Hkv * Dh, D}, make_mat(rng, Hkv * Dh, D, w_sc)));
            st.push_back(make_bf16_entry(p + "self_attn.v_proj.weight", {Hkv * Dh, D}, make_mat(rng, Hkv * Dh, D, w_sc)));
            st.push_back(make_bf16_entry(p + "self_attn.o_proj.weight", {D, Hq * Dh},  make_mat(rng, D, Hq * Dh, w_sc)));
            st.push_back(make_bf16_entry(p + "self_attn.gate_proj.weight", {Hq, D},    make_mat(rng, Hq, D, w_sc)));
            st.push_back(make_bf16_entry(p + "self_attn.q_norm.weight", {Dh}, make_norm_w(rng, Dh, 1.0f)));
            st.push_back(make_bf16_entry(p + "self_attn.k_norm.weight", {Dh}, make_norm_w(rng, Dh, 1.0f)));
        }
        st.push_back(make_bf16_entry(p + "feed_forward.w1.weight", {I, D}, make_mat(rng, I, D, w_sc)));
        st.push_back(make_bf16_entry(p + "feed_forward.w3.weight", {I, D}, make_mat(rng, I, D, w_sc)));
        st.push_back(make_bf16_entry(p + "feed_forward.w2.weight", {D, I}, make_mat(rng, D, I, w_sc)));
    }
    if (!write_safetensors(dir + "/model.safetensors", st)) return false;

    Json::Array lt_arr;
    for (int l = 0; l < 4; ++l) lt_arr.push_back(Json(std::string(ltypes[l])));
    Json::Object cfg;
    cfg["model_type"] = "lfm3";
    cfg["use_sandwich_norm"] = true;
    cfg["hidden_size"] = static_cast<int64_t>(D);
    cfg["intermediate_size"] = static_cast<int64_t>(I);
    cfg["num_hidden_layers"] = static_cast<int64_t>(4);
    cfg["vocab_size"] = static_cast<int64_t>(V);
    cfg["num_attention_heads"] = static_cast<int64_t>(Hq);
    cfg["num_key_value_heads"] = static_cast<int64_t>(Hkv);
    cfg["conv_L_cache"] = static_cast<int64_t>(7);
    cfg["conv_bias"] = false;
    cfg["norm_eps"] = 1e-5;
    cfg["rope_theta"] = 1000000.0;
    cfg["sliding_window"] = static_cast<int64_t>(20);
    cfg["eos_token_id"] = static_cast<int64_t>(2);
    cfg["tie_word_embeddings"] = true;
    cfg["layer_types"] = std::move(lt_arr);
    std::ofstream cf(dir + "/config.json");
    cf << Json(std::move(cfg)).dump();
    return cf.good() && write_synthetic_tokenizer(dir);
}

int cpu_argmax(const float* v, int V) {
    int best = 0;
    float best_v = v[0];
    for (int i = 1; i < V; ++i) {
        if (v[i] > best_v) { best_v = v[i]; best = i; }
    }
    return best;
}

float max_abs_diff(const float* a, const float* b, int V) {
    float md = 0.0f;
    for (int i = 0; i < V; ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

// ============================================================================
// Suite 1: Ragged Multi-Seq Batched Decode Parity (KV16/8/4, Sliding Window, Dh=64 & 128, Raw Fallback)
// ============================================================================
bool test_ragged_batched_decode_parity(MetalContext& ctx, const std::string& root) {
    const std::string g3_dir = root + "/gemma3_ragged";
    const std::string q3_dir = root + "/qwen3_dh128";
    CHECK(build_synthetic_attn_model(g3_dir, "gemma3_text", 256, 512, 4, 2, 64, 256, 3, 0x1111ull),
          "build gemma3_text");
    CHECK(build_synthetic_attn_model(q3_dir, "qwen3", 256, 512, 4, 2, 128, 256, 2, 0x2222ull),
          "build qwen3 dh128");

    // 6 ragged prompts crossing 32-token page boundaries, sliding window (24), and split-KV (>= 128).
    const int lens[6] = {5, 31, 32, 33, 65, 130};
    std::vector<std::vector<int>> prompts(6);
    std::vector<std::vector<int>> dec_steps(6);
    for (int b = 0; b < 6; ++b) {
        prompts[static_cast<size_t>(b)].resize(static_cast<size_t>(lens[b]));
        for (int j = 0; j < lens[b]; ++j) {
            prompts[static_cast<size_t>(b)][static_cast<size_t>(j)] = 5 + ((b * 37 + j * 13) % 240);
        }
        for (int s = 0; s < 5; ++s) {
            dec_steps[static_cast<size_t>(b)].push_back(10 + ((b * 19 + s * 29) % 230));
        }
    }

    auto verify_model_cfg = [&](const std::string& dir, int kv_bits, bool no_tile, const char* label) -> bool {
        if (no_tile) setenv("MOMETAL_NO_TILE_CACHE", "1", 1);
        else unsetenv("MOMETAL_NO_TILE_CACHE");

        ModelLoadConfig lcfg{};
        lcfg.model_dir = dir;
        lcfg.max_seq_len = 512;
        lcfg.kv_bits = kv_bits;
        lcfg.allow_lossy_q4 = true;
        auto model = ModelRegistry::load(ctx, lcfg);
        CHECK(model->supports_batched_decode() && model->max_batch_seqs() >= 6, "%s: batched support", label);
        const int V = model->info().vocab_size;

        // 1. Collect independent single-sequence reference logits for all 6 sequences over 5 decode steps.
        std::vector<std::vector<std::vector<float>>> ref_logits(6, std::vector<std::vector<float>>(5));
        std::vector<std::vector<int>> ref_argmax(6, std::vector<int>(5, -1));
        for (int b = 0; b < 6; ++b) {
            model->reset();
            (void)model->forward(prompts[static_cast<size_t>(b)].data(), lens[b]);
            for (int s = 0; s < 5; ++s) {
                int am = -1;
                const float* lg = model->forward(&dec_steps[static_cast<size_t>(b)][static_cast<size_t>(s)], 1, &am);
                ref_logits[static_cast<size_t>(b)][static_cast<size_t>(s)].assign(lg, lg + V);
                ref_argmax[static_cast<size_t>(b)][static_cast<size_t>(s)] = am;
            }
        }

        // 2. Run all 6 sequences concurrently in lockstep forward_batch_decode!
        model->reset();
        Model::SeqId seqs[6];
        for (int b = 0; b < 6; ++b) {
            seqs[b] = model->alloc_seq();
            CHECK(seqs[b] != Model::kInvalidSeq, "%s: alloc_seq %d", label, b);
            (void)model->prefill_seq_chunk(seqs[b], prompts[static_cast<size_t>(b)].data(), lens[b], /*compute_logits=*/false);
            CHECK(model->seq_position(seqs[b]) == lens[b], "%s: seq pos %d", label, b);
        }

        float worst_diff = 0.0f;
        for (int s = 0; s < 5; ++s) {
            int toks[6];
            int am_out[6] = {-1, -1, -1, -1, -1, -1};
            for (int b = 0; b < 6; ++b) toks[b] = dec_steps[static_cast<size_t>(b)][static_cast<size_t>(s)];
            const bool want_logits = (s != 3); // exercise both want_logits=true AND greedy skip-store (s==3)!
            const float* blg = model->forward_batch_decode(seqs, toks, 6, want_logits, am_out);
            for (int b = 0; b < 6; ++b) {
                CHECK(model->seq_position(seqs[b]) == lens[b] + s + 1, "%s: seq pos after step", label);
                CHECK(am_out[b] == ref_argmax[static_cast<size_t>(b)][static_cast<size_t>(s)],
                      "%s: step %d seq %d argmax mismatch (got %d, want %d)",
                      label, s, b, am_out[b], ref_argmax[static_cast<size_t>(b)][static_cast<size_t>(s)]);
                if (want_logits) {
                    const float* row = blg + static_cast<size_t>(b) * static_cast<size_t>(V);
                    const float d = max_abs_diff(row, ref_logits[static_cast<size_t>(b)][static_cast<size_t>(s)].data(), V);
                    worst_diff = std::max(worst_diff, d);
                    CHECK(cpu_argmax(row, V) == am_out[b], "%s: cpu vs gpu argmax mismatch", label);
                    CHECK(d < 2.5e-2f, "%s: step %d seq %d logit diff=%.5f too large", label, s, b, d);
                }
            }
        }
        for (int b = 0; b < 6; ++b) model->free_seq(seqs[b]);
        unsetenv("MOMETAL_NO_TILE_CACHE");
        std::printf("    %-24s : B=6 ragged (5..130 tok) max_diff=%.5f (exact argmax 30/30)\n", label, worst_diff);
        return true;
    };

    CHECK(verify_model_cfg(g3_dir, 16, false, "gemma3_dh64_kv16_tile"), "gemma3 kv16");
    CHECK(verify_model_cfg(g3_dir,  8, false, "gemma3_dh64_kv8_tile"),  "gemma3 kv8");
    CHECK(verify_model_cfg(g3_dir,  4, false, "gemma3_dh64_kv4_tile"),  "gemma3 kv4");
    CHECK(verify_model_cfg(q3_dir,  8, false, "qwen3_dh128_kv8_tile"),  "qwen3 dh128 kv8");
    CHECK(verify_model_cfg(q3_dir,  8, true,  "qwen3_dh128_kv8_raw"),   "qwen3 dh128 raw fallback");
    return true;
}

// ============================================================================
// Suite 2: Hybrid ShortConv + Attention (LFM3) Batched Decode & COW fork_seq()
// ============================================================================
bool test_hybrid_conv_batched_and_cow_fork(MetalContext& ctx, const std::string& root) {
    const std::string lfm_dir = root + "/lfm3_hybrid";
    CHECK(build_synthetic_lfm3_hybrid(lfm_dir, 256, 512, 4, 2, 64, 256, 0x3333ull), "build lfm3 hybrid");

    ModelLoadConfig lcfg{};
    lcfg.model_dir = lfm_dir;
    lcfg.max_seq_len = 512;
    lcfg.kv_bits = 8;
    lcfg.allow_lossy_q4 = true;
    auto model = ModelRegistry::load(ctx, lcfg);
    const int V = model->info().vocab_size;

    // Test COW fork at BOTH partial page (37 = 1 full page + 5 partial tokens) AND full page (64 = 2 full pages).
    for (int prefix_len : {37, 64}) {
        std::vector<int> shared(static_cast<size_t>(prefix_len));
        for (int i = 0; i < prefix_len; ++i) shared[static_cast<size_t>(i)] = 6 + ((i * 11 + prefix_len) % 230);

        const int B = 4;
        const int steps = 6;
        std::vector<std::vector<int>> branch_toks(B, std::vector<int>(steps));
        for (int b = 0; b < B; ++b) {
            for (int s = 0; s < steps; ++s) {
                branch_toks[static_cast<size_t>(b)][static_cast<size_t>(s)] = 15 + ((b * 43 + s * 17 + prefix_len) % 220);
            }
        }

        // Independent single-sequence references for each branch.
        std::vector<std::vector<float>> ref_final(B);
        std::vector<int> ref_am(B, -1);
        for (int b = 0; b < B; ++b) {
            model->reset();
            std::vector<int> full = shared;
            full.insert(full.end(), branch_toks[static_cast<size_t>(b)].begin(), branch_toks[static_cast<size_t>(b)].end());
            int am = -1;
            const float* lg = model->forward(full.data(), static_cast<int>(full.size()), &am);
            ref_final[static_cast<size_t>(b)].assign(lg, lg + V);
            ref_am[static_cast<size_t>(b)] = am;
        }

        // Prefill shared prefix ONCE, COW-fork into 4 branches, diverge in lockstep forward_batch_decode!
        model->reset();
        Model::SeqId seqs[B];
        seqs[0] = model->alloc_seq();
        (void)model->prefill_seq_chunk(seqs[0], shared.data(), prefix_len, /*compute_logits=*/false);
        for (int b = 1; b < B; ++b) {
            seqs[b] = model->fork_seq(seqs[0]);
            CHECK(seqs[b] != Model::kInvalidSeq && model->seq_position(seqs[b]) == prefix_len,
                  "fork_seq %d at prefix=%d", b, prefix_len);
        }

        const float* last_lg = nullptr;
        int last_am[B] = {};
        for (int s = 0; s < steps; ++s) {
            int toks[B];
            for (int b = 0; b < B; ++b) toks[b] = branch_toks[static_cast<size_t>(b)][static_cast<size_t>(s)];
            last_lg = model->forward_batch_decode(seqs, toks, B, /*want_logits=*/true, last_am);
        }

        float worst = 0.0f;
        for (int b = 0; b < B; ++b) {
            const float* row = last_lg + static_cast<size_t>(b) * static_cast<size_t>(V);
            const float d = max_abs_diff(row, ref_final[static_cast<size_t>(b)].data(), V);
            worst = std::max(worst, d);
            CHECK(last_am[b] == ref_am[static_cast<size_t>(b)],
                  "hybrid fork prefix=%d branch %d argmax mismatch (got %d want %d)",
                  prefix_len, b, last_am[b], ref_am[static_cast<size_t>(b)]);
            CHECK(d < 2.5e-2f, "hybrid fork prefix=%d branch %d diff=%.5f", prefix_len, b, d);
            model->free_seq(seqs[b]);
        }
        std::printf("    lfm3_hybrid cow_fork (prefix=%2d) : B=4 diverging branches max_diff=%.5f (exact argmax 4/4)\n",
                    prefix_len, worst);
    }
    return true;
}

// ============================================================================
// Suite 3: Zero-Copy attach_cached_prefix() + Interleaved Chunked Prefill + Batched Decode
// ============================================================================
bool test_prefix_attach_and_interleaved_prefill(MetalContext& ctx, const std::string& root) {
    const std::string q3_dir = root + "/qwen3_dh128";
    ModelLoadConfig lcfg{};
    lcfg.model_dir = q3_dir;
    lcfg.max_seq_len = 512;
    lcfg.kv_bits = 8;
    lcfg.allow_lossy_q4 = true;
    auto model = ModelRegistry::load(ctx, lcfg);
    const int V = model->info().vocab_size;

    // Shared 70-token prefix (2 sealed 32-tok pages + 6 tokens in page 2).
    std::vector<int> shared(70);
    for (int i = 0; i < 70; ++i) shared[static_cast<size_t>(i)] = 8 + ((i * 7) % 230);
    std::vector<int> prompt_a = shared;
    for (int i = 0; i < 6; ++i) prompt_a.push_back(50 + i);
    std::vector<int> prompt_b = shared;
    for (int i = 0; i < 12; ++i) prompt_b.push_back(120 + i);

    const int dec_a[4] = {20, 21, 22, 23};
    const int dec_b[2] = {30, 31};

    // Single-sequence references.
    model->reset();
    std::vector<int> full_a = prompt_a;
    full_a.insert(full_a.end(), dec_a, dec_a + 4);
    int ref_am_a = -1;
    const float* rla = model->forward(full_a.data(), static_cast<int>(full_a.size()), &ref_am_a);
    std::vector<float> ref_a(rla, rla + V);

    model->reset();
    std::vector<int> full_b = prompt_b;
    full_b.insert(full_b.end(), dec_b, dec_b + 2);
    int ref_am_b = -1;
    const float* rlb = model->forward(full_b.data(), static_cast<int>(full_b.size()), &ref_am_b);
    std::vector<float> ref_b(rlb, rlb + V);

    // Run interleaved: Seq A prefills & decodes 2 steps while Seq B attaches 70-tok COW prefix
    // and prefills its 12-tok suffix in 2 chunks of 6, then both decode together in B=2 lockstep!
    model->reset();
    Model::SeqId sa = model->alloc_seq();
    (void)model->prefill_seq_chunk(sa, prompt_a.data(), static_cast<int>(prompt_a.size()), /*compute_logits=*/false);

    // Seq A step 0
    int am1 = -1;
    (void)model->forward_batch_decode(&sa, &dec_a[0], 1, false, &am1);

    // Seq B attaches 70-token prefix directly from live Seq A via zero-copy COW!
    Model::SeqId sb = model->alloc_seq();
    const int matched = model->attach_cached_prefix(sb, prompt_b, /*allow_exact=*/false);
    CHECK(matched == 70, "expected 70-tok COW prefix match from live Seq A, got %d", matched);

    // Interleave Seq B chunk 1 (6 tokens) -> Seq A step 1 -> Seq B chunk 2 (6 tokens)
    (void)model->prefill_seq_chunk(sb, prompt_b.data() + 70, 6, /*compute_logits=*/false);
    (void)model->forward_batch_decode(&sa, &dec_a[1], 1, false, &am1);
    (void)model->prefill_seq_chunk(sb, prompt_b.data() + 76, 6, /*compute_logits=*/true);

    // Now lockstep B=2 batched decode for 2 steps!
    Model::SeqId pair[2] = {sa, sb};
    int step0_toks[2] = {dec_a[2], dec_b[0]};
    int step1_toks[2] = {dec_a[3], dec_b[1]};
    int am2[2] = {-1, -1};
    (void)model->forward_batch_decode(pair, step0_toks, 2, false, am2);
    const float* fin = model->forward_batch_decode(pair, step1_toks, 2, true, am2);

    const float da = max_abs_diff(fin, ref_a.data(), V);
    const float db = max_abs_diff(fin + V, ref_b.data(), V);
    CHECK(am2[0] == ref_am_a && am2[1] == ref_am_b,
          "interleaved argmax mismatch: A(%d vs %d) B(%d vs %d)", am2[0], ref_am_a, am2[1], ref_am_b);
    CHECK(da < 2.5e-2f && db < 2.5e-2f, "interleaved logit diff too large: da=%.5f db=%.5f", da, db);
    model->free_seq(sa);
    model->free_seq(sb);
    std::printf("    cow_attach(70 tok) + interleaved chunked prefill : da=%.5f db=%.5f (exact argmax 2/2)\n", da, db);
    return true;
}

// ============================================================================
// Suite 4: Concurrent Multi-Client HTTP Loopback + OpenAI n=3 + Mid-Stream Disconnect
// ============================================================================
int pick_free_loopback_port() {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    int port = -1;
    if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        socklen_t len = sizeof(addr);
        if (getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
    close(s);
    return port;
}

std::string http_post_loopback(int port, const std::string& path, const std::string& json_body,
                               bool disconnect_early = false) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(s);
        return {};
    }
    std::string req = "POST " + path + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Content-Type: application/json\r\n"
                      "Content-Length: " + std::to_string(json_body.size()) + "\r\n"
                      "Connection: close\r\n\r\n" + json_body;
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = send(s, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
        if (disconnect_early && resp.size() > 64) {
            break; // abruptly drop socket mid-stream!
        }
    }
    close(s);
    return resp;
}

bool wait_server_health(int port) {
    for (int i = 0; i < 100; ++i) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s >= 0) {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = htons(static_cast<uint16_t>(port));
            if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                                        "\r\nConnection: close\r\n\r\n";
                (void)send(s, req.data(), req.size(), 0);
                char buf[512];
                ssize_t n = recv(s, buf, sizeof(buf), 0);
                close(s);
                if (n > 0 && std::string(buf, static_cast<size_t>(n)).find("200 OK") != std::string::npos) {
                    return true;
                }
            } else {
                close(s);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}

bool test_concurrent_http_server(MetalContext& ctx, const std::string& root) {
    const std::string q3_dir = root + "/qwen3_dh128";
    ModelLoadConfig lcfg{};
    lcfg.model_dir = q3_dir;
    lcfg.max_seq_len = 512;
    lcfg.kv_bits = 8;
    lcfg.allow_lossy_q4 = true;
    auto model = ModelRegistry::load(ctx, lcfg);
    Tokenizer tok;
    tok.load(q3_dir, model->info().arch);

    const int port = pick_free_loopback_port();
    CHECK(port > 0, "pick_free_loopback_port");

    ServerConfig scfg{};
    scfg.host = "127.0.0.1";
    scfg.port = port;
    scfg.model_id = "synth-batch";
    scfg.enable_keep_warm = false;

    std::thread srv_thr([&]() {
        run_http_server(*model, tok, scfg);
    });
    struct ServerStopGuard {
        std::thread& t;
        ~ServerStopGuard() {
            mi::server_detail::g_shutdown_requested.store(true, std::memory_order_relaxed);
            if (t.joinable()) t.join();
            mi::server_detail::g_shutdown_requested.store(false, std::memory_order_relaxed);
        }
    } stop_guard{srv_thr};

    CHECK(wait_server_health(port), "server health ready on port %d", port);

    // Fire 5 simultaneous clients:
    //  0: non-streaming /v1/completions with n=3 parallel COW-forked choices
    //  1: streaming SSE /v1/completions
    //  2: streaming SSE /v1/completions that abruptly disconnects mid-stream
    //  3: non-streaming /v1/completions with shared prefix
    //  4: streaming SSE /v1/completions with n=2
    std::string resps[5];
    std::thread clients[5];
    clients[0] = std::thread([&]() {
        resps[0] = http_post_loopback(port, "/v1/completions",
            R"({"prompt":"Hello continuous batching shared prefix world!","max_tokens":12,"temperature":0.9,"n":3,"seed":7})");
    });
    clients[1] = std::thread([&]() {
        resps[1] = http_post_loopback(port, "/v1/completions",
            R"({"prompt":"Hello continuous batching shared prefix world! Stream A","max_tokens":16,"temperature":0.0,"stream":true})");
    });
    clients[2] = std::thread([&]() {
        resps[2] = http_post_loopback(port, "/v1/completions",
            R"({"prompt":"Hello continuous batching shared prefix world! Drop me","max_tokens":64,"temperature":0.0,"stream":true})",
            /*disconnect_early=*/true);
    });
    clients[3] = std::thread([&]() {
        resps[3] = http_post_loopback(port, "/v1/completions",
            R"({"prompt":"Hello continuous batching shared prefix world! Non-stream B","max_tokens":10,"temperature":0.0})");
    });
    clients[4] = std::thread([&]() {
        resps[4] = http_post_loopback(port, "/v1/completions",
            R"({"prompt":"Hello continuous batching shared prefix world! Fork stream","max_tokens":10,"temperature":0.8,"n":2,"stream":true,"seed":19})");
    });
    for (int i = 0; i < 5; ++i) clients[i].join();

    // Validate client 0 (n=3 non-streaming JSON)
    CHECK(resps[0].find("HTTP/1.1 200 OK") == 0, "client0 HTTP 200");
    {
        const size_t sep = resps[0].find("\r\n\r\n");
        CHECK(sep != std::string::npos, "client0 body sep");
        Json j = parse_json(resps[0].substr(sep + 4));
        CHECK(j.is_object() && j["choices"].is_array() && j["choices"].as_array().size() == 3u,
              "client0 expected 3 choices, got %zu", j["choices"].is_array() ? j["choices"].as_array().size() : 0u);
        for (size_t k = 0; k < 3; ++k) {
            CHECK(j["choices"].as_array()[k]["index"].as_int() == static_cast<int64_t>(k), "client0 choice index");
        }
    }
    // Validate client 1 (SSE stream completed cleanly to [DONE])
    CHECK(resps[1].find("HTTP/1.1 200 OK") == 0 && resps[1].find("data: [DONE]") != std::string::npos,
          "client1 SSE [DONE]");
    // Validate client 3 (non-streaming JSON survived client 2's disconnect)
    CHECK(resps[3].find("HTTP/1.1 200 OK") == 0 && resps[3].find("\"choices\"") != std::string::npos,
          "client3 non-stream OK");
    // Validate client 4 (n=2 SSE stream emitted both index 0 and index 1 + [DONE])
    CHECK(resps[4].find("HTTP/1.1 200 OK") == 0 &&
          resps[4].find("\"index\":0") != std::string::npos &&
          resps[4].find("\"index\":1") != std::string::npos &&
          resps[4].find("data: [DONE]") != std::string::npos,
          "client4 n=2 SSE indices 0 & 1 + [DONE]");

    std::printf("    5 concurrent HTTP clients (n=3 JSON, n=2 SSE, SSE stream, mid-stream disconnect): ALL OK\n");
    return true;
}

// ============================================================================
// Suite 5: Automatic Shared-Prefix LCP Pinning in BatchScheduler (No Explicit System Cut)
// ============================================================================
bool test_scheduler_auto_lcp_pinning(MetalContext& ctx, const std::string& root) {
    const std::string q3_dir = root + "/qwen3_dh128";
    ModelLoadConfig lcfg{};
    lcfg.model_dir = q3_dir;
    lcfg.max_seq_len = 512;
    lcfg.kv_bits = 8;
    lcfg.allow_lossy_q4 = true;
    auto model = ModelRegistry::load(ctx, lcfg);

    constexpr int SHARED_LEN = 80;
    constexpr int SUFFIX_LEN = 12;
    constexpr int GEN_LEN    = 8;
    std::vector<int> shared(static_cast<size_t>(SHARED_LEN));
    for (int i = 0; i < SHARED_LEN; ++i) shared[static_cast<size_t>(i)] = 10 + ((i * 19) % 220);

    std::vector<std::vector<int>> prompts(4);
    std::vector<std::vector<int>> refs(4);
    for (int b = 0; b < 4; ++b) {
        prompts[static_cast<size_t>(b)] = shared;
        for (int t = 0; t < SUFFIX_LEN; ++t) {
            prompts[static_cast<size_t>(b)].push_back(40 + ((b * 61 + t * 11) % 180));
        }
        model->reset();
        int nxt = -1;
        model->forward(prompts[static_cast<size_t>(b)].data(), static_cast<int>(prompts[static_cast<size_t>(b)].size()), &nxt);
        refs[static_cast<size_t>(b)].push_back(nxt);
        for (int s = 1; s < GEN_LEN; ++s) {
            nxt = model->forward_greedy(nxt);
            refs[static_cast<size_t>(b)].push_back(nxt);
        }
    }
    model->reset();
    model->clear_ram_snapshots();

    BatchScheduler sched(*model);
    SamplerConfig greedy{};
    greedy.temperature = 0.0f;

    std::vector<std::vector<int>> got(4);
    bool ok[4] = {};
    for (int b = 0; b < 4; ++b) {
        BatchRequestSpec r;
        r.prompt_ids = prompts[static_cast<size_t>(b)];
        r.max_tokens = GEN_LEN;
        r.sampler_cfg = greedy;
        r.prefill_chunk_tokens = 64; // fixed-grid snapshots (Defect #61: no traffic-derived cuts)
        r.snapshot_cut_pos = 0;
        r.on_token = [&, b](int, int tok) { got[static_cast<size_t>(b)].push_back(tok); return true; };
        r.on_request_done = [&, b](bool done, const std::string&) { ok[b] = done; };
        sched.submit(std::move(r));
    }
    while (sched.step()) {}

    for (int b = 0; b < 4; ++b) {
        CHECK(ok[b] && got[static_cast<size_t>(b)] == refs[static_cast<size_t>(b)],
              "fixed-grid block_graph req %d mismatch", b);
    }
    const auto st = sched.stats();
    CHECK(st.auto_prefix_pins >= 1, "expected auto_prefix_pins >= 1, got %llu",
          static_cast<unsigned long long>(st.auto_prefix_pins));
    CHECK(st.prefix_tokens_reused >= static_cast<uint64_t>(3 * 64),
          "expected prefix_tokens_reused >= %d, got %llu",
          3 * 64, static_cast<unsigned long long>(st.prefix_tokens_reused));
    std::printf("    fixed-grid pinning (4 concurrent reqs, 80-tok shared prefix, grid=64): pins=%llu reused=%llu exact 4/4\n",
                static_cast<unsigned long long>(st.auto_prefix_pins),
                static_cast<unsigned long long>(st.prefix_tokens_reused));
    return true;
}

void run_test(const char* name, std::function<bool()> fn) {
    std::printf("[RUN ] %s\n", name);
    std::fflush(stdout);
    bool ok = false;
    try {
        ok = fn();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "  [EXC ] %s: %s\n", name, ex.what());
        ok = false;
    } catch (...) {
        std::fprintf(stderr, "  [EXC ] %s: unknown exception\n", name);
        ok = false;
    }
    if (ok) {
        ++g_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_failed;
        std::printf("[FAIL] %s\n", name);
    }
}

} // namespace

int main() {
    MetalContext ctx;
    std::printf("=== Continuous Batching & Shared-Prefix Tree Decoding GPU Suite ===\n");
    std::printf("Device: %s\n", ctx.device_name().c_str());

    std::string tmpl = (fs::temp_directory_path() / "mometal_cbatch_XXXXXX").string();
    char* td = mkdtemp(tmpl.data());
    if (!td) {
        std::fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    TempDirGuard guard{std::string(td)};
    const std::string tile_dir = guard.path + "/tile_cache";
    setenv("MOMETAL_TILE_CACHE_DIR", tile_dir.c_str(), 1);

    run_test("1. Ragged B=6 batched decode parity (KV16/8/4, sliding window, Dh=64/128, raw fallback)",
             [&]() { return test_ragged_batched_decode_parity(ctx, guard.path); });
    run_test("2. Hybrid ShortConv+Attn (LFM3) batched decode & COW fork_seq() isolation",
             [&]() { return test_hybrid_conv_batched_and_cow_fork(ctx, guard.path); });
    run_test("3. Zero-copy COW attach_cached_prefix() + interleaved chunked prefill & batched decode",
             [&]() { return test_prefix_attach_and_interleaved_prefill(ctx, guard.path); });
    run_test("4. Live concurrent HTTP server (5 clients, OpenAI n=3 & n=2 SSE, mid-stream disconnect)",
             [&]() { return test_concurrent_http_server(ctx, guard.path); });
    run_test("5. BatchScheduler automatic LCP shared-prefix pinning across 4 concurrent requests",
             [&]() { return test_scheduler_auto_lcp_pinning(ctx, guard.path); });

    std::printf("=== Continuous Batching Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
