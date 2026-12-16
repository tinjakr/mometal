#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "block_graph_model.hpp"
#include "byte_budget.hpp"
#include "../core/options.hpp"

#include "arch_specs.hpp"
#include "../core/compute_pass.hpp"
#include "../core/json.hpp"
#include "../core/linear_roles.hpp"
#include "../core/memory_governor.hpp"
#include "../core/metal_bind.hpp"
#include "../core/prefix_cache.hpp"
#include "../core/state_bank.hpp"
#include "../core/state_io.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace mi::blocks {

namespace {

constexpr uint32_t QUEST_PAGE_SIZE        = 32u;
constexpr uint32_t QUEST_SINK_PAGES       = 4u;
constexpr uint32_t QUEST_RECENT_PAGES     = 64u;
constexpr uint32_t QUEST_MAX_ACTIVE_PAGES = 1024u;

inline uint32_t blk_clamp_tg_width(id pso_id, uint32_t want) {
    if (pso_id == nil) return want;
    const uint32_t max_t = static_cast<uint32_t>([(id<MTLComputePipelineState>)pso_id maxTotalThreadsPerThreadgroup]);
    if (max_t == 0u) return want;
    uint32_t w = std::min(want, max_t);
    w = (w >= 32u) ? (w & ~31u) : std::max<uint32_t>(1u, w);
    return std::max<uint32_t>(32u, w);
}

inline uint32_t blk_norm_tg(id pso_id, uint32_t D) {
    return (D >= 2048u) ? blk_clamp_tg_width(pso_id, 1024u) : 256u;
}

struct BlockNormParamsHost {
    uint32_t M;
    uint32_t D;
    float    eps;
    uint32_t flags;
    float    embed_scale;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockConvParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t L;
    uint32_t has_bias;
};

struct BlockGateProjParamsHost {
    uint32_t M;
    uint32_t Hq;
    uint32_t D;
    uint32_t pad0;
};

struct BlockAttnPrepParamsHost {
    uint32_t M;
    uint32_t H;
    uint32_t Dh;
    uint32_t rope_angles;
    uint32_t start_pos;
    uint32_t rope_kind;
    uint32_t flags;
    float    eps;
    float    neg_log2_theta;
    uint32_t pt_stride;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockBatchConvParamsHost {
    uint32_t B;
    uint32_t D;
    uint32_t L;
    uint32_t has_bias;
    uint32_t state_stride_f32;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockBatchAttnParamsHost {
    uint32_t B;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t pt_stride;
    uint32_t window_size;
    uint32_t num_splits;
    float    scale_log2;
};

struct BlockArgmaxBatchParamsHost {
    uint32_t B;
    uint32_t n_parts;
    uint32_t pad0;
    uint32_t pad1;
};

struct BlockHeadGateParamsHost {
    uint32_t M;
    uint32_t Hq;
    uint32_t Dh;
    uint32_t pad0;
};

struct BlockHeadParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t skip_store;
    float    softcap;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockElemParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t pad0;
    uint32_t pad1;
};

struct BlockQuestParamsHost {
    uint32_t kv_len;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t M;
    uint32_t start_page;
    uint32_t end_page;
    uint32_t total_pages;
    uint32_t sink_pages;
    uint32_t recent_start_page;
    uint32_t budget_pages;
    uint32_t max_active_pages;
    uint32_t score_stride;
    uint32_t gqa;
    uint32_t pad0;
    uint32_t pad1;
};

struct BlockTreePrepParamsHost {
    uint32_t M;
    uint32_t H;
    uint32_t Dh;
    uint32_t rope_angles;
    uint32_t start_pos;
    uint32_t rope_kind;
    uint32_t flags;
    float    eps;
    float    neg_log2_theta;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockKvCompactParamsHost {
    uint32_t Hkv;
    uint32_t Dh;
    uint32_t dst_start;
    uint32_t count;
    uint32_t src_pos[16];
};

struct BlockConvSpecParamsHost {
    uint32_t M;
    uint32_t D;
    uint32_t L;
    uint32_t has_bias;
    uint32_t acc_tokens;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockAneAddParamsHost {
    uint32_t M;
    uint32_t H;
    uint32_t stride_half;
    uint32_t add_mode;
};

struct BlockQGatePrepParamsHost {
    uint32_t M;
    uint32_t H;
    uint32_t Dh;
    uint32_t rope_angles;
    uint32_t start_pos;
    uint32_t rope_kind;
    uint32_t flags;
    uint32_t pos_mode;
    float    eps;
    float    neg_log2_theta;
    int32_t  rope_offset;
    uint32_t mrope_sec0;
    uint32_t mrope_sec1;
    uint32_t mrope_sec2;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(BlockQGatePrepParamsHost) == 64u);

struct BlockApplyGateParamsHost {
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BlockScatterEmbedParamsHost {
    uint32_t count;
    uint32_t D;
    uint32_t pad0;
    uint32_t pad1;
};

struct BlockGdnBatchParamsHost {
    uint32_t B;
    uint32_t Hk;
    uint32_t Hv;
    uint32_t Dk;
    uint32_t Dv;
    uint32_t C;
    uint32_t conv_slot_stride;
    uint32_t ssm_slot_stride;
    float    eps;
    uint32_t state_f32;
    uint32_t pad0;
    uint32_t pad1;
};

inline uint64_t hash_single_image_blk(const EncodedImage& img) noexcept {
    if (img.content_hash != 0ull) return img.content_hash;
    uint64_t h = RadixKvPool::splitmix64(
        (static_cast<uint64_t>(img.grid_h) << 32) ^ static_cast<uint64_t>(img.grid_w) ^ 0x9E3779B97F4A7C15ull);
    if (!img.embeddings_empty()) {
        uint32_t b0 = 0u, b1 = 0u;
        std::memcpy(&b0, img.embeddings_data(), sizeof(b0));
        std::memcpy(&b1, img.embeddings_data() + (img.embeddings_size() - 1u), sizeof(b1));
        h = RadixKvPool::splitmix64(h ^ (static_cast<uint64_t>(b0) << 32) ^ static_cast<uint64_t>(b1));
    }
    return h ? h : 1ull;
}

inline uint64_t compute_img_sig_blk(const std::vector<uint64_t>& hashes) noexcept {
    if (hashes.empty()) return 0ull;
    const uint64_t h = RadixKvPool::hash_image_hashes(hashes);
    return h ? h : 1ull;
}

struct DFlashTopKIndexedParamsHost {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t num_chunks;
    uint32_t use_row_map;
    uint32_t vocab_size;
};

struct DFlashTopKParamsHost {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    uint32_t num_chunks;
};

inline Q4MatRef df_as_q4_ref(const DFlashQ4Weight& w) noexcept {
    Q4MatRef r{};
    r.w       = w.w;
    r.s       = w.s;
    r.b       = w.b;
    r.tile    = w.tile;
    r.out_dim = w.out_dim;
    r.in_dim  = w.in_dim;
    r.quant   = QuantKind::Q4_G64_MLX;
    r.group_size = 64u;
    r.scale_dtype = 0u;
    return r;
}

std::string resolve_auto_dflash_dir(const std::string& model_dir, int hidden_size, int vocab_size, int num_layers) {
    namespace fs = std::filesystem;
    auto is_valid_dflash_dir = [&](const fs::path& dir) -> bool {
        std::error_code ec;
        if (!fs::is_directory(dir, ec) || ec) return false;
        const fs::path cfg_p = dir / "config.json";
        if (!fs::is_regular_file(cfg_p, ec) || ec) return false;
        bool has_st = false;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (e.path().extension() == ".safetensors") { has_st = true; break; }
        }
        if (!has_st) return false;
        try {
            const Json cfg = parse_json(read_file_to_string(cfg_p.string()));
            if (!cfg.is_object()) return false;
            const Json& obj = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;
            if (!obj.contains("hidden_size") || !obj.contains("vocab_size")) return false;
            if (static_cast<int>(obj["hidden_size"].as_int()) != hidden_size) return false;
            if (static_cast<int>(obj["vocab_size"].as_int()) != vocab_size) return false;
            bool has_targets = false;
            const Json* dc_ptr = nullptr;
            if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object()) dc_ptr = &cfg["dflash_config"];
            else if (obj.contains("dflash_config") && obj["dflash_config"].is_object()) dc_ptr = &obj["dflash_config"];
            if (dc_ptr && dc_ptr->contains("target_layer_ids") && (*dc_ptr)["target_layer_ids"].is_array()) {
                for (const auto& v : (*dc_ptr)["target_layer_ids"].as_array()) {
                    const int tid = static_cast<int>(v.as_int());
                    if (tid < 0 || tid >= num_layers) return false;
                    has_targets = true;
                }
            } else if (obj.contains("target_layer_ids") && obj["target_layer_ids"].is_array()) {
                for (const auto& v : obj["target_layer_ids"].as_array()) {
                    const int tid = static_cast<int>(v.as_int());
                    if (tid < 0 || tid >= num_layers) return false;
                    has_targets = true;
                }
            }
            if (!has_targets) return false;
            return true;
        } catch (...) {
            return false;
        }
    };
    auto find_latest_snapshot = [&](const fs::path& snaps_dir) -> std::string {
        std::error_code ec;
        if (!fs::is_directory(snaps_dir, ec) || ec) return {};
        std::vector<std::pair<fs::file_time_type, fs::path>> snaps;
        for (const auto& e : fs::directory_iterator(snaps_dir, ec)) {
            if (ec) break;
            std::error_code sec;
            if (e.is_directory(sec) && !sec) {
                snaps.emplace_back(fs::last_write_time(e.path(), sec), e.path());
            }
        }
        std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& sp : snaps) {
            if (is_valid_dflash_dir(sp.second)) return sp.second.string();
        }
        return {};
    };

    std::string base = model_dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    if (is_valid_dflash_dir(fs::path(base) / "dflash")) return (fs::path(base) / "dflash").string();
    if (is_valid_dflash_dir(fs::path(base + "-dflash"))) return base + "-dflash";
    if (is_valid_dflash_dir(fs::path(base + "-DFlash2"))) return base + "-DFlash2";

    // Strip common quantization suffixes (-4bit, -8bit, -bf16, -fp8, -mlx4) to discover sibling <stem>-DFlash2.
    const char* suffixes[] = {"-4bit", "-8bit", "-6bit", "-bf16", "-fp8", "-f16", "-mlx4", "-MLX-4bit"};
    for (const char* suf : suffixes) {
        const size_t slen = std::strlen(suf);
        if (base.size() > slen && base.compare(base.size() - slen, slen, suf) == 0) {
            const std::string stem = base.substr(0, base.size() - slen);
            if (is_valid_dflash_dir(fs::path(stem + "-DFlash2"))) return stem + "-DFlash2";
            if (is_valid_dflash_dir(fs::path(stem + "-dflash")))  return stem + "-dflash";
        }
    }

    if (auto home_opt = options::get_string(options::OptionId::Home); home_opt.has_value() && !home_opt->empty()) {
        const fs::path home(*home_opt);
        for (const fs::path& p : {home / "Models" / "Qwen3.8-27B-DFlash2", home / "models" / "Qwen3.8-27B-DFlash2"}) {
            if (is_valid_dflash_dir(p)) return p.string();
        }
        std::string s = find_latest_snapshot(
            home / ".cache" / "huggingface" / "hub" / "models--incoai--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!s.empty()) return s;
        s = find_latest_snapshot(
            home / ".cache" / "huggingface" / "hub" / "models--z-lab--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!s.empty()) return s;
    }
    return {};
}
static_assert(sizeof(BlockGdnBatchParamsHost) == 48u);

inline uint32_t gdn_sr_salt(uint32_t start_pos, int layer_idx) noexcept {
    uint32_t x = (start_pos * 2654435761u) ^ (static_cast<uint32_t>(layer_idx + 1) * 2246822519u);
    x ^= x >> 16u; x *= 0x85EBCA6Bu;
    x ^= x >> 13u; x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return x;
}

struct AneDynPackXParamsHost {
    uint32_t M, H, block_rows, stride_xq_bytes, stride_xm_half, fwht_blk, pad0, pad1;
};

struct AneStageGateUpParamsHost {
    uint32_t H, I_total, row_start, I_branch, stride_w_i8, is_packed544, exp_base0, exp_base1, fwht_blk, pad0;
};

struct AneStageDownParamsHost {
    uint32_t H, I_total, col_start, I_branch, stride_d_i8, is_packed272, exp_base0, fwht_act_blk;
    float    act_inv_scale;
    uint32_t row_start;
};
static_assert(sizeof(AneDynPackXParamsHost)    == 32, "AneDynPackXParamsHost ABI mismatch");
static_assert(sizeof(AneStageGateUpParamsHost) == 40, "AneStageGateUpParamsHost ABI mismatch");
static_assert(sizeof(AneStageDownParamsHost)   == 40, "AneStageDownParamsHost ABI mismatch");

std::string build_model_files_salt(const std::string& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> files;
    if (fs::is_regular_file(model_path, ec) && !ec) {
        files.push_back(fs::path(model_path));
    } else if (fs::is_directory(model_path, ec) && !ec) {
        for (const auto& entry : fs::directory_iterator(model_path, ec)) {
            if (ec) break;
            std::error_code fec;
            if (!entry.is_regular_file(fec) || fec) continue;
            const std::string ext = entry.path().extension().string();
            if (ext == ".safetensors" || ext == ".gguf") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
    }
    std::ostringstream oss;
    oss << model_path << "|";
    for (const auto& fp : files) {
        struct stat st{};
        if (stat(fp.c_str(), &st) == 0) {
            oss << fp.filename().string() << ":" << static_cast<uint64_t>(st.st_size)
                << ":" << static_cast<int64_t>(st.st_mtimespec.tv_sec) << ";";
        }
    }
    return oss.str();
}

static_assert(sizeof(BlockNormParamsHost)        == 32, "BlockNormParamsHost ABI mismatch");
static_assert(sizeof(BlockConvParamsHost)        == 16, "BlockConvParamsHost ABI mismatch");
static_assert(sizeof(BlockGateProjParamsHost)    == 16, "BlockGateProjParamsHost ABI mismatch");
static_assert(sizeof(BlockAttnPrepParamsHost)    == 48, "BlockAttnPrepParamsHost ABI mismatch");
static_assert(sizeof(BlockBatchConvParamsHost)   == 32, "BlockBatchConvParamsHost ABI mismatch");
static_assert(sizeof(BlockBatchAttnParamsHost)   == 32, "BlockBatchAttnParamsHost ABI mismatch");
static_assert(sizeof(BlockArgmaxBatchParamsHost) == 16, "BlockArgmaxBatchParamsHost ABI mismatch");
static_assert(sizeof(BlockHeadGateParamsHost)    == 16, "BlockHeadGateParamsHost ABI mismatch");
static_assert(sizeof(BlockHeadParamsHost)        == 32, "BlockHeadParamsHost ABI mismatch");
static_assert(sizeof(BlockElemParamsHost)        == 16, "BlockElemParamsHost ABI mismatch");

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline size_t align16_sz(size_t n) noexcept {
    return (n + 15ull) & ~15ull;
}

inline size_t align64_sz(size_t n) noexcept {
    return (n + 63ull) & ~63ull;
}

inline void barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

inline bool is_attn_mixer(SeqMixerKind m) noexcept {
    return m == SeqMixerKind::FULL_ATTENTION || m == SeqMixerKind::SLIDING_ATTENTION;
}

struct ProbedTensorMeta {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

std::unordered_map<std::string, ProbedTensorMeta> probe_safetensors_headers(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::unordered_map<std::string, ProbedTensorMeta> out;
    std::set<std::string> shards;
    const std::string idx_path = model_dir + "/model.safetensors.index.json";
    std::error_code ec;
    if (fs::is_regular_file(idx_path, ec) && !ec) {
        try {
            const Json idx = parse_json(read_file_to_string(idx_path));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                for (const auto& [k, v] : idx["weight_map"].as_object()) {
                    if (!v.is_string()) continue;
                    const std::string& rel = v.as_string();
                    if (rel.find("..") != std::string::npos || rel.empty() || rel.front() == '/') continue;
                    shards.insert((fs::path(model_dir) / rel).string());
                }
            }
        } catch (...) {
            shards.clear();
        }
    }
    if (shards.empty() && fs::is_directory(model_dir, ec) && !ec) {
        for (const auto& ent : fs::directory_iterator(model_dir, ec)) {
            if (ec || !ent.is_regular_file()) continue;
            const std::string fname = ent.path().filename().string();
            if (ent.path().extension() == ".safetensors" && fname.find("mtp") == std::string::npos) {
                shards.insert(ent.path().string());
            }
        }
    }
    for (const std::string& sp : shards) {
        std::ifstream ifs(sp, std::ios::binary);
        if (!ifs) continue;
        uint64_t hdr_len = 0u;
        ifs.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (!ifs || hdr_len == 0u || hdr_len > (100ull << 20u)) continue;
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!ifs) continue;
        try {
            const Json j = parse_json(hdr);
            if (!j.is_object()) continue;
            for (const auto& [name, val] : j.as_object()) {
                if (name == "__metadata__" || !val.is_object()) continue;
                ProbedTensorMeta meta;
                if (val.contains("dtype") && val["dtype"].is_string()) {
                    meta.dtype = parse_dtype(val["dtype"].as_string());
                }
                if (val.contains("shape") && val["shape"].is_array()) {
                    for (const auto& d : val["shape"].as_array()) {
                        meta.shape.push_back(d.as_int());
                    }
                }
                out.emplace(name, std::move(meta));
            }
        } catch (...) {
        }
    }
    return out;
}

bool is_probed_mlx_q4_g64(const std::unordered_map<std::string, ProbedTensorMeta>& meta,
                          const std::string& prefix, uint32_t N, uint32_t K) noexcept {
    if (prefix.empty() || N == 0u || K == 0u || (K & 63u) != 0u) return false;
    auto iw = meta.find(prefix + ".weight");
    auto is = meta.find(prefix + ".scales");
    auto ib = meta.find(prefix + ".biases");
    if (iw == meta.end() || is == meta.end() || ib == meta.end()) return false;
    const auto& w = iw->second;
    const auto& s = is->second;
    const auto& b = ib->second;
    return w.dtype == DType::U32 &&
           w.shape.size() == 2u && static_cast<uint64_t>(w.shape[0]) == N && static_cast<uint64_t>(w.shape[1]) * 8u == K &&
           s.shape.size() == 2u && static_cast<uint64_t>(s.shape[0]) == N && static_cast<uint64_t>(s.shape[1]) * 64u == K &&
           b.shape.size() == 2u && b.shape[0] == s.shape[0] && b.shape[1] == s.shape[1];
}

inline uint32_t infer_fp8_block_dim(uint32_t dim, uint32_t n_blocks) noexcept {
    if (n_blocks == 0u) return 0u;
    for (uint32_t cand : {128u, 64u, 32u, 256u}) {
        if ((dim + cand - 1u) / cand == n_blocks) return cand;
    }
    return (dim + n_blocks - 1u) / n_blocks;
}

inline float host_read_typed_scalar(const uint8_t* base, size_t idx, uint8_t dtype) noexcept {
    if (dtype == 0u) {
        uint16_t b = 0u;
        std::memcpy(&b, base + idx * 2u, 2u);
        return bf16_bits_to_f32(b);
    }
    if (dtype == 1u) {
        uint16_t h = 0u;
        std::memcpy(&h, base + idx * 2u, 2u);
        return fp16_bits_to_f32(h);
    }
    if (dtype == 2u) {
        float f = 0.0f;
        std::memcpy(&f, base + idx * 4u, 4u);
        return f;
    }
    return 1.0f;
}

inline float host_fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = (static_cast<uint32_t>(b) >> 7u) & 1u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 7u;
    if (e == 0u) {
        const float mag = static_cast<float>(m) * 0.001953125f;
        return s ? -mag : mag;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t u = (s << 31u) | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

BlockGraphModel::BlockGraphModel(MetalContext& ctx,
                                 const std::string& model_path,
                                 BlockPlan plan,
                                 int max_seq_len,
                                 int kv_bits,
                                 const GgufFile* preloaded_gguf,
                                 bool allow_lossy_q4)
    : BlockGraphModel(ctx, model_path, std::move(plan), [&]() {
          BlockGraphConfig cfg{};
          cfg.max_seq_len = max_seq_len;
          cfg.kv_bits = kv_bits;
          cfg.preloaded_gguf = preloaded_gguf;
          cfg.allow_lossy_q4 = allow_lossy_q4;
          return cfg;
      }()) {}

BlockGraphModel::BlockGraphModel(MetalContext& ctx,
                                 const std::string& model_path,
                                 BlockPlan plan,
                                 const BlockGraphConfig& cfg)
    : ctx_(ctx), plan_(std::move(plan)), allow_lossy_q4_(cfg.allow_lossy_q4),
      cfg_(cfg), sparse_kv_budget_(std::max(0, cfg.sparse_kv_budget)),
      pld_enabled_(cfg.enable_pld) {
    const GgufFile* preloaded_gguf = cfg.preloaded_gguf;
    validate_block_plan(plan_);

    max_seq_len_ = (cfg.max_seq_len > 0) ? cfg.max_seq_len : plan_.default_max_context;
    mi::validate_max_seq_len(max_seq_len_, plan_.arch.c_str());
    kv_bits_     = (cfg.kv_bits > 0) ? cfg.kv_bits : plan_.default_kv_bits;
    if (kv_bits_ != 16 && kv_bits_ != 8 && kv_bits_ != 4) {
        throw std::runtime_error(plan_.arch + ": unsupported --kv-bits value (expected 16, 8, or 4): " +
                                 std::to_string(kv_bits_));
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool is_gguf = (plan_.source_format == ModelFormat::GGUF_FILE ||
                          plan_.source_format == ModelFormat::GGUF_DIR);

    num_conv_layers_ = plan_.num_conv_layers();
    num_gdn_layers_  = plan_.num_gdn_layers();
    num_attn_layers_ = plan_.num_attn_layers();
    num_moe_layers_  = plan_.num_moe_layers();
    gdn_state_f32_   = options::get_bool(options::OptionId::Qwen38GdnFp32, false);
    uint32_t max_moe_E = 0u, max_moe_K = 0u, max_moe_I = 0u;
    bool gdn_gate_sigmoid = false;
    for (const auto& lp : plan_.layers) {
        if (lp.mlp == MlpKind::GEGLU) has_geglu_ = true;
        if (lp.has_attn_scalar_gate)  has_scalar_gate_ = true;
        if (lp.has_attn_output_gate)  has_attn_output_gate_ = true;
        if (lp.has_o_bias)            has_o_bias_ = true;
        if (lp.mixer == SeqMixerKind::GATED_DELTA_NET) {
            if (gdn_hv_ == 0u) {
                gdn_hk_ = static_cast<uint32_t>(lp.gdn_num_k_heads);
                gdn_hv_ = static_cast<uint32_t>(lp.gdn_num_v_heads);
                gdn_dk_ = static_cast<uint32_t>(lp.gdn_head_k_dim);
                gdn_dv_ = static_cast<uint32_t>(lp.gdn_head_v_dim);
                gdn_conv_dim_ = 2u * gdn_hk_ * gdn_dk_ + gdn_hv_ * gdn_dv_;
                gdn_gate_sigmoid = lp.gdn_gate_sigmoid;
            }
        }
        if (lp.mlp == MlpKind::MOE_SWIGLU) {
            max_moe_E = std::max(max_moe_E, static_cast<uint32_t>(lp.moe_num_experts));
            max_moe_K = std::max(max_moe_K, static_cast<uint32_t>(lp.moe_top_k));
            max_moe_I = std::max(max_moe_I, static_cast<uint32_t>(lp.moe_intermediate_size));
            if (lp.moe_has_shared_expert && lp.moe_shared_intermediate_size > 0 &&
                lp.moe_has_shared_gate && !lp.weights.moe_shared_router.empty()) {
                has_moe_shared_gate_ = true;
            }
        }
    }

    // 1. Open GGUF handle or CPU zero-wire embed table.
    if (is_gguf) {
        if (preloaded_gguf != nullptr && preloaded_gguf->valid()) {
            gguf_ = *preloaded_gguf;
        } else {
            gguf_.open(model_path);
        }
        if (cpu_gguf_embed_.open(gguf_, plan_.embed_tokens) &&
            cpu_gguf_embed_.out_dim() == static_cast<uint32_t>(plan_.vocab_size) &&
            cpu_gguf_embed_.in_dim() == static_cast<uint32_t>(plan_.hidden_size)) {
            embed_mode_ = EmbedMode::CPU_GGUF;
        } else {
            throw std::runtime_error(plan_.arch + ": failed to open GGUF embedding table '" + plan_.embed_tokens + "'");
        }
    } else {
        if (cpu_q4_embed_.open(model_path, plan_.embed_tokens) &&
            cpu_q4_embed_.out_dim() == static_cast<uint32_t>(plan_.vocab_size) &&
            cpu_q4_embed_.in_dim() == static_cast<uint32_t>(plan_.hidden_size)) {
            embed_mode_ = EmbedMode::CPU_MLX_Q4;
        } else {
            cpu_q4_embed_.close();
            embed_mode_ = EmbedMode::GPU_MLX_Q4;
        }
    }

    // 2. Build TileQ4Cache spec list (Tile288 / Tile576) from BlockPlan.
    std::vector<std::string> skip_prefixes = {
        "vision_tower.",
        "model.vision_tower.",
        "model.visual.",
        "visual.",
        "audio_tower.",
        "multi_modal_projector."
    };

    const bool disable_tile_cache = options::get_bool(options::OptionId::NoTileCache, false);

    const uint32_t D   = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t QN  = static_cast<uint32_t>(plan_.num_heads * plan_.head_dim);
    const uint32_t KVN = static_cast<uint32_t>(plan_.num_kv_heads * plan_.head_dim);
    const uint32_t V   = static_cast<uint32_t>(plan_.vocab_size);

    // Native GGUF (!allow_lossy_q4_) maps quantized weights zero-copy directly to GPU without TileQ4 requantization.
    // Native Safetensors (!allow_lossy_q4_) only builds TileQ4Cache entries for genuine MLX Q4_g64 weights,
    // leaving BF16/F16/F32/FP8/MLX-Q8/MLX-Q6 tensors in SafetensorsStore for native zero-lossy GPU execution.
    const bool use_tile_cache = !disable_tile_cache && (!is_gguf || allow_lossy_q4_);
    std::unordered_map<std::string, ProbedTensorMeta> probed_st;
    if (use_tile_cache && !is_gguf && !allow_lossy_q4_) {
        probed_st = probe_safetensors_headers(model_path);
    }

    if (use_tile_cache) {
        std::vector<TileSpec> specs;
        std::vector<std::string> tile_skip;

        auto allow_st_tile = [&](const std::string& src, uint32_t N, uint32_t K) -> bool {
            if (is_gguf || allow_lossy_q4_) return true;
            return is_probed_mlx_q4_g64(probed_st, src, N, K);
        };
        auto add_tile_skip = [&](const std::string& src) {
            // Skip only the tiled matrix payloads (.weight / .scales / .biases), preserving sibling `.bias` tensors!
            tile_skip.push_back(src + ".weight");
            tile_skip.push_back(src + ".scales");
            tile_skip.push_back(src + ".biases");
        };
        auto add_t288 = [&](const std::string& key, const std::string& src, uint32_t N, uint32_t K,
                            bool allow_any_n = false) {
            if (src.empty() || N == 0u || K == 0u || (K % 64u) != 0u) return;
            if (!allow_any_n && (N % 64u) != 0u) return;
            if (!allow_st_tile(src, N, K)) return;
            specs.push_back(TileSpec{key, src, "", N, K, TileKind::TILE288});
            if (!is_gguf) add_tile_skip(src);
        };
        auto add_t576 = [&](const std::string& key, const std::string& src0, const std::string& src1,
                            uint32_t N, uint32_t K) {
            if (src0.empty() || src1.empty() || N == 0u || K == 0u || (N % 32u) != 0u || (K % 64u) != 0u) return;
            if (!allow_st_tile(src0, N, K) || !allow_st_tile(src1, N, K)) return;
            specs.push_back(TileSpec{key, src0, src1, N, K, TileKind::TILE576});
            if (!is_gguf) {
                add_tile_skip(src0);
                add_tile_skip(src1);
            }
        };

        for (int i = 0; i < plan_.num_layers; ++i) {
            const LayerPlan& lp = plan_.layers[static_cast<size_t>(i)];
            const std::string kp = "L" + std::to_string(i) + ".";
            const uint32_t I = static_cast<uint32_t>(lp.intermediate_size > 0 ? lp.intermediate_size : plan_.intermediate_size);

            if (lp.mixer == SeqMixerKind::SHORT_CONV) {
                add_t288(kp + "conv.in",  lp.weights.conv_in_proj,  3u * D, D);
                add_t288(kp + "conv.out", lp.weights.conv_out_proj, D,      D);
            } else if (lp.mixer == SeqMixerKind::GATED_DELTA_NET) {
                const uint32_t gc = 2u * static_cast<uint32_t>(lp.gdn_num_k_heads * lp.gdn_head_k_dim) +
                                         static_cast<uint32_t>(lp.gdn_num_v_heads * lp.gdn_head_v_dim);
                const uint32_t gz = static_cast<uint32_t>(lp.gdn_num_v_heads * lp.gdn_head_v_dim);
                add_t288(kp + "gdn.qkv", lp.weights.gdn_in_qkv,   gc, D);
                add_t288(kp + "gdn.z",   lp.weights.gdn_in_z,     gz, D);
                add_t288(kp + "gdn.out", lp.weights.gdn_out_proj, D,  gz);
            } else {
                add_t288(kp + "attn.q", lp.weights.q_proj, lp.has_attn_output_gate ? (2u * QN) : QN, D);
                add_t288(kp + "attn.k", lp.weights.k_proj, KVN, D);
                add_t288(kp + "attn.v", lp.weights.v_proj, KVN, D);
                add_t288(kp + "attn.o", lp.weights.o_proj, D,   QN);
            }
            if (lp.mlp == MlpKind::SWIGLU) {
                add_t576(kp + "mlp.gu", lp.weights.mlp_gate, lp.weights.mlp_up, I, D);
                add_t288(kp + "mlp.dn", lp.weights.mlp_down, D, I);
            } else if (lp.mlp == MlpKind::GEGLU) {
                add_t288(kp + "mlp.gate", lp.weights.mlp_gate, I, D);
                add_t288(kp + "mlp.up",   lp.weights.mlp_up,   I, D);
                add_t288(kp + "mlp.dn",   lp.weights.mlp_down, D, I);
            } else if (lp.mlp == MlpKind::MOE_SWIGLU && lp.moe_has_shared_expert && lp.moe_shared_intermediate_size > 0) {
                const uint32_t SI = static_cast<uint32_t>(lp.moe_shared_intermediate_size);
                add_t576(kp + "moe.sh.gu", lp.weights.moe_shared_gate, lp.weights.moe_shared_up, SI, D);
                add_t288(kp + "moe.sh.dn", lp.weights.moe_shared_down, D, SI);
            }
        }

        // Tile lm_head (or tied embed_tokens when CPU embed handles token lookups).
        const bool cpu_emb_ready = (embed_mode_ == EmbedMode::CPU_GGUF || embed_mode_ == EmbedMode::CPU_MLX_Q4);
        if (!plan_.lm_head.empty()) {
            add_t288("lm_head", plan_.lm_head, V, D, /*allow_any_n=*/true);
            if (!is_gguf && cpu_emb_ready && allow_st_tile(plan_.embed_tokens, V, D)) {
                add_tile_skip(plan_.embed_tokens);
            }
        } else if (cpu_emb_ready) {
            add_t288("lm_head", plan_.embed_tokens, V, D, /*allow_any_n=*/true);
        }

        if (!specs.empty() && ctx_.supports_register_direct_lane()) {
            bool tc_ok = false;
            if (is_gguf) {
                tc_ok = tile_cache_.open_or_build_from_gguf(ctx_.device(), gguf_, specs, /*prefetch_now=*/true, allow_lossy_q4_);
            } else {
                tc_ok = tile_cache_.open_or_build(ctx_.device(), model_path, specs, /*prefetch_now=*/true, allow_lossy_q4_);
            }
            if (tc_ok && !is_gguf) {
                skip_prefixes.insert(skip_prefixes.end(), tile_skip.begin(), tile_skip.end());
            }
        } else if (!specs.empty() && !ctx_.supports_register_direct_lane()) {
            std::fprintf(stderr, "[lane-probe] %s: TileQ4Cache disabled; running BlockGraphModel on layout-free tier\n",
                         ctx_.lane_probe().detail.c_str());
        }
    }

    // 3. Map remaining safetensors weights or zero-copy GGUF shards.
    if (is_gguf) {
        if (!allow_lossy_q4_ || num_moe_layers_ > 0) {
            std::vector<std::string> skip_gguf;
            if (!plan_.lm_head.empty()) {
                skip_gguf.push_back(plan_.embed_tokens);
            }
            gguf_store_.load(ctx_.device(), gguf_, skip_gguf, /*prefetch_now=*/true);
        }
    } else {
        store_.load_dir(ctx_.device(), model_path, skip_prefixes, /*prefetch_now=*/true,
                        /*allow_unaligned_q4=*/true, /*allow_unaligned_bf16=*/false);
    }

    // Resolve dense or non-Q4 quantized safetensors embedding mode if MLX Q4 CPU embed wasn't available.
    if (!is_gguf && embed_mode_ == EmbedMode::GPU_MLX_Q4) {
        if (store_.has(plan_.embed_tokens + ".weight") && !store_.has(plan_.embed_tokens + ".scales")) {
            dense_embed_view_ = store_.get(plan_.embed_tokens + ".weight");
            if (dense_embed_view_.dtype == DType::BF16 ||
                dense_embed_view_.dtype == DType::F16 ||
                dense_embed_view_.dtype == DType::F32) {
                embed_mode_ = EmbedMode::CPU_DENSE;
            } else if (dense_embed_view_.dtype == DType::F8_E4M3) {
                embed_tokens_q4_ = load_q4_raw_from_store(plan_.embed_tokens, plan_.vocab_size, plan_.hidden_size);
                embed_mode_ = EmbedMode::CPU_MLX_QUANT;
            }
        } else if (store_.has(plan_.embed_tokens + ".weight") && store_.has(plan_.embed_tokens + ".scales")) {
            embed_tokens_q4_ = load_q4_raw_from_store(plan_.embed_tokens, plan_.vocab_size, plan_.hidden_size);
            if (!embed_tokens_q4_.is_q4_native()) {
                embed_mode_ = EmbedMode::CPU_MLX_QUANT;
            }
        }
    }

    final_norm_ = load_bf16_1d(plan_.final_norm);

    const std::string lm_src = plan_.lm_head.empty() ? plan_.embed_tokens : plan_.lm_head;
    lm_head_ = load_q4_or_tile("lm_head", lm_src, plan_.vocab_size, plan_.hidden_size);
    if (embed_mode_ == EmbedMode::GPU_MLX_Q4 && !embed_tokens_q4_.valid()) {
        if (plan_.lm_head.empty() && lm_head_.is_q4_native() && !lm_head_.has_tile288_any_n()) {
            embed_tokens_q4_ = lm_head_;
        } else {
            embed_tokens_q4_ = load_q4_raw_from_store(plan_.embed_tokens, plan_.vocab_size, plan_.hidden_size);
        }
    }

    // 4. Load per-layer weights & allocate persistent recurrent/KV state.
    seqs_[kDefaultSeq].in_use = true;
    layers_.resize(static_cast<size_t>(plan_.num_layers));
    states_.resize(static_cast<size_t>(plan_.num_layers));
    size_t state_bytes = 0u;

    struct CtorResidencyGuard {
        BlockGraphModel* self;
        bool committed = false;
        ~CtorResidencyGuard() {
            if (!committed) {
                self->cleanup_residency_allocations();
            }
        }
    } ctor_res_guard{this, false};

    total_conv_state_bytes_ = 0u;
    total_gdn_state_bytes_  = 0u;
    gdn_layer_idx_.assign(static_cast<size_t>(plan_.num_layers), -1);
    int next_gdn_idx = 0;
    if (num_moe_layers_ > 0) {
        moe_exec_.init(ctx_, max_moe_E, max_moe_K, D, max_moe_I, {});
    }
    for (int i = 0; i < plan_.num_layers; ++i) {
        const LayerPlan& lp = plan_.layers[static_cast<size_t>(i)];
        const std::string kp = "L" + std::to_string(i) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(i)];
        LayerState& st   = states_[static_cast<size_t>(i)];
        lw.plan = lp;

        lw.pre_mixer_norm = load_bf16_1d(lp.weights.pre_mixer_norm);
        lw.pre_mlp_norm   = load_bf16_1d(lp.weights.pre_mlp_norm);
        if (lp.residual == ResidualStyle::SANDWICH_NORM) {
            lw.post_mixer_norm = load_bf16_1d(lp.weights.post_mixer_norm);
            lw.post_mlp_norm   = load_bf16_1d(lp.weights.post_mlp_norm);
        } else {
            lw.post_mixer_norm = lw.pre_mixer_norm;
            lw.post_mlp_norm   = lw.pre_mlp_norm;
        }

        if (lp.mixer == SeqMixerKind::SHORT_CONV) {
            lw.conv_in_proj  = load_q4_or_tile(kp + "conv.in",  lp.weights.conv_in_proj,  3 * plan_.hidden_size, plan_.hidden_size);
            lw.conv_out_proj = load_q4_or_tile(kp + "conv.out", lp.weights.conv_out_proj, plan_.hidden_size,     plan_.hidden_size);
            lw.conv_weight   = load_bf16_1d(lp.weights.conv_weight);
            if (lw.conv_weight.numel() != static_cast<int64_t>(plan_.hidden_size) * lp.conv_kernel_size) {
                throw std::runtime_error(plan_.arch + ": unexpected conv weight numel at layer " + std::to_string(i));
            }
            if (lp.conv_has_bias && !lp.weights.conv_bias.empty()) {
                lw.conv_bias = load_bf16_1d(lp.weights.conv_bias);
            }
            const size_t cs_elems = static_cast<size_t>(lp.conv_kernel_size - 1) * static_cast<size_t>(plan_.hidden_size);
            const size_t cs_bytes = cs_elems * sizeof(float);
            const size_t cs_stride_f32 = align64_sz(cs_elems); // 256-byte aligned per slot
            const size_t cs_stride_bytes = cs_stride_f32 * sizeof(float);
            st.conv_state = ctx_.alloc_private(static_cast<size_t>(kTotalSeqSlots) * cs_stride_bytes);
            st.conv_state_bytes = cs_bytes;
            st.conv_slot_stride_f32 = cs_stride_f32;
            st.conv_slot_stride_bytes = cs_stride_bytes;
            total_conv_state_bytes_ += cs_bytes;
            state_bytes += static_cast<size_t>(kTotalSeqSlots) * cs_stride_bytes;
        } else if (lp.mixer == SeqMixerKind::GATED_DELTA_NET) {
            gdn_layer_idx_[static_cast<size_t>(i)] = next_gdn_idx++;
            const int g_c  = 2 * lp.gdn_num_k_heads * lp.gdn_head_k_dim + lp.gdn_num_v_heads * lp.gdn_head_v_dim;
            const int g_z  = lp.gdn_num_v_heads * lp.gdn_head_v_dim;
            const int g_hv = lp.gdn_num_v_heads;
            lw.gdn_in_qkv   = load_q4_or_tile(kp + "gdn.qkv", lp.weights.gdn_in_qkv,   g_c,               plan_.hidden_size);
            lw.gdn_in_z     = load_q4_or_tile(kp + "gdn.z",   lp.weights.gdn_in_z,     g_z,               plan_.hidden_size);
            lw.gdn_in_a     = load_q4_or_tile("",             lp.weights.gdn_in_a,     g_hv,              plan_.hidden_size);
            lw.gdn_in_b     = load_q4_or_tile("",             lp.weights.gdn_in_b,     g_hv,              plan_.hidden_size);
            lw.gdn_out_proj = load_q4_or_tile(kp + "gdn.out", lp.weights.gdn_out_proj, plan_.hidden_size, g_z);
            lw.gdn_conv1d_w = load_bf16_1d(lp.weights.gdn_conv1d_w);
            lw.gdn_a_log    = load_bf16_1d(lp.weights.gdn_a_log);
            lw.gdn_dt_bias  = load_bf16_1d(lp.weights.gdn_dt_bias);
            lw.gdn_norm     = load_bf16_1d(lp.weights.gdn_norm);

            const size_t cs_elems        = static_cast<size_t>(lp.gdn_conv_kernel - 1) * static_cast<size_t>(g_c);
            const size_t cs_bytes        = cs_elems * sizeof(float);
            const size_t cs_stride_f32   = align64_sz(cs_elems);
            const size_t cs_stride_bytes = cs_stride_f32 * sizeof(float);
            st.gdn_conv_state            = ctx_.alloc_private(cs_stride_bytes);
            st.gdn_conv_state_bytes      = cs_bytes;
            st.gdn_conv_slot_stride_f32  = cs_stride_f32;
            st.gdn_conv_slot_stride_bytes = cs_stride_bytes;

            const size_t elem_sz         = gdn_state_f32_ ? sizeof(float) : sizeof(uint16_t);
            const size_t ss_elems        = static_cast<size_t>(lp.gdn_num_v_heads) *
                                           static_cast<size_t>(lp.gdn_head_v_dim) *
                                           static_cast<size_t>(lp.gdn_head_k_dim);
            const size_t ss_bytes        = ss_elems * elem_sz;
            const size_t ss_stride_elems = align64_sz(ss_elems);
            const size_t ss_stride_bytes = ss_stride_elems * elem_sz;
            st.gdn_ssm_state             = ctx_.alloc_private(ss_stride_bytes);
            st.gdn_ssm_state_bytes       = ss_bytes;
            st.gdn_ssm_slot_stride_elems = ss_stride_elems;
            st.gdn_ssm_slot_stride_bytes = ss_stride_bytes;

            gdn_slot_cap_ = 1;
            total_gdn_state_bytes_ += cs_bytes + ss_bytes;
            state_bytes += cs_stride_bytes + ss_stride_bytes;
        } else {
            const int q_dim  = plan_.num_heads * plan_.head_dim;
            const int kv_dim = plan_.num_kv_heads * plan_.head_dim;
            lw.q_proj = load_q4_or_tile(kp + "attn.q", lp.weights.q_proj,
                                        lp.has_attn_output_gate ? (2 * q_dim) : q_dim, plan_.hidden_size);
            lw.k_proj = load_q4_or_tile(kp + "attn.k", lp.weights.k_proj, kv_dim,            plan_.hidden_size);
            lw.v_proj = load_q4_or_tile(kp + "attn.v", lp.weights.v_proj, kv_dim,            plan_.hidden_size);
            lw.o_proj = load_q4_or_tile(kp + "attn.o", lp.weights.o_proj, plan_.hidden_size, q_dim);

            if (lp.has_attn_scalar_gate) {
                lw.attn_gate_proj = is_gguf
                    ? load_q4_quantized_from_gguf(lp.weights.attn_gate_proj, plan_.num_heads, plan_.hidden_size)
                    : load_q4_raw_from_store(lp.weights.attn_gate_proj, plan_.num_heads, plan_.hidden_size);
            }
            if (lp.has_qkv_bias) {
                lw.q_bias = load_bf16_1d(lp.weights.q_bias);
                lw.k_bias = load_bf16_1d(lp.weights.k_bias);
                lw.v_bias = load_bf16_1d(lp.weights.v_bias);
            }
            if (lp.has_o_bias) {
                lw.o_bias = load_bf16_1d(lp.weights.o_bias);
            }
            if (lp.has_qk_norm) {
                lw.q_norm = load_bf16_1d(lp.weights.q_norm);
                lw.k_norm = load_bf16_1d(lp.weights.k_norm);
            }

            st.buf_slab_table = ctx_.alloc_shared(sizeof(KvSlabTableHost));
            std::memset([(id<MTLBuffer>)st.buf_slab_table contents], 0, sizeof(KvSlabTableHost));
            if (sparse_kv_budget_ > 0 && lp.mixer == SeqMixerKind::FULL_ATTENTION &&
                plan_.head_dim <= 256 && plan_.num_kv_heads > 0) {
                const uint32_t max_q_pages = std::min<uint32_t>(
                    ceil_div(static_cast<uint32_t>(max_seq_len_), 32u), 8192u);
                quest_score_stride_ = max_q_pages;
                const size_t kb_bytes = static_cast<size_t>(max_q_pages) *
                                        static_cast<size_t>(plan_.num_kv_heads) *
                                        static_cast<size_t>(plan_.head_dim) * 4u; // half2
                st.k_bounds = ctx_.alloc_private(kb_bytes);
                st.quest_built_pages = 0;
                state_bytes += kb_bytes;
            }
        }

        const int inter = (lp.intermediate_size > 0) ? lp.intermediate_size : plan_.intermediate_size;
        if (lp.mlp == MlpKind::MOE_SWIGLU) {
            load_moe_layer_weights(i, lp, lw, is_gguf);
            if (lw.moe.has_shared && !lw.moe.sh_gate.has_tile576() &&
                (!lw.moe.sh_gate.is_q4_native() || !lw.moe.sh_up.is_q4_native()) &&
                (lw.moe.sh_gate.quant != lw.moe.sh_up.quant ||
                 lw.moe.sh_gate.group_size != lw.moe.sh_up.group_size ||
                 lw.moe.sh_gate.scale_block_n != lw.moe.sh_up.scale_block_n ||
                 lw.moe.sh_gate.scale_dtype != lw.moe.sh_up.scale_dtype)) {
                has_hetero_swiglu_ = true;
            }
        } else if (lp.mlp == MlpKind::SWIGLU) {
            lw.mlp_gate = load_q4_or_tile(kp + "mlp.gu", lp.weights.mlp_gate, inter, plan_.hidden_size);
            if (lw.mlp_gate.has_tile576()) {
                lw.mlp_up.out_dim = static_cast<uint32_t>(inter);
                lw.mlp_up.in_dim  = static_cast<uint32_t>(plan_.hidden_size);
            } else {
                lw.mlp_up = load_q4_or_tile(kp + "mlp.up", lp.weights.mlp_up, inter, plan_.hidden_size);
                if ((!lw.mlp_gate.is_q4_native() || !lw.mlp_up.is_q4_native()) &&
                    (lw.mlp_gate.quant != lw.mlp_up.quant ||
                     lw.mlp_gate.group_size != lw.mlp_up.group_size ||
                     lw.mlp_gate.scale_block_n != lw.mlp_up.scale_block_n ||
                     lw.mlp_gate.scale_dtype != lw.mlp_up.scale_dtype)) {
                    has_hetero_swiglu_ = true;
                }
            }
            lw.mlp_down = load_q4_or_tile(kp + "mlp.dn", lp.weights.mlp_down, plan_.hidden_size, inter);
        } else {
            lw.mlp_gate = load_q4_or_tile(kp + "mlp.gate", lp.weights.mlp_gate, inter, plan_.hidden_size);
            lw.mlp_up   = load_q4_or_tile(kp + "mlp.up",   lp.weights.mlp_up,   inter, plan_.hidden_size);
            lw.mlp_down = load_q4_or_tile(kp + "mlp.dn",   lp.weights.mlp_down, plan_.hidden_size, inter);
        }
    }

    // 5. Initialize 32-slab paged COW RadixKvPool (slab 0 = 32 pages = 1024 tokens) & multi-seq page tables.
    buf_batch_pos_    = ctx_.alloc_shared(static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));
    buf_batch_kv_len_ = ctx_.alloc_shared(static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));
    buf_batch_slots_  = ctx_.alloc_shared(static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_batch_pos_ contents], 0, static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_batch_kv_len_ contents], 0, static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_batch_slots_ contents], 0, static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));

    if (num_attn_layers_ > 0) {
        const uint32_t max_pages = std::max<uint32_t>(
            1024u, ceil_div(static_cast<uint32_t>(max_seq_len_), RadixKvPool::PAGE_TOK));
        pt_stride_ = static_cast<uint32_t>(align64_sz(max_pages));
        const size_t seq_pt_bytes   = static_cast<size_t>(kTotalSeqSlots) * pt_stride_ * sizeof(uint32_t);
        const size_t batch_pt_bytes = static_cast<size_t>(kMaxBatchSeqs) * pt_stride_ * sizeof(uint32_t);
        buf_seq_page_tables_  = ctx_.alloc_shared(seq_pt_bytes);
        buf_batch_page_table_ = ctx_.alloc_shared(batch_pt_bytes);
        std::memset([(id<MTLBuffer>)buf_seq_page_tables_ contents], 0, seq_pt_bytes);
        std::memset([(id<MTLBuffer>)buf_batch_page_table_ contents], 0, batch_pt_bytes);

        const uint32_t slab0_pages = RadixKvPool::SLAB_SCHEDULE[0];
        if (!alloc_kv_slab(0u, slab0_pages)) {
            throw std::runtime_error(plan_.arch + ": failed to allocate initial KV slab 0");
        }
        kv_pool_.register_slab(0u, slab0_pages);
    }

    // 6. Initialize Metal pipelines (block_ops_m30 + LinearExec + AttnExec + shared head/util).
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();

        id<MTLLibrary> blk_lib    = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "block_ops_m30.metallib");
        id<MTLLibrary> common_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "common_m30.metallib");
        id<MTLLibrary> head_lib   = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
        id<MTLLibrary> lin_lib    = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (blk_lib == nil || common_lib == nil || head_lib == nil || lin_lib == nil) {
            throw std::runtime_error(plan_.arch + ": required embedded metallib unavailable");
        }

        const PipelineHints h_tg32 = PipelineHints::immutable_buffers(0x0u, true);
        const std::string tag = "blk_" + plan_.arch;
        const bool norm_plus1 = (plan_.norm_kind == NormKind::RMS_PLUS_ONE);
        const std::vector<std::pair<uint32_t, bool>> norm_b = {{mi::fc::FC_NORM_PLUS_ONE, norm_plus1}};

        pso_embed_norm_f16_ = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_embed_norm_f16", {}, norm_b, h_tg32);
        pso_residual_norm_  = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_residual_norm_f16", {}, norm_b, h_tg32);
        if (plan_.norm_kind == NormKind::RMS_DIRECT) {
            pso_sk_reduce_norm_       = MetalContext::pipeline_fc_cached(
                dev, tag, common_lib, "mma_qmm8_sk_reduce_rmsnorm_f16_unified", {}, {{4u, false}}, h_tg32);
            pso_sk_reduce_norm_mt_p1_ = MetalContext::pipeline_fc_cached(
                dev, tag, common_lib, "mma_sk_reduce_rmsnorm_mt_p1", {}, {}, h_tg32);
            pso_sk_reduce_norm_mt_p2_ = MetalContext::pipeline_fc_cached(
                dev, tag, common_lib, "mma_sk_reduce_rmsnorm_mt_p2_unified", {}, {{4u, false}}, h_tg32);

            const uint32_t D_u = static_cast<uint32_t>(plan_.hidden_size);
            if (D_u > 0u && D_u <= 8192u && (D_u & 3u) == 0u) {
                const PipelineHints h_red = PipelineHints::immutable_buffers(0x4u, /*tg_mult32=*/true);
                id p_sk2 = MetalContext::pipeline_fc_cached(
                    dev, tag, lin_lib, "tfc_lin_reduce1_norm",
                    {{mi::fc::FC_DIM_N, D_u}, {mi::fc::FC_SPLIT_K, 2u}}, {}, h_red);
                if (p_sk2 != nil && blk_clamp_tg_width(p_sk2, 1024u) == 1024u) {
                    pso_tfc_sk_red_norm_sk2_ = p_sk2;
                }
                uint32_t max_down_k = 0u;
                for (const auto& lw : layers_) {
                    if (lw.mlp_down.out_dim == D_u && lw.mlp_down.in_dim > max_down_k) {
                        max_down_k = lw.mlp_down.in_dim;
                    }
                }
                tfc_sk_mlp_ = (max_down_k >= 6144u) ? mi::linear_sk(max_down_k) : 2u;
                if (tfc_sk_mlp_ == 2u) {
                    pso_tfc_sk_red_norm_skm_ = pso_tfc_sk_red_norm_sk2_;
                } else {
                    id p_skm = MetalContext::pipeline_fc_cached(
                        dev, tag, lin_lib, "tfc_lin_reduce1_norm",
                        {{mi::fc::FC_DIM_N, D_u}, {mi::fc::FC_SPLIT_K, tfc_sk_mlp_}}, {}, h_red);
                    if (p_skm != nil && blk_clamp_tg_width(p_skm, 1024u) == 1024u) {
                        pso_tfc_sk_red_norm_skm_ = p_skm;
                    }
                }
            }
        }
        if (num_gdn_layers_ > 0 && gdn_hv_ > 0u && (gdn_hv_ % 8u) == 0u && (plan_.hidden_size % 64) == 0) {
            const std::vector<std::pair<uint32_t, uint32_t>> ab_u32 = {
                {mi::fc::FC_DIM_N, gdn_hv_}, {mi::fc::FC_DIM_K, static_cast<uint32_t>(plan_.hidden_size)}
            };
            const PipelineHints h_ab = PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true);
            pso_tfc_ab8_  = MetalContext::pipeline_fc_cached(dev, tag, head_lib, "tfc_ab_proj8",  ab_u32, {}, h_ab);
            pso_tfc_ab16_ = MetalContext::pipeline_fc_cached(dev, tag, head_lib, "tfc_ab_proj16", ab_u32, {}, h_ab);
        }
        pso_copy_           = MetalContext::pipeline_fc_cached(dev, tag, common_lib, "vec_copy_f32", {}, {});

        if (num_conv_layers_ > 0) {
            pso_conv_seq_        = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_short_conv_seq", {}, {}, h_tg32);
            pso_conv_prefill_    = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_short_conv_prefill", {}, {}, h_tg32);
            pso_conv_state_tail_ = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_short_conv_state_tail", {}, {}, h_tg32);
            pso_conv_batch_      = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_short_conv_batch", {}, {}, h_tg32);
        }
        if (num_attn_layers_ > 0) {
            pso_q_prep_        = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_q_prep", {}, norm_b, h_tg32);
            pso_q_prep_batch_  = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_q_prep_batch", {}, norm_b, h_tg32);
            pso_kv_prep_paged_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_kv_prep_paged",
                {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, norm_b, h_tg32);
            pso_kv_prep_batch_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_kv_prep_paged_batch",
                {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, norm_b, h_tg32);
            pso_attn_batch_decode_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_attn_batch_decode",
                {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)},
                 {mi::fc::FC_HEAD_DIM, static_cast<uint32_t>(plan_.head_dim)}},
                {}, h_tg32);
            pso_kv_copy_page_  = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_kv_copy_page", {}, {}, h_tg32);
            pso_kv_transfer_   = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_kv_paged_transfer", {}, {}, h_tg32);
        }
        if (has_scalar_gate_) {
            pso_gate_gemv_       = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_gate_proj_gemv", {}, {},
                                                                    PipelineHints::q4_weights(true));
            pso_gate_smalln_     = MetalContext::pipeline_fc_cached(dev, tag, common_lib, "qmm_q4_g64_smalln_f16x", {}, {},
                                                                    PipelineHints::q4_weights(true));
            pso_apply_head_gate_ = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_apply_head_gate_f16", {}, {}, h_tg32);
        }
        if (has_o_bias_) {
            pso_add_bias_f32_ = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_add_bias_f32", {}, {}, h_tg32);
        }
        if (has_geglu_) {
            pso_geglu_f16_ = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_geglu_f16", {}, {}, h_tg32);
        }
        if (embed_mode_ == EmbedMode::GPU_MLX_Q4) {
            pso_embed_gpu_ = MetalContext::pipeline_fc_cached(dev, tag, common_lib, "embed_q4_g64_f32", {}, {},
                                                              PipelineHints::q4_weights(false));
        }

        if (plan_.final_logit_softcap > 0.0f) {
            pso_softcap_f32_ = MetalContext::pipeline_fc_cached(dev, tag, blk_lib, "block_softcap_f32", {}, {}, h_tg32);
        }
        if (lm_head_.has_tile288_any_n()) {
            pso_head_t288_max_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_head_t288_gemv1_argmax",
                {{mi::fc::FC_DIM_N, V}, {mi::fc::FC_DIM_K, D}},
                {}, PipelineHints::immutable_buffers(0x1u, true));
            pso_head_t288_batch_max_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_head_t288_batch_argmax",
                {{mi::fc::FC_DIM_N, V}, {mi::fc::FC_DIM_K, D}},
                {}, PipelineHints::immutable_buffers(0x1u, true));
            pso_head_t288_batch_dyn_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_head_t288_batch_argmax",
                {{mi::fc::FC_DIM_K, D}},
                {}, PipelineHints::immutable_buffers(0x1u, true));
            pso_argmax2_batch_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_argmax2_batch", {}, {}, h_tg32);
        } else {
            if (lm_head_.is_q4_native()) {
                pso_head_raw_max_ = MetalContext::pipeline_fc_cached(
                    dev, tag, lin_lib, "tfc_lin_gemv1_argmax",
                    {{mi::fc::FC_DIM_N, V}, {mi::fc::FC_DIM_K, D}},
                    {}, PipelineHints::q4_weights(true));
            }
            pso_row_argmax_f32_ = MetalContext::pipeline_fc_cached(
                dev, tag, blk_lib, "block_row_argmax_f32", {}, {}, h_tg32);
        }
        pso_argmax2_ = MetalContext::pipeline_fc_cached(dev, tag, head_lib, "tfc_argmax2", {}, {}, h_tg32);

        // Gate 2 companion pipelines (block_gate2_m30.metallib).
        if (id<MTLLibrary> g2_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "block_gate2_m30.metallib")) {
            if (num_attn_layers_ > 0) {
                if (sparse_kv_budget_ > 0 && quest_score_stride_ > 0u) {
                    pso_quest_build_bounds_ = MetalContext::pipeline_fc_cached(
                        dev, tag, g2_lib, "block_quest_build_bounds",
                        {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, {}, h_tg32);
                    pso_quest_score_pages_ = MetalContext::pipeline_fc_cached(
                        dev, tag, g2_lib, "block_quest_score_pages", {}, {}, h_tg32);
                    pso_quest_select_topk_ = MetalContext::pipeline_fc_cached(
                        dev, tag, g2_lib, "block_quest_select_topk", {}, {}, h_tg32);
                }
                pso_kv_prep_tree_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_kv_prep_tree",
                    {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, norm_b, h_tg32);
                pso_kv_compact_path_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_kv_compact_path",
                    {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, {}, h_tg32);
                pso_q_prep_ex_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_q_prep_ex", {}, norm_b, h_tg32);
                pso_kv_prep_ex_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_kv_prep_ex",
                    {{mi::fc::FC_KV_BITS, static_cast<uint32_t>(kv_bits_)}}, norm_b, h_tg32);
            }
            if (num_conv_layers_ > 0) {
                pso_conv_spec_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_short_conv_spec", {}, {}, h_tg32);
                pso_conv_rollback_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_short_conv_rollback", {}, {}, h_tg32);
            }
            if (has_attn_output_gate_ || plan_.has_vision) {
                pso_q_gate_prep_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_q_gate_prep", {}, norm_b, h_tg32);
                pso_apply_gate_f16_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_apply_gate_f16", {}, {}, h_tg32);
            }
            if (plan_.has_vision) {
                pso_scatter_embeds_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_scatter_embeds_f32", {}, {}, h_tg32);
            }
            if (num_gdn_layers_ > 0) {
                pso_gdn_batch_prework_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_gdn_batch_prework", {}, {}, h_tg32);
                pso_gdn_batch_rec_ = MetalContext::pipeline_fc_cached(
                    dev, tag, g2_lib, "block_gdn_batch_recurrence", {}, {}, h_tg32);
            }
            pso_ane_add_f16_f32_ = MetalContext::pipeline_fc_cached(
                dev, tag, g2_lib, "block_add_rowmajor_f16_to_f32", {}, {}, h_tg32);
        }
    }

    // Shared LinearExec (Q4 linear/SwiGLU/Tile288/Tile576/Metal4-NAX + universal multi-quant kernels).
    std::vector<QuantKind> active_quants;
    {
        constexpr uint32_t kStoreRoles =
            (1u << mi::LIN1_ST)  | (1u << mi::LIN2_ST)  | (1u << mi::LIN3_ST) |
            (1u << mi::LIN8_ST)  | (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) |
            (1u << mi::LINT_ST);
        constexpr uint32_t kResRoles =
            (1u << mi::LIN1_RES)  | (1u << mi::LIN2_RES)  | (1u << mi::LIN3_RES) |
            (1u << mi::LIN8_RES)  | (1u << mi::LIN16_RES) | (1u << mi::LIN24_RES) |
            (1u << mi::LINT_RES);
        constexpr uint32_t kSplitKRoles =
            (1u << mi::LIN1_P) | (1u << mi::LIN2_P) | (1u << mi::LIN3_P) |
            (1u << mi::LIN8_P) | (1u << mi::LIN_RED1) | (1u << mi::LIN_RED);

        std::vector<mi::LinearShape> lin_shapes;
        std::vector<QuantKind> univ_quants;
        auto note_quant = [&](QuantKind qk) {
            if (std::find(active_quants.begin(), active_quants.end(), qk) == active_quants.end()) {
                active_quants.push_back(qk);
            }
            if (qk != QuantKind::Q4_G64_MLX &&
                std::find(univ_quants.begin(), univ_quants.end(), qk) == univ_quants.end()) {
                univ_quants.push_back(qk);
            }
        };
        auto add_lin = [&](const MatRef& w, bool want_sk, bool want_res = false) {
            if (!w.valid()) return;
            note_quant(w.quant);
            if (!w.is_q4_native()) return;
            const bool a16 = w.aligned16();
            const uint32_t roles = kStoreRoles | (want_res ? kResRoles : 0u) | (want_sk ? kSplitKRoles : 0u);
            for (auto& ls : lin_shapes) {
                if (ls.N == w.out_dim && ls.K == w.in_dim && ls.a16 == a16) {
                    ls.roles |= roles;
                    return;
                }
            }
            lin_shapes.push_back(mi::LinearShape{w.out_dim, w.in_dim, a16, roles});
        };

        std::vector<std::pair<uint32_t, uint32_t>> sw_shapes;
        auto add_sw = [&](const MatRef& g, const MatRef& u) {
            note_quant(g.quant);
            if (!g.has_tile576()) note_quant(u.quant);
            if (!g.is_q4_native() || (!g.has_tile576() && !u.is_q4_native())) {
                if (g.is_q4_native()) add_lin(g, false);
                if (!g.has_tile576() && u.is_q4_native()) add_lin(u, false);
                return;
            }
            const uint32_t N = g.out_dim;
            const uint32_t K = g.in_dim;
            for (const auto& s : sw_shapes) {
                if (s.first == N && s.second == K) return;
            }
            sw_shapes.emplace_back(N, K);
        };

        for (const auto& lw : layers_) {
            if (lw.plan.mixer == SeqMixerKind::SHORT_CONV) {
                add_lin(lw.conv_in_proj, false);
                add_lin(lw.conv_out_proj, false);
            } else if (lw.plan.mixer == SeqMixerKind::GATED_DELTA_NET) {
                add_lin(lw.gdn_in_qkv, false);
                add_lin(lw.gdn_in_z, false);
                add_lin(lw.gdn_in_a, false);
                add_lin(lw.gdn_in_b, false);
                const bool sk_gdn_out = (lw.gdn_out_proj.in_dim >= 6144u && lw.gdn_out_proj.out_dim == D);
                add_lin(lw.gdn_out_proj, sk_gdn_out);
            } else {
                add_lin(lw.q_proj, false);
                add_lin(lw.k_proj, false);
                add_lin(lw.v_proj, false);
                const bool sk_o = (lw.o_proj.in_dim >= 6144u && lw.o_proj.out_dim == D);
                add_lin(lw.o_proj, sk_o);
                if (lw.plan.has_attn_scalar_gate && !lw.attn_gate_proj.is_q4_native()) {
                    note_quant(lw.attn_gate_proj.quant);
                }
            }
            if (lw.plan.mlp == MlpKind::MOE_SWIGLU) {
                add_lin(lw.moe.router, false);
                note_quant(lw.moe.gu_quant);
                note_quant(lw.moe.down_quant);
                if (lw.moe.has_shared) {
                    add_sw(lw.moe.sh_gate, lw.moe.sh_up);
                    add_lin(lw.moe.sh_down, false, /*want_res=*/(!lw.moe.has_shared_gate || !lw.moe.sh_router.valid()));
                    if (lw.moe.has_shared_gate) add_lin(lw.moe.sh_router, false);
                }
            } else if (lw.plan.mlp == MlpKind::SWIGLU) {
                add_sw(lw.mlp_gate, lw.mlp_up);
                const bool sk_down = (lw.mlp_down.in_dim >= 6144u && lw.mlp_down.out_dim == D);
                add_lin(lw.mlp_down, sk_down);
            } else {
                add_lin(lw.mlp_gate, false);
                add_lin(lw.mlp_up, false);
                const bool sk_down = (lw.mlp_down.in_dim >= 6144u && lw.mlp_down.out_dim == D);
                add_lin(lw.mlp_down, sk_down);
            }
        }
        note_quant(lm_head_.quant);
        if (!lm_head_.has_tile288_any_n()) {
            add_lin(lm_head_, false);
        }

        LinearExecConfig lcfg;
        lcfg.cache_tag = "blk_" + plan_.arch + "_lin";
        lcfg.enable_metal4_nax = true;
        lcfg.enable_smalln_fallback = (num_gdn_layers_ > 0 || num_moe_layers_ > 0);
        lcfg.enable_q4d_gemv1 = false;
        lcfg.enable_tile_q4 = tile_cache_.ready();
        lcfg.tg_mult32 = true;
        lcfg.quant_kinds = std::move(univ_quants);
        lin_exec_.init(ctx_, lin_shapes, sw_shapes, lcfg);
    }

    // Shared GdnExec (embedded tfc_gdn_m30.metallib).
    if (num_gdn_layers_ > 0) {
        GdnExecConfig gcfg;
        gcfg.Hk            = gdn_hk_;
        gcfg.Hv            = gdn_hv_;
        gcfg.Dk            = gdn_dk_;
        gcfg.Dv            = gdn_dv_;
        gcfg.gate_sigmoid  = gdn_gate_sigmoid;
        gcfg.state_f32     = gdn_state_f32_;
        gcfg.need_f16_path = !gdn_state_f32_;
        gcfg.need_f32_path = true;
        gcfg.need_wy       = (gdn_dk_ == 128u && gdn_dv_ == 128u);
        gcfg.need_tree_commit = (gdn_dk_ == 128u && gdn_dv_ == 128u);
        gcfg.need_tree_wy  = (gdn_dk_ == 128u && gdn_dv_ == 128u);
        gcfg.cache_tag     = "blk_" + plan_.arch + "_gdn";
        gdn_exec_.init(ctx_.device(), gcfg);
    }

    // Lazy QwenVisionTower (maps vision weights only when encode_image_url is called).
    if (plan_.has_vision && !is_gguf) {
        vision_ = QwenVisionTower::create_lazy(ctx_, model_path);
    }

    // Shared AttnExec (unified_attn_m30.metallib).
    if (num_attn_layers_ > 0) {
        AttnExecConfig acfg;
        acfg.Hq = static_cast<uint32_t>(plan_.num_heads);
        acfg.Hkv = static_cast<uint32_t>(plan_.num_kv_heads);
        acfg.Dh = static_cast<uint32_t>(plan_.head_dim);
        acfg.kv_bits = static_cast<uint32_t>(kv_bits_);
        acfg.enable_p1_scalar = true;
        acfg.enable_p1_2d     = (plan_.head_dim == 256);
        acfg.enable_p1_bq48   = (plan_.head_dim == 256);
        acfg.enable_p1_m1_reg = (plan_.head_dim == 256);
        acfg.enable_p1_reg4d  = (plan_.head_dim == 256);
        acfg.enable_prep = false;
        acfg.paged_kv = true;
        acfg.cache_tag = "blk_" + plan_.arch + "_attn";
        attn_exec_.init(ctx_.device(), acfg);
    }

    // 7. Allocate scratch arena & shared I/O buffers.
    {
        const size_t C  = static_cast<size_t>(chunk_size_);
        const size_t Ds = static_cast<size_t>(plan_.hidden_size);
        size_t max_I = static_cast<size_t>(std::max(1, plan_.intermediate_size));
        for (const auto& lp : plan_.layers) {
            if (lp.intermediate_size > 0) max_I = std::max(max_I, static_cast<size_t>(lp.intermediate_size));
            if (lp.moe_shared_intermediate_size > 0) {
                max_I = std::max(max_I, static_cast<size_t>(lp.moe_shared_intermediate_size));
            }
        }
        const size_t QNs  = static_cast<size_t>(QN);
        const size_t KVNs = static_cast<size_t>(KVN);
        const size_t Vs   = static_cast<size_t>(V);

        constexpr uint64_t PHASE_CONV = 1ull << 0;
        constexpr uint64_t PHASE_ATTN = 1ull << 1;
        constexpr uint64_t PHASE_GDN  = 1ull << 2;
        constexpr uint64_t PHASE_MLP  = 1ull << 3;
        constexpr uint64_t PHASE_HEAD = 1ull << 4;
        constexpr uint64_t PHASE_PERM = PHASE_CONV | PHASE_ATTN | PHASE_GDN | PHASE_MLP | PHASE_HEAD;

        const uint32_t h_hidden     = scratch_arena_.declare("hidden",     C * Ds * sizeof(float),    PHASE_PERM);
        const uint32_t h_normed     = scratch_arena_.declare("normed",     C * Ds * sizeof(uint16_t), PHASE_PERM);
        const uint32_t h_branch_out = scratch_arena_.declare("branch_out", C * Ds * sizeof(float),    PHASE_PERM);
        const uint32_t h_dummy      = scratch_arena_.declare("dummy",      256u,                      PHASE_PERM);

        uint32_t h_bcx = UINT32_MAX, h_conv_out = UINT32_MAX;
        if (num_conv_layers_ > 0) {
            h_bcx      = scratch_arena_.declare("bcx",      C * 3u * Ds * sizeof(float), PHASE_CONV);
            h_conv_out = scratch_arena_.declare("conv_out", C * Ds * sizeof(uint16_t),   PHASE_CONV);
        }

        uint32_t h_q = UINT32_MAX, h_q_gate_raw = UINT32_MAX, h_attn_gate = UINT32_MAX;
        uint32_t h_k = UINT32_MAX, h_v = UINT32_MAX, h_gate = UINT32_MAX;
        uint32_t h_attn_out = UINT32_MAX, h_split_o = UINT32_MAX, h_split_lse = UINT32_MAX;
        if (num_attn_layers_ > 0) {
            h_q         = scratch_arena_.declare("q_f32",     C * QNs * sizeof(float),    PHASE_ATTN);
            if (has_attn_output_gate_) {
                h_q_gate_raw = scratch_arena_.declare("q_gate_raw", C * 2u * QNs * sizeof(float), PHASE_ATTN);
                h_attn_gate  = scratch_arena_.declare("attn_gate",  C * QNs * sizeof(float),      PHASE_ATTN);
            }
            h_k         = scratch_arena_.declare("k_f32",     C * KVNs * sizeof(float),   PHASE_ATTN);
            h_v         = scratch_arena_.declare("v_f32",     C * KVNs * sizeof(float),   PHASE_ATTN);
            if (has_scalar_gate_) {
                h_gate = scratch_arena_.declare("gate_f32", C * static_cast<size_t>(plan_.num_heads) * sizeof(float), PHASE_ATTN);
            }
            h_attn_out  = scratch_arena_.declare("attn_out",  C * QNs * sizeof(uint16_t), PHASE_ATTN);
            h_split_o   = scratch_arena_.declare("split_o",   max_split_slots_ * static_cast<size_t>(plan_.head_dim) * sizeof(uint16_t), PHASE_ATTN);
            h_split_lse = scratch_arena_.declare("split_lse", max_split_slots_ * sizeof(float), PHASE_ATTN);
        }

        uint32_t h_gdn_qkv = UINT32_MAX, h_gdn_qkvc = UINT32_MAX, h_gdn_z = UINT32_MAX;
        uint32_t h_gdn_q = UINT32_MAX, h_gdn_k = UINT32_MAX, h_gdn_a = UINT32_MAX, h_gdn_b = UINT32_MAX;
        uint32_t h_gdn_g = UINT32_MAX, h_gdn_beta = UINT32_MAX, h_gdn_y = UINT32_MAX, h_gdn_out = UINT32_MAX;
        if (num_gdn_layers_ > 0) {
            const size_t gc = static_cast<size_t>(gdn_conv_dim_);
            const size_t gz = static_cast<size_t>(gdn_hv_) * static_cast<size_t>(gdn_dv_);
            const size_t gk = static_cast<size_t>(gdn_hk_) * static_cast<size_t>(gdn_dk_);
            const size_t gv = static_cast<size_t>(gdn_hv_);
            h_gdn_qkv  = scratch_arena_.declare("gdn_qkv",  C * gc * sizeof(float),    PHASE_GDN);
            h_gdn_qkvc = scratch_arena_.declare("gdn_qkvc", C * gc * sizeof(float),    PHASE_GDN);
            h_gdn_z    = scratch_arena_.declare("gdn_z",    C * gz * sizeof(float),    PHASE_GDN);
            h_gdn_q    = scratch_arena_.declare("gdn_q",    C * gk * sizeof(float),    PHASE_GDN);
            h_gdn_k    = scratch_arena_.declare("gdn_k",    C * gk * sizeof(float),    PHASE_GDN);
            h_gdn_a    = scratch_arena_.declare("gdn_a",    C * gv * sizeof(float),    PHASE_GDN);
            h_gdn_b    = scratch_arena_.declare("gdn_b",    C * gv * sizeof(float),    PHASE_GDN);
            h_gdn_g    = scratch_arena_.declare("gdn_g",    C * gv * sizeof(float),    PHASE_GDN);
            h_gdn_beta = scratch_arena_.declare("gdn_beta", C * gv * sizeof(float),    PHASE_GDN);
            h_gdn_y    = scratch_arena_.declare("gdn_y",    C * gz * sizeof(float),    PHASE_GDN);
            h_gdn_out  = scratch_arena_.declare("gdn_out",  C * gz * sizeof(uint16_t), PHASE_GDN);
        }

        const uint32_t h_mlp_mid = scratch_arena_.declare("mlp_mid", C * max_I * sizeof(uint16_t), PHASE_MLP);
        uint32_t h_mlp_gate = UINT32_MAX, h_mlp_up = UINT32_MAX, h_moe_sh_out = UINT32_MAX;
        if (has_geglu_ || has_hetero_swiglu_) {
            h_mlp_gate = scratch_arena_.declare("mlp_gate_f32", C * max_I * sizeof(float), PHASE_MLP);
            h_mlp_up   = scratch_arena_.declare("mlp_up_f32",   C * max_I * sizeof(float), PHASE_MLP);
        }
        if (has_moe_shared_gate_) {
            h_moe_sh_out = scratch_arena_.declare("moe_sh_out_f32", C * Ds * sizeof(float), PHASE_MLP);
        }
        const uint32_t h_sk_part = scratch_arena_.declare("sk_part", 8u * 16u * Ds * sizeof(float), PHASE_MLP | PHASE_GDN | PHASE_ATTN);
        const uint32_t h_sk_part_sq = scratch_arena_.declare(
            "sk_part_sq", 16u * static_cast<size_t>(ceil_div(D, 128u)) * sizeof(float), PHASE_MLP | PHASE_GDN | PHASE_ATTN);

        const size_t n_am_parts = std::max<size_t>(
            static_cast<size_t>(ceil_div(V, 8u)),
            static_cast<size_t>(std::max(kMaxBatchSeqs, kMaxSpecVerifyM)) * static_cast<size_t>(ceil_div(V, 32u)));
        const uint32_t h_am_parts = scratch_arena_.declare("am_parts", n_am_parts * sizeof(ArgmaxOut), PHASE_HEAD);

        scratch_arena_.finalize((id<MTLDevice>)ctx_.device(), /*untracked=*/false);

        buf_hidden_       = scratch_arena_.buffer(h_hidden);
        buf_normed_       = scratch_arena_.buffer(h_normed);
        buf_branch_out_   = scratch_arena_.buffer(h_branch_out);
        buf_dummy_        = scratch_arena_.buffer(h_dummy);
        if (h_bcx != UINT32_MAX)        buf_bcx_          = scratch_arena_.buffer(h_bcx);
        if (h_conv_out != UINT32_MAX)   buf_conv_out_f16_ = scratch_arena_.buffer(h_conv_out);
        if (h_q != UINT32_MAX)          buf_q_f32_        = scratch_arena_.buffer(h_q);
        if (h_q_gate_raw != UINT32_MAX) buf_q_gate_raw_   = scratch_arena_.buffer(h_q_gate_raw);
        if (h_attn_gate != UINT32_MAX)  buf_attn_gate_f32_= scratch_arena_.buffer(h_attn_gate);
        if (h_k != UINT32_MAX)          buf_k_f32_        = scratch_arena_.buffer(h_k);
        if (h_v != UINT32_MAX)          buf_v_f32_        = scratch_arena_.buffer(h_v);
        if (h_gate != UINT32_MAX)       buf_gate_f32_     = scratch_arena_.buffer(h_gate);
        if (h_attn_out != UINT32_MAX)   buf_attn_out_f16_ = scratch_arena_.buffer(h_attn_out);
        if (h_split_o != UINT32_MAX)    buf_split_o_      = scratch_arena_.buffer(h_split_o);
        if (h_split_lse != UINT32_MAX)  buf_split_lse_    = scratch_arena_.buffer(h_split_lse);
        if (h_gdn_qkv != UINT32_MAX)    buf_gdn_qkv_      = scratch_arena_.buffer(h_gdn_qkv);
        if (h_gdn_qkvc != UINT32_MAX)   buf_gdn_qkvc_     = scratch_arena_.buffer(h_gdn_qkvc);
        if (h_gdn_z != UINT32_MAX)      buf_gdn_z_        = scratch_arena_.buffer(h_gdn_z);
        if (h_gdn_q != UINT32_MAX)      buf_gdn_q_        = scratch_arena_.buffer(h_gdn_q);
        if (h_gdn_k != UINT32_MAX)      buf_gdn_k_        = scratch_arena_.buffer(h_gdn_k);
        if (h_gdn_a != UINT32_MAX)      buf_gdn_a_        = scratch_arena_.buffer(h_gdn_a);
        if (h_gdn_b != UINT32_MAX)      buf_gdn_b_        = scratch_arena_.buffer(h_gdn_b);
        if (h_gdn_g != UINT32_MAX)      buf_gdn_g_        = scratch_arena_.buffer(h_gdn_g);
        if (h_gdn_beta != UINT32_MAX)   buf_gdn_beta_     = scratch_arena_.buffer(h_gdn_beta);
        if (h_gdn_y != UINT32_MAX)      buf_gdn_y_        = scratch_arena_.buffer(h_gdn_y);
        if (h_gdn_out != UINT32_MAX)    buf_gdn_out_f16_  = scratch_arena_.buffer(h_gdn_out);
        buf_mlp_mid_f16_  = scratch_arena_.buffer(h_mlp_mid);
        if (h_mlp_gate != UINT32_MAX)   buf_mlp_gate_f32_ = scratch_arena_.buffer(h_mlp_gate);
        if (h_mlp_up != UINT32_MAX)     buf_mlp_up_f32_   = scratch_arena_.buffer(h_mlp_up);
        if (h_moe_sh_out != UINT32_MAX) buf_moe_sh_out_f32_ = scratch_arena_.buffer(h_moe_sh_out);
        buf_sk_part_      = scratch_arena_.buffer(h_sk_part);
        buf_sk_part_sq_   = scratch_arena_.buffer(h_sk_part_sq);
        buf_argmax_parts_ = scratch_arena_.buffer(h_am_parts);

        buf_embed_stage_ = ctx_.alloc_shared(C * Ds * sizeof(float));
        if (embed_mode_ == EmbedMode::GPU_MLX_Q4) {
            buf_token_ids_ = ctx_.alloc_shared(C * sizeof(uint32_t));
        }
        buf_logits_     = ctx_.alloc_shared(Vs * sizeof(float));
        buf_argmax_out_ = ctx_.alloc_shared(static_cast<size_t>(kMaxBatchSeqs) * sizeof(uint32_t));
        if (sparse_kv_budget_ > 0 && quest_score_stride_ > 0u && num_attn_layers_ > 0) {
            const uint32_t gqa = static_cast<uint32_t>(std::max(1, plan_.num_heads / std::max(1, plan_.num_kv_heads)));
            const size_t sc_bytes = static_cast<size_t>(plan_.num_kv_heads) *
                                    static_cast<size_t>(std::min(32u, gqa) + 1u) *
                                    static_cast<size_t>(quest_score_stride_) * sizeof(float);
            const size_t pg_bytes = static_cast<size_t>(plan_.num_kv_heads) *
                                    static_cast<size_t>(QUEST_MAX_ACTIVE_PAGES) * sizeof(uint32_t);
            const size_t ct_bytes = static_cast<size_t>(plan_.num_kv_heads) * sizeof(uint32_t);
            buf_quest_scores_ = ctx_.alloc_private(sc_bytes);
            buf_quest_pages_  = ctx_.alloc_private(pg_bytes);
            buf_quest_counts_ = ctx_.alloc_private(ct_bytes);
        }
    }

    // 8. Universal Multi-Quant FastLmHead (auto-enabled for V>=32768, D>=512 or explicit mode).
    init_fast_lmhead(model_path);

    // 9. Fill ModelInfo.
    info_.arch = plan_.arch;
    info_.model_dir = model_path;
    info_.vocab_size = plan_.vocab_size;
    info_.hidden_size = plan_.hidden_size;
    info_.num_layers = plan_.num_layers;
    info_.num_visits = plan_.num_layers;
    info_.max_seq_len = max_seq_len_;
    info_.eos_token_ids = plan_.eos_token_ids;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + gguf_store_.total_mapped_bytes() + tile_cache_.mapped_bytes();
    info_.kv_cache_bytes += state_bytes;
    {
        std::string qstr;
        if (active_quants.size() == 1u && active_quants[0] == QuantKind::Q4_G64_MLX) {
            qstr = is_gguf ? "GGUF(lossy-Q4_g64)" : "MLX-Q4_g64";
        } else {
            qstr = is_gguf ? "GGUF(" : "Native(";
            for (size_t qi = 0; qi < active_quants.size(); ++qi) {
                if (qi > 0u) qstr += "+";
                qstr += quant_kind_name(active_quants[qi]);
            }
            qstr += ")";
        }
        info_.quant_desc = qstr
                         + (tile_cache_.ready() ? " + TileQ4" : "")
                         + (lin_exec_.metal4_nax_active() ? " (Metal4-NAX)" : "")
                         + " + KV" + std::to_string(kv_bits_);
        if (has_fast_lmhead()) {
            info_.quant_desc += std::string(" + FastLmHead(") + fast_lmhead_mode_name(fast_lmhead_mode_) + ")";
        }

        // 8b. Move 1 Universal Zero-Wire Dynamic-INT8 FWHT ANE-Split + <0.5s Hardware-Agnostic Auto-Calibration.
        init_ane_split(qstr + (tile_cache_.ready() ? "+TileQ4" : ""));
        if (has_ane()) {
            info_.quant_desc += std::string(" + ANE-Split(") + ane_split_->format_name() + ", " +
                                std::to_string(ane_split_->ane_inter()) + "/" +
                                std::to_string(ane_split_->intermediate_size()) +
                                (ane_is_moe_shared_ ? " shared)" : ")");
        }

        // 8c. Universal Model-Agnostic DFlash 2 Block-Diffusion Speculative Drafter (Gate 4).
        init_dflash(model_path);
        if (dflash_loaded_ && dflash_) {
            const DFlashConfig& dcfg = dflash_->config();
            info_.quant_desc += " + DFlash2(b" + std::to_string(dcfg.block_size) + ", " +
                                std::to_string(dcfg.num_layers) + "L)";
        }
    }

    mem_shedder_id_ = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
        const uint8_t v = (lvl >= MemoryPressureLevel::CRITICAL) ? 2u : 1u;
        uint8_t prev = pending_pressure_shed_.load(std::memory_order_relaxed);
        while (v > prev && !pending_pressure_shed_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
        return 0;
    });

    reset();
    collect_keep_warm_buffers();
    ctx_.flush_pso_cache();

    const auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ctor_res_guard.committed = true;
}

void BlockGraphModel::cleanup_residency_allocations() noexcept {
    if (!ctx_.supports_residency_set()) return;
    std::vector<id> dead = resident_slab_bufs_;
    dead.insert(dead.end(), keep_warm_bufs_.begin(), keep_warm_bufs_.end());
    if (scratch_arena_.heap() != nil) dead.push_back(scratch_arena_.heap());
    for (const auto& st : states_) {
        if (st.buf_slab_table != nil)      dead.push_back(st.buf_slab_table);
        if (st.k_bounds != nil)            dead.push_back(st.k_bounds);
        if (st.conv_spec_saved != nil)     dead.push_back(st.conv_spec_saved);
        if (st.conv_spec_uv_tape != nil)   dead.push_back(st.conv_spec_uv_tape);
        if (st.gdn_spec_conv_saved != nil) dead.push_back(st.gdn_spec_conv_saved);
        if (st.gdn_spec_ssm_saved != nil)  dead.push_back(st.gdn_spec_ssm_saved);
        if (st.gdn_spec_qkv_tape != nil)   dead.push_back(st.gdn_spec_qkv_tape);
        if (st.gdn_spec_a_tape != nil)     dead.push_back(st.gdn_spec_a_tape);
        if (st.gdn_spec_b_tape != nil)     dead.push_back(st.gdn_spec_b_tape);
    }
    if (buf_gdn_wy_scratch_ != nil) dead.push_back(buf_gdn_wy_scratch_);
    if (buf_hidden_alt_ != nil)     dead.push_back(buf_hidden_alt_);
    if (buf_ane_br_[0] != nil)      dead.push_back(buf_ane_br_[0]);
    if (buf_ane_br_[1] != nil)      dead.push_back(buf_ane_br_[1]);
    if (buf_mrope_pos_ != nil)      dead.push_back(buf_mrope_pos_);
    if (buf_vis_embeds_ != nil)     dead.push_back(buf_vis_embeds_);
    if (buf_vis_rows_ != nil)       dead.push_back(buf_vis_rows_);
    if (buf_seq_page_tables_ != nil)  dead.push_back(buf_seq_page_tables_);
    if (buf_batch_page_table_ != nil) dead.push_back(buf_batch_page_table_);
    if (buf_batch_pos_ != nil)        dead.push_back(buf_batch_pos_);
    if (buf_batch_kv_len_ != nil)     dead.push_back(buf_batch_kv_len_);
    if (buf_batch_slots_ != nil)      dead.push_back(buf_batch_slots_);
    if (buf_batch_logits_ != nil)     dead.push_back(buf_batch_logits_);
    if (buf_spec_logits_ != nil)      dead.push_back(buf_spec_logits_);
    if (buf_spec_argmax_out_ != nil)  dead.push_back(buf_spec_argmax_out_);
    if (buf_spec_tree_pos_ != nil)    dead.push_back(buf_spec_tree_pos_);
    if (buf_spec_dag_masks_ != nil)   dead.push_back(buf_spec_dag_masks_);
    if (buf_gdn_tree_params_ != nil)    dead.push_back(buf_gdn_tree_params_);
    if (buf_gdn_tree_wy_params_ != nil) dead.push_back(buf_gdn_tree_wy_params_);
    for (int s = 0; s < 2; ++s) {
        if (buf_gdn_wy_qkv_[s] != nil)   dead.push_back(buf_gdn_wy_qkv_[s]);
        if (buf_gdn_wy_k_[s] != nil)     dead.push_back(buf_gdn_wy_k_[s]);
        if (buf_gdn_wy_u_[s] != nil)     dead.push_back(buf_gdn_wy_u_[s]);
        if (buf_gdn_wy_gamma_[s] != nil) dead.push_back(buf_gdn_wy_gamma_[s]);
    }
    if (buf_quest_scores_ != nil)     dead.push_back(buf_quest_scores_);
    if (buf_quest_pages_ != nil)      dead.push_back(buf_quest_pages_);
    if (buf_quest_counts_ != nil)     dead.push_back(buf_quest_counts_);
    for (id b : df_k_cache_)          if (b != nil) dead.push_back(b);
    for (id b : df_v_cache_)          if (b != nil) dead.push_back(b);
    for (id b : {buf_df_capture_, buf_df_ctx_fc_h_, buf_df_ctx_fc_x_, buf_df_ctx_k_, buf_df_ctx_v_,
                 buf_df_ids_, buf_df_h_, buf_df_x_, buf_df_x2_, buf_df_dyn_,
                 buf_df_q_, buf_df_k_, buf_df_v_, buf_df_q_h_, buf_df_kn_, buf_df_vn_,
                 buf_df_attn_out_, buf_df_split_o_, buf_df_split_lse_, buf_df_o_,
                 buf_df_mlp_gate_, buf_df_sk_part_, buf_df_topk_part_, buf_df_topk_out_,
                 buf_df_sel_h_, buf_df_draft_dists_, buf_df_logits_}) {
        if (b != nil) dead.push_back(b);
    }
    for (id b : fast_lmhead_cache_.mtl_buffers()) dead.push_back(b);
    for (id b : fast_lmhead_enc_.scratch_buffers()) dead.push_back(b);
    if (!dead.empty()) {
        ctx_.remove_resident_allocations(dead, /*commit_now=*/true);
    }
    resident_slab_bufs_.clear();
    keep_warm_bufs_.clear();
}

BlockGraphModel::~BlockGraphModel() {
    ane_split_.reset();
    if (mem_shedder_id_ != 0) {
        MemoryGovernor::instance().unregister_shedder(mem_shedder_id_);
        mem_shedder_id_ = 0;
    }
    clear_ram_snapshots();
    cleanup_residency_allocations();
    df_k_cache_.clear();
    df_v_cache_.clear();
    dflash_.reset();
}

TensorView BlockGraphModel::load_bf16_1d(const std::string& name) {
    if (gguf_.valid()) {
        const GgufTensorInfo& ti = gguf_.get_tensor(name);
        const std::vector<uint16_t> bf16 = gguf_.read_tensor_bf16(name);
        std::vector<int64_t> sh;
        sh.reserve(ti.ne.size());
        for (auto it = ti.ne.rbegin(); it != ti.ne.rend(); ++it) sh.push_back(static_cast<int64_t>(*it));
        return store_.add_owned_tensor(ctx_.device(), name, DType::BF16, sh,
                                       bf16.data(), bf16.size() * sizeof(uint16_t));
    }
    TensorView tv = store_.get(name);
    if (tv.dtype == DType::BF16) return tv;
    if (tv.dtype == DType::F32 || tv.dtype == DType::F16) {
        const size_t n = static_cast<size_t>(tv.numel());
        std::vector<uint16_t> bf16(n);
        if (tv.dtype == DType::F32) {
            const float* fp = reinterpret_cast<const float*>(tv.host_ptr);
            for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16_bits(fp[i]);
        } else {
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(tv.host_ptr);
            for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16_bits(fp16_bits_to_f32(hp[i]));
        }
        return store_.add_owned_tensor(ctx_.device(), name + ".__bf16", DType::BF16, tv.shape,
                                       bf16.data(), bf16.size() * sizeof(uint16_t));
    }
    throw std::runtime_error(plan_.arch + ": unsupported 1D weight dtype for '" + name + "'");
}

MatRef BlockGraphModel::load_q4_raw_from_store(const std::string& prefix, int expect_out, int expect_in) {
    if (store_.has(prefix + ".scales") && store_.has(prefix + ".biases")) {
        auto ensure_bf16_sb = [&](const TensorView& tv, const std::string& tname) -> TensorView {
            if (tv.dtype == DType::BF16) return tv;
            if (tv.dtype == DType::F16 || tv.dtype == DType::F32) {
                const size_t n = tv.numel();
                std::vector<uint16_t> bf16(n);
                if (tv.dtype == DType::F32) {
                    const float* fp = reinterpret_cast<const float*>(tv.host_ptr);
                    for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16_bits(fp[i]);
                } else {
                    const uint16_t* hp = reinterpret_cast<const uint16_t*>(tv.host_ptr);
                    for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16_bits(fp16_bits_to_f32(hp[i]));
                }
                return store_.add_owned_tensor(ctx_.device(), tname + ".__bf16", DType::BF16, tv.shape,
                                               bf16.data(), bf16.size() * sizeof(uint16_t));
            }
            throw std::runtime_error(plan_.arch + ": unsupported scale/bias dtype for '" + tname + "'");
        };
        const TensorView w = store_.get(prefix + ".weight");
        const TensorView s = store_.get(prefix + ".scales");
        const TensorView b = store_.get(prefix + ".biases");
        if (w.shape.size() != 2 || w.dtype != DType::U32 ||
            s.shape.size() != 2 || b.shape.size() != 2 ||
            s.shape[0] != w.shape[0] || b.shape[0] != w.shape[0] || b.shape[1] != s.shape[1]) {
            throw std::runtime_error(plan_.arch + ": " + prefix + " invalid MLX quantized weight/scales/biases layout");
        }
        const uint32_t N = static_cast<uint32_t>(w.shape[0]);
        const uint64_t W1 = static_cast<uint64_t>(w.shape[1]);
        const uint64_t G  = static_cast<uint64_t>(s.shape[1]);
        if (expect_out > 0 && N != static_cast<uint32_t>(expect_out)) {
            throw std::runtime_error(plan_.arch + ": " + prefix + " out_dim mismatch");
        }
        const uint32_t K = (expect_in > 0) ? static_cast<uint32_t>(expect_in)
                                           : static_cast<uint32_t>(W1 * 8u);
        if (G == 0u || (K % G) != 0u) {
            throw std::runtime_error(plan_.arch + ": " + prefix + " scales group count mismatch");
        }
        const uint32_t gs = static_cast<uint32_t>(K / G);
        if (W1 * 8u == K) {
            if (gs != 64u) {
                throw std::runtime_error(plan_.arch + ": " + prefix + " scales/biases shape mismatch (expected group size 64)");
            }
            MatRef q;
            q.w = w;
            q.s = ensure_bf16_sb(s, prefix + ".scales");
            q.b = ensure_bf16_sb(b, prefix + ".biases");
            q.out_dim = N;
            q.in_dim  = K;
            q.quant   = QuantKind::Q4_G64_MLX;
            q.group_size = 64u;
            q.scale_dtype = 0u;
            return q;
        }
        if (W1 * 4u == K || W1 * 32u == static_cast<uint64_t>(K) * 6u) {
            if (gs < 8u || (gs & 7u) != 0u) {
                throw std::runtime_error(plan_.arch + ": " + prefix + " unsupported MLX group_size=" + std::to_string(gs));
            }
            MatRef m;
            m.w = w;
            if (s.dtype == b.dtype && (s.dtype == DType::BF16 || s.dtype == DType::F16 || s.dtype == DType::F32)) {
                m.s = s;
                m.b = b;
                m.scale_dtype = MatRef::scale_dtype_from(s.dtype);
            } else {
                m.s = ensure_bf16_sb(s, prefix + ".scales");
                m.b = ensure_bf16_sb(b, prefix + ".biases");
                m.scale_dtype = 0u;
            }
            m.out_dim = N;
            m.in_dim  = K;
            m.quant   = (W1 * 4u == K) ? QuantKind::MLX_Q8_G64 : QuantKind::MLX_Q6_G64;
            m.group_size = gs;
            m.row_bytes  = quant_kind_row_bytes(m.quant, K);
            return m;
        }
        throw std::runtime_error(plan_.arch + ": " + prefix + " unsupported MLX quantized bit-width (W1=" +
                                 std::to_string(W1) + ", K=" + std::to_string(K) + ")");
    }

    const TensorView dense = store_.get(prefix + ".weight");
    if (dense.shape.size() != 2) {
        throw std::runtime_error(plan_.arch + ": expected 2D weight tensor for '" + prefix + ".weight'");
    }
    const uint32_t N = static_cast<uint32_t>(dense.shape[0]);
    const uint32_t K = static_cast<uint32_t>(dense.shape[1]);
    if ((expect_out > 0 && N != static_cast<uint32_t>(expect_out)) ||
        (expect_in > 0 && K != static_cast<uint32_t>(expect_in))) {
        throw std::runtime_error(plan_.arch + ": " + prefix + " shape mismatch");
    }

    // Native FP8 E4M3 (unit, scalar, per-row, or 2D block scale).
    if (dense.dtype == DType::F8_E4M3) {
        MatRef m;
        m.w = dense;
        m.out_dim = N;
        m.in_dim  = K;
        m.quant   = QuantKind::FP8_E4M3;
        m.row_bytes = K;
        m.scale_dtype = 3u;
        m.group_size = 0u;
        m.scale_block_n = 0u;
        std::string scale_key;
        for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale"}) {
            if (store_.has(prefix + suf)) {
                scale_key = prefix + suf;
                break;
            }
        }
        if (!scale_key.empty()) {
            const TensorView sc = store_.get(scale_key);
            if (sc.dtype != DType::BF16 && sc.dtype != DType::F16 && sc.dtype != DType::F32) {
                throw std::runtime_error(plan_.arch + ": unsupported FP8 scale dtype for '" + scale_key + "'");
            }
            m.s = sc;
            m.scale_dtype = MatRef::scale_dtype_from(sc.dtype);
            if (sc.numel() == 1) {
                m.scale_block_n = 0u;
                m.group_size    = 0u;
            } else if ((sc.shape.size() == 1 && static_cast<uint32_t>(sc.shape[0]) == N) ||
                       (sc.shape.size() == 2 && static_cast<uint32_t>(sc.shape[0]) == N && sc.shape[1] == 1)) {
                m.scale_block_n = 0u;
                m.group_size    = 1u;
            } else if (sc.shape.size() == 2 && sc.shape[0] > 0 && sc.shape[1] > 0) {
                m.scale_block_n = infer_fp8_block_dim(N, static_cast<uint32_t>(sc.shape[0]));
                m.group_size    = infer_fp8_block_dim(K, static_cast<uint32_t>(sc.shape[1]));
            } else {
                throw std::runtime_error(plan_.arch + ": unsupported FP8 scale shape for '" + scale_key + "'");
            }
        }
        return m;
    }

    if (dense.dtype != DType::BF16 && dense.dtype != DType::F16 && dense.dtype != DType::F32) {
        throw std::runtime_error(plan_.arch + ": unsupported weight format for '" + prefix + "'");
    }

    // Native dense BF16/F16/F32 execution at full on-disk precision (zero lossy requantization).
    if (!allow_lossy_q4_) {
        MatRef m;
        m.w = dense;
        m.out_dim = N;
        m.in_dim  = K;
        m.quant   = (dense.dtype == DType::F32) ? QuantKind::F32
                  : ((dense.dtype == DType::F16) ? QuantKind::F16 : QuantKind::BF16);
        m.row_bytes = quant_kind_row_bytes(m.quant, K);
        m.group_size = 1u;
        m.scale_dtype = 3u;
        return m;
    }

    // Opt-in lossy Q4 quantization fallback when allow_lossy_q4_ == true and tile cache is disabled.
    if ((K & 63u) != 0u) {
        throw std::runtime_error(plan_.arch + ": K must be a multiple of 64 for '" + prefix + "'");
    }
    const GgmlType gtype = (dense.dtype == DType::F32) ? GgmlType::F32
                         : ((dense.dtype == DType::F16) ? GgmlType::F16 : GgmlType::BF16);
    const size_t row_bytes = static_cast<size_t>(K) * ((dense.dtype == DType::F32) ? 4u : 2u);
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    std::vector<uint32_t> qw(static_cast<size_t>(N) * KW);
    std::vector<uint16_t> qs(static_cast<size_t>(N) * G);
    std::vector<uint16_t> qb(static_cast<size_t>(N) * G);
    std::vector<float> row_f32(K);
    for (uint32_t r = 0; r < N; ++r) {
        (void)ggml_dequantize_row(gtype, dense.host_ptr + static_cast<size_t>(r) * row_bytes, K, row_f32.data());
        quantize_row_f32_to_q4_g64(row_f32.data(), K,
                                   qw.data() + static_cast<size_t>(r) * KW,
                                   qs.data() + static_cast<size_t>(r) * G,
                                   qb.data() + static_cast<size_t>(r) * G);
    }
    MatRef q;
    q.w = store_.add_owned_tensor(ctx_.device(), prefix + ".__q4w", DType::U32, {N, KW}, qw.data(), qw.size() * 4u);
    q.s = store_.add_owned_tensor(ctx_.device(), prefix + ".__q4s", DType::BF16, {N, G}, qs.data(), qs.size() * 2u);
    q.b = store_.add_owned_tensor(ctx_.device(), prefix + ".__q4b", DType::BF16, {N, G}, qb.data(), qb.size() * 2u);
    q.out_dim = N;
    q.in_dim  = K;
    q.quant   = QuantKind::Q4_G64_MLX;
    return q;
}

MatRef BlockGraphModel::load_q4_quantized_from_gguf(const std::string& tensor_name, int expect_out, int expect_in) {
    if (!allow_lossy_q4_) {
        const GgufTensorMetalView& mv = gguf_store_.get(tensor_name);
        if ((expect_out > 0 && mv.out_dim != static_cast<uint32_t>(expect_out)) ||
            (expect_in > 0 && mv.in_dim != static_cast<uint32_t>(expect_in))) {
            throw std::runtime_error(plan_.arch + ": GGUF tensor '" + tensor_name + "' shape mismatch");
        }
        const auto qk = quant_kind_from_ggml(mv.ggml_type);
        if (!qk.has_value()) {
            throw std::runtime_error(
                plan_.arch + ": GGUF tensor '" + tensor_name + "' uses GGML type #" +
                std::to_string(static_cast<uint32_t>(mv.ggml_type)) + " which has no native GPU kernel yet" +
                (ggml_type_supported_dequant(mv.ggml_type)
                    ? "; pass --allow-lossy-q4 to opt in to 4-bit re-quantization"
                    : ""));
        }
        MatRef m;
        m.w = mv.view;
        m.out_dim = mv.out_dim;
        m.in_dim  = mv.in_dim;
        m.quant   = *qk;
        m.row_bytes = mv.row_bytes;
        m.group_size = quant_kind_block_elems(*qk);
        m.scale_dtype = 3u;
        return m;
    }
    const GgufTensorInfo& ti = gguf_.get_tensor(tensor_name);
    const uint32_t N = ti.out_dim();
    const uint32_t K = ti.in_dim();
    if ((expect_out > 0 && N != static_cast<uint32_t>(expect_out)) ||
        (expect_in > 0 && K != static_cast<uint32_t>(expect_in)) ||
        (K & 63u) != 0u) {
        throw std::runtime_error(plan_.arch + ": GGUF tensor '" + tensor_name + "' shape mismatch");
    }
    const std::vector<float> f32 = gguf_.read_tensor_f32(tensor_name);
    const uint32_t KW = K >> 3u;
    const uint32_t G  = K >> 6u;
    std::vector<uint32_t> qw(static_cast<size_t>(N) * KW);
    std::vector<uint16_t> qs(static_cast<size_t>(N) * G);
    std::vector<uint16_t> qb(static_cast<size_t>(N) * G);
    for (uint32_t r = 0; r < N; ++r) {
        quantize_row_f32_to_q4_g64(f32.data() + static_cast<size_t>(r) * K, K,
                                   qw.data() + static_cast<size_t>(r) * KW,
                                   qs.data() + static_cast<size_t>(r) * G,
                                   qb.data() + static_cast<size_t>(r) * G);
    }
    MatRef q;
    q.w = store_.add_owned_tensor(ctx_.device(), tensor_name + ".__q4w", DType::U32, {N, KW}, qw.data(), qw.size() * 4u);
    q.s = store_.add_owned_tensor(ctx_.device(), tensor_name + ".__q4s", DType::BF16, {N, G}, qs.data(), qs.size() * 2u);
    q.b = store_.add_owned_tensor(ctx_.device(), tensor_name + ".__q4b", DType::BF16, {N, G}, qb.data(), qb.size() * 2u);
    q.out_dim = N;
    q.in_dim  = K;
    q.quant   = QuantKind::Q4_G64_MLX;
    return q;
}

MatRef BlockGraphModel::load_q4_or_tile(const std::string& tkey, const std::string& src_name,
                                        int expect_out, int expect_in) {
    if (tile_cache_.ready() && tile_cache_.has(tkey)) {
        MatRef q;
        q.tile    = tile_cache_.get(tkey);
        q.out_dim = static_cast<uint32_t>(expect_out);
        q.in_dim  = static_cast<uint32_t>(expect_in);
        q.quant   = QuantKind::Q4_G64_MLX;
        TileMeta tm{};
        if (TileQ4Cache::lookup_view_meta(q.tile, tm)) {
            q.tile_kind      = tm.kind;
            q.tile_exp_base0 = tm.exp_base0;
            q.tile_exp_base1 = tm.exp_base1;
        } else if (q.tile.nbytes == tile_kind_nbytes(q.out_dim, q.in_dim, TileKind::TILE576)) {
            q.tile_kind = TileKind::TILE576;
        } else if (q.tile.nbytes == tile_kind_nbytes(q.out_dim, q.in_dim, TileKind::TILE544)) {
            q.tile_kind = TileKind::TILE544;
        } else if (q.tile.nbytes == tile_kind_nbytes(q.out_dim, q.in_dim, TileKind::TILE272)) {
            q.tile_kind = TileKind::TILE272;
        } else {
            q.tile_kind = TileKind::TILE288;
        }
        return q;
    }
    if (gguf_.valid()) {
        return load_q4_quantized_from_gguf(src_name, expect_out, expect_in);
    }
    return load_q4_raw_from_store(src_name, expect_out, expect_in);
}

void BlockGraphModel::ensure_gdn_wy_scratch(uint32_t num_chunks) const {
    if (num_chunks == 0u || (buf_gdn_wy_scratch_ != nil && gdn_wy_cap_chunks_ >= num_chunks)) return;
    const uint32_t cap = std::max<uint32_t>(num_chunks, ceil_div(static_cast<uint32_t>(chunk_size_), 64u));
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t Hv = static_cast<size_t>(gdn_hv_);
    const size_t Dk = static_cast<size_t>(gdn_dk_);
    const size_t Dv = static_cast<size_t>(gdn_dv_);
    const size_t sz_W      = align256(static_cast<size_t>(cap) * Hv * 64ull * Dk * sizeof(float));
    const size_t sz_Utilde = align256(static_cast<size_t>(cap) * Hv * 64ull * Dv * sizeof(float));
    const size_t sz_M      = align256(static_cast<size_t>(cap) * Hv * 64ull * 64ull * sizeof(float));
    const size_t sz_decay  = align256(static_cast<size_t>(cap) * Hv * 132ull * sizeof(float));
    gdn_wy_off_W_      = 0u;
    gdn_wy_off_Utilde_ = gdn_wy_off_W_ + sz_W;
    gdn_wy_off_M_      = gdn_wy_off_Utilde_ + sz_Utilde;
    gdn_wy_off_decay_  = gdn_wy_off_M_ + sz_M;
    if (buf_gdn_wy_scratch_ != nil && ctx_.supports_residency_set()) {
        ctx_.remove_resident_allocations({buf_gdn_wy_scratch_}, /*commit_now=*/true);
    }
    buf_gdn_wy_scratch_ = ctx_.alloc_private(gdn_wy_off_decay_ + sz_decay);
    gdn_wy_cap_chunks_  = cap;
    if (ctx_.supports_residency_set()) {
        ctx_.add_resident_allocations({buf_gdn_wy_scratch_}, /*commit_now=*/true, /*required=*/false);
    }
}

void BlockGraphModel::load_moe_layer_weights(int layer_idx, const LayerPlan& lp, LayerWeights& lw,
                                             bool is_gguf) {
    const uint32_t E = static_cast<uint32_t>(lp.moe_num_experts);
    const uint32_t K = static_cast<uint32_t>(lp.moe_top_k);
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t I = static_cast<uint32_t>(lp.moe_intermediate_size);

    MoeLayerWeights& mw = lw.moe;
    mw.num_experts    = E;
    mw.top_k          = K;
    mw.hidden_size    = D;
    mw.moe_inter_size = I;
    mw.router_kind    = lp.moe_router_kind;
    mw.norm_topk_prob = lp.moe_norm_topk_prob;
    mw.router         = load_q4_or_tile("", lp.weights.moe_router, static_cast<int>(E), static_cast<int>(D));

    if (is_gguf) {
        auto load_gguf_3d = [&](const std::string& name, uint32_t expect_n, uint32_t expect_k,
                                QuantKind& out_qk, uint32_t& out_rb) -> id {
            const GgufTensorMetalView& mv = gguf_store_.get(name);
            if (mv.num_experts != E || mv.out_dim != expect_n || mv.in_dim != expect_k) {
                throw std::runtime_error(plan_.arch + ": GGUF MoE tensor '" + name + "' shape mismatch");
            }
            const auto qk = quant_kind_from_ggml(mv.ggml_type);
            if (!qk.has_value()) {
                throw std::runtime_error(plan_.arch + ": GGUF MoE tensor '" + name + "' uses unsupported GGML type");
            }
            out_qk = *qk;
            out_rb = mv.row_bytes;
            return moe_exec_.build_addr_table_stacked(
                mv.view, mv.expert_stride_bytes, {}, 0u, {}, 0u, E, mw.backing_bufs);
        };
        QuantKind g_qk{}, u_qk{}, d_qk{};
        uint32_t g_rb = 0u, u_rb = 0u, d_rb = 0u;
        mw.buf_gate_addrs = load_gguf_3d(lp.weights.moe_expert_gate, I, D, g_qk, g_rb);
        mw.buf_up_addrs   = load_gguf_3d(lp.weights.moe_expert_up,   I, D, u_qk, u_rb);
        mw.buf_down_addrs = load_gguf_3d(lp.weights.moe_expert_down, D, I, d_qk, d_rb);
        if (g_qk != u_qk || g_rb != u_rb) {
            throw std::runtime_error(plan_.arch + ": GGUF MoE gate/up quant mismatch at layer " + std::to_string(layer_idx));
        }
        mw.gu_quant = g_qk;   mw.gu_row_bytes = g_rb;   mw.gu_group_size = 1u; mw.gu_scale_dtype = 3u;
        mw.down_quant = d_qk; mw.dn_row_bytes = d_rb;   mw.dn_group_size = 1u; mw.dn_scale_dtype = 3u;
    } else {
        auto replace_sub = [](const std::string& s, const std::string& from, const std::string& to) -> std::string {
            const size_t pos = s.find(from);
            if (pos == std::string::npos) return s;
            std::string out = s;
            out.replace(pos, from.size(), to);
            return out;
        };
        std::string st3d_gate = lp.weights.moe_expert_gate;
        std::string st3d_up   = lp.weights.moe_expert_up;
        std::string st3d_down = lp.weights.moe_expert_down;
        if (!lp.moe_stacked_experts && st3d_gate.find(".experts.{e}.") != std::string::npos) {
            st3d_gate = replace_sub(st3d_gate, ".experts.{e}.", ".switch_mlp.");
            st3d_up   = replace_sub(st3d_up,   ".experts.{e}.", ".switch_mlp.");
            st3d_down = replace_sub(st3d_down, ".experts.{e}.", ".switch_mlp.");
        }
        const bool use_st_3d = lp.moe_stacked_experts ||
                               (st3d_gate.find("{e}") == std::string::npos && store_.has(st3d_gate + ".weight"));

        if (use_st_3d) {
            auto load_st_3d = [&](const std::string& pfx, uint32_t expect_n, uint32_t expect_k,
                                  QuantKind& out_qk, uint32_t& out_rb, uint32_t& out_gs,
                                  uint32_t& out_sbn, uint8_t& out_sdt) -> id {
                const TensorView w = store_.get(pfx + ".weight");
                if (w.shape.size() != 3 || static_cast<uint32_t>(w.shape[0]) != E ||
                    static_cast<uint32_t>(w.shape[1]) != expect_n) {
                    throw std::runtime_error(plan_.arch + ": switch_mlp 3D weight shape mismatch for '" + pfx + "'");
                }
                if (store_.has(pfx + ".scales") && store_.has(pfx + ".biases")) {
                    const TensorView s = store_.get(pfx + ".scales");
                    const TensorView b = store_.get(pfx + ".biases");
                    if (w.dtype != DType::U32 || s.shape.size() != 3 || b.shape.size() != 3 ||
                        s.shape[0] != w.shape[0] || s.shape[1] != w.shape[1] ||
                        b.shape[0] != s.shape[0] || b.shape[1] != s.shape[1] || b.shape[2] != s.shape[2]) {
                        throw std::runtime_error(plan_.arch + ": invalid MLX 3D switch_mlp scales/biases for '" + pfx + "'");
                    }
                    if (s.dtype != b.dtype ||
                        (s.dtype != DType::BF16 && s.dtype != DType::F16 && s.dtype != DType::F32)) {
                        throw std::runtime_error(
                            plan_.arch + ": unsupported or mismatched MLX 3D switch_mlp scales/biases dtype for '" + pfx + "'");
                    }
                    const uint64_t W2 = static_cast<uint64_t>(w.shape[2]);
                    const uint64_t G  = static_cast<uint64_t>(s.shape[2]);
                    if (G == 0u || (expect_k % G) != 0u) {
                        throw std::runtime_error(plan_.arch + ": invalid MLX 3D group count for '" + pfx + "'");
                    }
                    const uint32_t gs = static_cast<uint32_t>(expect_k / G);
                    if (W2 * 8u == expect_k && gs == 64u) {
                        out_qk = QuantKind::Q4_G64_MLX;
                    } else if (W2 * 4u == expect_k) {
                        if (gs < 8u || (gs & 7u) != 0u) {
                            throw std::runtime_error(plan_.arch + ": unsupported MLX 3D Q8 group_size=" + std::to_string(gs) +
                                                     " for '" + pfx + "'");
                        }
                        out_qk = QuantKind::MLX_Q8_G64;
                    } else if (W2 * 32u == static_cast<uint64_t>(expect_k) * 6u) {
                        if (gs < 8u || (gs & 7u) != 0u) {
                            throw std::runtime_error(plan_.arch + ": unsupported MLX 3D Q6 group_size=" + std::to_string(gs) +
                                                     " for '" + pfx + "'");
                        }
                        out_qk = QuantKind::MLX_Q6_G64;
                    } else {
                        throw std::runtime_error(plan_.arch + ": unsupported MLX 3D bit-width for '" + pfx + "'");
                    }
                    out_rb  = quant_kind_row_bytes(out_qk, expect_k);
                    out_gs  = gs;
                    out_sbn = 0u;
                    out_sdt = MatRef::scale_dtype_from(s.dtype);
                    const size_t sb_elem = (s.dtype == DType::F32) ? 4u : 2u;
                    const size_t w_str   = static_cast<size_t>(expect_n) * out_rb;
                    const size_t s_str   = static_cast<size_t>(expect_n) * static_cast<size_t>(G) * sb_elem;
                    return moe_exec_.build_addr_table_stacked(w, w_str, s, s_str, b, s_str, E, mw.backing_bufs);
                }
                if (static_cast<uint32_t>(w.shape[2]) != expect_k) {
                    throw std::runtime_error(plan_.arch + ": 3D switch_mlp K mismatch for '" + pfx + "'");
                }
                if (w.dtype == DType::BF16)         out_qk = QuantKind::BF16;
                else if (w.dtype == DType::F16)     out_qk = QuantKind::F16;
                else if (w.dtype == DType::F32)     out_qk = QuantKind::F32;
                else if (w.dtype == DType::F8_E4M3) out_qk = QuantKind::FP8_E4M3;
                else throw std::runtime_error(plan_.arch + ": unsupported 3D switch_mlp dtype for '" + pfx + "'");
                out_rb = quant_kind_row_bytes(out_qk, expect_k);
                out_gs = 1u; out_sbn = 0u; out_sdt = 3u;
                const size_t w_str = static_cast<size_t>(expect_n) * out_rb;

                if (w.dtype == DType::F8_E4M3) {
                    out_gs = 0u;
                    std::string scale_key;
                    for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale"}) {
                        if (store_.has(pfx + suf)) {
                            scale_key = pfx + suf;
                            break;
                        }
                    }
                    if (!scale_key.empty()) {
                        const TensorView sc = store_.get(scale_key);
                        if (sc.dtype != DType::BF16 && sc.dtype != DType::F16 && sc.dtype != DType::F32) {
                            throw std::runtime_error(plan_.arch + ": unsupported 3D FP8 scale dtype for '" + scale_key + "'");
                        }
                        const size_t sb_elem = (sc.dtype == DType::F32) ? 4u : 2u;
                        out_sdt = MatRef::scale_dtype_from(sc.dtype);
                        size_t s_str = 0u;
                        if ((sc.shape.size() == 1 && static_cast<uint32_t>(sc.shape[0]) == E) ||
                            (sc.shape.size() == 2 && static_cast<uint32_t>(sc.shape[0]) == E && sc.shape[1] == 1) ||
                            (sc.shape.size() == 3 && static_cast<uint32_t>(sc.shape[0]) == E && sc.shape[1] == 1 && sc.shape[2] == 1)) {
                            out_sbn = 0u;
                            out_gs  = 0u;
                            s_str   = sb_elem;
                        } else if ((sc.shape.size() == 2 && static_cast<uint32_t>(sc.shape[0]) == E &&
                                    static_cast<uint32_t>(sc.shape[1]) == expect_n) ||
                                   (sc.shape.size() == 3 && static_cast<uint32_t>(sc.shape[0]) == E &&
                                    static_cast<uint32_t>(sc.shape[1]) == expect_n && sc.shape[2] == 1)) {
                            out_sbn = 0u;
                            out_gs  = 1u;
                            s_str   = static_cast<size_t>(expect_n) * sb_elem;
                        } else if (sc.shape.size() == 3 && static_cast<uint32_t>(sc.shape[0]) == E &&
                                   sc.shape[1] > 0 && sc.shape[2] > 0) {
                            out_sbn = infer_fp8_block_dim(expect_n, static_cast<uint32_t>(sc.shape[1]));
                            out_gs  = infer_fp8_block_dim(expect_k, static_cast<uint32_t>(sc.shape[2]));
                            s_str   = static_cast<size_t>(sc.shape[1]) * static_cast<size_t>(sc.shape[2]) * sb_elem;
                        } else {
                            throw std::runtime_error(plan_.arch + ": unsupported 3D FP8 scale shape for '" + scale_key + "'");
                        }
                        return moe_exec_.build_addr_table_stacked(w, w_str, sc, s_str, {}, 0u, E, mw.backing_bufs);
                    }
                }
                return moe_exec_.build_addr_table_stacked(w, w_str, {}, 0u, {}, 0u, E, mw.backing_bufs);
            };

            QuantKind g_qk{}, u_qk{}, d_qk{};
            uint32_t g_rb = 0u, u_rb = 0u, d_rb = 0u;
            uint32_t g_gs = 64u, u_gs = 64u, d_gs = 64u;
            uint32_t g_sbn = 0u, u_sbn = 0u, d_sbn = 0u;
            uint8_t  g_sdt = 3u, u_sdt = 3u, d_sdt = 3u;
            mw.buf_gate_addrs = load_st_3d(st3d_gate, I, D, g_qk, g_rb, g_gs, g_sbn, g_sdt);
            mw.buf_up_addrs   = load_st_3d(st3d_up,   I, D, u_qk, u_rb, u_gs, u_sbn, u_sdt);
            mw.buf_down_addrs = load_st_3d(st3d_down, D, I, d_qk, d_rb, d_gs, d_sbn, d_sdt);
            if (g_qk != u_qk || g_gs != u_gs || g_sbn != u_sbn || g_sdt != u_sdt || g_rb != u_rb) {
                throw std::runtime_error(plan_.arch + ": switch_mlp gate/up quant mismatch at layer " + std::to_string(layer_idx));
            }
            mw.gu_quant = g_qk;   mw.gu_row_bytes = g_rb; mw.gu_group_size = g_gs; mw.gu_scale_block_n = g_sbn; mw.gu_scale_dtype = g_sdt;
            mw.down_quant = d_qk; mw.dn_row_bytes = d_rb; mw.dn_group_size = d_gs; mw.dn_scale_block_n = d_sbn; mw.dn_scale_dtype = d_sdt;
        } else {
            auto same_expert_layout = [](const MatRef& a, const MatRef& b) noexcept -> bool {
                return a.quant == b.quant &&
                       a.group_size == b.group_size &&
                       a.scale_block_n == b.scale_block_n &&
                       a.scale_dtype == b.scale_dtype &&
                       a.effective_row_bytes() == b.effective_row_bytes();
            };
            std::vector<MatRef> g_mats(E), u_mats(E), d_mats(E);
            for (uint32_t e = 0u; e < E; ++e) {
                const std::string es = std::to_string(e);
                const std::string gn = replace_sub(lp.weights.moe_expert_gate, "{e}", es);
                const std::string un = replace_sub(lp.weights.moe_expert_up,   "{e}", es);
                const std::string dn = replace_sub(lp.weights.moe_expert_down, "{e}", es);
                g_mats[e] = load_q4_raw_from_store(gn, static_cast<int>(I), static_cast<int>(D));
                u_mats[e] = load_q4_raw_from_store(un, static_cast<int>(I), static_cast<int>(D));
                d_mats[e] = load_q4_raw_from_store(dn, static_cast<int>(D), static_cast<int>(I));
                if (!same_expert_layout(g_mats[e], g_mats[0]) ||
                    !same_expert_layout(u_mats[e], g_mats[0]) ||
                    !same_expert_layout(d_mats[e], d_mats[0])) {
                    throw std::runtime_error(plan_.arch + ": heterogeneous per-expert quant/scale layout at layer " + std::to_string(layer_idx));
                }
            }
            mw.gu_quant         = g_mats[0].quant;
            mw.gu_row_bytes     = g_mats[0].effective_row_bytes();
            mw.gu_group_size    = g_mats[0].group_size;
            mw.gu_scale_block_n = g_mats[0].scale_block_n;
            mw.gu_scale_dtype   = g_mats[0].scale_dtype;

            mw.down_quant       = d_mats[0].quant;
            mw.dn_row_bytes     = d_mats[0].effective_row_bytes();
            mw.dn_group_size    = d_mats[0].group_size;
            mw.dn_scale_block_n = d_mats[0].scale_block_n;
            mw.dn_scale_dtype   = d_mats[0].scale_dtype;

            mw.buf_gate_addrs = moe_exec_.build_addr_table_from_mats(g_mats, mw.backing_bufs);
            mw.buf_up_addrs   = moe_exec_.build_addr_table_from_mats(u_mats, mw.backing_bufs);
            mw.buf_down_addrs = moe_exec_.build_addr_table_from_mats(d_mats, mw.backing_bufs);
        }
    }

    if (lp.moe_has_shared_expert && lp.moe_shared_intermediate_size > 0 && !lp.weights.moe_shared_gate.empty()) {
        const bool has_sh = is_gguf
            ? gguf_store_.has(lp.weights.moe_shared_gate)
            : (store_.has(lp.weights.moe_shared_gate + ".weight") ||
               tile_cache_.has("L" + std::to_string(layer_idx) + ".moe.sh.gu"));
        if (has_sh) {
            const std::string kp = "L" + std::to_string(layer_idx) + ".";
            const int SI = lp.moe_shared_intermediate_size;
            mw.has_shared = true;
            mw.sh_gate = load_q4_or_tile(kp + "moe.sh.gu", lp.weights.moe_shared_gate, SI, static_cast<int>(D));
            if (mw.sh_gate.has_tile576()) {
                mw.sh_up.out_dim = static_cast<uint32_t>(SI);
                mw.sh_up.in_dim  = D;
            } else {
                mw.sh_up = load_q4_or_tile("", lp.weights.moe_shared_up, SI, static_cast<int>(D));
            }
            mw.sh_down = load_q4_or_tile(kp + "moe.sh.dn", lp.weights.moe_shared_down, static_cast<int>(D), SI);

            const bool has_sg = lp.moe_has_shared_gate && !lp.weights.moe_shared_router.empty() &&
                (is_gguf ? gguf_store_.has(lp.weights.moe_shared_router)
                         : store_.has(lp.weights.moe_shared_router + ".weight"));
            if (has_sg) {
                mw.has_shared_gate = true;
                if (is_gguf) {
                    const GgufTensorInfo& ti = gguf_.get_tensor(lp.weights.moe_shared_router);
                    if (ti.ne.size() == 1u && ti.ne[0] == static_cast<uint64_t>(D)) {
                        if (!allow_lossy_q4_) {
                            const GgufTensorMetalView& mv = gguf_store_.get(lp.weights.moe_shared_router);
                            const auto qk = quant_kind_from_ggml(mv.ggml_type);
                            if (!qk.has_value()) {
                                throw std::runtime_error(
                                    plan_.arch + ": GGUF tensor '" + lp.weights.moe_shared_router + "' uses GGML type #" +
                                    std::to_string(static_cast<uint32_t>(mv.ggml_type)) + " which has no native GPU kernel yet" +
                                    (ggml_type_supported_dequant(mv.ggml_type)
                                        ? "; pass --allow-lossy-q4 to opt in to 4-bit re-quantization"
                                        : ""));
                            }
                            MatRef m;
                            m.w           = mv.view;
                            m.out_dim     = 1u;
                            m.in_dim      = D;
                            m.quant       = *qk;
                            m.row_bytes   = mv.row_bytes;
                            m.group_size  = quant_kind_block_elems(*qk);
                            m.scale_dtype = 3u;
                            mw.sh_router  = std::move(m);
                        } else {
                            if ((D & 63u) != 0u) {
                                throw std::runtime_error(plan_.arch + ": GGUF tensor '" + lp.weights.moe_shared_router + "' shape mismatch");
                            }
                            const std::vector<float> f32 = gguf_.read_tensor_f32(lp.weights.moe_shared_router);
                            if (f32.size() != static_cast<size_t>(D)) {
                                throw std::runtime_error(plan_.arch + ": GGUF tensor '" + lp.weights.moe_shared_router + "' size mismatch");
                            }
                            const uint32_t KW = D >> 3u;
                            const uint32_t G  = D >> 6u;
                            std::vector<uint32_t> qw(KW);
                            std::vector<uint16_t> qs(G);
                            std::vector<uint16_t> qb(G);
                            quantize_row_f32_to_q4_g64(f32.data(), D, qw.data(), qs.data(), qb.data());
                            MatRef q;
                            q.w = store_.add_owned_tensor(ctx_.device(), lp.weights.moe_shared_router + ".__q4w", DType::U32, {1, KW}, qw.data(), qw.size() * 4u);
                            q.s = store_.add_owned_tensor(ctx_.device(), lp.weights.moe_shared_router + ".__q4s", DType::BF16, {1, G}, qs.data(), qs.size() * 2u);
                            q.b = store_.add_owned_tensor(ctx_.device(), lp.weights.moe_shared_router + ".__q4b", DType::BF16, {1, G}, qb.data(), qb.size() * 2u);
                            q.out_dim = 1u;
                            q.in_dim  = D;
                            q.quant   = QuantKind::Q4_G64_MLX;
                            mw.sh_router = std::move(q);
                        }
                    } else {
                        mw.sh_router = load_q4_or_tile("", lp.weights.moe_shared_router, 1, static_cast<int>(D));
                    }
                } else {
                    mw.sh_router = load_q4_or_tile("", lp.weights.moe_shared_router, 1, static_cast<int>(D));
                }
            }
        }
    }
}

void BlockGraphModel::gather_embeddings_cpu(const int* tokens, int M, float* dst_f32) const {
    if (embed_mode_ == EmbedMode::CPU_MLX_Q4) {
        cpu_q4_embed_.gather_f32(tokens, M, dst_f32);
    } else if (embed_mode_ == EmbedMode::CPU_GGUF) {
        cpu_gguf_embed_.gather_f32(tokens, M, dst_f32);
    } else if (embed_mode_ == EmbedMode::CPU_DENSE) {
        const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
        const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
        const GgmlType gt = (dense_embed_view_.dtype == DType::F32) ? GgmlType::F32
                          : ((dense_embed_view_.dtype == DType::F16) ? GgmlType::F16 : GgmlType::BF16);
        const size_t rb = static_cast<size_t>(D) * ((dense_embed_view_.dtype == DType::F32) ? 4u : 2u);
        for (int r = 0; r < M; ++r) {
            const uint32_t tid = (tokens[r] >= 0 && static_cast<uint32_t>(tokens[r]) < V)
                ? static_cast<uint32_t>(tokens[r]) : 0u;
            (void)ggml_dequantize_row(gt, dense_embed_view_.host_ptr + static_cast<size_t>(tid) * rb,
                                      D, dst_f32 + static_cast<size_t>(r) * D);
        }
    } else if (embed_mode_ == EmbedMode::CPU_MLX_QUANT) {
        const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
        const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
        const MatRef& e = embed_tokens_q4_;
        const size_t rb = static_cast<size_t>(e.effective_row_bytes());
        for (int r = 0; r < M; ++r) {
            const uint32_t tid = (tokens[r] >= 0 && static_cast<uint32_t>(tokens[r]) < V)
                ? static_cast<uint32_t>(tokens[r]) : 0u;
            const uint8_t* rw = e.w.host_ptr + static_cast<size_t>(tid) * rb;
            float* out = dst_f32 + static_cast<size_t>(r) * D;
            if (e.quant == QuantKind::MLX_Q8_G64) {
                const uint32_t gs = e.group_size;
                const uint32_t gpr = D / gs;
                for (uint32_t k = 0u; k < D; ++k) {
                    const size_t sb_idx = static_cast<size_t>(tid) * gpr + (k / gs);
                    const float sc = host_read_typed_scalar(e.s.host_ptr, sb_idx, e.scale_dtype);
                    const float bi = host_read_typed_scalar(e.b.host_ptr, sb_idx, e.scale_dtype);
                    out[k] = static_cast<float>(rw[k]) * sc + bi;
                }
            } else if (e.quant == QuantKind::MLX_Q6_G64) {
                const uint32_t gs = e.group_size;
                const uint32_t gpr = D / gs;
                for (uint32_t k = 0u; k < D; k += 8u) {
                    const size_t sb_idx = static_cast<size_t>(tid) * gpr + (k / gs);
                    const float sc = host_read_typed_scalar(e.s.host_ptr, sb_idx, e.scale_dtype);
                    const float bi = host_read_typed_scalar(e.b.host_ptr, sb_idx, e.scale_dtype);
                    const uint8_t* bp = rw + static_cast<size_t>(k >> 3u) * 6u;
                    const uint32_t lo = static_cast<uint32_t>(bp[0]) | (static_cast<uint32_t>(bp[1]) << 8u) |
                                        (static_cast<uint32_t>(bp[2]) << 16u) | (static_cast<uint32_t>(bp[3]) << 24u);
                    const uint32_t hi = static_cast<uint32_t>(bp[4]) | (static_cast<uint32_t>(bp[5]) << 8u);
                    out[k + 0u] = static_cast<float>((lo >>  0u) & 63u) * sc + bi;
                    out[k + 1u] = static_cast<float>((lo >>  6u) & 63u) * sc + bi;
                    out[k + 2u] = static_cast<float>((lo >> 12u) & 63u) * sc + bi;
                    out[k + 3u] = static_cast<float>((lo >> 18u) & 63u) * sc + bi;
                    out[k + 4u] = static_cast<float>((lo >> 24u) & 63u) * sc + bi;
                    out[k + 5u] = static_cast<float>(((lo >> 30u) | (hi << 2u)) & 63u) * sc + bi;
                    out[k + 6u] = static_cast<float>((hi >>  4u) & 63u) * sc + bi;
                    out[k + 7u] = static_cast<float>((hi >> 10u) & 63u) * sc + bi;
                }
            } else if (e.quant == QuantKind::FP8_E4M3) {
                for (uint32_t k = 0u; k < D; ++k) {
                    float sc = 1.0f;
                    if (e.scale_dtype < 3u) {
                        if (e.scale_block_n > 0u && e.group_size > 0u) {
                            const uint32_t kb = (D + e.group_size - 1u) / e.group_size;
                            sc = host_read_typed_scalar(e.s.host_ptr,
                                                        static_cast<size_t>(tid / e.scale_block_n) * kb + (k / e.group_size),
                                                        e.scale_dtype);
                        } else if (e.group_size > 0u) {
                            sc = host_read_typed_scalar(e.s.host_ptr, tid, e.scale_dtype);
                        } else {
                            sc = host_read_typed_scalar(e.s.host_ptr, 0u, e.scale_dtype);
                        }
                    }
                    out[k] = host_fp8_e4m3_to_f32(rw[k]) * sc;
                }
            }
        }
    }
}

bool BlockGraphModel::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u || num_attn_layers_ == 0) return false;
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t slab_kv_sz =
        (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK *
         static_cast<size_t>(plan_.num_kv_heads) * static_cast<size_t>(plan_.head_dim) * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (kv_bits_ < 16)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK *
           static_cast<size_t>(plan_.num_kv_heads) * static_cast<size_t>(plan_.head_dim / 64) * 2ull * sizeof(uint16_t))
        : 0ull;
    const size_t slab_total_bytes = static_cast<size_t>(num_attn_layers_) * (2ull * slab_kv_sz + 2ull * slab_sb_sz);
    (void)MemoryGovernor::instance().ensure_headroom(slab_total_bytes);

    int cur_layer = -1;
    try {
        for (int i = 0; i < plan_.num_layers; ++i) {
            if (!is_attn_mixer(layers_[static_cast<size_t>(i)].plan.mixer)) continue;
            cur_layer = i;
            LayerState& st = states_[static_cast<size_t>(i)];
            st.k_slabs[slab_idx] = ctx_.alloc_private(slab_kv_sz);
            st.v_slabs[slab_idx] = ctx_.alloc_private(slab_kv_sz);
            st.slab_table.k_slab[slab_idx] = [(id<MTLBuffer>)st.k_slabs[slab_idx] gpuAddress];
            st.slab_table.v_slab[slab_idx] = [(id<MTLBuffer>)st.v_slabs[slab_idx] gpuAddress];
            if (slab_sb_sz > 0) {
                st.ks_slabs[slab_idx] = ctx_.alloc_private(slab_sb_sz);
                st.vs_slabs[slab_idx] = ctx_.alloc_private(slab_sb_sz);
                st.slab_table.ks_slab[slab_idx] = [(id<MTLBuffer>)st.ks_slabs[slab_idx] gpuAddress];
                st.slab_table.vs_slab[slab_idx] = [(id<MTLBuffer>)st.vs_slabs[slab_idx] gpuAddress];
            } else {
                st.ks_slabs[slab_idx] = nil;
                st.vs_slabs[slab_idx] = nil;
                st.slab_table.ks_slab[slab_idx] = 0ull;
                st.slab_table.vs_slab[slab_idx] = 0ull;
            }
            std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
        }
        if (ctx_.supports_residency_set()) {
            std::vector<id> slab_allocs;
            slab_allocs.reserve(static_cast<size_t>(num_attn_layers_) * 4u);
            for (int i = 0; i < plan_.num_layers; ++i) {
                if (!is_attn_mixer(layers_[static_cast<size_t>(i)].plan.mixer)) continue;
                const LayerState& st = states_[static_cast<size_t>(i)];
                if (st.k_slabs[slab_idx] != nil)  slab_allocs.push_back(st.k_slabs[slab_idx]);
                if (st.v_slabs[slab_idx] != nil)  slab_allocs.push_back(st.v_slabs[slab_idx]);
                if (st.ks_slabs[slab_idx] != nil) slab_allocs.push_back(st.ks_slabs[slab_idx]);
                if (st.vs_slabs[slab_idx] != nil) slab_allocs.push_back(st.vs_slabs[slab_idx]);
            }
            ctx_.add_resident_allocations(slab_allocs, /*commit_now=*/true, /*required=*/true);
            resident_slab_bufs_.insert(resident_slab_bufs_.end(), slab_allocs.begin(), slab_allocs.end());
        }
        info_.kv_cache_bytes += slab_total_bytes;
        return true;
    } catch (...) {
        for (int j = 0; j <= cur_layer; ++j) {
            if (!is_attn_mixer(layers_[static_cast<size_t>(j)].plan.mixer)) continue;
            LayerState& st = states_[static_cast<size_t>(j)];
            st.k_slabs[slab_idx] = nil;
            st.v_slabs[slab_idx] = nil;
            st.ks_slabs[slab_idx] = nil;
            st.vs_slabs[slab_idx] = nil;
            st.slab_table.k_slab[slab_idx] = 0ull;
            st.slab_table.v_slab[slab_idx] = 0ull;
            st.slab_table.ks_slab[slab_idx] = 0ull;
            st.slab_table.vs_slab[slab_idx] = 0ull;
            if (st.buf_slab_table != nil) {
                std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
            }
        }
        return false;
    }
}

void BlockGraphModel::trim_empty_kv_slabs(uint32_t min_keep_slabs) {
    const uint32_t old_slabs = kv_pool_.num_slabs();
    const uint32_t new_slabs = kv_pool_.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;
    std::vector<id> dead_allocs;
    size_t freed_bytes = 0u;
    for (int i = 0; i < plan_.num_layers; ++i) {
        if (!is_attn_mixer(layers_[static_cast<size_t>(i)].plan.mixer)) continue;
        LayerState& st = states_[static_cast<size_t>(i)];
        for (uint32_t s = new_slabs; s < old_slabs; ++s) {
            auto track_dead = [&](id b) {
                if (b != nil) {
                    freed_bytes += static_cast<size_t>([(id<MTLBuffer>)b length]);
                    dead_allocs.push_back(b);
                }
            };
            track_dead(st.k_slabs[s]);
            track_dead(st.v_slabs[s]);
            track_dead(st.ks_slabs[s]);
            track_dead(st.vs_slabs[s]);
            st.k_slabs[s] = nil;
            st.v_slabs[s] = nil;
            st.ks_slabs[s] = nil;
            st.vs_slabs[s] = nil;
            st.slab_table.k_slab[s] = 0ull;
            st.slab_table.v_slab[s] = 0ull;
            st.slab_table.ks_slab[s] = 0ull;
            st.slab_table.vs_slab[s] = 0ull;
        }
        std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
    }
    if (info_.kv_cache_bytes > freed_bytes) {
        info_.kv_cache_bytes -= freed_bytes;
    } else {
        info_.kv_cache_bytes = 0ull;
    }
    if (ctx_.supports_residency_set() && !dead_allocs.empty()) {
        ctx_.remove_resident_allocations(dead_allocs, /*commit_now=*/true);
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead_allocs.size());
        for (id b : dead_allocs) dead_ptrs.insert((__bridge const void*)b);
        resident_slab_bufs_.erase(
            std::remove_if(resident_slab_bufs_.begin(), resident_slab_bufs_.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            resident_slab_bufs_.end());
    }
}

void BlockGraphModel::sync_page_table_gpu(SeqId seq, size_t dirty_from) {
    if (buf_seq_page_tables_ == nil || seq < 0 || seq >= kTotalSeqSlots) return;
    SeqSlot& slot = seqs_[seq];
    const size_t n = slot.kv_pages.size();
    if (n == 0u) {
        slot.synced_pt.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_seq_page_tables_ contents])
                 + static_cast<size_t>(seq) * static_cast<size_t>(pt_stride_);
    if (slot.synced_pt.size() > n) slot.synced_pt.resize(n);
    const size_t start = std::min(dirty_from, slot.synced_pt.size());
    const size_t old_sz = slot.synced_pt.size();
    if (old_sz < n) slot.synced_pt.resize(n, RadixKvPool::INVALID_PAGE);
    for (size_t p = start; p < n; ++p) {
        const uint32_t pid = kv_pool_.packed_id(slot.kv_pages[p]);
        if (p >= old_sz || slot.synced_pt[p] != pid) {
            pt[p] = pid;
            slot.synced_pt[p] = pid;
        }
    }
}

void BlockGraphModel::use_kv_slab_resources(id enc_id, int layer_idx, bool write) const {
    if (ctx_.supports_residency_set()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LayerState& st = states_[static_cast<size_t>(layer_idx)];
    const MTLResourceUsage u = write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
    const uint32_t ns = kv_pool_.num_slabs();
    __unsafe_unretained id<MTLResource> res[RadixKvPool::MAX_SLABS * 4u];
    NSUInteger n = 0;
    for (uint32_t s = 0; s < ns; ++s) {
        if (st.k_slabs[s] != nil)  res[n++] = (id<MTLBuffer>)st.k_slabs[s];
        if (st.v_slabs[s] != nil)  res[n++] = (id<MTLBuffer>)st.v_slabs[s];
        if (st.ks_slabs[s] != nil) res[n++] = (id<MTLBuffer>)st.ks_slabs[s];
        if (st.vs_slabs[s] != nil) res[n++] = (id<MTLBuffer>)st.vs_slabs[s];
    }
    if (n > 0) [enc useResources:res count:n usage:u];
}

bool BlockGraphModel::evict_lru_ram_snapshot_for_kv() {
    auto has_exclusive_page = [&](const RamSnapshot& s) -> bool {
        for (uint32_t slot : s.page_slots) {
            if (slot < kv_pool_.total_pages() && kv_pool_.page(slot).refcnt == 1u) {
                return true;
            }
        }
        return false;
    };
    const size_t victim = mi::state_bank::select_kv_eviction_victim(
        ram_snapshots_,
        [](const RamSnapshot& s) { return s.valid && !s.page_slots.empty(); },
        has_exclusive_page);
    if (victim == ram_snapshots_.size()) return false;
    if (ram_snapshots_[victim].save_cb != nil) {
        [(id<MTLCommandBuffer>)ram_snapshots_[victim].save_cb waitUntilCompleted];
        ram_snapshots_[victim].save_cb = nil;
    }
    mi::state_bank::discard_and_release_buffer(ram_snapshots_[victim].conv_buf);
    kv_pool_.release_pages(ram_snapshots_[victim].page_slots);
    ram_snapshots_[victim].valid = false;
    return true;
}

void BlockGraphModel::prepare_kv_write_seq(SeqId seq, int start_pos, int n_tokens,
                                           std::vector<RadixKvPool::CowCopyOp>& out_cow_ops) {
    out_cow_ops.clear();
    if (n_tokens <= 0 || num_attn_layers_ == 0) return;
    if (!valid_active_seq(seq)) {
        throw std::invalid_argument(plan_.arch + ": invalid SeqId " + std::to_string(seq));
    }
    const int needed = start_pos + n_tokens;
    if (needed > max_seq_len_) {
        throw std::runtime_error(plan_.arch + ": sequence length " + std::to_string(needed) +
                                 " exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    SeqSlot& slot = seqs_[seq];
    const uint32_t first_p = static_cast<uint32_t>(start_pos) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t last_p  = static_cast<uint32_t>(needed - 1) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t range_pages = (last_p >= first_p) ? (last_p - first_p + 1u) : 0u;
    const uint32_t cap_limit = static_cast<uint32_t>(max_seq_len_);
    while (kv_pool_.total_token_capacity() >= cap_limit && kv_pool_.free_pages() < range_pages) {
        if (!evict_lru_ram_snapshot_for_kv()) break;
    }

    // Defect #16 (NORTH_STAR.md 4.6, S3): enforce a hard byte budget on the KV pool; delete allow_over_cap.
    const uint64_t budget_bytes = state_byte_budget();
    const uint64_t bpt = std::max<uint64_t>(1ull, kv_bytes_per_token());
    auto try_ensure = [&]() -> bool {
        out_cow_ops.clear();
        auto slab_cb = [this, budget_bytes, bpt](uint32_t s_idx, uint32_t n_pages) -> bool {
            const uint64_t next_toks =
                static_cast<uint64_t>(kv_pool_.total_token_capacity()) +
                static_cast<uint64_t>(n_pages) * RadixKvPool::PAGE_TOK;
            if (budget_bytes > 0 && next_toks * bpt > budget_bytes) {
                return false;
            }
            return alloc_kv_slab(s_idx, n_pages);
        };
        auto trim_cb = [this](uint32_t min_keep) {
            trim_empty_kv_slabs(min_keep);
        };
        return kv_pool_.ensure_writable_range(slot.kv_pages, start_pos, n_tokens, out_cow_ops, slab_cb, trim_cb);
    };

    bool ok = try_ensure();
    while (!ok && evict_lru_ram_snapshot_for_kv()) {
        ok = try_ensure();
    }
    if (!ok) {
        throw std::runtime_error(plan_.arch + ": paged COW Radix KV pool byte budget exhausted (needed=" + std::to_string(needed) + ")");
    }
    sync_page_table_gpu(seq, static_cast<size_t>(first_p));
}

uint64_t BlockGraphModel::kv_bytes_per_token() const noexcept {
    if (num_attn_layers_ == 0) return 0ull;
    const uint64_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const uint64_t kv_bytes =
        (2ull * static_cast<uint64_t>(num_attn_layers_) * static_cast<uint64_t>(plan_.num_kv_heads) *
         static_cast<uint64_t>(plan_.head_dim) * sizeof(uint16_t)) / elem_div;
    const uint64_t sb_bytes = (kv_bits_ < 16)
        ? (2ull * static_cast<uint64_t>(num_attn_layers_) * static_cast<uint64_t>(plan_.num_kv_heads) *
           static_cast<uint64_t>(plan_.head_dim / 64) * 2ull * sizeof(uint16_t))
        : 0ull;
    return kv_bytes + sb_bytes;
}

uint64_t BlockGraphModel::state_byte_budget() const noexcept {
    const uint64_t ram = MemoryGovernor::effective_total_ram_bytes();
    const uint64_t ws = ctx_.recommended_max_working_set_size();
    return ByteBudgetTerms::compute(ram, ws, info_.mapped_weight_bytes, 0ull, 0ull, 0ull).effective_budget_bytes;
}

size_t BlockGraphModel::service_memory_pressure(MemoryPressureLevel lvl) {
    const uint64_t before = info_.kv_cache_bytes;
    const uint8_t v = (lvl >= MemoryPressureLevel::CRITICAL) ? 2u : 1u;
    uint8_t prev = pending_pressure_shed_.load(std::memory_order_relaxed);
    while (v > prev && !pending_pressure_shed_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
    service_snapshot_pressure_and_volatility();
    trim_empty_kv_slabs(1u);
    const uint64_t after = info_.kv_cache_bytes;
    return (before > after) ? static_cast<size_t>(before - after) : 0u;
}

void BlockGraphModel::encode_cow_page_copies(id enc_id, const std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty() || num_attn_layers_ == 0) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_copy_page_];
    for (const auto& op : cow_ops) {
        if (op.valid_tokens == 0u) continue;
        const KvCopyPageParams cp{
            op.src_packed_id, op.dst_packed_id,
            static_cast<uint32_t>(plan_.num_kv_heads), static_cast<uint32_t>(plan_.head_dim),
            op.valid_tokens, static_cast<uint32_t>(kv_bits_), 0u, 0u
        };
        for (int i = 0; i < plan_.num_layers; ++i) {
            if (!is_attn_mixer(layers_[static_cast<size_t>(i)].plan.mixer)) continue;
            use_kv_slab_resources(enc, i, /*write=*/true);
            [enc setBuffer:(id<MTLBuffer>)states_[static_cast<size_t>(i)].buf_slab_table offset:0 atIndex:0];
            [enc setBytes:&cp length:sizeof(cp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(plan_.num_kv_heads), op.valid_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    barrier(enc);
}

void BlockGraphModel::collect_keep_warm_buffers() {
    keep_warm_bufs_.clear();
    std::unordered_set<const void*> seen;
    auto add_buf = [&](id b) {
        if (b != nil && seen.insert((__bridge const void*)b).second) {
            keep_warm_bufs_.push_back(b);
        }
    };
    for (id b : store_.mtl_buffers()) add_buf(b);
    for (id b : gguf_store_.mtl_buffers()) add_buf(b);
    for (id b : tile_cache_.mtl_buffers()) add_buf(b);
    for (id b : fast_lmhead_cache_.mtl_buffers()) add_buf(b);
    for (id b : fast_lmhead_enc_.scratch_buffers()) add_buf(b);
    for (const auto& st : states_) {
        add_buf(st.conv_state);
        add_buf(st.gdn_conv_state);
        add_buf(st.gdn_ssm_state);
        add_buf(st.buf_slab_table);
        add_buf(st.k_bounds);
    }
    for (const auto& lw : layers_) {
        add_buf(lw.moe.buf_gate_addrs);
        add_buf(lw.moe.buf_up_addrs);
        add_buf(lw.moe.buf_down_addrs);
    }
    add_buf(buf_seq_page_tables_);
    add_buf(buf_batch_page_table_);
    add_buf(buf_batch_pos_);
    add_buf(buf_batch_kv_len_);
    add_buf(buf_batch_slots_);
    add_buf(buf_quest_scores_);
    add_buf(buf_quest_pages_);
    add_buf(buf_quest_counts_);
    add_buf(buf_hidden_);
    add_buf(buf_logits_);
    if (dflash_loaded_) {
        for (id b : df_k_cache_) add_buf(b);
        for (id b : df_v_cache_) add_buf(b);
        for (id b : {buf_df_capture_, buf_df_ctx_fc_h_, buf_df_ctx_fc_x_, buf_df_ctx_k_, buf_df_ctx_v_,
                     buf_df_ids_, buf_df_h_, buf_df_x_, buf_df_x2_, buf_df_dyn_,
                     buf_df_q_, buf_df_k_, buf_df_v_, buf_df_q_h_, buf_df_kn_, buf_df_vn_,
                     buf_df_attn_out_, buf_df_split_o_, buf_df_split_lse_, buf_df_o_,
                     buf_df_mlp_gate_, buf_df_sk_part_, buf_df_topk_part_, buf_df_topk_out_,
                     buf_df_sel_h_, buf_df_draft_dists_, buf_df_logits_}) {
            add_buf(b);
        }
    }

    if (ctx_.supports_residency_set()) {
        std::vector<id> required_allocs;
        if (scratch_arena_.heap() != nil) required_allocs.push_back(scratch_arena_.heap());
        for (const auto& st : states_) {
            if (st.buf_slab_table != nil) required_allocs.push_back(st.buf_slab_table);
            if (st.k_bounds != nil)       required_allocs.push_back(st.k_bounds);
        }
        if (buf_seq_page_tables_ != nil)  required_allocs.push_back(buf_seq_page_tables_);
        if (buf_batch_page_table_ != nil) required_allocs.push_back(buf_batch_page_table_);
        if (buf_batch_pos_ != nil)        required_allocs.push_back(buf_batch_pos_);
        if (buf_batch_kv_len_ != nil)     required_allocs.push_back(buf_batch_kv_len_);
        if (buf_batch_slots_ != nil)      required_allocs.push_back(buf_batch_slots_);
        if (buf_quest_scores_ != nil)     required_allocs.push_back(buf_quest_scores_);
        if (buf_quest_pages_ != nil)      required_allocs.push_back(buf_quest_pages_);
        if (buf_quest_counts_ != nil)     required_allocs.push_back(buf_quest_counts_);
        if (!required_allocs.empty()) {
            ctx_.add_resident_allocations(required_allocs, /*commit_now=*/false, /*required=*/true);
        }
        ctx_.add_resident_allocations(keep_warm_bufs_, /*commit_now=*/true, /*required=*/false);
    }
}

void BlockGraphModel::clear_conv_state_slot(SeqId seq) {
    if ((num_conv_layers_ == 0 && num_gdn_layers_ == 0) || seq < 0 || seq >= kTotalSeqSlots) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < plan_.num_layers; ++i) {
            const LayerState& st = states_[static_cast<size_t>(i)];
            if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                const NSUInteger off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.conv_slot_stride_bytes);
                [blit fillBuffer:(id<MTLBuffer>)st.conv_state range:NSMakeRange(off, st.conv_state_bytes) value:0];
            }
            if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u && seq < gdn_slot_cap_) {
                const NSUInteger off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_conv_slot_stride_bytes);
                [blit fillBuffer:(id<MTLBuffer>)st.gdn_conv_state range:NSMakeRange(off, st.gdn_conv_state_bytes) value:0];
            }
            if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u && seq < gdn_slot_cap_) {
                const NSUInteger off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_ssm_slot_stride_bytes);
                [blit fillBuffer:(id<MTLBuffer>)st.gdn_ssm_state range:NSMakeRange(off, st.gdn_ssm_state_bytes) value:0];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "block_graph clear_conv_state_slot");
    }
}

void BlockGraphModel::copy_conv_state_slot(SeqId src_seq, SeqId dst_seq) {
    if ((num_conv_layers_ == 0 && num_gdn_layers_ == 0) || src_seq == dst_seq) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < plan_.num_layers; ++i) {
            const LayerState& st = states_[static_cast<size_t>(i)];
            if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                const NSUInteger src_off = static_cast<NSUInteger>(src_seq) * static_cast<NSUInteger>(st.conv_slot_stride_bytes);
                const NSUInteger dst_off = static_cast<NSUInteger>(dst_seq) * static_cast<NSUInteger>(st.conv_slot_stride_bytes);
                [blit copyFromBuffer:(id<MTLBuffer>)st.conv_state
                        sourceOffset:src_off
                            toBuffer:(id<MTLBuffer>)st.conv_state
                   destinationOffset:dst_off
                                size:st.conv_state_bytes];
            }
            if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                const NSUInteger src_off = static_cast<NSUInteger>(src_seq) * static_cast<NSUInteger>(st.gdn_conv_slot_stride_bytes);
                const NSUInteger dst_off = static_cast<NSUInteger>(dst_seq) * static_cast<NSUInteger>(st.gdn_conv_slot_stride_bytes);
                [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_conv_state
                        sourceOffset:src_off
                            toBuffer:(id<MTLBuffer>)st.gdn_conv_state
                   destinationOffset:dst_off
                                size:st.gdn_conv_state_bytes];
            }
            if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                const NSUInteger src_off = static_cast<NSUInteger>(src_seq) * static_cast<NSUInteger>(st.gdn_ssm_slot_stride_bytes);
                const NSUInteger dst_off = static_cast<NSUInteger>(dst_seq) * static_cast<NSUInteger>(st.gdn_ssm_slot_stride_bytes);
                [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_ssm_state
                        sourceOffset:src_off
                            toBuffer:(id<MTLBuffer>)st.gdn_ssm_state
                   destinationOffset:dst_off
                                size:st.gdn_ssm_state_bytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "block_graph copy_conv_state_slot");
    }
}

void BlockGraphModel::ensure_gdn_multi_slot() {
    if (num_gdn_layers_ == 0 || gdn_slot_cap_ >= kTotalSeqSlots) return;
    std::vector<id> old_bufs;
    std::vector<id> new_bufs;
    old_bufs.reserve(static_cast<size_t>(num_gdn_layers_) * 2u);
    new_bufs.reserve(static_cast<size_t>(num_gdn_layers_) * 2u);
    size_t delta_bytes = 0u;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < plan_.num_layers; ++i) {
            LayerState& st = states_[static_cast<size_t>(i)];
            if (layers_[static_cast<size_t>(i)].plan.mixer != SeqMixerKind::GATED_DELTA_NET) continue;
            if (st.gdn_conv_state != nil && st.gdn_conv_slot_stride_bytes > 0u) {
                const size_t new_sz = static_cast<size_t>(kTotalSeqSlots) * st.gdn_conv_slot_stride_bytes;
                id nb = ctx_.alloc_private(new_sz);
                [blit fillBuffer:(id<MTLBuffer>)nb range:NSMakeRange(0, new_sz) value:0];
                [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_conv_state sourceOffset:0
                            toBuffer:(id<MTLBuffer>)nb destinationOffset:0 size:st.gdn_conv_state_bytes];
                old_bufs.push_back(st.gdn_conv_state);
                new_bufs.push_back(nb);
                st.gdn_conv_state = nb;
                delta_bytes += static_cast<size_t>(kTotalSeqSlots - gdn_slot_cap_) * st.gdn_conv_slot_stride_bytes;
            }
            if (st.gdn_ssm_state != nil && st.gdn_ssm_slot_stride_bytes > 0u) {
                const size_t new_sz = static_cast<size_t>(kTotalSeqSlots) * st.gdn_ssm_slot_stride_bytes;
                id nb = ctx_.alloc_private(new_sz);
                [blit fillBuffer:(id<MTLBuffer>)nb range:NSMakeRange(0, new_sz) value:0];
                [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_ssm_state sourceOffset:0
                            toBuffer:(id<MTLBuffer>)nb destinationOffset:0 size:st.gdn_ssm_state_bytes];
                old_bufs.push_back(st.gdn_ssm_state);
                new_bufs.push_back(nb);
                st.gdn_ssm_state = nb;
                delta_bytes += static_cast<size_t>(kTotalSeqSlots - gdn_slot_cap_) * st.gdn_ssm_slot_stride_bytes;
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "block_graph ensure_gdn_multi_slot");
    }

    if (ctx_.supports_residency_set()) {
        if (!old_bufs.empty()) ctx_.remove_resident_allocations(old_bufs, /*commit_now=*/false);
        if (!new_bufs.empty()) ctx_.add_resident_allocations(new_bufs, /*commit_now=*/true, /*required=*/false);
    }
    if (!old_bufs.empty()) {
        std::unordered_set<const void*> old_ptrs;
        for (id b : old_bufs) old_ptrs.insert((__bridge const void*)b);
        keep_warm_bufs_.erase(
            std::remove_if(keep_warm_bufs_.begin(), keep_warm_bufs_.end(),
                           [&](id b) { return old_ptrs.count((__bridge const void*)b) != 0u; }),
            keep_warm_bufs_.end());
        keep_warm_bufs_.insert(keep_warm_bufs_.end(), new_bufs.begin(), new_bufs.end());
    }
    gdn_slot_cap_ = kTotalSeqSlots;
    info_.kv_cache_bytes += delta_bytes;
}

void BlockGraphModel::invalidate_quest_bounds(int keep_pages) const noexcept {
    const int k = std::max(0, keep_pages);
    for (const auto& st : states_) {
        if (st.quest_built_pages > k) st.quest_built_pages = k;
    }
    if (k == 0) quest_owner_seq_ = kInvalidSeq;
}

bool BlockGraphModel::dequant_mat_rows_f32(const MatRef& m, uint32_t row_start, uint32_t row_count, float* dst_f32) const {
    if (!m.valid() || !dst_f32 || row_count == 0u) return false;
    if (row_start >= m.out_dim || row_count > m.out_dim - row_start) return false;
    const uint32_t K = m.in_dim;

    // 1. Tile288 / Tile272 (lane-interleaved Q4_g64 in 32-row slabs, 288 B or 272 B per 8x64 tile).
    if (m.has_tile288_any_n()) {
        const uint8_t* base = m.tile.host_ptr;
        if (!base || (K & 63u) != 0u) return false;
        const bool is272 = m.is_tile272();
        uint32_t exp_base = 0u;
        if (is272) {
            if (m.tile_exp_base0 >= 1u && m.tile_exp_base0 <= 223u) {
                exp_base = static_cast<uint32_t>(m.tile_exp_base0);
            } else {
                TileMeta tm{};
                if (TileQ4Cache::lookup_view_meta(m.tile, tm) &&
                    tm.kind == TileKind::TILE272 &&
                    tm.exp_base0 >= 1u && tm.exp_base0 <= 223u) {
                    exp_base = static_cast<uint32_t>(tm.exp_base0);
                } else {
                    return false;
                }
            }
        }
        const size_t tile_stride = is272 ? 272u : 288u;
        const uint32_t G = K >> 6u;
        const uint32_t max_row = row_start + row_count - 1u;
        const size_t max_tile_idx = (static_cast<size_t>(max_row >> 5u) * G + (G - 1u)) * 4u + ((max_row >> 3u) & 3u);
        const size_t need_bytes = (max_tile_idx + 1u) * tile_stride;
        const size_t avail_bytes = (m.tile.nbytes != 0u)
            ? m.tile.nbytes
            : ((m.tile.buffer != nil && [(id<MTLBuffer>)m.tile.buffer length] >= m.tile.offset)
                   ? ([(id<MTLBuffer>)m.tile.buffer length] - m.tile.offset)
                   : 0u);
        if (need_bytes > avail_bytes) return false;
        for (uint32_t ri = 0u; ri < row_count; ++ri) {
            const uint32_t row = row_start + ri;
            const uint32_t slab = row >> 5u;
            const uint32_t t    = (row >> 3u) & 3u;
            const uint32_t fm   = row & 7u;
            float* out_r = dst_f32 + static_cast<size_t>(ri) * K;
            for (uint32_t g = 0u; g < G; ++g) {
                const size_t tile_idx = (static_cast<size_t>(slab) * G + g) * 4u + t;
                const uint8_t* tp = base + tile_idx * tile_stride;
                uint16_t su = 0u, bu = 0u;
                if (is272) {
                    uint16_t pv = 0u;
                    std::memcpy(&pv, tp + 256u + static_cast<size_t>(fm) * 2u, 2u);
                    TileQ4Cache::unpack_psb_bits(pv, exp_base, su, bu);
                } else {
                    std::memcpy(&su, tp + 256u + static_cast<size_t>(fm) * 4u, 2u);
                    std::memcpy(&bu, tp + 256u + static_cast<size_t>(fm) * 4u + 2u, 2u);
                }
                const float sc = bf16_bits_to_f32(su);
                const float bi = bf16_bits_to_f32(bu);
                float* og = out_r + static_cast<size_t>(g) * 64u;
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const uint32_t lane = ((fm & 4u) << 2u) | ((b & 2u) << 2u) | ((fm & 2u) << 1u) | ((fm & 1u) << 1u) | (b & 1u);
                    uint32_t w0 = 0u, w1 = 0u;
                    std::memcpy(&w0, tp + static_cast<size_t>(lane) * 8u, 4u);
                    std::memcpy(&w1, tp + static_cast<size_t>(lane) * 8u + 4u, 4u);
                    float* ob = og + static_cast<size_t>(b) * 16u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        ob[j]      = static_cast<float>((w0 >> (j * 4u)) & 0xFu) * sc + bi;
                        ob[8u + j] = static_cast<float>((w1 >> (j * 4u)) & 0xFu) * sc + bi;
                    }
                }
            }
        }
        return true;
    }

    const uint8_t* w_base = m.w.host_ptr;
    if (!w_base) return false;

    // 2. Raw MLX Q4_G64.
    if (m.quant == QuantKind::Q4_G64_MLX) {
        if (!m.s.host_ptr || !m.b.host_ptr || (K & 63u) != 0u) return false;
        const uint32_t KW = K >> 3u;
        const uint32_t KG = K >> 6u;
        const uint8_t sd = MatRef::scale_dtype_from(m.s.dtype);
        const uint8_t bd = MatRef::scale_dtype_from(m.b.dtype);
        for (uint32_t ri = 0u; ri < row_count; ++ri) {
            const uint32_t row = row_start + ri;
            const uint8_t* wr = w_base + static_cast<size_t>(row) * KW * 4u;
            float* out_r = dst_f32 + static_cast<size_t>(ri) * K;
            for (uint32_t g = 0u; g < KG; ++g) {
                const float sc = host_read_typed_scalar(m.s.host_ptr, static_cast<size_t>(row) * KG + g, sd);
                const float bi = host_read_typed_scalar(m.b.host_ptr, static_cast<size_t>(row) * KG + g, bd);
                float* og = out_r + static_cast<size_t>(g) * 64u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    uint32_t u = 0u;
                    std::memcpy(&u, wr + static_cast<size_t>(g * 8u + w) * 4u, 4u);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        og[w * 8u + j] = static_cast<float>((u >> (j * 4u)) & 0xFu) * sc + bi;
                    }
                }
            }
        }
        return true;
    }

    // 3. MLX Q8 / Q6.
    if (m.quant == QuantKind::MLX_Q8_G64 || m.quant == QuantKind::MLX_Q6_G64) {
        if (!m.s.host_ptr || !m.b.host_ptr || m.group_size == 0u) return false;
        const uint32_t gs = m.group_size;
        const uint32_t kb = (K + gs - 1u) / gs;
        for (uint32_t ri = 0u; ri < row_count; ++ri) {
            const uint32_t row = row_start + ri;
            const uint8_t* wr = w_base + static_cast<size_t>(row) * m.row_bytes;
            float* out_r = dst_f32 + static_cast<size_t>(ri) * K;
            if (m.quant == QuantKind::MLX_Q8_G64) {
                for (uint32_t k = 0u; k < K; ++k) {
                    const size_t sb_idx = static_cast<size_t>(row) * kb + (k / gs);
                    const float sc = host_read_typed_scalar(m.s.host_ptr, sb_idx, m.scale_dtype);
                    const float bi = host_read_typed_scalar(m.b.host_ptr, sb_idx, m.scale_dtype);
                    out_r[k] = static_cast<float>(wr[k]) * sc + bi;
                }
            } else {
                for (uint32_t k = 0u; k + 7u < K; k += 8u) {
                    const size_t sb_idx = static_cast<size_t>(row) * kb + (k / gs);
                    const float sc = host_read_typed_scalar(m.s.host_ptr, sb_idx, m.scale_dtype);
                    const float bi = host_read_typed_scalar(m.b.host_ptr, sb_idx, m.scale_dtype);
                    const uint8_t* bp = wr + static_cast<size_t>(k >> 3u) * 6u;
                    uint32_t lo = 0u;
                    uint16_t hi = 0u;
                    std::memcpy(&lo, bp, 4u);
                    std::memcpy(&hi, bp + 4u, 2u);
                    out_r[k + 0u] = static_cast<float>((lo >>  0u) & 63u) * sc + bi;
                    out_r[k + 1u] = static_cast<float>((lo >>  6u) & 63u) * sc + bi;
                    out_r[k + 2u] = static_cast<float>((lo >> 12u) & 63u) * sc + bi;
                    out_r[k + 3u] = static_cast<float>((lo >> 18u) & 63u) * sc + bi;
                    out_r[k + 4u] = static_cast<float>((lo >> 24u) & 63u) * sc + bi;
                    out_r[k + 5u] = static_cast<float>(((lo >> 30u) | (static_cast<uint32_t>(hi) << 2u)) & 63u) * sc + bi;
                    out_r[k + 6u] = static_cast<float>((hi >>  4u) & 63u) * sc + bi;
                    out_r[k + 7u] = static_cast<float>((hi >> 10u) & 63u) * sc + bi;
                }
            }
        }
        return true;
    }

    // 4. FP8 E4M3.
    if (m.quant == QuantKind::FP8_E4M3) {
        const uint32_t kb = (m.group_size > 1u) ? ((K + m.group_size - 1u) / m.group_size) : 1u;
        for (uint32_t ri = 0u; ri < row_count; ++ri) {
            const uint32_t row = row_start + ri;
            const uint8_t* wr = w_base + static_cast<size_t>(row) * m.row_bytes;
            float* out_r = dst_f32 + static_cast<size_t>(ri) * K;
            for (uint32_t k = 0u; k < K; ++k) {
                float sc = 1.0f;
                if (m.s.host_ptr && m.scale_dtype < 3u) {
                    if (m.scale_block_n > 0u && m.group_size > 1u) {
                        const size_t si = static_cast<size_t>(row / m.scale_block_n) * kb + (k / m.group_size);
                        sc = host_read_typed_scalar(m.s.host_ptr, si, m.scale_dtype);
                    } else if (m.group_size == 1u) {
                        sc = host_read_typed_scalar(m.s.host_ptr, row, m.scale_dtype);
                    } else {
                        sc = host_read_typed_scalar(m.s.host_ptr, 0u, m.scale_dtype);
                    }
                }
                out_r[k] = host_fp8_e4m3_to_f32(wr[k]) * sc;
            }
        }
        return true;
    }

    // 4b. OCP MXFP4 (17 B / 32 elements: 1B E8M0 exponent + 16B packed FP4 E2M1).
    if (m.quant == QuantKind::MXFP4) {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
           -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
        };
        const uint32_t nb = K >> 5u;
        for (uint32_t ri = 0u; ri < row_count; ++ri) {
            const uint32_t row = row_start + ri;
            const uint8_t* wr = w_base + static_cast<size_t>(row) * m.row_bytes;
            float* out_r = dst_f32 + static_cast<size_t>(ri) * K;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = wr + static_cast<size_t>(b) * 17u;
                const uint32_t e = bp[0];
                float sc = 0.0f;
                if (e == 0u) {
                    const uint32_t u = 0x00400000u;
                    std::memcpy(&sc, &u, 4u);
                } else if (e < 255u) {
                    const uint32_t u = e << 23u;
                    std::memcpy(&sc, &u, 4u);
                }
                float* ob = out_r + static_cast<size_t>(b) * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t q = bp[1u + j];
                    ob[2u * j]      = kE2M1[q & 0xFu] * sc;
                    ob[2u * j + 1u] = kE2M1[q >> 4u]  * sc;
                }
            }
        }
        return true;
    }

    // 5. Dense BF16/F16/F32 and all 11 GGML native formats.
    GgmlType gt = GgmlType::F32;
    switch (m.quant) {
        case QuantKind::BF16:        gt = GgmlType::BF16;   break;
        case QuantKind::F16:         gt = GgmlType::F16;    break;
        case QuantKind::F32:         gt = GgmlType::F32;    break;
        case QuantKind::GGUF_Q8_0:   gt = GgmlType::Q8_0;   break;
        case QuantKind::GGUF_Q4_0:   gt = GgmlType::Q4_0;   break;
        case QuantKind::GGUF_Q4_1:   gt = GgmlType::Q4_1;   break;
        case QuantKind::GGUF_Q5_0:   gt = GgmlType::Q5_0;   break;
        case QuantKind::GGUF_Q5_1:   gt = GgmlType::Q5_1;   break;
        case QuantKind::GGUF_Q4_K:   gt = GgmlType::Q4_K;   break;
        case QuantKind::GGUF_Q5_K:   gt = GgmlType::Q5_K;   break;
        case QuantKind::GGUF_Q6_K:   gt = GgmlType::Q6_K;   break;
        case QuantKind::GGUF_Q3_K:   gt = GgmlType::Q3_K;   break;
        case QuantKind::GGUF_Q2_K:   gt = GgmlType::Q2_K;   break;
        case QuantKind::GGUF_IQ4_NL: gt = GgmlType::IQ4_NL; break;
        case QuantKind::GGUF_IQ4_XS: gt = GgmlType::IQ4_XS; break;
        default: return false;
    }
    for (uint32_t ri = 0u; ri < row_count; ++ri) {
        const uint32_t row = row_start + ri;
        if (!ggml_dequantize_row(gt, w_base + static_cast<size_t>(row) * m.row_bytes,
                                 K, dst_f32 + static_cast<size_t>(ri) * K)) {
            return false;
        }
    }
    return true;
}

void BlockGraphModel::init_fast_lmhead(const std::string& model_path) {
    fast_lmhead_mode_ = FastLmHeadMode::Off;
    fast_lmhead_k_    = 0u;
    fast_lmhead_native_ = NativeLmHeadView{};

    const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    if (V < 64u || D < 64u || (D % 64u) != 0u || !lm_head_.valid()) {
        return;
    }

    std::string mode_str = cfg_.fast_lmhead_mode;
    if (mode_str.empty() || mode_str == "auto") {
        if (auto opt = options::get_string(options::OptionId::FastLmHead); opt.has_value() && !opt->empty()) {
            mode_str = *opt;
        } else {
            mode_str = "auto";
        }
    }

    if (mode_str == "off" || mode_str == "none" || mode_str == "0") {
        return;
    }
    const bool is_auto = (mode_str == "auto");
    if (is_auto && (V < 32768u || D < 512u)) {
        return;
    }

    const FastLmHeadMode mode = parse_fast_lmhead_mode(mode_str);
    if (mode == FastLmHeadMode::Off) return;

    id flm_lib = MetalContext::load_embedded_library(ctx_.device(), "fast_lmhead_m30.metallib");
    if (!flm_lib) return;

    // Build universal row-reader spec (works identically for Q4/Tile288, BF16/F16/F32, FP8, MLX-Q8/Q6, and all GGUFs!).
    FastLmHeadUniversalSpec uspec{};
    uspec.model_tag = plan_.arch;
    uspec.fingerprint_salt = build_model_files_salt(model_path) +
                             "|arch=" + plan_.arch +
                             "|head=" + plan_.lm_head +
                             "|q=" + quant_kind_name(lm_head_.quant) +
                             "|lossy=" + std::to_string(allow_lossy_q4_ ? 1 : 0) +
                             "|nplus1=" + std::to_string(plan_.norm_kind == NormKind::RMS_PLUS_ONE ? 1 : 0);
    uspec.V = V;
    uspec.D = D;
    uspec.final_norm_gamma.resize(D, 1.0f);
    if (final_norm_.valid() && final_norm_.host_ptr) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(final_norm_.host_ptr);
        const bool plus1 = (plan_.norm_kind == NormKind::RMS_PLUS_ONE);
        for (uint32_t d = 0u; d < D; ++d) {
            const float g = bf16_bits_to_f32(bp[d]);
            uspec.final_norm_gamma[d] = plus1 ? (1.0f + g) : g;
        }
    }
    uspec.lm_head_reader = [this](uint32_t r0, uint32_t rc, float* dst) -> bool {
        return dequant_mat_rows_f32(lm_head_, r0, rc, dst);
    };

    // Weight-only residual covariance from the last layer's output projections.
    if (!layers_.empty()) {
        const LayerWeights& last = layers_.back();
        if (last.mlp_down.valid() && last.mlp_down.out_dim == D) {
            uspec.cov_mats.push_back(FastLmHeadUniversalSpec::CovMat{
                D, last.mlp_down.in_dim, 1.0f,
                [this, m = &last.mlp_down](uint32_t r0, uint32_t rc, float* dst) -> bool {
                    return dequant_mat_rows_f32(*m, r0, rc, dst);
                }
            });
        }
        const MatRef* mix_out = (last.plan.mixer == SeqMixerKind::SHORT_CONV)
            ? &last.conv_out_proj
            : ((last.plan.mixer == SeqMixerKind::GATED_DELTA_NET) ? &last.gdn_out_proj : &last.o_proj);
        if (mix_out->valid() && mix_out->out_dim == D) {
            uspec.cov_mats.push_back(FastLmHeadUniversalSpec::CovMat{
                D, mix_out->in_dim, 1.0f,
                [this, m = mix_out](uint32_t r0, uint32_t rc, float* dst) -> bool {
                    return dequant_mat_rows_f32(*m, r0, rc, dst);
                }
            });
        }
    }

    if (!fast_lmhead_cache_.open_or_build_universal(ctx_.device(), uspec, mode, cfg_.fast_lmhead_cache_dir)) {
        return;
    }

    const uint32_t def_k = (V >= 16384u)
        ? std::min(V, fast_lmhead_default_k(mode, D))
        : std::min(V, std::max<uint32_t>(64u, V / 2u));
    const uint32_t max_m = std::max<uint32_t>(65u, static_cast<uint32_t>(kMaxBatchSeqs));
    if (!fast_lmhead_enc_.init_with_library(ctx_.device(), flm_lib, V, D, max_m,
                                            fast_lmhead_cache_.view().r, std::max(def_k, 4096u))) {
        fast_lmhead_cache_.release();
        return;
    }

    if (lm_head_.is_q4_native()) {
        fast_lmhead_native_.W = lm_head_.w;
        fast_lmhead_native_.S = lm_head_.s;
        fast_lmhead_native_.B = lm_head_.b;
        fast_lmhead_native_.tile = lm_head_.tile;
        fast_lmhead_native_.V = V;
        fast_lmhead_native_.D = D;
        fast_lmhead_native_.tile_is_272 = false;
        fast_lmhead_native_.prefer_tile = lm_head_.has_tile288_any_n();
    }

    fast_lmhead_k_    = def_k;
    fast_lmhead_mode_ = mode;
}

void BlockGraphModel::encode_fast_lmhead_argmax(id enc_id, id x_buf, size_t x_off, uint32_t M,
                                                id out_argmax_buf, size_t out_argmax_off) const {
    if (lm_head_.is_q4_native() && fast_lmhead_native_.valid()) {
        fast_lmhead_enc_.encode_argmax(
            enc_id, fast_lmhead_cache_.view(), fast_lmhead_native_,
            x_buf, x_off, M, out_argmax_buf, out_argmax_off, nil, 0u, fast_lmhead_k_, /*x_is_f32=*/false);
    } else {
        fast_lmhead_enc_.encode_argmax_custom_s2(
            enc_id, fast_lmhead_cache_.view(), x_buf, x_off, M,
            [this](id cb_enc, id xf16, size_t xoff, id cids, id cvals, uint32_t cb_M, uint32_t K_sh) {
                lin_exec_.encode_s2_gather(cb_enc, lm_head_, xf16, xoff, cb_M,
                                           cids, 0u, cvals, 0u, K_sh, plan_.final_logit_softcap);
            },
            out_argmax_buf, out_argmax_off, nil, 0u, fast_lmhead_k_, /*x_is_f32=*/false);
    }
    ++fast_lmhead_calls_;
}

void BlockGraphModel::reset() {
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    df_gdn_rb_active_ = false;
    df_gdn_rb_full_accept_ = false;
    df_pending_gdn_rb_tokens_ = 0;
    gdn_wy_pending_commit_ = false;
    gdn_wy_pending_len_ = 0u;
    gdn_wy_slot_ = 0u;
    df_conv_rb_active_ = false;
    df_pending_conv_rb_tokens_ = 0;
    df_owner_seq_ = kDefaultSeq;
    reset_dflash_ring(0, /*invalidate_history=*/true);
    prefill_cancelled_ = false;
    max_spec_tokens_ = 0;
    invalidate_quest_bounds(0);
    if (pld_enabled_) suffix_cache_.begin_turn();
    for (int s = 0; s < kTotalSeqSlots; ++s) {
        seqs_[s].pos = 0;
        seqs_[s].rope_delta = 0;
        seqs_[s].image_hashes.clear();
        seqs_[s].img_sig = 0ull;
        kv_pool_.release_pages(seqs_[s].kv_pages);
        seqs_[s].synced_pt.clear();
        seqs_[s].tokens.clear();
        seqs_[s].suffix_cursor.reset();
        seqs_[s].last_spec_acc = 0;
        seqs_[s].in_use = (s == kDefaultSeq);
    }

    if (num_conv_layers_ > 0 || num_gdn_layers_ > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < plan_.num_layers; ++i) {
                const LayerState& st = states_[static_cast<size_t>(i)];
                if (st.conv_state != nil) {
                    [blit fillBuffer:(id<MTLBuffer>)st.conv_state range:NSMakeRange(0, [(id<MTLBuffer>)st.conv_state length]) value:0];
                }
                if (st.gdn_conv_state != nil) {
                    [blit fillBuffer:(id<MTLBuffer>)st.gdn_conv_state range:NSMakeRange(0, [(id<MTLBuffer>)st.gdn_conv_state length]) value:0];
                }
                if (st.gdn_ssm_state != nil) {
                    [blit fillBuffer:(id<MTLBuffer>)st.gdn_ssm_state range:NSMakeRange(0, [(id<MTLBuffer>)st.gdn_ssm_state length]) value:0];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "block_graph reset");
        }
    }
    if (kv_pool_.total_token_capacity() > 8192u && ram_snapshots_.empty()) {
        trim_empty_kv_slabs(1u);
    }
}

bool BlockGraphModel::rewind_to(int target_pos) {
    return rewind_seq(kDefaultSeq, target_pos);
}

Model::SeqId BlockGraphModel::alloc_seq() {
    ensure_gdn_multi_slot();
    for (int s = 1; s < kTotalSeqSlots; ++s) {
        if (!seqs_[s].in_use) {
            seqs_[s].in_use = true;
            seqs_[s].pos = 0;
            seqs_[s].rope_delta = 0;
            seqs_[s].image_hashes.clear();
            seqs_[s].img_sig = 0ull;
            seqs_[s].kv_pages.clear();
            seqs_[s].synced_pt.clear();
            seqs_[s].tokens.clear();
            seqs_[s].suffix_cursor.reset();
            seqs_[s].last_spec_acc = 0;
            clear_conv_state_slot(s);
            return s;
        }
    }
    return kInvalidSeq;
}

Model::SeqId BlockGraphModel::fork_seq(SeqId src_seq) {
    if (!valid_active_seq(src_seq)) return kInvalidSeq;
    if (src_seq == df_owner_seq_) flush_pending_spec_state();
    ensure_gdn_multi_slot();
    SeqId dst = kInvalidSeq;
    for (int s = 1; s < kTotalSeqSlots; ++s) {
        if (!seqs_[s].in_use) {
            dst = s;
            break;
        }
    }
    if (dst == kInvalidSeq) return kInvalidSeq;

    const SeqSlot& src = seqs_[src_seq];
    SeqSlot& out = seqs_[dst];
    out.in_use = true;
    out.pos = src.pos;
    out.rope_delta = src.rope_delta;
    out.image_hashes = src.image_hashes;
    out.img_sig = src.img_sig;
    out.kv_pages = src.kv_pages;
    out.synced_pt.clear();
    out.tokens = src.tokens;
    out.suffix_cursor = src.suffix_cursor;
    out.last_spec_acc = src.last_spec_acc;
    if (num_attn_layers_ > 0) {
        kv_pool_.retain_pages(out.kv_pages);
        sync_page_table_gpu(dst, 0u);
    }
    if (num_conv_layers_ > 0 || num_gdn_layers_ > 0) {
        if (src.pos > 0) {
            copy_conv_state_slot(src_seq, dst);
        } else {
            clear_conv_state_slot(dst);
        }
    }
    return dst;
}

void BlockGraphModel::free_seq(SeqId seq) {
    if (seq <= kDefaultSeq || seq >= kTotalSeqSlots || !seqs_[seq].in_use) return;
    if (seq == df_owner_seq_) {
        flush_pending_spec_state();
        reset_dflash_ring(0, /*invalidate_history=*/true);
        df_owner_seq_ = kDefaultSeq;
    }
    if (seq == quest_owner_seq_) invalidate_quest_bounds(0);
    kv_pool_.release_pages(seqs_[seq].kv_pages);
    seqs_[seq].synced_pt.clear();
    seqs_[seq].tokens.clear();
    seqs_[seq].suffix_cursor.reset();
    seqs_[seq].last_spec_acc = 0;
    seqs_[seq].pos = 0;
    seqs_[seq].rope_delta = 0;
    seqs_[seq].image_hashes.clear();
    seqs_[seq].img_sig = 0ull;
    seqs_[seq].in_use = false;
    if (kv_pool_.total_token_capacity() > 8192u && ram_snapshots_.empty()) {
        bool any_live = false;
        for (int s = 0; s < kTotalSeqSlots; ++s) {
            if (seqs_[s].in_use && seqs_[s].pos > 0) { any_live = true; break; }
        }
        if (!any_live) trim_empty_kv_slabs(1u);
    }
}

void BlockGraphModel::reset_seq(SeqId seq) {
    if (!valid_active_seq(seq)) return;
    if (seq == df_owner_seq_) {
        df_pending_commit_ = 0;
        df_pending_pos_ = 0;
        df_gdn_rb_active_ = false;
        df_gdn_rb_full_accept_ = false;
        df_pending_gdn_rb_tokens_ = 0;
        gdn_wy_pending_commit_ = false;
        gdn_wy_pending_len_ = 0u;
        gdn_wy_slot_ = 0u;
        df_conv_rb_active_ = false;
        df_pending_conv_rb_tokens_ = 0;
        reset_dflash_ring(0, /*invalidate_history=*/true);
    }
    if (seq == quest_owner_seq_) invalidate_quest_bounds(0);
    seqs_[seq].pos = 0;
    seqs_[seq].rope_delta = 0;
    seqs_[seq].image_hashes.clear();
    seqs_[seq].img_sig = 0ull;
    kv_pool_.release_pages(seqs_[seq].kv_pages);
    seqs_[seq].synced_pt.clear();
    seqs_[seq].tokens.clear();
    seqs_[seq].suffix_cursor.reset();
    seqs_[seq].last_spec_acc = 0;
    clear_conv_state_slot(seq);
    if (seq == kDefaultSeq) prefill_cancelled_ = false;
}

int BlockGraphModel::seq_position(SeqId seq) const {
    return valid_active_seq(seq) ? seqs_[seq].pos : -1;
}

bool BlockGraphModel::rewind_seq(SeqId seq, int target_pos) {
    if (!valid_active_seq(seq)) return false;
    if (seq == df_owner_seq_) flush_pending_spec_state();
    SeqSlot& slot = seqs_[seq];
    if (target_pos == slot.pos) return true;
    if (target_pos < 0 || target_pos > slot.pos) return false;
    if (target_pos == 0) {
        reset_seq(seq);
        return true;
    }
    // Pure attention models (without MRoPE vision delta / image state) support exact O(1) KV rewind to any prefix position.
    if (num_conv_layers_ == 0 && num_gdn_layers_ == 0 &&
        slot.rope_delta == 0 && slot.img_sig == 0ull && slot.image_hashes.empty()) {
        const size_t keep_pages = (static_cast<size_t>(target_pos) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (keep_pages < slot.kv_pages.size()) {
            std::vector<uint32_t> drop(slot.kv_pages.begin() + static_cast<std::ptrdiff_t>(keep_pages),
                                       slot.kv_pages.end());
            slot.kv_pages.resize(keep_pages);
            kv_pool_.release_pages(drop);
            sync_page_table_gpu(seq, keep_pages);
        }
        slot.pos = target_pos;
        slot.suffix_cursor.reset();
        slot.last_spec_acc = 0;
        if (seq == quest_owner_seq_) invalidate_quest_bounds(target_pos / 32);
        if (slot.tokens.size() > static_cast<size_t>(target_pos)) {
            slot.tokens.resize(static_cast<size_t>(target_pos));
        }
        if (seq == kDefaultSeq) {
            prefill_cancelled_ = false;
        }
        if (seq == df_owner_seq_) {
            reset_dflash_ring(target_pos, /*invalidate_history=*/false);
        }
        return true;
    }
    // Recurrent (GDN / ShortConv) or MRoPE models: exact rewind is supported to any saved RAM snapshot at target_pos.
    std::vector<uint64_t> expected_prefix_imgs;
    if (!slot.image_hashes.empty() && plan_.image_token_id >= 0) {
        if (slot.tokens.size() < static_cast<size_t>(target_pos)) return false;
        if (target_pos > 0 && static_cast<size_t>(target_pos) < slot.tokens.size() &&
            slot.tokens[static_cast<size_t>(target_pos - 1)] == plan_.image_token_id &&
            slot.tokens[static_cast<size_t>(target_pos)] == plan_.image_token_id) {
            return false; // target_pos lands inside an image_pad span
        }
        size_t img_count = 0u;
        for (int k = 0; k < target_pos; ++k) {
            if (slot.tokens[static_cast<size_t>(k)] == plan_.image_token_id &&
                (k == 0 || slot.tokens[static_cast<size_t>(k - 1)] != plan_.image_token_id)) {
                ++img_count;
            }
        }
        if (img_count > slot.image_hashes.size()) return false;
        expected_prefix_imgs.assign(slot.image_hashes.begin(),
                                    slot.image_hashes.begin() + static_cast<std::ptrdiff_t>(img_count));
    }
    service_snapshot_pressure_and_volatility();
    auto invalidate_snap = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };
    const size_t total_rec_bytes = total_conv_state_bytes_ + total_gdn_state_bytes_;
    for (size_t i = ram_snapshots_.size(); i > 0u; --i) {
        RamSnapshot& snap = ram_snapshots_[i - 1u];
        if (!snap.valid || snap.position != target_pos) continue;
        if (!mi::state_bank::poll_capture_cb(snap.save_cb, [&]() { invalidate_snap(snap); })) continue;
        if (snap.tokens.size() != static_cast<size_t>(target_pos)) continue;
        if (snap.image_hashes != expected_prefix_imgs) continue;
        if (slot.tokens.size() >= static_cast<size_t>(target_pos) &&
            !std::equal(snap.tokens.begin(), snap.tokens.end(), slot.tokens.begin())) {
            continue;
        }
        const size_t keep_pages = (num_attn_layers_ > 0)
            ? ((static_cast<size_t>(target_pos) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT)
            : 0u;
        if (num_attn_layers_ > 0 && snap.page_slots.size() < keep_pages) continue;
        if (!mi::state_bank::wait_and_pin_candidate(snap.save_cb, snap.conv_buf, [&]() { invalidate_snap(snap); })) {
            continue;
        }
        if (total_rec_bytes > 0u && snap.conv_buf != nil) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t off = 0;
                for (int l = 0; l < plan_.num_layers; ++l) {
                    const LayerState& st = states_[static_cast<size_t>(l)];
                    if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                        const NSUInteger dst_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.conv_slot_stride_bytes);
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.conv_buf
                                sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)st.conv_state
                           destinationOffset:dst_off
                                        size:st.conv_state_bytes];
                        off += st.conv_state_bytes;
                    }
                    if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                        const NSUInteger dst_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_conv_slot_stride_bytes);
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.conv_buf
                                sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)st.gdn_conv_state
                           destinationOffset:dst_off
                                        size:st.gdn_conv_state_bytes];
                        off += st.gdn_conv_state_bytes;
                    }
                    if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                        const NSUInteger dst_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_ssm_slot_stride_bytes);
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.conv_buf
                                sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)st.gdn_ssm_state
                           destinationOffset:dst_off
                                        size:st.gdn_ssm_state_bytes];
                        off += st.gdn_ssm_state_bytes;
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                    if (snap.pin_priority < 2) mi::state_bank::mark_buffer_volatile(snap.conv_buf);
                    return false;
                }
            }
            if (snap.pin_priority < 2) mi::state_bank::mark_buffer_volatile(snap.conv_buf);
        }
        snap.last_used_seq = ++ram_snap_seq_;
        kv_pool_.release_pages(slot.kv_pages);
        if (num_attn_layers_ > 0) {
            slot.kv_pages.assign(snap.page_slots.begin(), snap.page_slots.begin() + static_cast<std::ptrdiff_t>(keep_pages));
            kv_pool_.retain_pages(slot.kv_pages);
            slot.synced_pt.clear();
            sync_page_table_gpu(seq, 0u);
        }
        slot.pos = target_pos;
        slot.rope_delta = snap.rope_delta;
        slot.image_hashes = snap.image_hashes;
        slot.img_sig = compute_img_sig_blk(snap.image_hashes);
        slot.tokens = snap.tokens;
        slot.suffix_cursor.reset();
        slot.last_spec_acc = 0;
        if (seq == quest_owner_seq_) invalidate_quest_bounds(target_pos / 32);
        if (seq == kDefaultSeq) {
            prefill_cancelled_ = false;
        }
        if (seq == df_owner_seq_) {
            reset_dflash_ring(target_pos, /*invalidate_history=*/true);
        }
        return true;
    }
    return false;
}

int BlockGraphModel::attach_cached_prefix(SeqId seq, const std::vector<int>& tokens, bool allow_exact) {
    if (!valid_active_seq(seq) || tokens.empty()) return 0;
    flush_pending_spec_state();
    const size_t max_match = allow_exact ? tokens.size() : (tokens.size() > 1u ? tokens.size() - 1u : 0u);
    if (max_match == 0u) return 0;

    service_snapshot_pressure_and_volatility();
    auto invalidate_snap = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };

    enum class MatchKind : uint8_t { NONE = 0, LIVE_SEQ = 1, RAM_SNAP = 2, RADIX = 3 };
    MatchKind best_kind = MatchKind::NONE;
    size_t best_len = 0u;
    int best_src = -1;
    std::vector<uint32_t> radix_slots;

    const bool has_recurrent = (num_conv_layers_ > 0 || num_gdn_layers_ > 0);
    const size_t total_rec_bytes = total_conv_state_bytes_ + total_gdn_state_bytes_;

    // 1. Live active sequences (zero-copy COW for pure attention; exact-pos COW + recurrent blit for hybrid conv/GDN)
    for (int other = 0; other < kTotalSeqSlots; ++other) {
        if (other == seq || !seqs_[other].in_use || seqs_[other].pos <= 0 ||
            seqs_[other].rope_delta != 0 || seqs_[other].img_sig != 0ull || !seqs_[other].image_hashes.empty()) {
            continue;
        }
        const SeqSlot& os = seqs_[other];
        if (os.tokens.size() != static_cast<size_t>(os.pos)) continue;
        const size_t lim = std::min(os.tokens.size(), max_match);
        size_t lcp = 0u;
        while (lcp < lim && os.tokens[lcp] == tokens[lcp]) ++lcp;
        if (!has_recurrent) {
            if (lcp > best_len) {
                best_len = lcp;
                best_kind = MatchKind::LIVE_SEQ;
                best_src = other;
            }
        } else {
            if (lcp == os.tokens.size() && lcp > best_len) {
                best_len = lcp;
                best_kind = MatchKind::LIVE_SEQ;
                best_src = other;
            }
        }
    }

    // 2. RAM snapshots (exact-pos for hybrid conv/GDN; any prefix for pure attention)
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.valid || s.rope_delta != 0 || !s.image_hashes.empty()) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_snap(s); })) continue;
        if (s.position <= 0 || s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t lim = std::min(s.tokens.size(), max_match);
        size_t lcp = 0u;
        while (lcp < lim && s.tokens[lcp] == tokens[lcp]) ++lcp;
        if (!has_recurrent) {
            if (lcp > best_len) {
                best_len = lcp;
                best_kind = MatchKind::RAM_SNAP;
                best_src = static_cast<int>(i);
            }
        } else {
            if (lcp == s.tokens.size() && lcp > best_len) {
                best_len = lcp;
                best_kind = MatchKind::RAM_SNAP;
                best_src = static_cast<int>(i);
            }
        }
    }

    // 3. Sealed 32-token RadixKvPool blocks (pure attention only)
    if (!has_recurrent && num_attn_layers_ > 0 && max_match >= RadixKvPool::PAGE_TOK) {
        const size_t n_blocks = kv_pool_.match_radix_prefix(tokens.data(), max_match, radix_slots);
        const size_t r_len = n_blocks * RadixKvPool::PAGE_TOK;
        if (r_len > best_len) {
            best_len = r_len;
            best_kind = MatchKind::RADIX;
            best_src = 0;
        }
    }

    if (best_kind == MatchKind::NONE || best_len == 0u) return 0;

    SeqSlot& dst = seqs_[seq];
    const size_t keep_pages = (num_attn_layers_ > 0)
        ? ((best_len + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT)
        : 0u;

    if (best_kind == MatchKind::LIVE_SEQ) {
        const SeqSlot& src = seqs_[best_src];
        if (num_attn_layers_ > 0 && src.kv_pages.size() < keep_pages) return 0;
        if (has_recurrent) {
            copy_conv_state_slot(best_src, seq);
        }
        kv_pool_.release_pages(dst.kv_pages);
        if (num_attn_layers_ > 0) {
            dst.kv_pages.assign(src.kv_pages.begin(), src.kv_pages.begin() + static_cast<std::ptrdiff_t>(keep_pages));
            kv_pool_.retain_pages(dst.kv_pages);
            dst.synced_pt.clear();
            sync_page_table_gpu(seq, 0u);
        }
    } else if (best_kind == MatchKind::RAM_SNAP) {
        RamSnapshot& snap = ram_snapshots_[static_cast<size_t>(best_src)];
        if (num_attn_layers_ > 0 && snap.page_slots.size() < keep_pages) return 0;
        if (!mi::state_bank::wait_and_pin_candidate(snap.save_cb, snap.conv_buf, [&]() { invalidate_snap(snap); })) {
            return 0;
        }
        if (total_rec_bytes > 0u && snap.conv_buf != nil) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t off = 0;
                for (int i = 0; i < plan_.num_layers; ++i) {
                    const LayerState& st = states_[static_cast<size_t>(i)];
                    if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                        const NSUInteger dst_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.conv_slot_stride_bytes);
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.conv_buf
                                sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)st.conv_state
                           destinationOffset:dst_off
                                        size:st.conv_state_bytes];
                        off += st.conv_state_bytes;
                    }
                    if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                        const NSUInteger dst_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_conv_slot_stride_bytes);
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.conv_buf
                                sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)st.gdn_conv_state
                           destinationOffset:dst_off
                                        size:st.gdn_conv_state_bytes];
                        off += st.gdn_conv_state_bytes;
                    }
                    if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                        const NSUInteger dst_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_ssm_slot_stride_bytes);
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.conv_buf
                                sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)st.gdn_ssm_state
                           destinationOffset:dst_off
                                        size:st.gdn_ssm_state_bytes];
                        off += st.gdn_ssm_state_bytes;
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                    if (snap.pin_priority < 2) mi::state_bank::mark_buffer_volatile(snap.conv_buf);
                    return 0;
                }
            }
            if (snap.pin_priority < 2) mi::state_bank::mark_buffer_volatile(snap.conv_buf);
        }
        snap.last_used_seq = ++ram_snap_seq_;
        kv_pool_.release_pages(dst.kv_pages);
        if (num_attn_layers_ > 0) {
            dst.kv_pages.assign(snap.page_slots.begin(), snap.page_slots.begin() + static_cast<std::ptrdiff_t>(keep_pages));
            kv_pool_.retain_pages(dst.kv_pages);
            dst.synced_pt.clear();
            sync_page_table_gpu(seq, 0u);
        }
    } else {
        // RADIX
        kv_pool_.release_pages(dst.kv_pages);
        dst.kv_pages = std::move(radix_slots);
        kv_pool_.retain_pages(dst.kv_pages);
        dst.synced_pt.clear();
        sync_page_table_gpu(seq, 0u);
    }

    dst.pos = static_cast<int>(best_len);
    dst.rope_delta = 0;
    dst.image_hashes.clear();
    dst.img_sig = 0ull;
    dst.suffix_cursor.reset();
    dst.last_spec_acc = 0;
    if (seq == quest_owner_seq_) invalidate_quest_bounds(0);
    if (seq == df_owner_seq_) reset_dflash_ring(dst.pos, /*invalidate_history=*/true);
    dst.tokens.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(best_len));
    if (pld_enabled_) {
        suffix_cache_.ingest_restored_prefix(dst.tokens.data(), dst.tokens.size());
    }
    return dst.pos;
}

void BlockGraphModel::encode_gate_proj(id enc_id, const Q4MatRef& w, id x_buf, id y_buf, uint32_t M) const {
    if (!w.is_q4_native()) {
        lin_exec_.encode_linear(enc_id, w, x_buf, 0u, y_buf, 0u, M, /*add_res=*/false);
        return;
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (M <= 8u) {
        const BlockGateProjParamsHost gp{M, w.out_dim, w.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gate_gemv_];
        bind_buffers(enc, {w.w, w.s, w.b, x_buf, y_buf});
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 4u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const QmmParams qp{M, w.out_dim, w.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gate_smalln_];
        bind_buffers(enc, {w.w, w.s, w.b, x_buf, y_buf});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

void BlockGraphModel::encode_embeddings_and_l0_norm(id enc_id, uint32_t M,
                                                    const MultimodalChunkCtx* mm,
                                                    id hid_buf_override,
                                                    size_t embed_row_off) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    id hid_b = (hid_buf_override != nil) ? hid_buf_override : buf_hidden_;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
    if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
        const size_t src_off = embed_row_off * static_cast<size_t>(D) * sizeof(float);
        const BlockNormParamsHost np{M, D, plan_.norm_eps, 1u, plan_.embed_scale, 0u, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
        bind_buffers(enc, {{buf_embed_stage_, src_off}, hid_b, layers_[0].pre_mixer_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_embed_norm_f16_, D), 1, 1)];
        barrier(enc);
    } else {
        const size_t tid_off = embed_row_off * sizeof(uint32_t);
        const EmbedParams ep{M, D, V};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_gpu_];
        bind_buffers(enc, {embed_tokens_q4_.w, embed_tokens_q4_.s, embed_tokens_q4_.b, {buf_token_ids_, tid_off}, hid_b});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D / 8u, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D / 8u), 1, 1)];
        barrier(enc);

        if (mm != nullptr && mm->vis_count > 0u && pso_scatter_embeds_ != nil &&
            mm->vis_emb_buf != nil && mm->vis_row_buf != nil) {
            const BlockScatterEmbedParamsHost sp{mm->vis_count, D, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
            bind_buffers(enc, {mm->vis_emb_buf, mm->vis_row_buf, hid_b});
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D, mm->vis_count, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
            barrier(enc);
        }

        const uint32_t copy_flag = (plan_.embed_scale != 1.0f) ? 1u : 0u;
        const BlockNormParamsHost np{M, D, plan_.norm_eps, copy_flag, plan_.embed_scale, 0u, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
        bind_buffers(enc, {hid_b, hid_b, layers_[0].pre_mixer_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_embed_norm_f16_, D), 1, 1)];
        barrier(enc);
    }
}

bool BlockGraphModel::can_fuse_sk_reduce_norm(const MatRef& w, const LayerPlan& lp, uint32_t M, bool do_next) const noexcept {
    if (!do_next || plan_.norm_kind != NormKind::RMS_DIRECT || lp.residual != ResidualStyle::PRE_NORM) return false;
    if (pso_sk_reduce_norm_ == nil || buf_sk_part_ == nil) return false;
    if (M < 1u || M > 16u) return false;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    if (w.out_dim != D || w.in_dim < 6144u || w.k_blocks_override > 0u) return false;
    if (!w.is_q4_native() && M != 1u) return false;
    if (w.is_q4_native() && M >= 4u && !ctx_.supports_register_direct_lane()) return false;
    const uint32_t sk = (M == 1u) ? 2u : mi::linear_sk(w.in_dim);
    return static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(D) * sizeof(float) <=
           [(id<MTLBuffer>)buf_sk_part_ length];
}

void BlockGraphModel::encode_sk_reduce_norm(id enc_id, const MatRef& w, id x_buf, size_t x_off, id hid_buf,
                                            const TensorView& next_norm, uint32_t M) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D  = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t sk = (M == 1u) ? 2u : mi::linear_sk(w.in_dim);
    lin_exec_.encode_partials(enc, w, x_buf, x_off, buf_sk_part_, M, sk);
    barrier(enc);

    const QmmSkNormParams sp{M, D, w.in_dim, 1u, sk, plan_.norm_eps};
    id tfc_red_pso = (sk == 2u) ? pso_tfc_sk_red_norm_sk2_
                   : ((sk == tfc_sk_mlp_) ? pso_tfc_sk_red_norm_skm_ : nil);
    if (tfc_red_pso != nil && M >= 1u && M <= 16u && D <= 8192u && (D & 3u) == 0u) {
        const struct { uint32_t N; float eps; } nr{D, plan_.norm_eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)tfc_red_pso];
        bind_buffers(enc, {buf_sk_part_, hid_buf, next_norm, buf_normed_});
        [enc setBytes:&nr length:sizeof(nr) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        barrier(enc);
        return;
    }

    // Single-pass 1024-thread fused SK-reduce + residual + RMSNorm handles D <= 8192 in registers with 1 dispatch
    // and 1 barrier (saving 128 dispatches + 128 barriers per M=8 verify round vs 2-pass mt_p1/p2!).
    const bool prefer_1pass = (M == 1u) || (D <= 8192u && (D & 3u) == 0u &&
                                            blk_clamp_tg_width(pso_sk_reduce_norm_, 1024u) == 1024u);
    const uint32_t n_tiles = ((D & 3u) == 0u) ? ceil_div(D, 512u) : ceil_div(D, 128u);
    const bool use_mt = (!prefer_1pass) &&
                        (M >= 2u) &&
                        (pso_sk_reduce_norm_mt_p1_ != nil) &&
                        (pso_sk_reduce_norm_mt_p2_ != nil) &&
                        (buf_sk_part_sq_ != nil) &&
                        (static_cast<size_t>(M) * n_tiles * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part_sq_ length]);
    if (use_mt) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sk_reduce_norm_mt_p1_];
        bind_buffers(enc, {buf_sk_part_, hid_buf, buf_sk_part_sq_});
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sk_reduce_norm_mt_p2_];
        bind_buffers(enc, {hid_buf, next_norm, buf_sk_part_sq_, buf_normed_});
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);
        return;
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_sk_reduce_norm_];
    bind_buffers(enc, {buf_sk_part_, hid_buf, next_norm, buf_normed_});
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(blk_clamp_tg_width(pso_sk_reduce_norm_, 1024u), 1, 1)];
    barrier(enc);
}

void BlockGraphModel::encode_gdn_ab_proj(id enc_id, const LayerWeights& lw, id x_buf,
                                         id a_dst, id b_dst, uint32_t M) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const bool can_tfc = lw.gdn_in_a.is_q4_native() && lw.gdn_in_b.is_q4_native() &&
                         lw.gdn_in_a.w.buffer != nil && lw.gdn_in_b.w.buffer != nil &&
                         lw.gdn_in_a.out_dim == gdn_hv_ && lw.gdn_in_b.out_dim == gdn_hv_ &&
                         lw.gdn_in_a.in_dim == D && lw.gdn_in_b.in_dim == D;
    if (can_tfc && M <= 8u && pso_tfc_ab8_ != nil) {
        const QmmParams qp{M, gdn_hv_, D, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tfc_ab8_];
        bind_buffers(enc, {lw.gdn_in_a.w, lw.gdn_in_a.s, lw.gdn_in_a.b,
                           lw.gdn_in_b.w, lw.gdn_in_b.s, lw.gdn_in_b.b,
                           x_buf, a_dst, b_dst});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(gdn_hv_, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (can_tfc && M > 8u && pso_tfc_ab16_ != nil) {
        const QmmParams qp{M, gdn_hv_, D, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tfc_ab16_];
        bind_buffers(enc, {lw.gdn_in_a.w, lw.gdn_in_a.s, lw.gdn_in_a.b,
                           lw.gdn_in_b.w, lw.gdn_in_b.s, lw.gdn_in_b.b,
                           x_buf, a_dst, b_dst});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(gdn_hv_, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    lin_exec_.encode_linear(enc, lw.gdn_in_a, x_buf, 0, a_dst, 0, M, /*add_res=*/false);
    lin_exec_.encode_linear(enc, lw.gdn_in_b, x_buf, 0, b_dst, 0, M, /*add_res=*/false);
}

void BlockGraphModel::encode_layer_mixer_and_pre_mlp_norm(id enc_id, int l, SeqId seq,
                                                          uint32_t M, uint32_t start_pos,
                                                          const SpecVerifyCtx* spec,
                                                          const MultimodalChunkCtx* mm,
                                                          id hid_buf_override) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    id hid_b = (hid_buf_override != nil) ? hid_buf_override : buf_hidden_;
    const uint32_t D   = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(plan_.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(plan_.num_kv_heads);
    const uint32_t Dh  = static_cast<uint32_t>(plan_.head_dim);
    const uint32_t gqa = (Hkv > 0u) ? (Hq / Hkv) : 1u;
    const uint32_t qm  = kv_bits_to_quant_mode(static_cast<uint32_t>(kv_bits_));
    const float base_scale = (plan_.attn_scale_override > 0.0f)
        ? plan_.attn_scale_override
        : (1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1u, Dh))));
    const float scale_log2 = base_scale * 1.4426950408889634f;
    const uint32_t rope_kind_u32 = static_cast<uint32_t>(plan_.rope_kind);
    const size_t pt_off = seq_pt_byte_offset(seq);

    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    const LayerPlan& lp    = lw.plan;
    const LayerState& st   = states_[static_cast<size_t>(l)];

    if (lp.mixer == SeqMixerKind::SHORT_CONV) {
        lin_exec_.encode_linear(enc, lw.conv_in_proj, buf_normed_, 0, buf_bcx_, 0, M, /*add_res=*/false);
        barrier(enc);

        const BlockConvParamsHost cp{M, D, static_cast<uint32_t>(lp.conv_kernel_size), lw.conv_bias.valid() ? 1u : 0u};
        const BufferBinding bias_bind = lw.conv_bias.valid() ? BufferBinding(lw.conv_bias) : BufferBinding(buf_dummy_);
        const size_t cs_off = static_cast<size_t>(seq) * st.conv_slot_stride_bytes;
        if (spec != nullptr && spec->record_conv_tape && pso_conv_spec_ != nil &&
            st.conv_spec_saved != nil && st.conv_spec_uv_tape != nil) {
            const BlockConvSpecParamsHost csp{
                M, D, static_cast<uint32_t>(lp.conv_kernel_size), lw.conv_bias.valid() ? 1u : 0u,
                0u, 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_spec_];
            bind_buffers(enc, {buf_bcx_, lw.conv_weight, bias_bind, {st.conv_state, cs_off},
                               st.conv_spec_saved, st.conv_spec_uv_tape, buf_conv_out_f16_});
            [enc setBytes:&csp length:sizeof(csp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            lin_exec_.encode_linear(enc, lw.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, M, /*add_res=*/false);
            barrier(enc);
        } else if (M <= 64u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_seq_];
            bind_buffers(enc, {buf_bcx_, lw.conv_weight, bias_bind, {st.conv_state, cs_off}, buf_conv_out_f16_});
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            lin_exec_.encode_linear(enc, lw.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, M, /*add_res=*/false);
            barrier(enc);
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_prefill_];
            bind_buffers(enc, {buf_bcx_, lw.conv_weight, bias_bind, {st.conv_state, cs_off}, buf_conv_out_f16_});
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(D, 64u), ceil_div(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier(enc);

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_state_tail_];
            bind_buffers(enc, {buf_bcx_, {st.conv_state, cs_off}});
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            lin_exec_.encode_linear(enc, lw.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, M, /*add_res=*/false);
            barrier(enc);
        }
    } else if (lp.mixer == SeqMixerKind::GATED_DELTA_NET) {
        const size_t cs_off = static_cast<size_t>(seq) * st.gdn_conv_slot_stride_bytes;
        const size_t ss_off = static_cast<size_t>(seq) * st.gdn_ssm_slot_stride_bytes;
        const int gi = (l >= 0 && static_cast<size_t>(l) < gdn_layer_idx_.size()) ? gdn_layer_idx_[static_cast<size_t>(l)] : -1;
        const bool use_tree_wy = (spec != nullptr && spec->use_gdn_tree_wy && gdn_exec_.has_tree_wy() &&
                                  gi >= 0 && M >= 1u && M <= 8u &&
                                  buf_gdn_wy_qkv_[0] != nil && buf_gdn_wy_k_[0] != nil &&
                                  buf_gdn_wy_u_[0] != nil && buf_gdn_wy_gamma_[0] != nil);

        if (use_tree_wy) {
            const uint32_t cur_s  = spec->gdn_wy_cur_slot & 1u;
            const uint32_t prev_s = spec->gdn_wy_prev_slot & 1u;
            const size_t qkv_off  = static_cast<size_t>(gi) * gdn_wy_qkv_stride_;
            const size_t k_off    = static_cast<size_t>(gi) * gdn_wy_k_stride_;
            const size_t u_off    = static_cast<size_t>(gi) * gdn_wy_u_stride_;
            const size_t g_off    = static_cast<size_t>(gi) * gdn_wy_g_stride_;

            lin_exec_.encode_linear(enc, lw.gdn_in_qkv, buf_normed_, 0, buf_gdn_wy_qkv_[cur_s], qkv_off, M, /*add_res=*/false);
            lin_exec_.encode_linear(enc, lw.gdn_in_z,   buf_normed_, 0, buf_gdn_z_, 0, M, /*add_res=*/false);
            encode_gdn_ab_proj(enc, lw, buf_normed_, buf_gdn_a_, buf_gdn_b_, M);
            barrier(enc);

            const bool fold = spec->gdn_wy_fold_commit && spec->gdn_wy_fold_len > 0u;
            GdnPrevConvParamsHost prev_cp{};
            prev_cp.prev_len = fold ? std::min<uint32_t>(spec->gdn_wy_fold_len, 8u) : 0u;
            for (uint32_t j = 0u; j < prev_cp.prev_len; ++j) prev_cp.prev_path[j] = spec->gdn_wy_fold_path[j];

            const bool use_buf_p = spec->gdn_tree_wy_use_buf && buf_gdn_tree_params_ != nil && buf_gdn_tree_wy_params_ != nil;
            gdn_exec_.encode_prework_tree(
                enc, buf_gdn_wy_qkv_[cur_s], qkv_off, lw.gdn_conv1d_w,
                st.gdn_conv_state, cs_off,
                buf_gdn_qkvc_, buf_gdn_q_, buf_gdn_wy_k_[cur_s], k_off,
                buf_gdn_a_, buf_gdn_b_, lw.gdn_a_log, lw.gdn_dt_bias,
                buf_gdn_g_, buf_gdn_beta_, M, plan_.norm_eps,
                use_buf_p ? nullptr : &spec->gdn_tp,
                use_buf_p ? buf_gdn_tree_params_ : nil, 0u,
                fold, fold ? buf_gdn_wy_qkv_[prev_s] : nil, fold ? qkv_off : 0u,
                fold ? &prev_cp : nullptr);
            barrier(enc);

            GdnFusedCommitParamsHost fcp{};
            fcp.prev_len = prev_cp.prev_len;
            fcp.sr_salt  = fold ? gdn_sr_salt(spec->gdn_wy_fold_pos, l) : 0u;
            fcp.norm_eps = plan_.norm_eps;
            for (uint32_t j = 0u; j < fcp.prev_len; ++j) fcp.prev_path[j] = spec->gdn_wy_fold_path[j];

            gdn_exec_.encode_tree_wy_verify_norm_m8(
                enc, buf_gdn_q_, buf_gdn_wy_k_[cur_s], k_off, buf_gdn_qkvc_,
                buf_gdn_g_, buf_gdn_beta_, st.gdn_ssm_state, ss_off,
                buf_gdn_z_, lw.gdn_norm, buf_gdn_out_f16_,
                use_buf_p ? nullptr : &spec->gdn_wyp,
                use_buf_p ? buf_gdn_tree_wy_params_ : nil, 0u,
                buf_gdn_wy_u_[cur_s], u_off, buf_gdn_wy_gamma_[cur_s], g_off,
                fold,
                fold ? buf_gdn_wy_k_[prev_s] : buf_dummy_, fold ? k_off : 0u,
                fold ? buf_gdn_wy_u_[prev_s] : buf_dummy_, fold ? u_off : 0u,
                fold ? buf_gdn_wy_gamma_[prev_s] : buf_dummy_, fold ? g_off : 0u,
                fcp);
            barrier(enc);

            if (can_fuse_sk_reduce_norm(lw.gdn_out_proj, lp, M, /*do_next=*/true)) {
                encode_sk_reduce_norm(enc, lw.gdn_out_proj, buf_gdn_out_f16_, 0u, hid_b, lw.pre_mlp_norm, M);
                return;
            }
            id gdn_sk = (M == 1u && lw.gdn_out_proj.has_tile288() && D >= 4096u) ? nil : buf_sk_part_;
            const bool did_sk_bar = lin_exec_.encode_linear(
                enc, lw.gdn_out_proj, buf_gdn_out_f16_, 0, buf_branch_out_, 0, M,
                /*add_res=*/false, gdn_sk, D);
            if (!did_sk_bar) barrier(enc);
        } else {
        lin_exec_.encode_linear(enc, lw.gdn_in_qkv, buf_normed_, 0, buf_gdn_qkv_, 0, M, /*add_res=*/false);
        lin_exec_.encode_linear(enc, lw.gdn_in_z,   buf_normed_, 0, buf_gdn_z_,   0, M, /*add_res=*/false);
        encode_gdn_ab_proj(enc, lw, buf_normed_, buf_gdn_a_, buf_gdn_b_, M);
        barrier(enc);

        const bool rec_tape = (spec != nullptr && spec->record_gdn_tape &&
                               st.gdn_spec_conv_saved != nil && st.gdn_spec_ssm_saved != nil &&
                               st.gdn_spec_qkv_tape != nil && st.gdn_spec_a_tape != nil && st.gdn_spec_b_tape != nil);
        const bool use_wy_prefill = (!rec_tape) && (M >= 128u) &&
                                    (gdn_dk_ == 128u && gdn_dv_ == 128u) &&
                                    (gdn_exec_.pso_wy_factor() != nil && gdn_exec_.pso_wy_rec() != nil);
        const bool use_gdn_f16 = use_wy_prefill && (!gdn_state_f32_);

        // When rec_tape is active: save ONLY tiny conv state + qkv/a/b tapes concurrently with encode_prework
        // (zero 75.5 MiB SSM copy — encode_recurrence writes post-M SSM into gdn_spec_ssm_saved, keeping gdn_ssm_state untouched!).
        if (rec_tape) {
            auto copy_u32 = [&](id src_b, size_t src_o, id dst_b, size_t dst_o, size_t bytes) {
                const uint32_t n_f32 = static_cast<uint32_t>(bytes / sizeof(float));
                if (n_f32 == 0u) return;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
                bind_buffers(enc, {{src_b, src_o}, {dst_b, dst_o}});
                [enc setBytes:&n_f32 length:sizeof(n_f32) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n_f32, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, n_f32), 1, 1)];
            };
            copy_u32(st.gdn_conv_state, cs_off, st.gdn_spec_conv_saved, 0u, st.gdn_conv_state_bytes);
            copy_u32(buf_gdn_qkv_, 0u, st.gdn_spec_qkv_tape, 0u, static_cast<size_t>(M) * gdn_conv_dim_ * sizeof(float));
            copy_u32(buf_gdn_a_,   0u, st.gdn_spec_a_tape,   0u, static_cast<size_t>(M) * gdn_hv_ * sizeof(float));
            copy_u32(buf_gdn_b_,   0u, st.gdn_spec_b_tape,   0u, static_cast<size_t>(M) * gdn_hv_ * sizeof(float));
        }

        gdn_exec_.encode_prework(enc, buf_gdn_qkv_, lw.gdn_conv1d_w, st.gdn_conv_state,
                                 buf_gdn_qkvc_, buf_gdn_q_, buf_gdn_k_, buf_gdn_a_, buf_gdn_b_,
                                 lw.gdn_a_log, lw.gdn_dt_bias, buf_gdn_g_, buf_gdn_beta_,
                                 M, plan_.norm_eps, use_gdn_f16, cs_off);
        barrier(enc);

        gdn_exec_.encode_conv_update(enc, buf_gdn_qkv_, st.gdn_conv_state, M, cs_off);
        if (use_wy_prefill) {
            const uint32_t num_chunks = ceil_div(M, 64u);
            ensure_gdn_wy_scratch(num_chunks);
            const uint32_t sr_salt = gdn_sr_salt(start_pos, l);
            const size_t wy_v_off = gdn_state_f32_
                ? (static_cast<size_t>(2u) * gdn_hk_ * gdn_dk_ * sizeof(float))
                : 0u;
            gdn_exec_.encode_wy_factor(enc, buf_gdn_q_, buf_gdn_k_, buf_gdn_qkvc_, wy_v_off,
                                       buf_gdn_g_, buf_gdn_beta_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_W_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_Utilde_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_M_,
                                       buf_gdn_wy_scratch_, gdn_wy_off_decay_,
                                       M, sr_salt);
            barrier(enc);
            gdn_exec_.encode_wy_recurrence(enc, buf_gdn_q_, buf_gdn_k_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_W_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_Utilde_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_M_,
                                           buf_gdn_wy_scratch_, gdn_wy_off_decay_,
                                           st.gdn_ssm_state, buf_gdn_y_, 0u, st.gdn_ssm_state,
                                           M, sr_salt, 0u, ss_off, ss_off);
            barrier(enc);
        } else {
            gdn_exec_.encode_recurrence(enc, buf_gdn_q_, buf_gdn_k_, buf_gdn_qkvc_,
                                        buf_gdn_g_, buf_gdn_beta_,
                                        st.gdn_ssm_state,
                                        rec_tape ? st.gdn_spec_ssm_saved : st.gdn_ssm_state,
                                        buf_gdn_y_, 0u, M, /*use_f16=*/false,
                                        ss_off, rec_tape ? 0u : ss_off);
            barrier(enc);
        }

        gdn_exec_.encode_gated_norm(enc, buf_gdn_y_, 0u, buf_gdn_z_, lw.gdn_norm,
                                    buf_gdn_out_f16_, M, plan_.norm_eps, use_gdn_f16);
        barrier(enc);

        if (can_fuse_sk_reduce_norm(lw.gdn_out_proj, lp, M, /*do_next=*/true)) {
            encode_sk_reduce_norm(enc, lw.gdn_out_proj, buf_gdn_out_f16_, 0u, hid_b, lw.pre_mlp_norm, M);
            return;
        }
        id gdn_sk = (M == 1u && lw.gdn_out_proj.has_tile288() && D >= 4096u) ? nil : buf_sk_part_;
        const bool did_sk_bar = lin_exec_.encode_linear(
            enc, lw.gdn_out_proj, buf_gdn_out_f16_, 0, buf_branch_out_, 0, M,
            /*add_res=*/false, gdn_sk, D);
        if (!did_sk_bar) barrier(enc);
        }
    } else {
        const bool is_sliding = (lp.mixer == SeqMixerKind::SLIDING_ATTENTION && lp.sliding_window > 0);
        const bool has_out_gate = lp.has_attn_output_gate && pso_q_gate_prep_ != nil &&
                                  buf_q_gate_raw_ != nil && buf_attn_gate_f32_ != nil;
        lin_exec_.encode_linear(enc, lw.q_proj, buf_normed_, 0, has_out_gate ? buf_q_gate_raw_ : buf_q_f32_, 0, M, /*add_res=*/false);
        lin_exec_.encode_linear(enc, lw.k_proj, buf_normed_, 0, buf_k_f32_, 0, M, /*add_res=*/false);
        lin_exec_.encode_linear(enc, lw.v_proj, buf_normed_, 0, buf_v_f32_, 0, M, /*add_res=*/false);
        if (lp.has_attn_scalar_gate) {
            encode_gate_proj(enc, lw.attn_gate_proj, buf_normed_, buf_gate_f32_, M);
        }
        barrier(enc);

        const float neg_log2_theta = static_cast<float>(-std::log2(lp.rope_theta));
        const uint32_t prep_flags = (lp.has_qk_norm ? 1u : 0u) | (lp.has_qkv_bias ? 2u : 0u) |
                                    (plan_.mrope_interleaved ? 4u : 0u);
        const BufferBinding qn_b = lp.has_qk_norm  ? BufferBinding(lw.q_norm) : BufferBinding(buf_dummy_);
        const BufferBinding kn_b = lp.has_qk_norm  ? BufferBinding(lw.k_norm) : BufferBinding(buf_dummy_);
        const BufferBinding qb_b = lp.has_qkv_bias ? BufferBinding(lw.q_bias) : BufferBinding(buf_dummy_);
        const BufferBinding kb_b = lp.has_qkv_bias ? BufferBinding(lw.k_bias) : BufferBinding(buf_dummy_);
        const BufferBinding vb_b = lp.has_qkv_bias ? BufferBinding(lw.v_bias) : BufferBinding(buf_dummy_);

        const bool is_tree = (spec != nullptr && spec->is_tree &&
                              (spec->dag_masks != nullptr || spec->dag_masks_buf != nil) &&
                              pso_kv_prep_tree_ != nil && buf_spec_tree_pos_ != nil);
        const bool use_mrope = (!is_tree && mm != nullptr && mm->pos3d_buf != nil && pso_kv_prep_ex_ != nil);
        const int32_t rope_off = static_cast<int32_t>(seqs_[seq].rope_delta);
        const bool need_q_ex  = !has_out_gate && (use_mrope || rope_off != 0) && pso_q_prep_ex_ != nil;
        const bool need_kv_ex = use_mrope || (rope_off != 0 && pso_kv_prep_ex_ != nil);

        if (has_out_gate) {
            const uint32_t pos_mode = use_mrope ? 1u : (is_tree ? 2u : 0u);
            const BufferBinding pos_b = use_mrope
                ? BufferBinding{mm->pos3d_buf, mm->pos3d_off}
                : (is_tree ? BufferBinding(buf_spec_tree_pos_) : BufferBinding(buf_dummy_));
            const BlockQGatePrepParamsHost qgp{
                M, Hq, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags, pos_mode,
                plan_.norm_eps, neg_log2_theta, rope_off,
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[0])),
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[1])),
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[2])),
                0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_gate_prep_];
            bind_buffers(enc, {buf_q_gate_raw_, qn_b, buf_q_f32_, buf_attn_gate_f32_, pos_b});
            [enc setBytes:&qgp length:sizeof(qgp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (need_q_ex) {
            const uint32_t pos_mode = use_mrope ? 1u : (is_tree ? 2u : 0u);
            const BufferBinding pos_b = use_mrope
                ? BufferBinding{mm->pos3d_buf, mm->pos3d_off}
                : (is_tree ? BufferBinding(buf_spec_tree_pos_) : BufferBinding(buf_dummy_));
            const BlockQGatePrepParamsHost qep{
                M, Hq, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags, pos_mode,
                plan_.norm_eps, neg_log2_theta, rope_off,
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[0])),
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[1])),
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[2])),
                0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_prep_ex_];
            bind_buffers(enc, {buf_q_f32_, qn_b, qb_b, pos_b});
            [enc setBytes:&qep length:sizeof(qep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (is_tree) {
            const BlockAttnPrepParamsHost qp{
                M, Hq, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags & 3u,
                plan_.norm_eps, neg_log2_theta, 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_prep_batch_];
            bind_buffers(enc, {buf_q_f32_, qn_b, qb_b, buf_spec_tree_pos_});
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            const BlockAttnPrepParamsHost qp{
                M, Hq, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags & 3u,
                plan_.norm_eps, neg_log2_theta, 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_prep_];
            bind_buffers(enc, {buf_q_f32_, qn_b, qb_b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        use_kv_slab_resources(enc, l, /*write=*/true);
        if (need_kv_ex) {
            const uint32_t pos_mode = use_mrope ? 1u : (is_tree ? 2u : 0u);
            const BufferBinding pos_b = use_mrope
                ? BufferBinding{mm->pos3d_buf, mm->pos3d_off}
                : (is_tree ? BufferBinding(buf_spec_tree_pos_) : BufferBinding(buf_dummy_));
            const BlockQGatePrepParamsHost kvp{
                M, Hkv, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags, pos_mode,
                plan_.norm_eps, neg_log2_theta, rope_off,
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[0])),
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[1])),
                static_cast<uint32_t>(std::max(0, plan_.mrope_section[2])),
                0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_prep_ex_];
            bind_buffers(enc, {buf_k_f32_, buf_v_f32_, kn_b, kb_b, vb_b, st.buf_slab_table,
                               {buf_seq_page_tables_, pt_off}, pos_b});
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (is_tree) {
            const BlockTreePrepParamsHost kvp{
                M, Hkv, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags & 3u,
                plan_.norm_eps, neg_log2_theta, 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_prep_tree_];
            bind_buffers(enc, {buf_k_f32_, buf_v_f32_, kn_b, kb_b, vb_b, st.buf_slab_table,
                               {buf_seq_page_tables_, pt_off}, buf_spec_tree_pos_});
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            const BlockAttnPrepParamsHost kvp{
                M, Hkv, Dh, lp.rope_angles, start_pos, rope_kind_u32, prep_flags & 3u,
                plan_.norm_eps, neg_log2_theta, 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_prep_paged_];
            bind_buffers(enc, {buf_k_f32_, buf_v_f32_, kn_b, kb_b, vb_b, st.buf_slab_table, {buf_seq_page_tables_, pt_off}});
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        barrier(enc);

        const uint32_t kv_len = start_pos + M;
        const uint32_t win_sz = is_sliding ? static_cast<uint32_t>(lp.sliding_window) : 0u;
        const uint32_t total_pages = ceil_div(kv_len, QUEST_PAGE_SIZE);
        const uint32_t budget_pages = (sparse_kv_budget_ > 0)
            ? std::clamp<uint32_t>(ceil_div(static_cast<uint32_t>(sparse_kv_budget_), QUEST_PAGE_SIZE),
                                   4u, QUEST_MAX_ACTIVE_PAGES)
            : 0u;
        const uint32_t sink_pages   = (budget_pages > 0u) ? std::min<uint32_t>(QUEST_SINK_PAGES, std::max<uint32_t>(1u, budget_pages / 8u)) : 0u;
        const uint32_t recent_pages = (budget_pages > 0u) ? std::min<uint32_t>(QUEST_RECENT_PAGES, std::max<uint32_t>(1u, budget_pages / 4u)) : 0u;
        const bool use_quest = (!is_sliding) && (!is_tree) &&
                               (lp.mixer == SeqMixerKind::FULL_ATTENTION) &&
                               (sparse_kv_budget_ > 0) &&
                               (st.k_bounds != nil) &&
                               (pso_quest_build_bounds_ != nil) &&
                               (pso_quest_score_pages_ != nil) &&
                               (pso_quest_select_topk_ != nil) &&
                               (M <= 8u) &&
                               (total_pages > budget_pages + 4u) &&
                               (total_pages <= quest_score_stride_);

        if (use_quest) {
            const uint32_t recent_start_page = total_pages - recent_pages;
            const BlockQuestParamsHost qpar{
                kv_len, Hq, Hkv, Dh, M,
                static_cast<uint32_t>(st.quest_built_pages), recent_start_page, total_pages,
                sink_pages, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES,
                quest_score_stride_, gqa, 0u, 0u
            };
            if (qpar.end_page > qpar.start_page) {
                use_kv_slab_resources(enc, l, /*write=*/false);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_build_bounds_];
                bind_buffers(enc, {st.k_bounds});
                [enc setBytes:&qpar length:sizeof(qpar) atIndex:1];
                bind_buffers(enc, {st.buf_slab_table, {buf_seq_page_tables_, pt_off}}, 2);
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, qpar.end_page - qpar.start_page, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
                st.quest_built_pages = static_cast<int>(qpar.end_page);
            }
            const uint32_t n_mid = (recent_start_page > sink_pages) ? (recent_start_page - sink_pages) : 0u;
            const uint32_t score_tgy = std::max<uint32_t>(1u, std::min<uint32_t>(ceil_div(n_mid, 8u), 16u));
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_];
            bind_buffers(enc, {buf_q_f32_, st.k_bounds, buf_quest_scores_});
            [enc setBytes:&qpar length:sizeof(qpar) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, score_tgy, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_];
            bind_buffers(enc, {buf_quest_scores_, buf_quest_pages_, buf_quest_counts_});
            [enc setBytes:&qpar length:sizeof(qpar) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
            ++quest_dispatches_;
        }

        const uint32_t eff_kv = use_quest
            ? std::min(kv_len, budget_pages * QUEST_PAGE_SIZE)
            : (is_sliding ? std::min(kv_len, win_sz + M) : kv_len);

        // Select fastest specialized unified_attn kernel (full Dh=256 Apple9 reg4d/bq48/2d parity with Qwen38Model).
        const uint32_t q_rows = M * gqa;
        const bool use_reg4d  = (!is_sliding && Dh == 256u && M <= 8u && q_rows <= 48u && attn_exec_.pso_p1_reg4d(0) != nil);
        id pso_reg4d = nil;
        uint32_t bq_reg4d = 24u;
        if (use_reg4d) {
            if (q_rows <= 8u)       { pso_reg4d = attn_exec_.pso_p1_reg4d(0); bq_reg4d = 8u;  }
            else if (q_rows <= 16u) { pso_reg4d = attn_exec_.pso_p1_reg4d(1); bq_reg4d = 16u; }
            else if (q_rows <= 24u) { pso_reg4d = attn_exec_.pso_p1_reg4d(2); bq_reg4d = 24u; }
            else if (q_rows <= 32u) { pso_reg4d = attn_exec_.pso_p1_reg4d(1); bq_reg4d = 16u; }
            else                    { pso_reg4d = attn_exec_.pso_p1_reg4d(2); bq_reg4d = 24u; }
        }
        id pso_bq48   = attn_exec_.pso_p1_2d_bq48();
        id pso_2d     = attn_exec_.pso_p1_2d();
        id pso_m1_reg = attn_exec_.pso_p1_m1_reg();
        const bool use_bq48   = (!is_sliding && !use_reg4d && Dh == 256u && q_rows > 24u && pso_bq48 != nil &&
                                 [(id<MTLComputePipelineState>)pso_bq48 maxTotalThreadsPerThreadgroup] >= 384u);
        const bool use_m1_reg = (!is_sliding && !use_reg4d && !use_bq48 && Dh == 256u && M == 1u && pso_m1_reg != nil);
        const bool use_2d     = (!is_sliding && !use_reg4d && !use_bq48 && !use_m1_reg && Dh == 256u && q_rows > 8u && pso_2d != nil);
        const uint32_t bq     = use_reg4d ? bq_reg4d : (use_bq48 ? 48u : (use_m1_reg ? 8u : ((Dh == 256u) ? 24u : 16u)));
        const uint32_t tg_p1  = use_reg4d ? 128u : (use_bq48 ? 384u : (use_2d ? 192u : 128u));
        const uint32_t bk     = (Dh == 256u) ? 16u : 32u;
        id pso_p1 = use_reg4d ? pso_reg4d
                  : (use_bq48 ? pso_bq48
                              : (use_m1_reg ? pso_m1_reg
                                            : (use_2d ? pso_2d : attn_exec_.pso_p1())));

        const uint32_t splits = choose_split_kv(
            eff_kv, M, Hq, Hkv, Dh, qm,
            static_cast<uint32_t>(ctx_.estimated_gpu_cores()),
            ctx_.estimated_bandwidth_gbs(),
            static_cast<uint32_t>(max_split_slots_), bq, bk);

        UnifiedAttnParams up{};
        up.Q_batch           = M;
        up.kv_len            = kv_len;
        up.q_start_pos       = start_pos;
        up.num_splits        = splits;
        up.scale_log2        = scale_log2;
        up.window_size       = win_sz;
        up.sink_tokens       = 0u;
        up.ring_capacity     = 0u;
        up.mask_mode         = is_tree ? 1u : 0u;
        up.mask_base_pos     = is_tree ? start_pos : 0u;
        up.min_q_pos         = start_pos;
        up.max_q_pos         = start_pos + M - 1u;
        up.use_page_table    = use_quest ? 3u : 2u;
        up.num_active_pages  = use_quest ? budget_pages : 0u;
        up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
        up.num_q_heads       = Hq;
        up.num_kv_heads      = Hkv;
        up.head_dim          = Dh;
        up.flags             = UATTN_FLAG_OUT_F16 |
                               (has_out_gate ? UATTN_FLAG_HAS_GATE : 0u) |
                               (use_quest ? UATTN_FLAG_PAGE_COUNTS : 0u);
        up.pad0              = 0u;

        id z_gate_buf = has_out_gate ? buf_attn_gate_f32_ : buf_dummy_;
        use_kv_slab_resources(enc, l, /*write=*/false);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p1];
        bind_buffers(enc, {
            buf_q_f32_,
            st.buf_slab_table,
            {buf_seq_page_tables_, pt_off},
            buf_dummy_,
            buf_dummy_,
            z_gate_buf,
            (splits == 1u) ? buf_attn_out_f16_ : buf_split_o_,
            (splits == 1u) ? buf_dummy_ : buf_split_lse_
        });
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        if (is_tree) {
            if (spec->dag_masks_buf != nil) {
                [enc setBuffer:(id<MTLBuffer>)spec->dag_masks_buf offset:0 atIndex:9];
            } else {
                [enc setBytes:spec->dag_masks length:static_cast<NSUInteger>(M) * 8u * sizeof(uint32_t) atIndex:9];
            }
            bind_buffers(enc, {buf_dummy_, buf_dummy_, buf_dummy_, buf_dummy_}, 10);
        } else {
            bind_buffers(enc, {
                buf_dummy_,
                use_quest ? buf_quest_pages_  : buf_dummy_,
                use_quest ? buf_quest_counts_ : buf_dummy_,
                buf_dummy_,
                buf_dummy_
            }, 9);
        }
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(q_rows, bq), Hkv, splits)
            threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];
        barrier(enc);

        if (splits > 1u) {
            attn_exec_.encode_combine(enc, buf_split_o_, buf_split_lse_, z_gate_buf, buf_attn_out_f16_, up);
            barrier(enc);
        }

        if (lp.has_attn_scalar_gate) {
            const BlockHeadGateParamsHost hgp{M, Hq, Dh, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_apply_head_gate_];
            bind_buffers(enc, {buf_attn_out_f16_, buf_gate_f32_});
            [enc setBytes:&hgp length:sizeof(hgp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier(enc);
        }

        if (!lp.has_o_bias && can_fuse_sk_reduce_norm(lw.o_proj, lp, M, /*do_next=*/true)) {
            encode_sk_reduce_norm(enc, lw.o_proj, buf_attn_out_f16_, 0u, hid_b, lw.pre_mlp_norm, M);
            return;
        }
        id o_sk = (M == 1u && lw.o_proj.has_tile288() && D >= 4096u) ? nil : buf_sk_part_;
        const bool did_sk_o = lin_exec_.encode_linear(
            enc, lw.o_proj, buf_attn_out_f16_, 0, buf_branch_out_, 0, M,
            /*add_res=*/false, o_sk, D);
        if (!did_sk_o) barrier(enc);

        if (lp.has_o_bias) {
            const BlockElemParamsHost bp{M, D, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_add_bias_f32_];
            bind_buffers(enc, {buf_branch_out_, lw.o_bias});
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
            barrier(enc);
        }
    }

    // Optional post_mixer_norm + residual add + pre_mlp_norm -> buf_normed_.
    {
        const uint32_t flags = ((lp.residual == ResidualStyle::SANDWICH_NORM) ? 2u : 0u) | 4u;
        const BlockNormParamsHost np{M, D, plan_.norm_eps, flags, 1.0f, 0u, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_residual_norm_];
        bind_buffers(enc, {buf_branch_out_, hid_b, lw.post_mixer_norm, lw.pre_mlp_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_residual_norm_, D), 1, 1)];
        barrier(enc);
    }
}

bool BlockGraphModel::encode_layer_mlp_gpu(id enc_id, int l, uint32_t M,
                                           bool fuse_post_norm, bool compute_logits) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    const LayerPlan& lp = lw.plan;
    if (lp.mlp == MlpKind::MOE_SWIGLU) {
        moe_exec_.encode(enc, lin_exec_, lw.moe, buf_normed_, 0u, buf_branch_out_, 0u, M,
                         /*add_res=*/false, buf_mlp_gate_f32_, buf_mlp_up_f32_,
                         buf_mlp_mid_f16_, buf_moe_sh_out_f32_);
        return false;
    }
    if (lp.mlp == MlpKind::SWIGLU) {
        lin_exec_.encode_swiglu(enc, lw.mlp_gate, lw.mlp_up, buf_normed_, 0, buf_mlp_mid_f16_, M,
                                /*rows8=*/false, buf_mlp_gate_f32_, buf_mlp_up_f32_);
        barrier(enc);
    } else {
        lin_exec_.encode_linear(enc, lw.mlp_gate, buf_normed_, 0, buf_mlp_gate_f32_, 0, M, /*add_res=*/false);
        lin_exec_.encode_linear(enc, lw.mlp_up,   buf_normed_, 0, buf_mlp_up_f32_,   0, M, /*add_res=*/false);
        barrier(enc);

        const uint32_t I = lw.mlp_gate.out_dim;
        const BlockElemParamsHost ep{M, I, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_geglu_f16_];
        bind_buffers(enc, {buf_mlp_gate_f32_, buf_mlp_up_f32_, buf_mlp_mid_f16_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(I, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, I), 1, 1)];
        barrier(enc);
    }

    const bool has_next = (l + 1 < plan_.num_layers);
    const bool do_next  = has_next || compute_logits;
    if (fuse_post_norm && can_fuse_sk_reduce_norm(lw.mlp_down, lp, M, do_next)) {
        const TensorView& next_w = has_next ? layers_[static_cast<size_t>(l + 1)].pre_mixer_norm : final_norm_;
        encode_sk_reduce_norm(enc, lw.mlp_down, buf_mlp_mid_f16_, 0u, buf_hidden_, next_w, M);
        return true;
    }

    id dn_sk = (M == 1u && lw.mlp_down.has_tile288() && D >= 4096u) ? nil : buf_sk_part_;
    const bool did_sk_barrier = lin_exec_.encode_linear(
        enc, lw.mlp_down, buf_mlp_mid_f16_, 0, buf_branch_out_, 0, M,
        /*add_res=*/false, dn_sk, D);
    if (!did_sk_barrier) {
        barrier(enc);
    }
    return false;
}

void BlockGraphModel::encode_layer_post_mlp_norm(id enc_id, int l, uint32_t M, bool compute_logits) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    const LayerPlan& lp = lw.plan;
    const bool has_next = (l + 1 < plan_.num_layers);
    const bool do_next  = has_next || compute_logits;
    const TensorView& next_w = has_next ? layers_[static_cast<size_t>(l + 1)].pre_mixer_norm : final_norm_;
    const uint32_t flags = ((lp.residual == ResidualStyle::SANDWICH_NORM) ? 2u : 0u) | (do_next ? 4u : 0u);
    const BlockNormParamsHost np{M, D, plan_.norm_eps, flags, 1.0f, 0u, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_residual_norm_];
    bind_buffers(enc, {buf_branch_out_, buf_hidden_, lw.post_mlp_norm, next_w, buf_normed_});
    [enc setBytes:&np length:sizeof(np) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_residual_norm_, D), 1, 1)];
    if (do_next) {
        barrier(enc);
    }
}

void BlockGraphModel::encode_single_row_head(id enc_id, uint32_t M, bool compute_argmax, bool skip_logits) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
    const size_t last_x_off = static_cast<size_t>(M - 1u) * static_cast<size_t>(D) * sizeof(uint16_t);
    if (skip_logits && compute_argmax && has_fast_lmhead()) {
        encode_fast_lmhead_argmax(enc, buf_normed_, last_x_off, 1u, buf_argmax_out_, 0u);
        return;
    }
    uint32_t n_parts = 0u;
    if (lm_head_.has_tile288_any_n() && pso_head_t288_max_ != nil) {
        const BlockHeadParamsHost bhp{1u, V, D, skip_logits ? 1u : 0u, plan_.final_logit_softcap, 0u, 0u, 0u};
        n_parts = ceil_div(V, 32u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_head_t288_max_];
        bind_buffers(enc, {lm_head_.tile, {buf_normed_, last_x_off}, buf_logits_, buf_argmax_parts_});
        [enc setBytes:&bhp length:sizeof(bhp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (!lm_head_.is_q4_native()) {
        n_parts = ceil_div(V, 8u);
        lin_exec_.encode_head_argmax1(enc, lm_head_, buf_normed_, last_x_off,
                                      buf_logits_, buf_argmax_parts_,
                                      skip_logits, plan_.final_logit_softcap);
    } else {
        const QmmParams hp{1u, V, D, skip_logits ? 1u : 0u};
        n_parts = ceil_div(V, 8u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_head_raw_max_];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, {buf_normed_, last_x_off}, buf_logits_, buf_argmax_parts_});
        [enc setBytes:&hp length:sizeof(hp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        if (!skip_logits && plan_.final_logit_softcap > 0.0f && pso_softcap_f32_ != nil) {
            barrier(enc);
            const BlockHeadParamsHost bhp{1u, V, D, 0u, plan_.final_logit_softcap, 0u, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_softcap_f32_];
            bind_buffers(enc, {buf_logits_});
            [enc setBytes:&bhp length:sizeof(bhp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(V, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    if (compute_argmax) {
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
        bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
        [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void BlockGraphModel::init_ane_split(const std::string& quant_key) {
    if (cfg_.ane_split_inter == 0) return;
    if (cfg_.ane_dir == "off" || cfg_.ane_dir == "none") return;
    if (pso_ane_add_f16_f32_ == nil) return;

    const int H = plan_.hidden_size;
    if (H < 128 || (H % 64) != 0 || H > 8192) return;

    ane_is_moe_shared_ = false;
    ane_mlp_kind_ = MlpKind::SWIGLU;

    int first_sw_idx = -1;
    int I = 0;
    for (int l = 0; l < plan_.num_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const bool is_dense_mlp = (lw.plan.mlp == MlpKind::SWIGLU ||
                                   (lw.plan.mlp == MlpKind::GEGLU && pso_geglu_f16_ != nil));
        if (is_dense_mlp &&
            lw.mlp_gate.out_dim >= 128u && (lw.mlp_gate.out_dim % 64u) == 0u &&
            lw.mlp_gate.in_dim == static_cast<uint32_t>(H) &&
            lw.mlp_down.in_dim == lw.mlp_gate.out_dim &&
            lw.mlp_down.out_dim == static_cast<uint32_t>(H)) {
            first_sw_idx = l;
            I = static_cast<int>(lw.mlp_gate.out_dim);
            ane_mlp_kind_ = lw.plan.mlp;
            break;
        }
    }
    if (first_sw_idx < 0) {
        // Pure MoE with always-on dense shared SwiGLU expert (e.g. qwen3_5_moe, qwen2_moe):
        // offload 100% of the shared expert to ANE while GPU runs routed experts concurrently!
        for (int l = 0; l < plan_.num_layers; ++l) {
            const LayerWeights& lw = layers_[static_cast<size_t>(l)];
            if (lw.plan.mlp == MlpKind::MOE_SWIGLU &&
                lw.moe.has_shared && lw.moe.sh_gate.valid() &&
                (lw.moe.sh_gate.has_tile576() || lw.moe.sh_up.valid()) && lw.moe.sh_down.valid() &&
                lw.moe.sh_gate.out_dim >= 128u && (lw.moe.sh_gate.out_dim % 64u) == 0u &&
                lw.moe.sh_gate.in_dim == static_cast<uint32_t>(H) &&
                lw.moe.sh_down.in_dim == lw.moe.sh_gate.out_dim &&
                lw.moe.sh_down.out_dim == static_cast<uint32_t>(H)) {
                first_sw_idx = l;
                I = static_cast<int>(lw.moe.sh_gate.out_dim);
                ane_is_moe_shared_ = true;
                ane_mlp_kind_ = MlpKind::SWIGLU;
                break;
            }
        }
    }
    if (first_sw_idx < 0 || I < 128) return;

    const AneMlpAct ane_act = (ane_mlp_kind_ == MlpKind::GEGLU) ? AneMlpAct::GeGLU : AneMlpAct::SwiGLU;

    bool all_uniform_dense = (!ane_is_moe_shared_ && plan_.num_layers > 0);
    bool any_sandwich_2half = false;
    bool any_tile_gu = false;
    bool any_tile_dn = false;
    for (int l = 0; l < plan_.num_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        if (ane_is_moe_shared_) {
            if (lw.plan.mlp == MlpKind::MOE_SWIGLU && lw.moe.has_shared &&
                lw.moe.sh_gate.out_dim == static_cast<uint32_t>(I) &&
                lw.moe.sh_gate.in_dim == static_cast<uint32_t>(H)) {
                if (lw.moe.sh_gate.has_tile576()) any_tile_gu = true;
                if (lw.moe.sh_down.has_tile288()) any_tile_dn = true;
            }
        } else {
            const bool layer_match = (lw.plan.mlp == ane_mlp_kind_ &&
                                      lw.mlp_gate.out_dim == static_cast<uint32_t>(I) &&
                                      lw.mlp_gate.in_dim == static_cast<uint32_t>(H) &&
                                      lw.mlp_down.in_dim == static_cast<uint32_t>(I) &&
                                      lw.mlp_down.out_dim == static_cast<uint32_t>(H));
            if (layer_match) {
                if (lw.mlp_gate.has_tile576()) any_tile_gu = true;
                if (lw.mlp_gate.has_tile288() || lw.mlp_up.has_tile288() || lw.mlp_down.has_tile288()) {
                    any_tile_dn = true;
                }
            }
            const bool res_ok = (lw.plan.residual == ResidualStyle::PRE_NORM ||
                                 lw.plan.residual == ResidualStyle::SANDWICH_NORM);
            if (!layer_match || !res_ok) {
                all_uniform_dense = false;
            } else if (lw.plan.residual == ResidualStyle::SANDWICH_NORM) {
                any_sandwich_2half = true;
            }
        }
    }

    // Load dynamic-INT8 staging pipelines up front so calibration can measure real staging cost accurately.
    id dyn_lib = MetalContext::load_embedded_library(ctx_.device(), "ane_dyn_split_m30.metallib");
    if (!dyn_lib) {
        std::fprintf(stderr, "[ane-split] Could not load ane_dyn_split_m30.metallib; falling back to GPU-only.\n");
        return;
    }
    try {
        pso_ane_pack_dyn_i8_ = MetalContext::pipeline_cached(
            ctx_.device(), "ane_dyn_split", dyn_lib, "qwen_ane_pack_dyn_i8");
        if (any_tile_gu) {
            pso_ane_stage_gateup_i8_ = MetalContext::pipeline_cached(
                ctx_.device(), "ane_dyn_split", dyn_lib, "qwen_ane_stage_gateup_i8_h64");
        }
        if (any_tile_dn) {
            pso_ane_stage_down_i8_ = MetalContext::pipeline_cached(
                ctx_.device(), "ane_dyn_split", dyn_lib, "qwen_ane_stage_down_i8_h64");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ane-split] Failed loading ane_dyn_split pipelines (%s); falling back to GPU-only.\n", e.what());
        pso_ane_pack_dyn_i8_ = nil;
        pso_ane_stage_gateup_i8_ = nil;
        pso_ane_stage_down_i8_ = nil;
        return;
    }

    const int rows = (cfg_.ane_rows >= 64 && (cfg_.ane_rows % 16) == 0 && cfg_.ane_rows <= 512)
        ? cfg_.ane_rows : 256;
    const bool enable_2half = all_uniform_dense && (2 * rows <= chunk_size_);

    // Helper: measure live GPU dynamic INT8 weight-staging time for a full intermediate dimension I on layer `first_sw_idx`.
    // Uses 4 back-to-back dispatches inside a single command buffer and hardware GPU timestamps (GPUEndTime - GPUStartTime)
    // so host submission latency is never amplified by (I / probe_i).
    auto probe_stage_full_ms = [&]() -> double {
        const LayerWeights& lw0 = layers_[static_cast<size_t>(first_sw_idx)];
        const MatRef& g_ref = ane_is_moe_shared_ ? lw0.moe.sh_gate : lw0.mlp_gate;
        const MatRef& u_ref = ane_is_moe_shared_ ? lw0.moe.sh_up   : lw0.mlp_up;
        const MatRef& d_ref = ane_is_moe_shared_ ? lw0.moe.sh_down : lw0.mlp_down;
        const uint32_t probe_i = std::min<uint32_t>(static_cast<uint32_t>(I), 2048u);
        if (probe_i < 64u || (probe_i % 64u) != 0u) return 0.0;
        const uint32_t hu = static_cast<uint32_t>(H);
        const uint32_t wgu_stride = ((probe_i + 63u) & ~63u);
        const uint32_t wd_stride  = ((hu + 63u) & ~63u);
        double med_ms = 0.0;
        @autoreleasepool {
            AneDynWeightSlot tmp_ws{};
            tmp_ws.br[0].wg.mtl_buffer    = ctx_.alloc_private(static_cast<size_t>(hu) * wgu_stride);
            tmp_ws.br[0].wg.bytes_per_row = wgu_stride;
            tmp_ws.br[0].sg.mtl_buffer    = ctx_.alloc_private(static_cast<size_t>(probe_i) * sizeof(uint16_t));
            tmp_ws.br[0].wu.mtl_buffer    = ctx_.alloc_private(static_cast<size_t>(hu) * wgu_stride);
            tmp_ws.br[0].wu.bytes_per_row = wgu_stride;
            tmp_ws.br[0].su.mtl_buffer    = ctx_.alloc_private(static_cast<size_t>(probe_i) * sizeof(uint16_t));
            tmp_ws.br[0].wd.mtl_buffer    = ctx_.alloc_private(static_cast<size_t>(probe_i) * wd_stride);
            tmp_ws.br[0].wd.bytes_per_row = wd_stride;
            tmp_ws.br[0].sd.mtl_buffer    = ctx_.alloc_private(static_cast<size_t>(hu) * sizeof(uint16_t));

            constexpr int kReps = 4;
            auto run_stage = [&]() -> double {
                const auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer(/*retained_references=*/true);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int r = 0; r < kReps; ++r) {
                    encode_ane_stage_triplet(enc, g_ref, u_ref, d_ref, 0u, 1u, probe_i,
                                             64u, 64u, 0.125f, tmp_ws);
                    if (r + 1 < kReps) barrier(enc);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                MetalContext::check_command_buffer(cb, "ane_split_stage_probe");
                const double gpu_s = cb.GPUEndTime - cb.GPUStartTime;
                if (gpu_s > 0.0 && std::isfinite(gpu_s)) {
                    return (gpu_s * 1000.0) / static_cast<double>(kReps);
                }
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
                       static_cast<double>(kReps);
            };
            (void)run_stage();
            std::array<double, 3> st_s{run_stage(), run_stage(), run_stage()};
            std::sort(st_s.begin(), st_s.end());
            med_ms = st_s[1];
        }
        return med_ms * (static_cast<double>(I) / static_cast<double>(probe_i));
    };

    int ane_inter = 0;
    if (cfg_.ane_split_inter > 0) {
        ane_inter = ane_is_moe_shared_
            ? I
            : std::clamp((cfg_.ane_split_inter / 64) * 64, 64, I);
    } else if (cfg_.ane_split_inter == -1 ||
               (cfg_.ane_split_inter == -2 &&
                ((!ane_is_moe_shared_ && H >= 1024 && I >= 4096) ||
                 (ane_is_moe_shared_  && H >= 1024 && I >= 512)))) {
        // Measure 1 GPU MLP layer + live weight-staging time (+ mixer projections for 2-half pipelining) at M=rows.
        double gpu_full_ms = 0.0;
        double gpu_non_mlp_ms = 0.0;
        double gpu_stage_full_ms = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> zcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer(/*retained_references=*/true);
            id<MTLBlitCommandEncoder> blit = [zcb blitCommandEncoder];
            [blit fillBuffer:(id<MTLBuffer>)buf_normed_
                       range:NSMakeRange(0, static_cast<size_t>(rows) * static_cast<size_t>(H) * sizeof(uint16_t))
                       value:0];
            [blit endEncoding];
            [zcb commit];
            [zcb waitUntilCompleted];

            if (ane_is_moe_shared_) {
                const LayerWeights& lw0 = layers_[static_cast<size_t>(first_sw_idx)];
                auto run_sh_gpu = [&]() -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer(/*retained_references=*/true);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    const uint32_t r = static_cast<uint32_t>(rows);
                    lin_exec_.encode_swiglu(enc, lw0.moe.sh_gate, lw0.moe.sh_up, buf_normed_, 0u, buf_mlp_mid_f16_, r,
                                            false, buf_mlp_gate_f32_, buf_mlp_up_f32_);
                    barrier(enc);
                    lin_exec_.encode_linear(enc, lw0.moe.sh_down, buf_mlp_mid_f16_, 0u, buf_branch_out_, 0u, r, false);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    MetalContext::check_command_buffer(cb, "ane_split_moe_sh_probe");
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                auto run_routed = [&]() -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer(/*retained_references=*/true);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    moe_exec_.encode(enc, lin_exec_, lw0.moe, buf_normed_, 0u, buf_branch_out_, 0u,
                                     static_cast<uint32_t>(rows), false, buf_mlp_gate_f32_, buf_mlp_up_f32_,
                                     buf_mlp_mid_f16_, buf_moe_sh_out_f32_, /*skip_shared=*/true);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    MetalContext::check_command_buffer(cb, "ane_split_moe_routed_probe");
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                (void)run_sh_gpu();
                std::array<double, 3> sh_s{run_sh_gpu(), run_sh_gpu(), run_sh_gpu()};
                std::sort(sh_s.begin(), sh_s.end());
                gpu_full_ms = sh_s[1];

                (void)run_routed();
                std::array<double, 3> rt_s{run_routed(), run_routed(), run_routed()};
                std::sort(rt_s.begin(), rt_s.end());
                gpu_non_mlp_ms = rt_s[1];
            } else {
                auto run_one = [&]() -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer(/*retained_references=*/true);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_layer_mlp_gpu(enc, first_sw_idx, static_cast<uint32_t>(rows));
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    MetalContext::check_command_buffer(cb, "ane_split_gpu_probe");
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                (void)run_one();
                (void)run_one();
                std::array<double, 3> samples{run_one(), run_one(), run_one()};
                std::sort(samples.begin(), samples.end());
                gpu_full_ms = samples[1];

                if (enable_2half) {
                    const LayerWeights& lw0 = layers_[static_cast<size_t>(first_sw_idx)];
                    auto run_mix = [&]() -> double {
                        const auto t0 = std::chrono::steady_clock::now();
                        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer(/*retained_references=*/true);
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        const uint32_t r = static_cast<uint32_t>(rows);
                        if (lw0.plan.mixer == SeqMixerKind::GATED_DELTA_NET) {
                            lin_exec_.encode_linear(enc, lw0.gdn_in_qkv, buf_normed_, 0, buf_gdn_qkv_, 0, r, false);
                            lin_exec_.encode_linear(enc, lw0.gdn_in_z,   buf_normed_, 0, buf_gdn_z_,   0, r, false);
                            barrier(enc);
                            lin_exec_.encode_linear(enc, lw0.gdn_out_proj, buf_gdn_out_f16_, 0, buf_branch_out_, 0, r, false);
                        } else if (lw0.plan.mixer == SeqMixerKind::SHORT_CONV) {
                            lin_exec_.encode_linear(enc, lw0.conv_in_proj, buf_normed_, 0, buf_bcx_, 0, r, false);
                            barrier(enc);
                            lin_exec_.encode_linear(enc, lw0.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, r, false);
                        } else {
                            id qb = lw0.plan.has_attn_output_gate && buf_q_gate_raw_ != nil ? buf_q_gate_raw_ : buf_q_f32_;
                            lin_exec_.encode_linear(enc, lw0.q_proj, buf_normed_, 0, qb, 0, r, false);
                            lin_exec_.encode_linear(enc, lw0.k_proj, buf_normed_, 0, buf_k_f32_, 0, r, false);
                            lin_exec_.encode_linear(enc, lw0.v_proj, buf_normed_, 0, buf_v_f32_, 0, r, false);
                            barrier(enc);
                            lin_exec_.encode_linear(enc, lw0.o_proj, buf_attn_out_f16_, 0, buf_branch_out_, 0, r, false);
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        MetalContext::check_command_buffer(cb, "ane_split_mix_probe");
                        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    };
                    (void)run_mix();
                    std::array<double, 3> msamp{run_mix(), run_mix(), run_mix()};
                    std::sort(msamp.begin(), msamp.end());
                    // Include mixer projections + ~1.5 ms for recurrence/attention/norm overlapped with ANE.
                    gpu_non_mlp_ms = msamp[1] + 1.5;
                }
            }
            gpu_stage_full_ms = probe_stage_full_ms();
        }

        ane_cal_result_ = AneSplitEngine::calibrate_optimal_ane_inter(
            ctx_, H, I, rows, quant_key, gpu_full_ms, cfg_.ane_cal_cache_file,
            ane_is_moe_shared_ ? 0.0 : gpu_non_mlp_ms, gpu_stage_full_ms, ane_act);

        if (ane_is_moe_shared_) {
            // MoE shared expert runs 100% on ANE in parallel with routed experts on GPU;
            // enable iff serial staging + max(routed_gpu, ane_shared) beats routed_gpu + shared_gpu by >= 6%.
            const bool mono = options::is_set(options::OptionId::AneSplitMono) &&
                              options::get_bool(options::OptionId::AneSplitMono, false);
            const double f0 = (I >= 512) ? 0.70 : 0.50;
            const double raw_probe = static_cast<double>(I) * f0;
            const int probe_branches = mono ? 1
                : ((raw_probe > 12288.0) ? 4 : ((raw_probe > 8192.0) ? 3 : ((raw_probe > 4096.0) ? 2 : 1)));
            const int probe_step = 64 * probe_branches;
            const int max_probe = (I / probe_step) * probe_step;
            const int probe_i = std::clamp(
                static_cast<int>(std::lround(raw_probe / static_cast<double>(probe_step))) * probe_step,
                64, (max_probe >= 64) ? max_probe : I);
            const double probe_frac = std::max(0.05, static_cast<double>(probe_i) / static_cast<double>(I));
            const double ane_sh_ms = ane_cal_result_.ane_probe_ms > 0.0
                ? (0.25 + std::max(0.05, ane_cal_result_.ane_probe_ms - 0.25) / probe_frac)
                : 0.0;
            const double seq_ms = gpu_non_mlp_ms + gpu_full_ms;
            const double par_ms = gpu_stage_full_ms + std::max(gpu_non_mlp_ms, ane_sh_ms) + 0.20;
            ane_inter = (ane_sh_ms > 0.0 && par_ms < 0.94 * seq_ms) ? I : 0;
        } else {
            ane_inter = ane_cal_result_.ane_inter;
        }
        if (ane_inter <= 0) {
            std::fprintf(stderr,
                         "[ane-split] Auto-calibration chose GPU-only (%s, H=%d I=%d rows=%d: GPU=%.2f ms, stage=%.2f ms, ANE_probe=%.2f ms, cal=%.1f ms%s)\n",
                         quant_key.c_str(), H, I, rows, ane_cal_result_.gpu_full_ms, gpu_stage_full_ms,
                         ane_cal_result_.ane_probe_ms, ane_cal_result_.cal_ms,
                         ane_cal_result_.from_cache ? ", cached" : "");
            return;
        }
        std::fprintf(stderr,
                     "[ane-split] Auto-calibrated I_ane=%d/%d (%s%s, rows=%d: GPU=%.2f ms, mix=%.2f ms, stage=%.2f ms, ANE_probe=%.2f ms, cal=%.1f ms%s)\n",
                     ane_inter, I, quant_key.c_str(), ane_is_moe_shared_ ? "+MoE-Shared" : "",
                     rows, ane_cal_result_.gpu_full_ms, gpu_non_mlp_ms, gpu_stage_full_ms,
                     ane_cal_result_.ane_probe_ms, ane_cal_result_.cal_ms,
                     ane_cal_result_.from_cache ? ", cached" : "");
    } else {
        // Policy auto skips tiny models unless explicitly requested via --ane-split.
        return;
    }

    ane_split_ = std::make_unique<AneSplitEngine>(
        ctx_, plan_.num_layers, H, I, ane_inter, rows, ane_act);
    if (!ane_split_ || !ane_split_->ready()) {
        std::fprintf(stderr, "[ane-split] Failed to initialize dynamic-INT8 ANE-Split; falling back to GPU-only.\n");
        ane_split_.reset();
        return;
    }

    // Tile576/Tile288 prefix paths require register-direct lane layout and 64-aligned I_gpu;
    // mixed-precision layers (one side tiled, one side universal) are supported independently!
    if ((any_tile_gu || any_tile_dn) &&
        (!ctx_.supports_register_direct_lane() ||
         (ane_split_->gpu_inter() > 0 && (ane_split_->gpu_inter() & 63) != 0))) {
        std::fprintf(stderr,
                     "[ane-split] Disabling ANE-Split due to Tile576/Tile288 preconditions (lane_ok=%d I_gpu=%d).\n",
                     ctx_.supports_register_direct_lane() ? 1 : 0,
                     ane_split_->gpu_inter());
        ane_split_.reset();
        return;
    }

    if (!ane_split_pipelines_ready()) {
        std::fprintf(stderr, "[ane-split] Dynamic-INT8 staging pipelines incomplete; falling back to GPU-only.\n");
        ane_split_.reset();
        return;
    }

    if (enable_2half) {
        buf_hidden_alt_ = ctx_.alloc_private(static_cast<size_t>(chunk_size_) * static_cast<size_t>(H) * sizeof(float));
        std::vector<id> res_add{buf_hidden_alt_};
        if (any_sandwich_2half) {
            const size_t br_rows = static_cast<size_t>(std::min(chunk_size_, std::max(ane_split_->block_rows(), ane_split_->wide_block_rows())));
            const size_t br_bytes = br_rows * static_cast<size_t>(H) * sizeof(float);
            buf_ane_br_[0] = ctx_.alloc_private(br_bytes);
            buf_ane_br_[1] = ctx_.alloc_private(br_bytes);
            res_add.push_back(buf_ane_br_[0]);
            res_add.push_back(buf_ane_br_[1]);
        }
        if (ctx_.supports_residency_set()) {
            ctx_.add_resident_allocations(res_add, /*commit_now=*/true, /*required=*/true);
        }
        can_ane_2half_ = true;
    }

    ane_split_->start_warmup_async();
}

bool BlockGraphModel::ane_split_pipelines_ready() const noexcept {
    if (!ane_split_ || !ane_split_->ready()) return false;
    if (pso_ane_pack_dyn_i8_ == nil || pso_ane_add_f16_f32_ == nil) return false;
    return true;
}

void BlockGraphModel::encode_ane_split_pack(id enc_id, uint32_t M, int io_slot, bool wide) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t H = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t blk = static_cast<uint32_t>(wide ? ane_split_->wide_block_rows() : ane_split_->block_rows());
    const uint32_t fwht_blk = static_cast<uint32_t>(ane_split_->fwht_in_block());
    const AneDynPackXParamsHost pk{
        M, H, blk,
        static_cast<uint32_t>(ane_split_->input_row_stride_bytes(io_slot, wide)),
        static_cast<uint32_t>(ane_split_->xm_row_stride_elems(io_slot, wide)),
        fwht_blk, 0u, 0u
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_dyn_i8_];
    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)ane_split_->input_mtl_buffer(io_slot, wide) offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)ane_split_->xm_mtl_buffer(io_slot, wide) offset:0 atIndex:2];
    [enc setBytes:&pk length:sizeof(pk) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void BlockGraphModel::encode_ane_stage_triplet(id enc_id, const MatRef& gate, const MatRef& up, const MatRef& down,
                                               uint32_t I_gpu, uint32_t n_br, uint32_t I_br,
                                               uint32_t fwht_in, uint32_t fwht_act, float act_inv_sc,
                                               const AneDynWeightSlot& ws) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t H = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t I_tot = gate.out_dim;
    const float in_fwht_sc = (fwht_in == 64u) ? 0.125f : 1.0f;
    const float act_fwht_sc = (fwht_act == 64u) ? act_inv_sc : 1.0f;

    const bool tile_gu  = gate.has_tile576() && pso_ane_stage_gateup_i8_ != nil;
    const bool tile_g28 = !tile_gu && gate.has_tile288() && pso_ane_stage_down_i8_ != nil;
    const bool tile_u28 = !tile_gu && up.has_tile288()   && pso_ane_stage_down_i8_ != nil;
    const bool tile_dn  = down.has_tile288() && pso_ane_stage_down_i8_ != nil;

    auto lookup_t272 = [](const MatRef& m, uint32_t& out_eb) -> bool {
        out_eb = 0u;
        TileMeta tm{};
        if (TileQ4Cache::lookup_view_meta(m.tile, tm) &&
            tm.kind == TileKind::TILE272 &&
            tm.exp_base0 >= 1u && tm.exp_base0 <= 223u) {
            out_eb = static_cast<uint32_t>(tm.exp_base0);
            return true;
        }
        return false;
    };

    TileMeta gm{};
    const bool is544 = tile_gu && TileQ4Cache::lookup_view_meta(gate.tile, gm) &&
                       gm.kind == TileKind::TILE544 &&
                       gm.exp_base0 >= 1u && gm.exp_base0 <= 223u &&
                       gm.exp_base1 >= 1u && gm.exp_base1 <= 223u;
    uint32_t eb_g28 = 0u, eb_u28 = 0u, eb_dn = 0u;
    const bool g_is272  = tile_g28 && lookup_t272(gate, eb_g28);
    const bool u_is272  = tile_u28 && lookup_t272(up,   eb_u28);
    const bool dn_is272 = tile_dn  && lookup_t272(down, eb_dn);

    for (uint32_t b = 0u; b < n_br; ++b) {
        const uint32_t off = I_gpu + b * I_br;
        const AneDynWeightBranch& br = ws.br[b];
        if (tile_gu) {
            const AneStageGateUpParamsHost gp{
                H, I_tot, off, I_br,
                static_cast<uint32_t>(br.wg.bytes_per_row),
                is544 ? 1u : 0u,
                is544 ? static_cast<uint32_t>(gm.exp_base0) : 0u,
                is544 ? static_cast<uint32_t>(gm.exp_base1) : 0u,
                fwht_in, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_stage_gateup_i8_];
            bind_buffers(enc, {gate.tile, br.wg.mtl_buffer, br.sg.mtl_buffer,
                               br.wu.mtl_buffer, br.su.mtl_buffer});
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(I_br / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (tile_g28 || tile_u28) {
            if (tile_g28) {
                const AneStageDownParamsHost gp28{
                    I_br, H, 0u, H,
                    static_cast<uint32_t>(br.wg.bytes_per_row),
                    g_is272 ? 1u : 0u, eb_g28, fwht_in, in_fwht_sc, off
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_stage_down_i8_];
                bind_buffers(enc, {gate.tile, br.wg.mtl_buffer, br.sg.mtl_buffer});
                [enc setBytes:&gp28 length:sizeof(gp28) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(I_br / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                lin_exec_.encode_ane_stage_mat_i8(
                    enc, gate, off, I_br, 0u, H,
                    br.wg.mtl_buffer, static_cast<uint32_t>(br.wg.bytes_per_row),
                    br.sg.mtl_buffer, fwht_in, in_fwht_sc);
            }
            if (tile_u28) {
                const AneStageDownParamsHost up28{
                    I_br, H, 0u, H,
                    static_cast<uint32_t>(br.wu.bytes_per_row),
                    u_is272 ? 1u : 0u, eb_u28, fwht_in, in_fwht_sc, off
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_stage_down_i8_];
                bind_buffers(enc, {up.tile, br.wu.mtl_buffer, br.su.mtl_buffer});
                [enc setBytes:&up28 length:sizeof(up28) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(I_br / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                lin_exec_.encode_ane_stage_mat_i8(
                    enc, up, off, I_br, 0u, H,
                    br.wu.mtl_buffer, static_cast<uint32_t>(br.wu.bytes_per_row),
                    br.su.mtl_buffer, fwht_in, in_fwht_sc);
            }
        } else {
            lin_exec_.encode_ane_stage_gateup_i8(
                enc, gate, up, off, I_br, 0u, H,
                br.wg.mtl_buffer, static_cast<uint32_t>(br.wg.bytes_per_row), br.sg.mtl_buffer,
                br.wu.mtl_buffer, static_cast<uint32_t>(br.wu.bytes_per_row), br.su.mtl_buffer,
                fwht_in, in_fwht_sc);
        }

        if (tile_dn) {
            const AneStageDownParamsHost dp{
                H, I_tot, off, I_br,
                static_cast<uint32_t>(br.wd.bytes_per_row),
                dn_is272 ? 1u : 0u, eb_dn,
                fwht_act, act_inv_sc, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_stage_down_i8_];
            bind_buffers(enc, {down.tile, br.wd.mtl_buffer, br.sd.mtl_buffer});
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(H / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            lin_exec_.encode_ane_stage_mat_i8(
                enc, down, 0u, H, off, I_br,
                br.wd.mtl_buffer, static_cast<uint32_t>(br.wd.bytes_per_row),
                br.sd.mtl_buffer, fwht_act, act_fwht_sc);
        }
    }
}

void BlockGraphModel::encode_ane_split_stage_weights(id enc_id, const LayerWeights& lw, int w_slot) const {
    const MatRef& g_ref = ane_is_moe_shared_ ? lw.moe.sh_gate : lw.mlp_gate;
    const MatRef& u_ref = ane_is_moe_shared_ ? lw.moe.sh_up   : lw.mlp_up;
    const MatRef& d_ref = ane_is_moe_shared_ ? lw.moe.sh_down : lw.mlp_down;
    encode_ane_stage_triplet(
        enc_id, g_ref, u_ref, d_ref,
        static_cast<uint32_t>(ane_split_->gpu_inter()),
        static_cast<uint32_t>(ane_split_->num_branches()),
        static_cast<uint32_t>(ane_split_->branch_inter()),
        static_cast<uint32_t>(ane_split_->fwht_in_block()),
        static_cast<uint32_t>(ane_split_->fwht_act_block()),
        ane_split_->fwht_act_inv_scale(),
        ane_split_->weight_slot(w_slot));
}

void BlockGraphModel::encode_ane_gpu_mlp_prefix(id enc_id, const LayerWeights& lw,
                                                uint32_t M, uint32_t I_gpu,
                                                id dst_f32, bool add_res) const {
    if (I_gpu == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    id out_b = (dst_f32 != nil) ? dst_f32 : buf_branch_out_;

    // 1. Gate/Up + activation prefix [0..I_gpu-1] -> buf_mlp_mid_f16_
    bool gu_done = false;
    if (lw.plan.mlp == MlpKind::SWIGLU && lw.mlp_gate.has_tile576()) {
        gu_done = lin_exec_.encode_tile_swiglu_prefix(
            enc, lw.mlp_gate, buf_normed_, 0u, buf_mlp_mid_f16_, M, I_gpu);
    }
    if (!gu_done) {
        MatRef g_pfx = lw.mlp_gate;
        MatRef u_pfx = lw.mlp_up;
        g_pfx.tile = {};
        u_pfx.tile = {};
        g_pfx.out_dim = I_gpu;
        u_pfx.out_dim = I_gpu;
        if (lw.plan.mlp == MlpKind::GEGLU) {
            if (!lw.mlp_gate.has_tile288() ||
                !lin_exec_.encode_tile_linear_row_prefix(enc, lw.mlp_gate, buf_normed_, 0u, buf_mlp_gate_f32_, 0u, M, I_gpu, false)) {
                lin_exec_.encode_linear(enc, g_pfx, buf_normed_, 0u, buf_mlp_gate_f32_, 0u, M, /*add_res=*/false);
            }
            if (!lw.mlp_up.has_tile288() ||
                !lin_exec_.encode_tile_linear_row_prefix(enc, lw.mlp_up, buf_normed_, 0u, buf_mlp_up_f32_, 0u, M, I_gpu, false)) {
                lin_exec_.encode_linear(enc, u_pfx, buf_normed_, 0u, buf_mlp_up_f32_,   0u, M, /*add_res=*/false);
            }
            barrier(enc);
            const BlockElemParamsHost ep{M, I_gpu, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_geglu_f16_];
            bind_buffers(enc, {buf_mlp_gate_f32_, buf_mlp_up_f32_, buf_mlp_mid_f16_});
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(I_gpu, M, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, I_gpu), 1, 1)];
        } else {
            lin_exec_.encode_swiglu(enc, g_pfx, u_pfx, buf_normed_, 0u, buf_mlp_mid_f16_, M,
                                    /*rows8=*/false, buf_mlp_gate_f32_, buf_mlp_up_f32_);
        }
    }
    barrier(enc);

    // 2. Down projection prefix [0..I_gpu-1] -> out_b
    if (lw.mlp_down.has_tile288() &&
        lin_exec_.encode_tile_down_prefix(enc, lw.mlp_down, buf_mlp_mid_f16_, out_b, 0u, M, I_gpu, add_res)) {
        return;
    }
    MatRef d_pfx = lw.mlp_down;
    d_pfx.tile = {};
    d_pfx.row_bytes = lw.mlp_down.effective_row_bytes();
    d_pfx.k_blocks_override = (lw.mlp_down.group_size > 0u)
        ? ceil_div(lw.mlp_down.in_dim, lw.mlp_down.group_size)
        : 0u;
    d_pfx.in_dim = I_gpu;
    lin_exec_.encode_linear(enc, d_pfx, buf_mlp_mid_f16_, 0u, out_b, 0u, M, add_res);
}

bool BlockGraphModel::forward_chunk_ane_split(SeqId seq, uint32_t M, uint32_t start_pos,
                                              const std::vector<RadixKvPool::CowCopyOp>& cow_ops,
                                              bool compute_logits, bool compute_argmax, bool skip_logits,
                                              bool use_wide, double& out_gpu_ms,
                                              const MultimodalChunkCtx* mm,
                                              const DFlashCaptureCtx* df_cap,
                                              uint32_t df_pos_start,
                                              const int* df_pos3d_cap,
                                              int df_end_rope_delta) {
    if (!ane_split_) return false;
    ane_split_->wait_warmup();
    if (use_wide && !ane_split_->has_wide_prefill()) return false;
    if (!ane_split_pipelines_ready()) return false;

    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t I_ane_tot = static_cast<uint32_t>(ane_split_->intermediate_size());
    const uint32_t I_gpu = static_cast<uint32_t>(ane_split_->gpu_inter());
    id<MTLSharedEvent> ev = (id<MTLSharedEvent>)ane_split_->shared_event(0);
    if (!ev || !ane_split_->input_mtl_buffer(0, use_wide) || !ane_split_->output_mtl_buffer(0, use_wide)) {
        return false;
    }

    if (sparse_kv_budget_ > 0 && seq != quest_owner_seq_) {
        invalidate_quest_bounds(0);
        quest_owner_seq_ = seq;
    }

    const bool do_df = (dflash_loaded_ && df_cap != nullptr && df_cap->n_rows > 0u);
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLCommandBuffer> ring[4] = {nil, nil, nil, nil};
        NSError* first_err = nil;

        struct AneSplitGuard {
            AneSplitEngine* engine;
            __strong id<MTLCommandBuffer>* ring_bufs;
            bool active;
            ~AneSplitGuard() {
                if (!active) return;
                if (engine != nullptr) engine->abandon();
                for (int k = 0; k < 4; ++k) {
                    if (ring_bufs[k] != nil) {
                        if (ring_bufs[k].status != MTLCommandBufferStatusNotEnqueued) {
                            [ring_bufs[k] waitUntilCompleted];
                        }
                        ring_bufs[k] = nil;
                    }
                }
            }
        } guard{ane_split_.get(), ring, true};

        auto wait_slot = [&](int slot) {
            if (ring[slot] != nil) {
                [ring[slot] waitUntilCompleted];
                if (ring[slot].error) {
                    if (!first_err) first_err = ring[slot].error;
                    ane_split_->abandon();
                }
                ring[slot] = nil;
            }
        };

        for (int l = 0; l < plan_.num_layers; ++l) {
            const int rslot = l & 3;
            wait_slot(rslot);
            if (first_err) break;

            const LayerWeights& lw = layers_[static_cast<size_t>(l)];
            const LayerPlan& lp = lw.plan;
            const bool layer_ane = ane_is_moe_shared_
                ? (lp.mlp == MlpKind::MOE_SWIGLU &&
                   lw.moe.has_shared && lw.moe.sh_gate.valid() &&
                   (lw.moe.sh_gate.has_tile576() || lw.moe.sh_up.valid()) && lw.moe.sh_down.valid() &&
                   lw.moe.sh_gate.out_dim == I_ane_tot &&
                   lw.moe.sh_gate.in_dim == D &&
                   lw.moe.sh_down.in_dim == I_ane_tot &&
                   lw.moe.sh_down.out_dim == D &&
                   (!lw.moe.sh_gate.has_tile576() || pso_ane_stage_gateup_i8_ != nil) &&
                   (!lw.moe.sh_down.has_tile288() || pso_ane_stage_down_i8_ != nil))
                : (lp.mlp == ane_mlp_kind_ &&
                   lw.mlp_gate.out_dim == I_ane_tot &&
                   lw.mlp_gate.in_dim == D &&
                   lw.mlp_down.in_dim == I_ane_tot &&
                   lw.mlp_down.out_dim == D &&
                   (!lw.mlp_gate.has_tile576() || pso_ane_stage_gateup_i8_ != nil) &&
                   (!lw.mlp_gate.has_tile288() || pso_ane_stage_down_i8_ != nil) &&
                   (!lw.mlp_up.has_tile288()   || pso_ane_stage_down_i8_ != nil) &&
                   (!lw.mlp_down.has_tile288() || pso_ane_stage_down_i8_ != nil));

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            if (l == 0) {
                if (!cow_ops.empty()) {
                    encode_cow_page_copies(enc1, cow_ops);
                }
                encode_embeddings_and_l0_norm(enc1, M, mm);
            }

            encode_layer_mixer_and_pre_mlp_norm(enc1, l, seq, M, start_pos, /*spec=*/nullptr, mm);

            if (!layer_ane) {
                const bool fused_post = encode_layer_mlp_gpu(enc1, l, M, /*fuse_post_norm=*/true, compute_logits);
                if (!fused_post) {
                    encode_layer_post_mlp_norm(enc1, l, M, compute_logits);
                }
                if (do_df) {
                    const int df_slot = dflash_->target_capture_slot(l);
                    if (df_slot >= 0) {
                        if (!fused_post && l == plan_.num_layers - 1 && !compute_logits) barrier(enc1);
                        encode_dflash_capture(enc1, buf_hidden_, df_cap->src_row, df_cap->dst_row, df_cap->n_rows, df_slot);
                        barrier(enc1);
                    }
                }
                if (l == plan_.num_layers - 1) {
                    if (compute_logits) {
                        encode_single_row_head(enc1, M, compute_argmax, skip_logits);
                    }
                    if (do_df && df_cap->commit_after) {
                        if (df_pos3d_cap != nullptr) {
                            encode_dflash_context_commit_mrope(
                                enc1, df_cap->dst_row, df_cap->n_rows, df_pos_start,
                                df_pos3d_cap, df_end_rope_delta, seqs_[seq].rope_delta);
                        } else {
                            encode_dflash_context_commit(
                                enc1, df_cap->dst_row, df_cap->n_rows, df_pos_start, seqs_[seq].rope_delta);
                        }
                    }
                }
                [enc1 endEncoding];
            } else {
                encode_ane_split_pack(enc1, M, 0, use_wide);
                encode_ane_split_stage_weights(enc1, lw, 0);
                [enc1 endEncoding];

                uint64_t v_fork = 0ull, v_join = 0ull;
                ane_split_->alloc_event_pair(v_fork, v_join, 0);
                ane_split_->schedule_layer_event(l, v_fork, v_join, static_cast<int>(M), 0, 0, use_wide);
                [cb encodeSignalEvent:ev value:v_fork];

                if (ane_is_moe_shared_) {
                    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    moe_exec_.encode(enc2, lin_exec_, lw.moe, buf_normed_, 0u, buf_branch_out_, 0u, M,
                                     /*add_res=*/false, buf_mlp_gate_f32_, buf_mlp_up_f32_,
                                     buf_mlp_mid_f16_, buf_moe_sh_out_f32_, /*skip_shared=*/true);
                    [enc2 endEncoding];
                } else if (I_gpu > 0u) {
                    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_ane_gpu_mlp_prefix(enc2, lw, M, I_gpu);
                    [enc2 endEncoding];
                }

                [cb encodeWaitForEvent:ev value:v_join];

                id<MTLComputeCommandEncoder> enc3 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (ane_is_moe_shared_ && lw.moe.has_shared_gate && lw.moe.sh_router.valid() && buf_moe_sh_out_f32_ != nil) {
                    const BlockAneAddParamsHost ap{
                        M, D,
                        static_cast<uint32_t>(ane_split_->output_row_stride_elems(0, use_wide)),
                        /*add_mode=*/0u
                    };
                    [enc3 setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_f16_f32_];
                    [enc3 setBuffer:(id<MTLBuffer>)ane_split_->output_mtl_buffer(0, use_wide) offset:0 atIndex:0];
                    [enc3 setBuffer:(id<MTLBuffer>)buf_moe_sh_out_f32_ offset:0 atIndex:1];
                    [enc3 setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc3 dispatchThreads:MTLSizeMake(D, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    barrier(enc3);
                    moe_exec_.encode_add_gated_shared(
                        enc3, lin_exec_, lw.moe, buf_normed_, 0u,
                        buf_moe_sh_out_f32_, 0u, buf_branch_out_, 0u, M);
                } else {
                    const BlockAneAddParamsHost ap{
                        M, D,
                        static_cast<uint32_t>(ane_split_->output_row_stride_elems(0, use_wide)),
                        (ane_is_moe_shared_ || I_gpu > 0u) ? 1u : 0u
                    };
                    [enc3 setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_f16_f32_];
                    [enc3 setBuffer:(id<MTLBuffer>)ane_split_->output_mtl_buffer(0, use_wide) offset:0 atIndex:0];
                    [enc3 setBuffer:(id<MTLBuffer>)buf_branch_out_ offset:0 atIndex:1];
                    [enc3 setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc3 dispatchThreads:MTLSizeMake(D, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    barrier(enc3);
                }
                encode_layer_post_mlp_norm(enc3, l, M, compute_logits);
                if (do_df) {
                    const int df_slot = dflash_->target_capture_slot(l);
                    if (df_slot >= 0) {
                        if (l == plan_.num_layers - 1 && !compute_logits) barrier(enc3);
                        encode_dflash_capture(enc3, buf_hidden_, df_cap->src_row, df_cap->dst_row, df_cap->n_rows, df_slot);
                        barrier(enc3);
                    }
                }
                if (l == plan_.num_layers - 1) {
                    if (compute_logits) {
                        encode_single_row_head(enc3, M, compute_argmax, skip_logits);
                    }
                    if (do_df && df_cap->commit_after) {
                        if (df_pos3d_cap != nullptr) {
                            encode_dflash_context_commit_mrope(
                                enc3, df_cap->dst_row, df_cap->n_rows, df_pos_start,
                                df_pos3d_cap, df_end_rope_delta, seqs_[seq].rope_delta);
                        } else {
                            encode_dflash_context_commit(
                                enc3, df_cap->dst_row, df_cap->n_rows, df_pos_start, seqs_[seq].rope_delta);
                        }
                    }
                }
                [enc3 endEncoding];
            }

            [cb commit];
            ring[rslot] = cb;
        }

        for (int k = 0; k < 4; ++k) wait_slot(k);
        guard.active = false;

        if (first_err) {
            ane_split_->abandon();
            throw std::runtime_error(std::string("BlockGraphModel ANE-Split Metal error: ") +
                                     [[first_err localizedDescription] UTF8String]);
        }
    }

    out_gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ane_split_->ready()) {
        throw std::runtime_error("BlockGraphModel ANE-Split runtime prediction error");
    }
    return true;
}

bool BlockGraphModel::forward_chunk_ane_split_2half(SeqId seq, uint32_t M_total, uint32_t start_pos,
                                                    const std::vector<RadixKvPool::CowCopyOp>& cow_ops,
                                                    bool compute_logits, bool compute_argmax, bool skip_logits,
                                                    bool use_wide, double& out_gpu_ms,
                                                    int df_cap_from) {
    if (!ane_split_ || !can_ane_2half_ || buf_hidden_alt_ == nil) return false;
    ane_split_->wait_warmup();
    if (!ane_split_pipelines_ready()) return false;

    const bool wide = use_wide && ane_split_->has_wide_prefill();
    const uint32_t blk = static_cast<uint32_t>(wide ? ane_split_->wide_block_rows() : ane_split_->block_rows());
    if (M_total <= 1u || M_total > 2u * blk) return false;
    const uint32_t mA = M_total / 2u;
    const uint32_t mB = M_total - mA;
    if (mA == 0u || mB == 0u || mA > blk || mB > blk) return false;

    const uint32_t ms[2]      = {mA, mB};
    const uint32_t pos_off[2] = {start_pos, start_pos + mA};
    const size_t   row_off[2] = {0u, static_cast<size_t>(mA)};
    id hid_bufs[2]            = {buf_hidden_, buf_hidden_alt_};

    uint32_t df_cap_src[2] = {0u, 0u}, df_cap_n[2] = {0u, 0u}, df_cap_dst[2] = {0u, 0u}, df_cap_pos[2] = {0u, 0u};
    const bool do_df = (dflash_loaded_ && seq == df_owner_seq_ && df_cap_from >= 0);
    if (do_df) {
        for (int s = 0; s < 2; ++s) {
            const int p0 = static_cast<int>(pos_off[s]);
            const int c0 = std::max(p0, df_cap_from);
            const int c1 = p0 + static_cast<int>(ms[s]);
            if (c1 > c0) {
                df_cap_src[s] = static_cast<uint32_t>(c0 - p0);
                df_cap_n[s]   = static_cast<uint32_t>(c1 - c0);
                df_cap_pos[s] = static_cast<uint32_t>(c0);
            }
        }
        df_cap_dst[0] = 0u;
        df_cap_dst[1] = df_cap_n[0];
    }

    const uint32_t D     = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t I_gpu = static_cast<uint32_t>(ane_split_->gpu_inter());
    id<MTLSharedEvent> slot_ev[2] = {
        (id<MTLSharedEvent>)ane_split_->shared_event(0),
        (id<MTLSharedEvent>)ane_split_->shared_event(1)
    };
    if (!slot_ev[0] || !slot_ev[1] ||
        !ane_split_->input_mtl_buffer(0, wide) || !ane_split_->input_mtl_buffer(1, wide) ||
        !ane_split_->output_mtl_buffer(0, wide) || !ane_split_->output_mtl_buffer(1, wide)) {
        return false;
    }

    if (sparse_kv_budget_ > 0 && seq != quest_owner_seq_) {
        invalidate_quest_bounds(0);
        quest_owner_seq_ = seq;
    }

    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLCommandBuffer> cb_stage0 = nil;
        id<MTLCommandBuffer> ring[4] = {nil, nil, nil, nil};
        id<MTLCommandBuffer> cb_fin[2] = {nil, nil};
        uint64_t slot_wait_val[2] = {0ull, 0ull};
        NSError* first_err = nil;

        struct AneSplit2HalfGuard {
            AneSplitEngine* engine;
            __strong id<MTLCommandBuffer>* stage0;
            __strong id<MTLCommandBuffer>* ring_bufs;
            __strong id<MTLCommandBuffer>* fin_bufs;
            bool active;
            ~AneSplit2HalfGuard() {
                if (!active) return;
                if (engine != nullptr) engine->abandon();
                auto drain = [](__strong id<MTLCommandBuffer>& cb_ref) {
                    if (cb_ref != nil) {
                        if (cb_ref.status != MTLCommandBufferStatusNotEnqueued) {
                            [cb_ref waitUntilCompleted];
                        }
                        cb_ref = nil;
                    }
                };
                drain(*stage0);
                for (int k = 0; k < 4; ++k) drain(ring_bufs[k]);
                for (int s = 0; s < 2; ++s) drain(fin_bufs[s]);
            }
        } guard{ane_split_.get(), &cb_stage0, ring, cb_fin, true};

        auto wait_cb = [&](__strong id<MTLCommandBuffer>& cb_ref) {
            if (cb_ref != nil) {
                [cb_ref waitUntilCompleted];
                if (cb_ref.error) {
                    if (!first_err) first_err = cb_ref.error;
                    ane_split_->abandon();
                }
                cb_ref = nil;
            }
        };

        // Pre-stage layer 0 dynamic INT8 weights into w_slot=0 once so ANE(0, 0) never waits.
        if (plan_.num_layers > 0) {
            id<MTLCommandBuffer> cb0 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!cow_ops.empty()) {
                encode_cow_page_copies(enc0, cow_ops);
            }
            encode_ane_split_stage_weights(enc0, layers_[0], 0);
            [enc0 endEncoding];
            [cb0 commit];
            cb_stage0 = cb0;
        }

        const int total_steps = plan_.num_layers * 2;
        for (int step = 0; step < total_steps; ++step) {
            const int L = step >> 1;
            const int s = step & 1;
            const int w_slot = L & 1;
            const int rslot = step & 3;
            wait_cb(ring[rslot]);
            if (first_err) break;

            const LayerWeights& lw = layers_[static_cast<size_t>(L)];
            const uint32_t M = ms[s];
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[s] > 0ull) {
                [cb encodeWaitForEvent:slot_ev[s] value:slot_wait_val[s]];
            }

            // Encoder 1: (L==0 embed+L0 norm OR L>0 ANE add + [sandwich post_mlp_norm] + DFlash capture + pre_mixer_norm)
            //            + mixer + pre_mlp_norm + ANE pack
            id<MTLComputeCommandEncoder> enc1 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (L == 0) {
                encode_embeddings_and_l0_norm(enc1, M, /*mm=*/nullptr, hid_bufs[s], row_off[s]);
            } else {
                const LayerWeights& prev_lw = layers_[static_cast<size_t>(L - 1)];
                const bool prev_sandwich = (prev_lw.plan.residual == ResidualStyle::SANDWICH_NORM);
                if (prev_sandwich) {
                    const BlockAneAddParamsHost ap{
                        M, D,
                        static_cast<uint32_t>(ane_split_->output_row_stride_elems(s, wide)),
                        (I_gpu > 0u) ? 1u : 0u
                    };
                    [enc1 setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_f16_f32_];
                    [enc1 setBuffer:(id<MTLBuffer>)ane_split_->output_mtl_buffer(s, wide) offset:0 atIndex:0];
                    [enc1 setBuffer:(id<MTLBuffer>)buf_ane_br_[s] offset:0 atIndex:1];
                    [enc1 setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc1 dispatchThreads:MTLSizeMake(D, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    barrier(enc1);

                    // Fused post_mlp_norm(buf_ane_br_[s]) + residual add into hid_bufs[s] + pre_mixer_norm(L) -> buf_normed_
                    const BlockNormParamsHost np{M, D, plan_.norm_eps, 2u | 4u, 1.0f, 0u, 0u, 0u};
                    [enc1 setComputePipelineState:(id<MTLComputePipelineState>)pso_residual_norm_];
                    bind_buffers(enc1, {buf_ane_br_[s], hid_bufs[s], prev_lw.post_mlp_norm, lw.pre_mixer_norm, buf_normed_});
                    [enc1 setBytes:&np length:sizeof(np) atIndex:5];
                    [enc1 dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_residual_norm_, D), 1, 1)];
                    barrier(enc1);

                    if (do_df && df_cap_n[s] > 0u) {
                        const int df_slot = dflash_->target_capture_slot(L - 1);
                        if (df_slot >= 0) {
                            encode_dflash_capture(enc1, hid_bufs[s], df_cap_src[s], df_cap_dst[s], df_cap_n[s], df_slot);
                            barrier(enc1);
                        }
                    }
                } else {
                    const BlockAneAddParamsHost ap{
                        M, D,
                        static_cast<uint32_t>(ane_split_->output_row_stride_elems(s, wide)),
                        /*add_mode=*/1u
                    };
                    [enc1 setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_f16_f32_];
                    [enc1 setBuffer:(id<MTLBuffer>)ane_split_->output_mtl_buffer(s, wide) offset:0 atIndex:0];
                    [enc1 setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:1];
                    [enc1 setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc1 dispatchThreads:MTLSizeMake(D, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    barrier(enc1);

                    if (do_df && df_cap_n[s] > 0u) {
                        const int df_slot = dflash_->target_capture_slot(L - 1);
                        if (df_slot >= 0) {
                            encode_dflash_capture(enc1, hid_bufs[s], df_cap_src[s], df_cap_dst[s], df_cap_n[s], df_slot);
                        }
                    }

                    const BlockNormParamsHost np{M, D, plan_.norm_eps, 0u, 1.0f, 0u, 0u, 0u};
                    [enc1 setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
                    bind_buffers(enc1, {hid_bufs[s], hid_bufs[s], lw.pre_mixer_norm, buf_normed_});
                    [enc1 setBytes:&np length:sizeof(np) atIndex:4];
                    [enc1 dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_embed_norm_f16_, D), 1, 1)];
                    barrier(enc1);
                }
            }

            encode_layer_mixer_and_pre_mlp_norm(enc1, L, seq, M, pos_off[s], /*spec=*/nullptr, /*mm=*/nullptr, hid_bufs[s]);
            encode_ane_split_pack(enc1, M, s, wide);
            [enc1 endEncoding];

            // Fork ANE for (L, s): runs asynchronously while GPU runs GPU prefix (+ stages L+1 on s==1)!
            uint64_t v_fork = 0ull, v_join = 0ull;
            ane_split_->alloc_event_pair(v_fork, v_join, s);
            ane_split_->schedule_layer_event(L, v_fork, v_join, static_cast<int>(M), s, w_slot, wide);
            [cb encodeSignalEvent:slot_ev[s] value:v_fork];
            slot_wait_val[s] = v_join;

            const bool stage_next = (s == 1) && (L + 1 < plan_.num_layers);
            if (I_gpu > 0u || stage_next) {
                id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (I_gpu > 0u) {
                    if (lw.plan.residual == ResidualStyle::SANDWICH_NORM) {
                        encode_ane_gpu_mlp_prefix(enc2, lw, M, I_gpu, buf_ane_br_[s], /*add_res=*/false);
                    } else {
                        encode_ane_gpu_mlp_prefix(enc2, lw, M, I_gpu, hid_bufs[s], /*add_res=*/true);
                    }
                }
                if (stage_next) {
                    encode_ane_split_stage_weights(enc2, layers_[static_cast<size_t>(L + 1)], (L + 1) & 1);
                }
                [enc2 endEncoding];
            }

            [cb commit];
            ring[rslot] = cb;
        }

        // Finalize both halves after layer num_layers - 1 finishes on ANE.
        if (!first_err && plan_.num_layers > 0) {
            const LayerWeights& last_lw = layers_[static_cast<size_t>(plan_.num_layers - 1)];
            const bool last_sandwich = (last_lw.plan.residual == ResidualStyle::SANDWICH_NORM);
            for (int s = 0; s < 2; ++s) {
                const uint32_t M = ms[s];
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                if (slot_wait_val[s] > 0ull) [cb encodeWaitForEvent:slot_ev[s] value:slot_wait_val[s]];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (last_sandwich) {
                    const BlockAneAddParamsHost ap{
                        M, D,
                        static_cast<uint32_t>(ane_split_->output_row_stride_elems(s, wide)),
                        (I_gpu > 0u) ? 1u : 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_f16_f32_];
                    [enc setBuffer:(id<MTLBuffer>)ane_split_->output_mtl_buffer(s, wide) offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_ane_br_[s] offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(D, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    barrier(enc);

                    const bool do_final = (s == 1 && compute_logits);
                    const BlockNormParamsHost np{M, D, plan_.norm_eps, 2u | (do_final ? 4u : 0u), 1.0f, 0u, 0u, 0u};
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_residual_norm_];
                    bind_buffers(enc, {buf_ane_br_[s], hid_bufs[s], last_lw.post_mlp_norm, final_norm_, buf_normed_});
                    [enc setBytes:&np length:sizeof(np) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_residual_norm_, D), 1, 1)];
                    if (do_final) {
                        barrier(enc);
                        encode_single_row_head(enc, M, compute_argmax, skip_logits);
                    }
                } else {
                    const BlockAneAddParamsHost ap{
                        M, D,
                        static_cast<uint32_t>(ane_split_->output_row_stride_elems(s, wide)),
                        /*add_mode=*/1u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_f16_f32_];
                    [enc setBuffer:(id<MTLBuffer>)ane_split_->output_mtl_buffer(s, wide) offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(D, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    if (s == 1 && compute_logits) {
                        barrier(enc);
                        const BlockNormParamsHost np{M, D, plan_.norm_eps, 0u, 1.0f, 0u, 0u, 0u};
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
                        bind_buffers(enc, {hid_bufs[1], hid_bufs[1], final_norm_, buf_normed_});
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_embed_norm_f16_, D), 1, 1)];
                        barrier(enc);
                        encode_single_row_head(enc, M, compute_argmax, skip_logits);
                    }
                }
                if (do_df && df_cap_n[s] > 0u) {
                    barrier(enc);
                    const int slot_last = dflash_->target_capture_slot(plan_.num_layers - 1);
                    if (slot_last >= 0) {
                        encode_dflash_capture(enc, hid_bufs[s], df_cap_src[s], df_cap_dst[s], df_cap_n[s], slot_last);
                        barrier(enc);
                    }
                    encode_dflash_context_commit(enc, df_cap_dst[s], df_cap_n[s], df_cap_pos[s], seqs_[seq].rope_delta);
                }
                [enc endEncoding];
                [cb commit];
                cb_fin[s] = cb;
            }
        }

        wait_cb(cb_stage0);
        for (int k = 0; k < 4; ++k) wait_cb(ring[k]);
        for (int s = 0; s < 2; ++s) wait_cb(cb_fin[s]);
        guard.active = false;

        if (first_err) {
            ane_split_->abandon();
            throw std::runtime_error(std::string("BlockGraphModel 2-half ANE-Split Metal error: ") +
                                     [[first_err localizedDescription] UTF8String]);
        }
    }

    out_gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ane_split_->ready()) {
        throw std::runtime_error("BlockGraphModel 2-half ANE-Split runtime prediction error");
    }
    return true;
}

void BlockGraphModel::encode_chunk(id enc_id, SeqId seq, uint32_t M, uint32_t start_pos,
                                   bool compute_logits, bool compute_argmax, bool skip_logits,
                                   mi::exec::StepRunner* runner,
                                   const SpecVerifyCtx* spec,
                                   const MultimodalChunkCtx* mm,
                                   const DFlashCaptureCtx* df_cap) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
    if (sparse_kv_budget_ > 0 && seq != quest_owner_seq_) {
        invalidate_quest_bounds(0);
        quest_owner_seq_ = seq;
    }

    const DFlashCaptureCtx* eff_cap = (df_cap != nullptr && df_cap->n_rows > 0u)
        ? df_cap
        : ((spec != nullptr && spec->df_cap.n_rows > 0u) ? &spec->df_cap : nullptr);
    const bool do_df_cap = (dflash_loaded_ && eff_cap != nullptr && eff_cap->n_rows > 0u);

    // 1. Embeddings -> buf_hidden_ (FP32) + L0 pre_mixer_norm -> buf_normed_ (FP16).
    encode_embeddings_and_l0_norm(enc, M, mm);

    // 2. Declarative layer schedule loop (zero virtual dispatch).
    for (int l = 0; l < plan_.num_layers; ++l) {
        encode_layer_mixer_and_pre_mlp_norm(enc, l, seq, M, start_pos, spec, mm);
        const bool fused_post = encode_layer_mlp_gpu(enc, l, M, /*fuse_post_norm=*/true, compute_logits);
        if (!fused_post) {
            encode_layer_post_mlp_norm(enc, l, M, compute_logits);
        }
        if (do_df_cap) {
            const int df_slot = dflash_->target_capture_slot(l);
            if (df_slot >= 0) {
                if (!fused_post && l == plan_.num_layers - 1 && !compute_logits) {
                    barrier(enc);
                }
                encode_dflash_capture(enc, buf_hidden_, eff_cap->src_row, eff_cap->dst_row, eff_cap->n_rows, df_slot);
                barrier(enc);
            }
        }
        if (runner != nullptr) {
            enc = runner->maybe_cut_after_visit(static_cast<uint32_t>(l + 1), static_cast<uint32_t>(plan_.num_layers));
        }
    }

    // 3. LM head: all M rows when speculative verify is active, otherwise last token row (M - 1).
    if (compute_logits && spec != nullptr && spec->all_rows_head) {
        if (!spec->want_all_logits && has_fast_lmhead() && M <= fast_lmhead_enc_.max_M()) {
            encode_fast_lmhead_argmax(enc, buf_normed_, 0u, M, spec->argmax_out_buf, 0u);
        } else if (lm_head_.has_tile288_any_n() && pso_head_t288_batch_max_ != nil) {
            const uint32_t n_parts = ceil_div(V, 32u);
            const BlockHeadParamsHost bhp{M, V, D, spec->want_all_logits ? 0u : 1u, plan_.final_logit_softcap, 0u, 0u, 0u};
            id out_y = (spec->want_all_logits && spec->logits_buf != nil) ? spec->logits_buf : buf_dummy_;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_head_t288_batch_max_];
            bind_buffers(enc, {lm_head_.tile, buf_normed_, out_y, buf_argmax_parts_});
            [enc setBytes:&bhp length:sizeof(bhp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, ceil_div(M, 8u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!spec->want_all_logits) {
                barrier(enc);
                const BlockArgmaxBatchParamsHost ap{M, n_parts, 0u, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_batch_];
                bind_buffers(enc, {buf_argmax_parts_, spec->argmax_out_buf});
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            lin_exec_.encode_linear(enc, lm_head_, buf_normed_, 0u, spec->logits_buf, 0u, M, /*add_res=*/false);
            barrier(enc);
            if (!spec->want_all_logits || plan_.final_logit_softcap > 0.0f) {
                const BlockHeadParamsHost bhp{M, V, D, 0u, plan_.final_logit_softcap, 0u, 0u, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_row_argmax_f32_];
                bind_buffers(enc, {spec->logits_buf, spec->argmax_out_buf});
                [enc setBytes:&bhp length:sizeof(bhp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else if (compute_logits) {
        encode_single_row_head(enc, M, compute_argmax, skip_logits);
    }

    // 4. Optional DFlash 2 context commit directly on the live encoder (safe across StepRunner cuts!).
    if (do_df_cap && eff_cap->commit_after) {
        if (eff_cap->commit_pos3d != nullptr) {
            encode_dflash_context_commit_mrope(
                enc, eff_cap->dst_row, eff_cap->n_rows, eff_cap->commit_pos_start,
                eff_cap->commit_pos3d, eff_cap->commit_end_rope_delta, eff_cap->commit_rope_offset);
        } else {
            encode_dflash_context_commit(
                enc, eff_cap->dst_row, eff_cap->n_rows, eff_cap->commit_pos_start, eff_cap->commit_rope_offset);
        }
    }
}

void BlockGraphModel::encode_batch_decode(id enc_id, uint32_t B, uint32_t max_kv_len,
                                          bool want_logits, bool compute_argmax, id logits_buf,
                                          mi::exec::StepRunner* runner) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D   = static_cast<uint32_t>(plan_.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(plan_.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(plan_.num_kv_heads);
    const uint32_t Dh  = static_cast<uint32_t>(plan_.head_dim);
    const uint32_t V   = static_cast<uint32_t>(plan_.vocab_size);
    const uint32_t gqa = (Hkv > 0u) ? (Hq / Hkv) : 1u;
    const float base_scale = (plan_.attn_scale_override > 0.0f)
        ? plan_.attn_scale_override
        : (1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1u, Dh))));
    const float scale_log2 = base_scale * 1.4426950408889634f;
    const uint32_t rope_kind_u32 = static_cast<uint32_t>(plan_.rope_kind);

    // 1. Embeddings -> buf_hidden_ [B, D] (FP32) + L0 pre_mixer_norm -> buf_normed_ [B, D] (FP16).
    if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
        const BlockNormParamsHost np{B, D, plan_.norm_eps, 1u, plan_.embed_scale, 0u, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
        bind_buffers(enc, {buf_embed_stage_, buf_hidden_, layers_[0].pre_mixer_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_embed_norm_f16_, D), 1, 1)];
        barrier(enc);
    } else {
        const EmbedParams ep{B, D, V};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_gpu_];
        bind_buffers(enc, {embed_tokens_q4_.w, embed_tokens_q4_.s, embed_tokens_q4_.b, buf_token_ids_, buf_hidden_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D / 8u), 1, 1)];
        barrier(enc);

        const uint32_t copy_flag = (plan_.embed_scale != 1.0f) ? 1u : 0u;
        const BlockNormParamsHost np{B, D, plan_.norm_eps, copy_flag, plan_.embed_scale, 0u, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_norm_f16_];
        bind_buffers(enc, {buf_hidden_, buf_hidden_, layers_[0].pre_mixer_norm, buf_normed_});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_embed_norm_f16_, D), 1, 1)];
        barrier(enc);
    }

    // 2. Declarative layer schedule across all B active sequences in lockstep.
    for (int l = 0; l < plan_.num_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const LayerPlan& lp    = lw.plan;
        const LayerState& st   = states_[static_cast<size_t>(l)];

        bool fused_mixer_norm = false;
        if (lp.mixer == SeqMixerKind::SHORT_CONV) {
            lin_exec_.encode_linear(enc, lw.conv_in_proj, buf_normed_, 0, buf_bcx_, 0, B, /*add_res=*/false);
            barrier(enc);

            const BlockBatchConvParamsHost bcp{
                B, D, static_cast<uint32_t>(lp.conv_kernel_size),
                lw.conv_bias.valid() ? 1u : 0u,
                static_cast<uint32_t>(st.conv_slot_stride_f32), 0u, 0u, 0u
            };
            const BufferBinding bias_bind = lw.conv_bias.valid() ? BufferBinding(lw.conv_bias) : BufferBinding(buf_dummy_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_batch_];
            bind_buffers(enc, {buf_bcx_, lw.conv_weight, bias_bind, st.conv_state, buf_batch_slots_, buf_conv_out_f16_});
            [enc setBytes:&bcp length:sizeof(bcp) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
            barrier(enc);

            lin_exec_.encode_linear(enc, lw.conv_out_proj, buf_conv_out_f16_, 0, buf_branch_out_, 0, B, /*add_res=*/false);
            barrier(enc);
        } else if (lp.mixer == SeqMixerKind::GATED_DELTA_NET) {
            lin_exec_.encode_linear(enc, lw.gdn_in_qkv, buf_normed_, 0, buf_gdn_qkv_, 0, B, /*add_res=*/false);
            lin_exec_.encode_linear(enc, lw.gdn_in_z,   buf_normed_, 0, buf_gdn_z_,   0, B, /*add_res=*/false);
            encode_gdn_ab_proj(enc, lw, buf_normed_, buf_gdn_a_, buf_gdn_b_, B);
            barrier(enc);

            const BlockGdnBatchParamsHost gp{
                B, gdn_hk_, gdn_hv_, gdn_dk_, gdn_dv_, gdn_conv_dim_,
                static_cast<uint32_t>(st.gdn_conv_slot_stride_f32),
                static_cast<uint32_t>(st.gdn_ssm_slot_stride_elems),
                plan_.norm_eps, gdn_state_f32_ ? 1u : 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_batch_prework_];
            bind_buffers(enc, {buf_gdn_qkv_, lw.gdn_conv1d_w, st.gdn_conv_state, buf_batch_slots_,
                               buf_gdn_qkvc_, buf_gdn_q_, buf_gdn_k_, buf_gdn_a_, buf_gdn_b_,
                               lw.gdn_a_log, lw.gdn_dt_bias, buf_gdn_g_, buf_gdn_beta_});
            [enc setBytes:&gp length:sizeof(gp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(2u * gdn_hk_ + gdn_hv_, B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_batch_rec_];
            bind_buffers(enc, {buf_gdn_q_, buf_gdn_k_, buf_gdn_qkvc_, buf_gdn_g_, buf_gdn_beta_,
                               st.gdn_ssm_state, buf_batch_slots_, buf_gdn_y_});
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreads:MTLSizeMake(32, gdn_dv_ / 4u, gdn_hv_ * B)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier(enc);

            gdn_exec_.encode_gated_norm(enc, buf_gdn_y_, 0u, buf_gdn_z_, lw.gdn_norm,
                                        buf_gdn_out_f16_, B, plan_.norm_eps, /*use_f16=*/false);
            barrier(enc);

            if (can_fuse_sk_reduce_norm(lw.gdn_out_proj, lp, B, /*do_next=*/true)) {
                encode_sk_reduce_norm(enc, lw.gdn_out_proj, buf_gdn_out_f16_, 0u, buf_hidden_, lw.pre_mlp_norm, B);
                fused_mixer_norm = true;
            } else {
                const bool did_sk_bar = lin_exec_.encode_linear(
                    enc, lw.gdn_out_proj, buf_gdn_out_f16_, 0, buf_branch_out_, 0, B,
                    /*add_res=*/false, buf_sk_part_, D);
                if (!did_sk_bar) barrier(enc);
            }
        } else {
            const bool is_sliding = (lp.mixer == SeqMixerKind::SLIDING_ATTENTION && lp.sliding_window > 0);
            const bool has_out_gate = lp.has_attn_output_gate && pso_q_gate_prep_ != nil &&
                                      pso_apply_gate_f16_ != nil && buf_q_gate_raw_ != nil && buf_attn_gate_f32_ != nil;
            lin_exec_.encode_linear(enc, lw.q_proj, buf_normed_, 0, has_out_gate ? buf_q_gate_raw_ : buf_q_f32_, 0, B, /*add_res=*/false);
            lin_exec_.encode_linear(enc, lw.k_proj, buf_normed_, 0, buf_k_f32_, 0, B, /*add_res=*/false);
            lin_exec_.encode_linear(enc, lw.v_proj, buf_normed_, 0, buf_v_f32_, 0, B, /*add_res=*/false);
            if (lp.has_attn_scalar_gate) {
                encode_gate_proj(enc, lw.attn_gate_proj, buf_normed_, buf_gate_f32_, B);
            }
            barrier(enc);

            const float neg_log2_theta = static_cast<float>(-std::log2(lp.rope_theta));
            const uint32_t prep_flags = (lp.has_qk_norm ? 1u : 0u) | (lp.has_qkv_bias ? 2u : 0u);
            const BufferBinding qn_b = lp.has_qk_norm  ? BufferBinding(lw.q_norm) : BufferBinding(buf_dummy_);
            const BufferBinding kn_b = lp.has_qk_norm  ? BufferBinding(lw.k_norm) : BufferBinding(buf_dummy_);
            const BufferBinding qb_b = lp.has_qkv_bias ? BufferBinding(lw.q_bias) : BufferBinding(buf_dummy_);
            const BufferBinding kb_b = lp.has_qkv_bias ? BufferBinding(lw.k_bias) : BufferBinding(buf_dummy_);
            const BufferBinding vb_b = lp.has_qkv_bias ? BufferBinding(lw.v_bias) : BufferBinding(buf_dummy_);

            if (has_out_gate) {
                const BlockQGatePrepParamsHost qgp{
                    B, Hq, Dh, lp.rope_angles, 0u, rope_kind_u32, prep_flags, /*pos_mode=*/2u,
                    plan_.norm_eps, neg_log2_theta, 0, 0u, 0u, 0u, 0u, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_gate_prep_];
                bind_buffers(enc, {buf_q_gate_raw_, qn_b, buf_q_f32_, buf_attn_gate_f32_, buf_batch_pos_});
                [enc setBytes:&qgp length:sizeof(qgp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                const BlockAttnPrepParamsHost qp{
                    B, Hq, Dh, lp.rope_angles, 0u, rope_kind_u32, prep_flags,
                    plan_.norm_eps, neg_log2_theta, pt_stride_, 0u, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_q_prep_batch_];
                bind_buffers(enc, {buf_q_f32_, qn_b, qb_b, buf_batch_pos_});
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            use_kv_slab_resources(enc, l, /*write=*/true);
            const BlockAttnPrepParamsHost kvp{
                B, Hkv, Dh, lp.rope_angles, 0u, rope_kind_u32, prep_flags,
                plan_.norm_eps, neg_log2_theta, pt_stride_, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_prep_batch_];
            bind_buffers(enc, {buf_k_f32_, buf_v_f32_, kn_b, kb_b, vb_b, st.buf_slab_table, buf_batch_page_table_, buf_batch_pos_});
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier(enc);

            const uint32_t win_sz    = is_sliding ? static_cast<uint32_t>(lp.sliding_window) : 0u;
            const uint32_t eff_kv    = (is_sliding && max_kv_len > win_sz) ? win_sz : max_kv_len;
            const uint32_t n_qchunks = ceil_div(gqa, 4u);
            const uint32_t splits_cap = std::min<uint32_t>(
                16u, std::max<uint32_t>(1u, static_cast<uint32_t>(max_split_slots_) /
                                                std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxBatchSeqs) * Hq)));
            const uint32_t splits = std::min<uint32_t>(splits_cap, std::max<uint32_t>(1u, eff_kv >> 7u));

            const BlockBatchAttnParamsHost bap{
                B, Hq, Hkv, Dh, pt_stride_, win_sz, splits, scale_log2
            };
            use_kv_slab_resources(enc, l, /*write=*/false);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_attn_batch_decode_];
            bind_buffers(enc, {
                buf_q_f32_,
                st.buf_slab_table,
                buf_batch_page_table_,
                buf_batch_kv_len_,
                (splits == 1u) ? buf_attn_out_f16_ : buf_split_o_,
                (splits == 1u) ? buf_dummy_ : buf_split_lse_
            });
            [enc setBytes:&bap length:sizeof(bap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Hkv * n_qchunks, B, splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);

            if (splits > 1u) {
                UnifiedAttnParams up{};
                up.Q_batch      = B;
                up.num_splits   = splits;
                up.num_q_heads  = Hq;
                up.num_kv_heads = Hkv;
                up.head_dim     = Dh;
                up.flags        = UATTN_FLAG_OUT_F16 | (has_out_gate ? UATTN_FLAG_HAS_GATE : 0u);
                attn_exec_.encode_combine(enc, buf_split_o_, buf_split_lse_,
                                          has_out_gate ? buf_attn_gate_f32_ : buf_dummy_, buf_attn_out_f16_, up);
                barrier(enc);
            } else if (has_out_gate) {
                const uint32_t cnt = B * Hq * Dh;
                const BlockApplyGateParamsHost agp{cnt, 0u, 0u, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_apply_gate_f16_];
                bind_buffers(enc, {buf_attn_out_f16_, buf_attn_gate_f32_});
                [enc setBytes:&agp length:sizeof(agp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, cnt), 1, 1)];
                barrier(enc);
            }

            if (lp.has_attn_scalar_gate) {
                const BlockHeadGateParamsHost hgp{B, Hq, Dh, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_apply_head_gate_];
                bind_buffers(enc, {buf_attn_out_f16_, buf_gate_f32_});
                [enc setBytes:&hgp length:sizeof(hgp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier(enc);
            }

            if (!lp.has_o_bias && can_fuse_sk_reduce_norm(lw.o_proj, lp, B, /*do_next=*/true)) {
                encode_sk_reduce_norm(enc, lw.o_proj, buf_attn_out_f16_, 0u, buf_hidden_, lw.pre_mlp_norm, B);
                fused_mixer_norm = true;
            } else {
                const bool did_sk_o = lin_exec_.encode_linear(
                    enc, lw.o_proj, buf_attn_out_f16_, 0, buf_branch_out_, 0, B,
                    /*add_res=*/false, buf_sk_part_, D);
                if (!did_sk_o) barrier(enc);

                if (lp.has_o_bias) {
                    const BlockElemParamsHost bp{B, D, 0u, 0u};
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_add_bias_f32_];
                    bind_buffers(enc, {buf_branch_out_, lw.o_bias});
                    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, D), 1, 1)];
                    barrier(enc);
                }
            }
        }

        // Optional post_mixer_norm + residual add + pre_mlp_norm -> buf_normed_.
        if (!fused_mixer_norm) {
            const uint32_t flags = ((lp.residual == ResidualStyle::SANDWICH_NORM) ? 2u : 0u) | 4u;
            const BlockNormParamsHost np{B, D, plan_.norm_eps, flags, 1.0f, 0u, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_residual_norm_];
            bind_buffers(enc, {buf_branch_out_, buf_hidden_, lw.post_mixer_norm, lw.pre_mlp_norm, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_residual_norm_, D), 1, 1)];
            barrier(enc);
        }

        // MLP (MoE, SwiGLU, or GeGLU) batched across all B sequences in 1 dispatch!
        if (!encode_layer_mlp_gpu(enc, l, B, /*fuse_post_norm=*/true, /*compute_logits=*/true)) {
            // Optional post_mlp_norm + residual add + next pre_mixer_norm (or final_norm_).
            const bool has_next = (l + 1 < plan_.num_layers);
            const TensorView& next_w = has_next ? layers_[static_cast<size_t>(l + 1)].pre_mixer_norm : final_norm_;
            const uint32_t flags = ((lp.residual == ResidualStyle::SANDWICH_NORM) ? 2u : 0u) | 4u;
            const BlockNormParamsHost np{B, D, plan_.norm_eps, flags, 1.0f, 0u, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_residual_norm_];
            bind_buffers(enc, {buf_branch_out_, buf_hidden_, lw.post_mlp_norm, next_w, buf_normed_});
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(blk_norm_tg(pso_residual_norm_, D), 1, 1)];
            barrier(enc);
        }
        if (runner != nullptr) {
            enc = runner->maybe_cut_after_visit(static_cast<uint32_t>(l + 1), static_cast<uint32_t>(plan_.num_layers));
        }
    }

    // 3. Batched LM head over all B rows (FastLmHead for greedy; Tile288/LinearExec otherwise).
    if (!want_logits && compute_argmax && has_fast_lmhead() && B <= fast_lmhead_enc_.max_M()) {
        encode_fast_lmhead_argmax(enc, buf_normed_, 0u, B, buf_argmax_out_, 0u);
    } else if (lm_head_.has_tile288_any_n() && pso_head_t288_batch_max_ != nil) {
        const uint32_t n_parts = ceil_div(V, 32u);
        const BlockHeadParamsHost bhp{B, V, D, want_logits ? 0u : 1u, plan_.final_logit_softcap, 0u, 0u, 0u};
        id out_y = (want_logits && logits_buf != nil) ? logits_buf : buf_dummy_;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_head_t288_batch_max_];
        bind_buffers(enc, {lm_head_.tile, buf_normed_, out_y, buf_argmax_parts_});
        [enc setBytes:&bhp length:sizeof(bhp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, ceil_div(B, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (compute_argmax) {
            barrier(enc);
            const BlockArgmaxBatchParamsHost ap{B, n_parts, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_batch_];
            bind_buffers(enc, {buf_argmax_parts_, buf_argmax_out_});
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        // Raw Q4 fallback: compute [B, V] logits via LinearExec, then apply optional softcap + per-row argmax.
        lin_exec_.encode_linear(enc, lm_head_, buf_normed_, 0, logits_buf, 0, B, /*add_res=*/false);
        barrier(enc);
        if (compute_argmax || plan_.final_logit_softcap > 0.0f) {
            const BlockHeadParamsHost bhp{B, V, D, 0u, plan_.final_logit_softcap, 0u, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_row_argmax_f32_];
            bind_buffers(enc, {logits_buf, buf_argmax_out_});
            [enc setBytes:&bhp length:sizeof(bhp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

void BlockGraphModel::run_seq_forward(SeqId seq, const int* tokens, int n_tokens,
                                      bool compute_logits, bool want_logits,
                                      int* out_argmax, StepStats* stats,
                                      const std::vector<EncodedImage>* images) {
    if (!valid_active_seq(seq)) {
        throw std::invalid_argument(plan_.arch + ": invalid SeqId " + std::to_string(seq));
    }
    if (!tokens || n_tokens <= 0) {
        throw std::invalid_argument(plan_.arch + ": forward requires at least one token");
    }
    SeqSlot& slot = seqs_[seq];
    if (slot.pos + n_tokens > max_seq_len_) {
        throw std::runtime_error(plan_.arch + ": context would reach " + std::to_string(slot.pos + n_tokens) +
                                 " tokens (max_seq_len=" + std::to_string(max_seq_len_) + ")");
    }
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= plan_.vocab_size) {
            throw std::invalid_argument(plan_.arch + ": token id " + std::to_string(tokens[i]) + " outside vocabulary");
        }
    }

    const bool is_mm = (images != nullptr && !images->empty());
    std::vector<int32_t> all_pos3d;
    std::vector<const float*> all_vis_ptrs;
    std::vector<int> end_rope_after;
    std::vector<uint64_t> call_img_hashes;
    std::vector<size_t> img_count_after;
    if (is_mm) {
        if (!plan_.has_vision || plan_.image_token_id < 0) {
            throw std::runtime_error(plan_.arch + ": multimodal forward called on a text-only model");
        }
        const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
        all_pos3d.resize(static_cast<size_t>(n_tokens) * 3u);
        all_vis_ptrs.assign(static_cast<size_t>(n_tokens), nullptr);
        end_rope_after.resize(static_cast<size_t>(n_tokens), 0);
        img_count_after.resize(static_cast<size_t>(n_tokens), 0u);
        call_img_hashes.reserve(images->size());
        for (const auto& img : *images) {
            call_img_hashes.push_back(hash_single_image_blk(img));
        }
        int cur_rope = slot.pos + slot.rope_delta;
        size_t img_idx = 0u;
        for (int i = 0; i < n_tokens; ) {
            if (tokens[i] == plan_.image_token_id) {
                if (img_idx >= images->size()) {
                    throw std::runtime_error(plan_.arch + ": multimodal prompt has more image_pad spans than images");
                }
                const EncodedImage& img = (*images)[img_idx++];
                if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0) {
                    throw std::runtime_error(plan_.arch + ": multimodal encoded image has invalid grid dimensions");
                }
                const int llm_gh = img.grid_h / 2;
                const int llm_gw = img.grid_w / 2;
                const int n_img = img.num_tokens();
                if (n_img <= 0 || n_img != llm_gh * llm_gw || i + n_img > n_tokens) {
                    throw std::runtime_error(plan_.arch + ": multimodal image_pad token count mismatch");
                }
                if (img.embeddings_size() != static_cast<size_t>(n_img) * static_cast<size_t>(D)) {
                    throw std::runtime_error(plan_.arch + ": multimodal image embedding size mismatch with hidden_size");
                }
                for (int k = 0; k < n_img; ++k) {
                    if (tokens[i + k] != plan_.image_token_id) {
                        throw std::runtime_error(plan_.arch + ": multimodal image_pad span interrupted");
                    }
                }
                const int next_rope = cur_rope + std::max(llm_gh, llm_gw);
                for (int r = 0; r < llm_gh; ++r) {
                    for (int c = 0; c < llm_gw; ++c) {
                        const int k = r * llm_gw + c;
                        const size_t idx = static_cast<size_t>(i + k);
                        all_pos3d[idx * 3u + 0u] = static_cast<int32_t>(cur_rope);
                        all_pos3d[idx * 3u + 1u] = static_cast<int32_t>(cur_rope + r);
                        all_pos3d[idx * 3u + 2u] = static_cast<int32_t>(cur_rope + c);
                        all_vis_ptrs[idx] = img.embeddings_data() + static_cast<size_t>(k) * D;
                        end_rope_after[idx] = next_rope;
                        img_count_after[idx] = img_idx;
                    }
                }
                cur_rope = next_rope;
                i += n_img;
            } else {
                const size_t idx = static_cast<size_t>(i);
                all_pos3d[idx * 3u + 0u] = static_cast<int32_t>(cur_rope);
                all_pos3d[idx * 3u + 1u] = static_cast<int32_t>(cur_rope);
                all_pos3d[idx * 3u + 2u] = static_cast<int32_t>(cur_rope);
                cur_rope += 1;
                end_rope_after[idx] = cur_rope;
                img_count_after[idx] = img_idx;
                ++i;
            }
        }
        if (img_idx != images->size()) {
            throw std::runtime_error(plan_.arch + ": multimodal prompt has fewer image_pad spans than images");
        }
        if (buf_mrope_pos_ == nil) {
            buf_mrope_pos_ = ctx_.alloc_shared(static_cast<size_t>(chunk_size_) * 3u * sizeof(int32_t));
            if (ctx_.supports_residency_set()) {
                ctx_.add_resident_allocations({buf_mrope_pos_}, /*commit_now=*/true, /*required=*/false);
            }
        }
        if (embed_mode_ == EmbedMode::GPU_MLX_Q4 && buf_vis_embeds_ == nil) {
            buf_vis_embeds_ = ctx_.alloc_shared(static_cast<size_t>(chunk_size_) * static_cast<size_t>(D) * sizeof(float));
            buf_vis_rows_   = ctx_.alloc_shared(static_cast<size_t>(chunk_size_) * sizeof(uint32_t));
            if (ctx_.supports_residency_set()) {
                ctx_.add_resident_allocations({buf_vis_embeds_, buf_vis_rows_}, /*commit_now=*/true, /*required=*/false);
            }
        }
    }

    if (seq == df_owner_seq_) {
        flush_pending_spec_state();
    } else if (dflash_loaded_ && (!valid_active_seq(df_owner_seq_) || seqs_[df_owner_seq_].pos == 0)) {
        ensure_dflash_owner(seq);
    }
    if (seq == kDefaultSeq) {
        prefill_cancelled_ = false;
    }
    service_snapshot_pressure_and_volatility();

    const bool was_empty = (slot.pos == 0);
    const int total_end_pos = slot.pos + n_tokens;
    const int df_cap_from = (dflash_loaded_ && seq == df_owner_seq_)
        ? std::max(0, total_end_pos - dflash_->config().sliding_window)
        : -1;
    double total_gpu_ms = 0.0;
    int offset = 0;
    size_t committed_call_imgs = 0u;
    bool cancelled = false;
    while (offset < n_tokens) {
        if (seq == kDefaultSeq && offset > 0 && prefill_cancel_fn_ && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            cancelled = true;
            break;
        }
        const int eff_chunk = (ane_enabled_ && has_ane()) ? preferred_prefill_chunk_tokens() : chunk_size_;
        int M = std::min(eff_chunk, n_tokens - offset);
        if (is_mm && offset + M < n_tokens &&
            all_vis_ptrs[static_cast<size_t>(offset + M)] != nullptr &&
            all_vis_ptrs[static_cast<size_t>(offset + M - 1)] != nullptr) {
            int cut = offset + M - 1;
            while (cut > offset && all_vis_ptrs[static_cast<size_t>(cut - 1)] != nullptr) --cut;
            if (cut > offset) M = cut - offset;
        }
        const bool is_last     = (offset + M == n_tokens);
        const bool do_logits   = is_last && compute_logits;
        const bool do_argmax   = do_logits && (out_argmax != nullptr || !want_logits);
        const bool skip_logits = !want_logits;

        std::vector<RadixKvPool::CowCopyOp> cow_ops;
        prepare_kv_write_seq(seq, slot.pos, M, cow_ops);

        MultimodalChunkCtx mm_ctx{};
        const MultimodalChunkCtx* mm_ptr = nullptr;
        if (is_mm) {
            int32_t* p3d_dst = reinterpret_cast<int32_t*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            std::memcpy(p3d_dst, all_pos3d.data() + static_cast<size_t>(offset) * 3u,
                        static_cast<size_t>(M) * 3u * sizeof(int32_t));
            mm_ctx.pos3d_buf = buf_mrope_pos_;
            mm_ctx.pos3d_off = 0u;
            mm_ptr = &mm_ctx;
        }

        if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
            float* dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_embed_stage_ contents]);
            gather_embeddings_cpu(tokens + offset, M, dst);
            if (is_mm) {
                const size_t D = static_cast<size_t>(plan_.hidden_size);
                for (int k = 0; k < M; ++k) {
                    const float* vp = all_vis_ptrs[static_cast<size_t>(offset + k)];
                    if (vp != nullptr) {
                        std::memcpy(dst + static_cast<size_t>(k) * D, vp, D * sizeof(float));
                    }
                }
            }
        } else {
            uint32_t* dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int k = 0; k < M; ++k) dst[k] = static_cast<uint32_t>(tokens[offset + k]);
            if (is_mm) {
                const size_t D = static_cast<size_t>(plan_.hidden_size);
                float* ve_dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
                uint32_t* vr_dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
                uint32_t vc = 0u;
                for (int k = 0; k < M; ++k) {
                    const float* vp = all_vis_ptrs[static_cast<size_t>(offset + k)];
                    if (vp != nullptr) {
                        std::memcpy(ve_dst + static_cast<size_t>(vc) * D, vp, D * sizeof(float));
                        vr_dst[vc] = static_cast<uint32_t>(k);
                        ++vc;
                    }
                }
                if (vc > 0u) {
                    mm_ctx.vis_emb_buf = buf_vis_embeds_;
                    mm_ctx.vis_row_buf = buf_vis_rows_;
                    mm_ctx.vis_count   = vc;
                }
            }
        }

        DFlashCaptureCtx df_cap{};
        const int df_c0 = (df_cap_from >= 0) ? std::max(slot.pos, df_cap_from) : -1;
        const int df_c1 = slot.pos + M;
        const int df_n  = (df_cap_from >= 0 && df_c1 > df_c0) ? (df_c1 - df_c0) : 0;
        const int* df_pos3d_ptr = nullptr;
        int df_end_rd = slot.rope_delta;
        if (df_n > 0) {
            df_cap.src_row            = static_cast<uint32_t>(df_c0 - slot.pos);
            df_cap.dst_row            = 0u;
            df_cap.n_rows             = static_cast<uint32_t>(df_n);
            df_cap.commit_after       = true;
            df_cap.commit_pos_start   = static_cast<uint32_t>(df_c0);
            df_cap.commit_rope_offset = slot.rope_delta;
            if (is_mm) {
                df_pos3d_ptr = reinterpret_cast<const int*>(
                    all_pos3d.data() + static_cast<size_t>(offset + (df_c0 - slot.pos)) * 3u);
                df_end_rd = end_rope_after[static_cast<size_t>(offset + M - 1)] - df_c1;
                df_cap.commit_pos3d          = df_pos3d_ptr;
                df_cap.commit_end_rope_delta = df_end_rd;
            }
        }

        bool used_ane = false;
        if (ane_enabled_ && has_ane() && M >= 16) {
            const bool try_2half = can_ane_2half_ && !is_mm &&
                                   M > ane_split_->block_rows() &&
                                   M <= 2 * ane_split_->block_rows();
            const bool can_wide = !try_2half && ane_split_->has_wide_prefill() &&
                                  M > ane_split_->block_rows() &&
                                  M <= ane_split_->wide_block_rows();
            const bool can_primary = !try_2half && !can_wide &&
                                     ane_split_->choose_wide_schedule(static_cast<uint32_t>(M), false) ==
                                         AneSplitWideSchedule::OneHalf;
            if (try_2half || can_wide || can_primary) {
                double ane_ms = 0.0;
                try {
                    if (try_2half) {
                        used_ane = forward_chunk_ane_split_2half(
                            seq, static_cast<uint32_t>(M), static_cast<uint32_t>(slot.pos),
                            cow_ops, do_logits, do_argmax, skip_logits, /*use_wide=*/false, ane_ms, df_cap_from);
                    } else {
                        used_ane = forward_chunk_ane_split(
                            seq, static_cast<uint32_t>(M), static_cast<uint32_t>(slot.pos),
                            cow_ops, do_logits, do_argmax, skip_logits, can_wide, ane_ms, mm_ptr,
                            (df_n > 0) ? &df_cap : nullptr, static_cast<uint32_t>(std::max(0, df_c0)),
                            df_pos3d_ptr, df_end_rd);
                    }
                } catch (...) {
                    kv_pool_.rollback_cow_ops(slot.kv_pages, cow_ops);
                    sync_page_table_gpu(seq);
                    throw;
                }
                if (used_ane) {
                    total_gpu_ms += ane_ms;
                }
            }
        }

        if (!used_ane) @autoreleasepool {
            const bool is_decode = (M <= 8);
            mi::exec::CutPolicy cut_pol{};
            // Single unretained concurrent CB for fast decode (overlaps QKV / GDN projections on all GPU cores);
            // streaming commit cuts every 4 layers for prefill chunks (M > 8).
            cut_pol.first_after_visit = (!is_decode && plan_.num_layers >= 4) ? 2u : 0u;
            cut_pol.every_n_visits = is_decode ? 0u : 4u;
            cut_pol.unretained = true;
            cut_pol.serial = false;
            cut_pol.wait_mode = is_decode ? mi::exec::WaitMode::SharedEventSpin : mi::exec::WaitMode::Blocking;
            id<MTLComputeCommandEncoder> enc = step_runner_.begin(ctx_, cut_pol);
            if (!cow_ops.empty()) {
                encode_cow_page_copies(enc, cow_ops);
            }
            encode_chunk(enc, seq, static_cast<uint32_t>(M), static_cast<uint32_t>(slot.pos),
                         do_logits, do_argmax, skip_logits, &step_runner_, /*spec=*/nullptr, mm_ptr,
                         (df_n > 0) ? &df_cap : nullptr);
            const uint64_t ticket = step_runner_.submit();
            const auto timing = step_runner_.wait(
                ticket, "block_graph forward", /*span_gpu_time=*/is_decode,
                [&]() {
                    kv_pool_.rollback_cow_ops(slot.kv_pages, cow_ops);
                    sync_page_table_gpu(seq);
                });
            total_gpu_ms += timing.gpu_ms;
        }
        if (df_n > 0) {
            df_kv_len_ = df_c1;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }

        kv_pool_.finish_cow_ops(cow_ops);
        const int prev_pos = slot.pos;
        slot.tokens.insert(slot.tokens.end(), tokens + offset, tokens + offset + M);
        slot.pos += M;
        if (is_mm) {
            slot.rope_delta = end_rope_after[static_cast<size_t>(offset + M - 1)] - slot.pos;
            const size_t new_imgs = img_count_after[static_cast<size_t>(offset + M - 1)];
            while (committed_call_imgs < new_imgs) {
                slot.image_hashes.push_back(call_img_hashes[committed_call_imgs++]);
            }
            slot.img_sig = compute_img_sig_blk(slot.image_hashes);
        }
        if (num_attn_layers_ > 0) {
            kv_pool_.commit_tokens(slot.kv_pages, prev_pos, tokens + offset, M, slot.rope_delta, slot.img_sig);
        }
        offset += M;
    }

    if (pld_enabled_ && offset > 0) {
        if (was_empty) suffix_cache_.begin_turn();
        suffix_cache_.push_session_tokens(tokens, static_cast<size_t>(offset));
    }
    if (dflash_loaded_ && seq == df_owner_seq_ && offset > 0) {
        observe_dflash_prompt_vocab(tokens, offset);
    }
    if (out_argmax != nullptr && compute_logits && !cancelled) {
        const uint32_t* am = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
        *out_argmax = static_cast<int>(am[0]);
    }
    if (stats != nullptr) {
        stats->gpu_ms = total_gpu_ms;
        stats->tokens_processed = offset;
    }
}

const float* BlockGraphModel::prefill_seq_chunk(SeqId seq, const int* tokens, int n_tokens,
                                                bool compute_logits, int* out_argmax,
                                                StepStats* stats) {
    run_seq_forward(seq, tokens, n_tokens, compute_logits, /*want_logits=*/compute_logits, out_argmax, stats);
    return compute_logits ? reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]) : nullptr;
}

const float* BlockGraphModel::forward_batch_decode(const SeqId* seqs, const int* tokens, int B,
                                                   bool want_logits, int* out_argmax,
                                                   StepStats* stats) {
    if (!seqs || !tokens || B <= 0 || B > kMaxBatchSeqs) {
        throw std::invalid_argument(plan_.arch + ": forward_batch_decode invalid B=" + std::to_string(B));
    }
    if (B == 1) {
        run_seq_forward(seqs[0], tokens, 1, /*compute_logits=*/true, want_logits, out_argmax, stats);
        return want_logits ? reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]) : nullptr;
    }
    for (int b = 0; b < B; ++b) {
        if (seqs[b] == df_owner_seq_) {
            flush_pending_spec_state();
            break;
        }
    }

    // Validate distinct active sequences, token range, and max_seq_len.
    bool seen[kTotalSeqSlots] = {};
    uint32_t max_kv_len = 0u;
    bool any_rope_delta = false;
    for (int b = 0; b < B; ++b) {
        const SeqId s = seqs[b];
        if (!valid_active_seq(s)) {
            throw std::invalid_argument(plan_.arch + ": forward_batch_decode invalid SeqId " + std::to_string(s));
        }
        if (seen[s]) {
            throw std::invalid_argument(plan_.arch + ": duplicate SeqId " + std::to_string(s) + " in batch");
        }
        seen[s] = true;
        if (tokens[b] < 0 || tokens[b] >= plan_.vocab_size) {
            throw std::invalid_argument(plan_.arch + ": token id " + std::to_string(tokens[b]) + " outside vocabulary");
        }
        if (seqs_[s].pos + 1 > max_seq_len_) {
            throw std::runtime_error(plan_.arch + ": sequence " + std::to_string(s) +
                                     " exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
        }
        if (seqs_[s].rope_delta != 0) any_rope_delta = true;
        max_kv_len = std::max(max_kv_len, static_cast<uint32_t>(seqs_[s].pos + 1));
    }

    if (any_rope_delta) {
        if (want_logits && buf_batch_logits_ == nil) {
            const size_t bl_bytes = static_cast<size_t>(kMaxBatchSeqs) * static_cast<size_t>(plan_.vocab_size) * sizeof(float);
            buf_batch_logits_ = ctx_.alloc_shared(bl_bytes);
            if (ctx_.supports_residency_set()) {
                ctx_.add_resident_allocations({buf_batch_logits_}, /*commit_now=*/true, /*required=*/false);
            }
        }
        double total_ms = 0.0;
        const size_t V = static_cast<size_t>(plan_.vocab_size);
        float* bl_dst = want_logits ? reinterpret_cast<float*>([(id<MTLBuffer>)buf_batch_logits_ contents]) : nullptr;
        const float* lg_src = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
        for (int b = 0; b < B; ++b) {
            StepStats st_b{};
            int am_b = 0;
            run_seq_forward(seqs[b], &tokens[b], 1, /*compute_logits=*/true, want_logits,
                            out_argmax ? &am_b : nullptr, stats ? &st_b : nullptr);
            if (out_argmax) out_argmax[b] = am_b;
            if (want_logits && bl_dst != nullptr) {
                std::memcpy(bl_dst + static_cast<size_t>(b) * V, lg_src, V * sizeof(float));
            }
            total_ms += st_b.gpu_ms;
        }
        if (stats != nullptr) {
            stats->gpu_ms = total_ms;
            stats->tokens_processed = B;
        }
        return want_logits ? bl_dst : nullptr;
    }

    service_snapshot_pressure_and_volatility();

    const bool need_batch_logits_buf = want_logits || (!lm_head_.has_tile288_any_n() && !has_fast_lmhead());
    if (need_batch_logits_buf && buf_batch_logits_ == nil) {
        const size_t bl_bytes = static_cast<size_t>(kMaxBatchSeqs) * static_cast<size_t>(plan_.vocab_size) * sizeof(float);
        buf_batch_logits_ = ctx_.alloc_shared(bl_bytes);
        if (ctx_.supports_residency_set()) {
            ctx_.add_resident_allocations({buf_batch_logits_}, /*commit_now=*/true, /*required=*/false);
        }
    }

    // Prepare COW writable pages for every sequence in the batch sequentially (prevents any COW write race!).
    std::vector<std::vector<RadixKvPool::CowCopyOp>> per_seq_cow(static_cast<size_t>(B));
    std::vector<RadixKvPool::CowCopyOp> flat_cow_ops;
    try {
        for (int b = 0; b < B; ++b) {
            const SeqId s = seqs[b];
            prepare_kv_write_seq(s, seqs_[s].pos, 1, per_seq_cow[static_cast<size_t>(b)]);
            for (const auto& op : per_seq_cow[static_cast<size_t>(b)]) {
                flat_cow_ops.push_back(op);
            }
        }
    } catch (...) {
        for (int b = B - 1; b >= 0; --b) {
            if (!per_seq_cow[static_cast<size_t>(b)].empty()) {
                kv_pool_.rollback_cow_ops(seqs_[seqs[b]].kv_pages, per_seq_cow[static_cast<size_t>(b)]);
                sync_page_table_gpu(seqs[b]);
            }
        }
        throw;
    }

    // Upload per-sequence positions, kv_lens, slot indices, and active page-table rows.
    uint32_t* pos_ptr  = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_batch_pos_ contents]);
    uint32_t* kv_ptr   = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_batch_kv_len_ contents]);
    uint32_t* slot_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_batch_slots_ contents]);
    const uint32_t* seq_pt_base = (buf_seq_page_tables_ != nil)
        ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_seq_page_tables_ contents]) : nullptr;
    uint32_t* batch_pt_base = (buf_batch_page_table_ != nil)
        ? reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_batch_page_table_ contents]) : nullptr;

    for (int b = 0; b < B; ++b) {
        const SeqId s = seqs[b];
        const SeqSlot& slot = seqs_[s];
        pos_ptr[b]  = static_cast<uint32_t>(slot.pos);
        kv_ptr[b]   = static_cast<uint32_t>(slot.pos + 1);
        slot_ptr[b] = static_cast<uint32_t>(s);
        if (batch_pt_base != nullptr && seq_pt_base != nullptr && !slot.kv_pages.empty()) {
            std::memcpy(batch_pt_base + static_cast<size_t>(b) * pt_stride_,
                        seq_pt_base + static_cast<size_t>(s) * pt_stride_,
                        slot.kv_pages.size() * sizeof(uint32_t));
        }
    }

    if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
        float* dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_embed_stage_ contents]);
        gather_embeddings_cpu(tokens, B, dst);
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (int b = 0; b < B; ++b) dst[b] = static_cast<uint32_t>(tokens[b]);
    }

    const bool do_argmax = (out_argmax != nullptr || !want_logits);
    double gpu_dur = 0.0;
    @autoreleasepool {
        mi::exec::CutPolicy cut_pol{};
        cut_pol.first_after_visit = (plan_.num_layers >= 4) ? 2u : 0u;
        cut_pol.every_n_visits = 8u;
        cut_pol.unretained = true;
        cut_pol.serial = (B <= 8);
        cut_pol.wait_mode = mi::exec::WaitMode::SharedEventSpin;
        id<MTLComputeCommandEncoder> enc = step_runner_.begin(ctx_, cut_pol);
        if (!flat_cow_ops.empty()) {
            encode_cow_page_copies(enc, flat_cow_ops);
        }
        encode_batch_decode(enc, static_cast<uint32_t>(B), max_kv_len,
                            want_logits, do_argmax, buf_batch_logits_, &step_runner_);
        const uint64_t ticket = step_runner_.submit();
        const auto timing = step_runner_.wait(
            ticket, "block_graph forward_batch_decode", /*span_gpu_time=*/true,
            [&]() {
                for (int b = B - 1; b >= 0; --b) {
                    kv_pool_.rollback_cow_ops(seqs_[seqs[b]].kv_pages, per_seq_cow[static_cast<size_t>(b)]);
                    sync_page_table_gpu(seqs[b]);
                }
            });
        gpu_dur = timing.gpu_ms;
    }

    for (int b = 0; b < B; ++b) {
        const SeqId s = seqs[b];
        SeqSlot& slot = seqs_[s];
        kv_pool_.finish_cow_ops(per_seq_cow[static_cast<size_t>(b)]);
        if (num_attn_layers_ > 0) {
            kv_pool_.commit_tokens(slot.kv_pages, slot.pos, &tokens[b], 1, slot.rope_delta, slot.img_sig);
        }
        slot.tokens.push_back(tokens[b]);
        slot.pos += 1;
        if (s == quest_owner_seq_) {
            invalidate_quest_bounds((slot.pos - 1) / 32);
        }
        if (s == df_owner_seq_ && dflash_loaded_) {
            // Batched decode did not capture DFlash target hiddens for df_owner_seq_; keep ring metadata coherent.
            reset_dflash_ring(slot.pos, /*invalidate_history=*/true);
        }
    }

    if (out_argmax != nullptr) {
        const uint32_t* am = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
        for (int b = 0; b < B; ++b) {
            out_argmax[b] = static_cast<int>(am[b]);
        }
    }
    if (stats != nullptr) {
        stats->gpu_ms = gpu_dur;
        stats->tokens_processed = B;
    }
    return want_logits ? reinterpret_cast<const float*>([(id<MTLBuffer>)buf_batch_logits_ contents]) : nullptr;
}

const float* BlockGraphModel::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    run_seq_forward(kDefaultSeq, tokens, n_tokens, /*compute_logits=*/true, /*want_logits=*/true, out_argmax, stats);
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int BlockGraphModel::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    run_seq_forward(kDefaultSeq, &token, 1, /*compute_logits=*/true, /*want_logits=*/false, &next_tok, stats);
    return next_tok;
}

EncodedImage BlockGraphModel::encode_image_url(const std::string& url) {
    if (!has_vision()) {
        throw std::runtime_error(plan_.arch + ": vision tower weights not loaded");
    }
    return vision_->encode_url(url);
}

int BlockGraphModel::count_image_tokens_url(const std::string& url) const {
    if (!has_vision()) {
        throw std::runtime_error(plan_.arch + ": vision tower weights not loaded");
    }
    return vision_->count_image_tokens_url(url);
}

IngestedFrameResult BlockGraphModel::ingest_raw_frame_pair(const RawFramePairSpec& spec) {
    if (!has_vision()) {
        throw std::runtime_error(plan_.arch + ": vision tower weights not loaded");
    }
    return vision_->ingest_raw_frame_pair(spec);
}

const float* BlockGraphModel::forward_multimodal(const int* tokens, int n_tokens,
                                                 const std::vector<EncodedImage>& images,
                                                 int* out_argmax, StepStats* stats) {
    if (images.empty()) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }
    run_seq_forward(kDefaultSeq, tokens, n_tokens, /*compute_logits=*/true, /*want_logits=*/true,
                    out_argmax, stats, &images);
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

void BlockGraphModel::add_suffix_corpus(const int* tokens, int n_tokens) {
    if (!pld_enabled_ || !tokens || n_tokens <= 0) return;
    suffix_cache_.add_repo_doc(tokens, n_tokens);
}

void BlockGraphModel::ensure_spec_buffers(int need_logits_m, bool need_gdn_legacy_tape) {
    std::vector<id> new_res;
    if (buf_spec_argmax_out_ == nil) {
        buf_spec_argmax_out_ = ctx_.alloc_shared(static_cast<size_t>(kMaxSpecVerifyM) * sizeof(uint32_t));
        new_res.push_back(buf_spec_argmax_out_);
    }
    if (buf_spec_tree_pos_ == nil) {
        buf_spec_tree_pos_ = ctx_.alloc_shared(static_cast<size_t>(kMaxSpecTreeM) * sizeof(uint32_t));
        new_res.push_back(buf_spec_tree_pos_);
    }
    if (buf_spec_dag_masks_ == nil) {
        buf_spec_dag_masks_ = ctx_.alloc_shared(static_cast<size_t>(kMaxSpecTreeM) * 8u * sizeof(uint32_t));
        std::memset([(id<MTLBuffer>)buf_spec_dag_masks_ contents], 0,
                    static_cast<size_t>(kMaxSpecTreeM) * 8u * sizeof(uint32_t));
        new_res.push_back(buf_spec_dag_masks_);
    }
    if (need_logits_m > spec_logits_cap_m_) {
        if (buf_spec_logits_ != nil && ctx_.supports_residency_set()) {
            ctx_.remove_resident_allocations({buf_spec_logits_}, /*commit_now=*/true);
        }
        const size_t sz = static_cast<size_t>(need_logits_m) * static_cast<size_t>(plan_.vocab_size) * sizeof(float);
        buf_spec_logits_ = ctx_.alloc_shared(sz);
        spec_logits_cap_m_ = need_logits_m;
        new_res.push_back(buf_spec_logits_);
    }
    if (num_conv_layers_ > 0) {
        const size_t Ds = static_cast<size_t>(plan_.hidden_size);
        for (int l = 0; l < plan_.num_layers; ++l) {
            LayerState& st = states_[static_cast<size_t>(l)];
            if (layers_[static_cast<size_t>(l)].plan.mixer != SeqMixerKind::SHORT_CONV) continue;
            if (st.conv_spec_saved == nil && st.conv_state_bytes > 0u) {
                st.conv_spec_saved = ctx_.alloc_private(st.conv_state_bytes);
                new_res.push_back(st.conv_spec_saved);
            }
            if (st.conv_spec_uv_tape == nil) {
                st.conv_spec_uv_tape = ctx_.alloc_private(static_cast<size_t>(kMaxSpecVerifyM) * Ds * sizeof(float));
                new_res.push_back(st.conv_spec_uv_tape);
            }
        }
    }
    if (num_gdn_layers_ > 0) {
        if (gdn_exec_.has_tree_wy()) {
            const size_t n_gl = static_cast<size_t>(num_gdn_layers_);
            auto a256 = [](size_t b) -> size_t { return (b + 255ull) & ~255ull; };
            gdn_wy_qkv_stride_ = a256(8ull * static_cast<size_t>(gdn_conv_dim_) * sizeof(float));
            gdn_wy_k_stride_   = a256(8ull * static_cast<size_t>(gdn_hk_) * static_cast<size_t>(gdn_dk_) * sizeof(float));
            gdn_wy_u_stride_   = a256(8ull * static_cast<size_t>(gdn_hv_) * static_cast<size_t>(gdn_dv_) * sizeof(float));
            gdn_wy_g_stride_   = a256(8ull * static_cast<size_t>(gdn_hv_) * 2ull * sizeof(float));
            for (int s = 0; s < 2; ++s) {
                if (buf_gdn_wy_qkv_[s] == nil) {
                    buf_gdn_wy_qkv_[s] = ctx_.alloc_private(n_gl * gdn_wy_qkv_stride_);
                    new_res.push_back(buf_gdn_wy_qkv_[s]);
                }
                if (buf_gdn_wy_k_[s] == nil) {
                    buf_gdn_wy_k_[s] = ctx_.alloc_private(n_gl * gdn_wy_k_stride_);
                    new_res.push_back(buf_gdn_wy_k_[s]);
                }
                if (buf_gdn_wy_u_[s] == nil) {
                    buf_gdn_wy_u_[s] = ctx_.alloc_private(n_gl * gdn_wy_u_stride_);
                    new_res.push_back(buf_gdn_wy_u_[s]);
                }
                if (buf_gdn_wy_gamma_[s] == nil) {
                    buf_gdn_wy_gamma_[s] = ctx_.alloc_private(n_gl * gdn_wy_g_stride_);
                    new_res.push_back(buf_gdn_wy_gamma_[s]);
                }
            }
            if (buf_gdn_tree_params_ == nil) {
                buf_gdn_tree_params_ = ctx_.alloc_shared(sizeof(GdnTreeParamsHost));
                std::memset([(id<MTLBuffer>)buf_gdn_tree_params_ contents], 0, sizeof(GdnTreeParamsHost));
                new_res.push_back(buf_gdn_tree_params_);
            }
            if (buf_gdn_tree_wy_params_ == nil) {
                buf_gdn_tree_wy_params_ = ctx_.alloc_shared(sizeof(GdnTreeWyParamsHost));
                std::memset([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], 0, sizeof(GdnTreeWyParamsHost));
                new_res.push_back(buf_gdn_tree_wy_params_);
            }
        }
        if (need_gdn_legacy_tape || !gdn_exec_.has_tree_wy()) {
            const size_t max_gdn_m = static_cast<size_t>(kMaxSpecSampleM);
            const size_t qkv_bytes = max_gdn_m * static_cast<size_t>(gdn_conv_dim_) * sizeof(float);
            const size_t ab_bytes  = max_gdn_m * static_cast<size_t>(gdn_hv_) * sizeof(float);
            for (int l = 0; l < plan_.num_layers; ++l) {
                LayerState& st = states_[static_cast<size_t>(l)];
                if (layers_[static_cast<size_t>(l)].plan.mixer != SeqMixerKind::GATED_DELTA_NET) continue;
                if (st.gdn_spec_conv_saved == nil && st.gdn_conv_state_bytes > 0u) {
                    st.gdn_spec_conv_saved = ctx_.alloc_private(st.gdn_conv_state_bytes);
                    new_res.push_back(st.gdn_spec_conv_saved);
                }
                if (st.gdn_spec_ssm_saved == nil && st.gdn_ssm_state_bytes > 0u) {
                    st.gdn_spec_ssm_saved = ctx_.alloc_private(st.gdn_ssm_state_bytes);
                    new_res.push_back(st.gdn_spec_ssm_saved);
                }
                if (st.gdn_spec_qkv_tape == nil && qkv_bytes > 0u) {
                    st.gdn_spec_qkv_tape = ctx_.alloc_private(qkv_bytes);
                    new_res.push_back(st.gdn_spec_qkv_tape);
                }
                if (st.gdn_spec_a_tape == nil && ab_bytes > 0u) {
                    st.gdn_spec_a_tape = ctx_.alloc_private(ab_bytes);
                    new_res.push_back(st.gdn_spec_a_tape);
                }
                if (st.gdn_spec_b_tape == nil && ab_bytes > 0u) {
                    st.gdn_spec_b_tape = ctx_.alloc_private(ab_bytes);
                    new_res.push_back(st.gdn_spec_b_tape);
                }
            }
        }
    }
    if (!new_res.empty() && ctx_.supports_residency_set()) {
        ctx_.add_resident_allocations(new_res, /*commit_now=*/true, /*required=*/false);
    }
}

void BlockGraphModel::encode_conv_spec_rollback(id enc_id, SeqId seq, uint32_t acc_tokens) const {
    if (num_conv_layers_ == 0 || pso_conv_rollback_ == nil) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_rollback_];
    for (int l = 0; l < plan_.num_layers; ++l) {
        const LayerPlan& lp = layers_[static_cast<size_t>(l)].plan;
        if (lp.mixer != SeqMixerKind::SHORT_CONV) continue;
        const LayerState& st = states_[static_cast<size_t>(l)];
        if (st.conv_state == nil || st.conv_spec_saved == nil || st.conv_spec_uv_tape == nil) continue;
        const size_t cs_off = static_cast<size_t>(seq) * st.conv_slot_stride_bytes;
        const BlockConvSpecParamsHost csp{
            0u, D, static_cast<uint32_t>(lp.conv_kernel_size), 0u, acc_tokens, 0u, 0u, 0u
        };
        bind_buffers(enc, {st.conv_spec_saved, st.conv_spec_uv_tape, {st.conv_state, cs_off}});
        [enc setBytes:&csp length:sizeof(csp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier(enc);
}

void BlockGraphModel::encode_gdn_spec_rollback(id enc_id, SeqId seq, uint32_t acc_tokens, bool full_accept) const {
    if (num_gdn_layers_ == 0) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto copy_u32 = [&](id src_b, size_t src_o, id dst_b, size_t dst_o, size_t bytes) {
        const uint32_t n_f32 = static_cast<uint32_t>(bytes / sizeof(float));
        if (n_f32 == 0u) return;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
        bind_buffers(enc, {{src_b, src_o}, {dst_b, dst_o}});
        [enc setBytes:&n_f32 length:sizeof(n_f32) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_f32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, n_f32), 1, 1)];
    };

    if (full_accept) {
        // All M speculative tokens were accepted: gdn_conv_state is already at post-M; commit saved SSM state in parallel!
        for (int l = 0; l < plan_.num_layers; ++l) {
            if (layers_[static_cast<size_t>(l)].plan.mixer != SeqMixerKind::GATED_DELTA_NET) continue;
            const LayerState& st = states_[static_cast<size_t>(l)];
            if (st.gdn_ssm_state == nil || st.gdn_spec_ssm_saved == nil) continue;
            const size_t ss_off = static_cast<size_t>(seq) * st.gdn_ssm_slot_stride_bytes;
            copy_u32(st.gdn_spec_ssm_saved, 0u, st.gdn_ssm_state, ss_off, st.gdn_ssm_state_bytes);
        }
        barrier(enc);
        return;
    }

    // Partial/0 accept: st.gdn_ssm_state was NEVER overwritten during speculative verify (zero 75.5 MiB copy!).
    // Restore tiny conv state for all GDN layers in parallel, then replay acc_tokens in-place.
    for (int l = 0; l < plan_.num_layers; ++l) {
        if (layers_[static_cast<size_t>(l)].plan.mixer != SeqMixerKind::GATED_DELTA_NET) continue;
        const LayerState& st = states_[static_cast<size_t>(l)];
        if (st.gdn_conv_state == nil || st.gdn_spec_conv_saved == nil) continue;
        const size_t cs_off = static_cast<size_t>(seq) * st.gdn_conv_slot_stride_bytes;
        copy_u32(st.gdn_spec_conv_saved, 0u, st.gdn_conv_state, cs_off, st.gdn_conv_state_bytes);
    }
    barrier(enc);
    if (acc_tokens == 0u) return;

    for (int l = 0; l < plan_.num_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        if (lw.plan.mixer != SeqMixerKind::GATED_DELTA_NET) continue;
        const LayerState& st = states_[static_cast<size_t>(l)];
        if (st.gdn_conv_state == nil || st.gdn_ssm_state == nil ||
            st.gdn_spec_qkv_tape == nil || st.gdn_spec_a_tape == nil || st.gdn_spec_b_tape == nil) {
            continue;
        }
        const size_t cs_off = static_cast<size_t>(seq) * st.gdn_conv_slot_stride_bytes;
        const size_t ss_off = static_cast<size_t>(seq) * st.gdn_ssm_slot_stride_bytes;
        gdn_exec_.encode_prework(enc, st.gdn_spec_qkv_tape, lw.gdn_conv1d_w, st.gdn_conv_state,
                                 buf_gdn_qkvc_, buf_gdn_q_, buf_gdn_k_,
                                 st.gdn_spec_a_tape, st.gdn_spec_b_tape,
                                 lw.gdn_a_log, lw.gdn_dt_bias, buf_gdn_g_, buf_gdn_beta_,
                                 acc_tokens, plan_.norm_eps, /*use_f16=*/false, cs_off);
        barrier(enc);
        gdn_exec_.encode_conv_update(enc, st.gdn_spec_qkv_tape, st.gdn_conv_state, acc_tokens, cs_off);
        gdn_exec_.encode_recurrence(enc, buf_gdn_q_, buf_gdn_k_, buf_gdn_qkvc_,
                                    buf_gdn_g_, buf_gdn_beta_,
                                    st.gdn_ssm_state, st.gdn_ssm_state,
                                    buf_gdn_y_, 0u, acc_tokens, /*use_f16=*/false, ss_off, ss_off);
        barrier(enc);
    }
}

void BlockGraphModel::encode_gdn_tree_wy_commit_all(id enc_id, SeqId seq, uint32_t bank_slot,
                                                    const uint32_t* path, uint32_t len,
                                                    uint32_t commit_pos) const {
    if (num_gdn_layers_ == 0 || len == 0u || !gdn_exec_.has_tree_wy()) return;
    const uint32_t s = bank_slot & 1u;
    if (buf_gdn_wy_qkv_[s] == nil || buf_gdn_wy_k_[s] == nil ||
        buf_gdn_wy_u_[s] == nil || buf_gdn_wy_gamma_[s] == nil) return;

    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    GdnPrevConvParamsHost cp{};
    cp.prev_len = std::min<uint32_t>(len, 8u);
    for (uint32_t j = 0u; j < cp.prev_len; ++j) cp.prev_path[j] = path ? path[j] : j;

    // Dispatch conv-state commits and Tree-WY rank-L SSM commits across all GDN layers concurrently, then 1 barrier!
    for (int l = 0; l < plan_.num_layers; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        if (lw.plan.mixer != SeqMixerKind::GATED_DELTA_NET) continue;
        const int gi = gdn_layer_idx_[static_cast<size_t>(l)];
        if (gi < 0) continue;
        const LayerState& st = states_[static_cast<size_t>(l)];
        const size_t cs_off  = static_cast<size_t>(seq) * st.gdn_conv_slot_stride_bytes;
        const size_t ss_off  = static_cast<size_t>(seq) * st.gdn_ssm_slot_stride_bytes;
        const size_t qkv_off = static_cast<size_t>(gi) * gdn_wy_qkv_stride_;
        const size_t k_off   = static_cast<size_t>(gi) * gdn_wy_k_stride_;
        const size_t u_off   = static_cast<size_t>(gi) * gdn_wy_u_stride_;
        const size_t g_off   = static_cast<size_t>(gi) * gdn_wy_g_stride_;
        gdn_exec_.encode_conv_commit_path(enc, buf_gdn_wy_qkv_[s], qkv_off,
                                          lw.gdn_conv1d_w, st.gdn_conv_state, cs_off,
                                          lw.gdn_a_log, lw.gdn_dt_bias, buf_dummy_, cp);
        gdn_exec_.encode_tree_wy_commit(enc, buf_gdn_wy_k_[s], k_off,
                                        buf_gdn_wy_u_[s], u_off,
                                        buf_gdn_wy_gamma_[s], g_off,
                                        st.gdn_ssm_state, ss_off, st.gdn_ssm_state, ss_off,
                                        path, len, gdn_sr_salt(commit_pos, l));
    }
    barrier(enc);
}

void BlockGraphModel::encode_kv_compact_path(id enc_id, SeqId seq, uint32_t dst_start,
                                             const uint32_t* src_pos, uint32_t count) const {
    if (num_attn_layers_ == 0 || pso_kv_compact_path_ == nil || !src_pos || count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t Hkv = static_cast<uint32_t>(plan_.num_kv_heads);
    const uint32_t Dh  = static_cast<uint32_t>(plan_.head_dim);
    const size_t pt_off = seq_pt_byte_offset(seq);
    BlockKvCompactParamsHost cp{};
    cp.Hkv = Hkv;
    cp.Dh = Dh;
    cp.dst_start = dst_start;
    cp.count = std::min<uint32_t>(count, 16u);
    for (uint32_t i = 0u; i < cp.count; ++i) cp.src_pos[i] = src_pos[i];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_path_];
    for (int l = 0; l < plan_.num_layers; ++l) {
        if (!is_attn_mixer(layers_[static_cast<size_t>(l)].plan.mixer)) continue;
        use_kv_slab_resources(enc, l, /*write=*/true);
        bind_buffers(enc, {states_[static_cast<size_t>(l)].buf_slab_table, {buf_seq_page_tables_, pt_off}});
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier(enc);
}

void BlockGraphModel::init_dflash(const std::string& model_path) {
    dflash_loaded_ = false;
    df_use_1cb_ = false;
    if (cfg_.dflash_dir.empty() || cfg_.dflash_dir == "off" || cfg_.dflash_dir == "none") {
        return;
    }

    std::string resolved;
    if (cfg_.dflash_dir == "auto") {
        resolved = resolve_auto_dflash_dir(model_path, plan_.hidden_size, plan_.vocab_size, plan_.num_layers);
        if (resolved.empty()) return;
    } else {
        resolved = cfg_.dflash_dir;
    }

    try {
        dflash_ = std::make_unique<DFlashEngine>(ctx_, resolved);
        const DFlashConfig& dcfg = dflash_->config();
        if (!dflash_->ready()) {
            throw std::runtime_error("Failed to initialize DFlash 2 engine from " + resolved);
        }
        if (dcfg.hidden_size != plan_.hidden_size || dcfg.vocab_size != plan_.vocab_size) {
            throw std::runtime_error("DFlash 2 hidden_size/vocab_size mismatch with target " + plan_.arch);
        }
        if (dcfg.block_size < 2 || dcfg.block_size > 8) {
            throw std::runtime_error("Unsupported DFlash 2 block_size=" + std::to_string(dcfg.block_size) + " (expected 2..8)");
        }
        if (dcfg.head_dim != 128) {
            throw std::runtime_error("Unsupported DFlash 2 head_dim=" + std::to_string(dcfg.head_dim) + " (expected 128)");
        }
        if (dcfg.num_heads <= 0 || dcfg.num_kv_heads <= 0 || (dcfg.num_heads % dcfg.num_kv_heads) != 0) {
            throw std::runtime_error("Invalid DFlash 2 head counts");
        }
        if (dcfg.conv_kernel_size != 2) {
            throw std::runtime_error("Unsupported DFlash 2 conv_kernel_size=" + std::to_string(dcfg.conv_kernel_size));
        }
        if (dcfg.selector_top_k <= 0 || dcfg.selector_top_k > 256) {
            throw std::runtime_error("DFlash 2 selector_top_k out of range");
        }
        for (int tid : dcfg.target_layer_ids) {
            if (tid < 0 || tid >= plan_.num_layers) {
                throw std::runtime_error("DFlash 2 target_layer_id=" + std::to_string(tid) +
                                         " out of range for num_layers=" + std::to_string(plan_.num_layers));
            }
        }
        const uint32_t H = static_cast<uint32_t>(plan_.hidden_size);
        const size_t n_tgt = dcfg.target_layer_ids.size();
        if (dflash_->fc().out_dim != H || dflash_->fc().in_dim != static_cast<uint32_t>(n_tgt) * H) {
            throw std::runtime_error("DFlash 2 fc.weight shape mismatch with target_layer_ids x hidden_size");
        }

        df_sel_top_k_ = std::clamp<uint32_t>(std::max<uint32_t>(32u, static_cast<uint32_t>(dcfg.selector_top_k)), 1u, 32u);
        const TensorView empty_tv{};
        const bool has_raw_q4_lmh = lm_head_.is_q4_native() &&
                                    lm_head_.w.buffer != nil && lm_head_.s.buffer != nil && lm_head_.b.buffer != nil;
        df_pso_ = dflash_->build_pipelines(ctx_,
                                           has_raw_q4_lmh ? lm_head_.w : empty_tv,
                                           has_raw_q4_lmh ? lm_head_.s : empty_tv,
                                           has_raw_q4_lmh ? lm_head_.b : empty_tv,
                                           df_sel_top_k_);

        // Build dedicated LinearExec for DFlash's Q4 layers (completely isolated from target quant format!).
        // Register ONLY the shapes DFlash actually invokes through LinearExec (fc, k_proj, v_proj, down_proj, SwiGLU)
        // with minimal roles so warm load stays <0.1s.
        {
            std::vector<mi::LinearShape> df_lin;
            std::vector<std::pair<uint32_t, uint32_t>> df_sw;
            constexpr uint32_t kDfStore = (1u << mi::LIN1_ST) | (1u << mi::LIN2_ST) | (1u << mi::LIN3_ST) |
                                          (1u << mi::LIN8_ST) | (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) |
                                          (1u << mi::LINT_ST);
            constexpr uint32_t kDfPart  = (1u << mi::LIN1_P) | (1u << mi::LIN2_P) | (1u << mi::LIN3_P) |
                                          (1u << mi::LIN8_P) | (1u << mi::LIN8_P8);
            auto add_df_lin = [&](const DFlashQ4Weight& dw, uint32_t roles) {
                if (dw.w.buffer == nil && dw.tile.buffer == nil) return;
                if (!mi::linear_supported(dw.out_dim, dw.in_dim)) return;
                const Q4MatRef r = df_as_q4_ref(dw);
                const bool a16 = r.aligned16();
                for (auto& x : df_lin) {
                    if (x.N == r.out_dim && x.K == r.in_dim && x.a16 == a16) {
                        x.roles |= roles;
                        return;
                    }
                }
                df_lin.push_back(mi::LinearShape{r.out_dim, r.in_dim, a16, roles});
            };
            auto add_df_sw = [&](const DFlashQ4Weight& g) {
                if (g.w.buffer == nil && g.tile.buffer == nil) return;
                if (!mi::swiglu_supported(g.out_dim, g.in_dim)) return;
                const std::pair<uint32_t, uint32_t> nk{g.out_dim, g.in_dim};
                if (std::find(df_sw.begin(), df_sw.end(), nk) == df_sw.end()) df_sw.push_back(nk);
            };
            add_df_lin(dflash_->fc(), kDfStore | kDfPart);
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                add_df_sw(dl.gate_proj);
                add_df_lin(dl.k_proj, kDfStore);
                add_df_lin(dl.v_proj, kDfStore);
                add_df_lin(dl.down_proj, kDfStore | kDfPart);
            }
            LinearExecConfig lcfg{};
            lcfg.cache_tag = "blk_dflash_lin";
            lcfg.enable_metal4_nax = false;
            lcfg.enable_smalln_fallback = true;
            lcfg.enable_q4d_gemv1 = false;
            lcfg.enable_tile_q4 = dflash_->has_tiled_mlp();
            lcfg.imm_mask = 0x7u;
            lcfg.tg_mult32 = true;
            df_lin_exec_.init(ctx_, df_lin, df_sw, lcfg);
        }

        // Allocate DFlash sliding-window KV ring & dedicated scratch buffers.
        const size_t B = static_cast<size_t>(dcfg.block_size);
        const size_t P = B - 1u;
        const size_t Hs = static_cast<size_t>(H);
        const size_t Hq_df = static_cast<size_t>(dcfg.num_heads);
        const size_t Hkv_df = static_cast<size_t>(dcfg.num_kv_heads);
        const size_t Dh_df = static_cast<size_t>(dcfg.head_dim);
        const size_t I_df = static_cast<size_t>(dcfg.intermediate_size);
        const size_t L_df = static_cast<size_t>(dcfg.num_layers);
        const size_t G_dyn = 2u * static_cast<size_t>(dcfg.conv_kernel_size) *
                             (Hs / static_cast<size_t>(std::max(1, dcfg.conv_group_size)));
        const size_t num_chunks = std::max<size_t>(256u, ceil_div(static_cast<uint32_t>(plan_.vocab_size), 2048u));

        size_t df_kv_bytes = 0u;
        df_k_cache_.assign(L_df, nil);
        df_v_cache_.assign(L_df, nil);
        const size_t ring_sz = Hkv_df * static_cast<size_t>(dcfg.sliding_window) * Dh_df * sizeof(uint16_t);
        for (size_t l = 0; l < L_df; ++l) {
            df_k_cache_[l] = ctx_.alloc_private(ring_sz);
            df_v_cache_[l] = ctx_.alloc_private(ring_sz);
            df_kv_bytes += 2u * ring_sz;
        }

        const size_t split_2h_rows = (ane_split_ && ane_split_->ready())
            ? (2u * static_cast<size_t>(std::max(ane_split_->block_rows(), ane_split_->wide_block_rows())))
            : 0u;
        df_cap_rows_   = std::max<size_t>(static_cast<size_t>(chunk_size_), split_2h_rows);
        df_ctx_chunk_  = static_cast<uint32_t>(std::max<size_t>(B, std::min<size_t>(128u, df_cap_rows_)));
        df_max_splits_ = std::max<size_t>(4096u, Hq_df * B * 16u);

        buf_df_capture_     = ctx_.alloc_private(df_cap_rows_ * n_tgt * Hs * sizeof(uint16_t));
        buf_df_ctx_fc_h_    = ctx_.alloc_private(static_cast<size_t>(df_ctx_chunk_) * Hs * sizeof(float));
        buf_df_ctx_fc_x_    = ctx_.alloc_private(static_cast<size_t>(df_ctx_chunk_) * Hs * sizeof(uint16_t));
        buf_df_ctx_k_       = ctx_.alloc_private(std::max<size_t>(1u, L_df) * static_cast<size_t>(df_ctx_chunk_) * Hkv_df * Dh_df * sizeof(float));
        buf_df_ctx_v_       = ctx_.alloc_private(std::max<size_t>(1u, L_df) * static_cast<size_t>(df_ctx_chunk_) * Hkv_df * Dh_df * sizeof(float));
        buf_df_ids_         = ctx_.alloc_shared(B * sizeof(uint32_t));
        buf_df_h_           = ctx_.alloc_shared(B * Hs * sizeof(float));
        buf_df_x_           = ctx_.alloc_private(B * Hs * sizeof(uint16_t));
        buf_df_x2_          = ctx_.alloc_private(B * Hs * sizeof(uint16_t));
        buf_df_dyn_         = ctx_.alloc_private(B * G_dyn * sizeof(float));
        buf_df_q_           = ctx_.alloc_private(B * Hq_df * Dh_df * sizeof(float));
        buf_df_k_           = ctx_.alloc_private(B * Hkv_df * Dh_df * sizeof(float));
        buf_df_v_           = ctx_.alloc_private(B * Hkv_df * Dh_df * sizeof(float));
        buf_df_q_h_         = ctx_.alloc_private(Hq_df * 8u * Dh_df * sizeof(uint16_t));
        buf_df_kn_          = ctx_.alloc_private(Hkv_df * B * Dh_df * sizeof(uint16_t));
        buf_df_vn_          = ctx_.alloc_private(Hkv_df * B * Dh_df * sizeof(uint16_t));
        buf_df_attn_out_    = ctx_.alloc_private(B * Hq_df * Dh_df * sizeof(uint16_t));
        buf_df_split_o_     = ctx_.alloc_private(df_max_splits_ * Dh_df * sizeof(uint16_t));
        buf_df_split_lse_   = ctx_.alloc_private(df_max_splits_ * sizeof(float));
        const size_t o_bytes = std::max(
            B * Hs * sizeof(float),
            DFlashEngine::part_sq_bytes(std::max<uint32_t>(static_cast<uint32_t>(B), df_ctx_chunk_), H));
        buf_df_o_           = ctx_.alloc_private(o_bytes);
        buf_df_mlp_gate_    = ctx_.alloc_private(B * std::max<size_t>(1u, I_df) * sizeof(uint16_t));
        const size_t sk_max = std::max<size_t>(8u, std::max<size_t>(df_pso_.fc_sk, df_pso_.down_sk));
        buf_df_sk_part_     = ctx_.alloc_private(sk_max * std::max<size_t>(B, 16u) * Hs * sizeof(float));
        buf_df_topk_part_   = ctx_.alloc_private(P * num_chunks * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
        buf_df_topk_out_    = ctx_.alloc_shared(P * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
        buf_df_sel_h_       = ctx_.alloc_shared(P * static_cast<size_t>(dcfg.selector_rank) * sizeof(uint16_t));
        buf_df_draft_dists_ = ctx_.alloc_shared(P * sizeof(DraftDist));

        if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
            df_mask_embed_.assign(Hs, 0.0f);
            const int mid = std::clamp(dcfg.mask_token_id, 0, plan_.vocab_size - 1);
            gather_embeddings_cpu(&mid, 1, df_mask_embed_.data());
        }

        df_use_1cb_ = (embed_mode_ == EmbedMode::GPU_MLX_Q4) &&
                      dflash_->has_gpu_codebooks() &&
                      (pso_embed_gpu_ != nil) &&
                      (df_pso_.cand_select != nil);

        const uint32_t V_u = static_cast<uint32_t>(plan_.vocab_size);
        df_draft_vocab_base_ = (V_u > 65536u) ? 32768u : V_u;
        df_draft_vocab_size_ = df_draft_vocab_base_;
        df_draft_special_lo_ = (V_u > 1024u) ? (V_u - 512u) : V_u;
        df_draft_miss_mask_  = 0u;

        info_.mapped_weight_bytes += dflash_->gpu_weight_bytes();
        info_.kv_cache_bytes      += df_kv_bytes;
        dflash_loaded_ = true;
    } catch (const std::exception& e) {
        df_k_cache_.clear();
        df_v_cache_.clear();
        dflash_.reset();
        dflash_loaded_ = false;
        df_use_1cb_ = false;
        if (cfg_.dflash_explicit) {
            throw;
        }
        std::fprintf(stderr, "[dflash] Disabling DFlash drafter (%s)\n", e.what());
    }
}

void BlockGraphModel::maybe_widen_dflash_vocab(int tok) noexcept {
    const uint32_t V_u = static_cast<uint32_t>(plan_.vocab_size);
    if (df_draft_vocab_size_ >= V_u || tok < 0) return;
    const uint32_t utok = static_cast<uint32_t>(tok);
    if (utok >= df_draft_special_lo_) return;
    const bool missed = (utok >= df_draft_vocab_size_);
    df_draft_miss_mask_ = ((df_draft_miss_mask_ << 1u) | (missed ? 1u : 0u)) & 0xFFFFu;
    if (!missed) return;
    if (__builtin_popcount(df_draft_miss_mask_) >= 2) {
        constexpr uint32_t kMedVocab = 65536u;
        constexpr uint32_t kHiVocab  = 151936u;
        if (df_draft_vocab_size_ < kMedVocab && kMedVocab < V_u) {
            df_draft_vocab_size_ = kMedVocab;
        } else if (df_draft_vocab_size_ < kHiVocab && kHiVocab < V_u) {
            df_draft_vocab_size_ = kHiVocab;
        } else {
            df_draft_vocab_size_ = V_u;
        }
        df_draft_miss_mask_ = 0u;
    }
}

void BlockGraphModel::observe_dflash_prompt_vocab(const int* tokens, int n_tokens) noexcept {
    if (!tokens || n_tokens < 16) return;
    const uint32_t V_u = static_cast<uint32_t>(plan_.vocab_size);
    if (df_draft_vocab_size_ >= V_u) return;
    constexpr uint32_t kFastVocab = 32768u;
    constexpr uint32_t kMedVocab  = 65536u;
    constexpr uint32_t kHiVocab   = 151936u;
    int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
    for (int i = 0; i < n_tokens; ++i) {
        const int tk = tokens[i];
        if (tk < 0 || static_cast<uint32_t>(tk) >= df_draft_special_lo_) continue;
        ++n_reg;
        const uint32_t utk = static_cast<uint32_t>(tk);
        if (utk >= kFastVocab) ++n_gt32;
        if (utk >= kMedVocab)  ++n_gt64;
        if (utk >= kHiVocab)   ++n_gt152;
    }
    if (n_reg >= 16) {
        if (n_gt152 * 10 > n_reg) {
            df_draft_vocab_size_ = V_u;
        } else if (n_gt64 * 10 > n_reg && df_draft_vocab_size_ < kHiVocab) {
            df_draft_vocab_size_ = std::min<uint32_t>(kHiVocab, V_u);
        } else if (n_gt32 * 10 > n_reg && df_draft_vocab_size_ < kMedVocab) {
            df_draft_vocab_size_ = std::min<uint32_t>(kMedVocab, V_u);
        }
    }
}

void BlockGraphModel::reset_dflash_ring(int new_pos, bool invalidate_history) {
    if (!dflash_loaded_ || !dflash_) return;
    if (new_pos <= 0) {
        df_kv_len_ = 0;
        df_ring_valid_from_ = 0;
        df_ring_max_written_ = 0;
        df_ema_acc_ = 0.45f;
        df_ema_d0_hit_ = 0.65f;
        df_ema_d0_pred_ = 0.65f;
        df_last_m8_chosen_ = dflash_->config().block_size;
        df_temp_cal_.reset();
        df_draft_vocab_size_ = df_draft_vocab_base_;
        df_draft_miss_mask_  = 0u;
        return;
    }
    if (invalidate_history) {
        df_kv_len_ = new_pos;
        df_ring_valid_from_ = new_pos;
        df_ring_max_written_ = new_pos;
        return;
    }
    const int win = dflash_->config().sliding_window;
    df_kv_len_ = std::min(df_kv_len_, new_pos);
    if (df_ring_max_written_ > new_pos) {
        df_ring_valid_from_ = std::max(df_ring_valid_from_, df_ring_max_written_ - win);
    }
    if (df_kv_len_ < new_pos) {
        df_kv_len_ = new_pos;
        df_ring_valid_from_ = new_pos;
    }
}

void BlockGraphModel::ensure_dflash_owner(SeqId seq) {
    if (df_owner_seq_ == seq) return;
    flush_pending_spec_state();
    df_owner_seq_ = seq;
    reset_dflash_ring(valid_active_seq(seq) ? seqs_[seq].pos : 0, /*invalidate_history=*/true);
}

void BlockGraphModel::flush_pending_spec_state() {
    const bool need_gdn    = df_gdn_rb_active_;
    const bool need_gdn_wy = gdn_wy_pending_commit_ && (gdn_wy_pending_len_ > 0u);
    const bool need_conv   = df_conv_rb_active_;
    const bool need_df     = dflash_loaded_ && (df_pending_commit_ > 0);
    if (!need_gdn && !need_gdn_wy && !need_conv && !need_df) return;

    const int  gdn_toks = df_pending_gdn_rb_tokens_;
    const bool gdn_full = df_gdn_rb_full_accept_;
    const int  conv_toks = df_pending_conv_rb_tokens_;
    const int  df_n      = df_pending_commit_;
    const int  df_pos    = df_pending_pos_;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (need_gdn_wy) {
            encode_gdn_tree_wy_commit_all(enc, df_owner_seq_, gdn_wy_slot_,
                                          gdn_wy_pending_path_, gdn_wy_pending_len_, gdn_wy_pending_pos_);
        }
        if (need_gdn) {
            encode_gdn_spec_rollback(enc, df_owner_seq_, static_cast<uint32_t>(gdn_toks), gdn_full);
        }
        if (need_conv) {
            encode_conv_spec_rollback(enc, df_owner_seq_, static_cast<uint32_t>(conv_toks));
        }
        if (need_df) {
            encode_dflash_context_commit(enc, 0u, static_cast<uint32_t>(df_n),
                                         static_cast<uint32_t>(df_pos), seqs_[df_owner_seq_].rope_delta);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "block_graph flush_pending_spec_state");
    }

    df_gdn_rb_active_ = false;
    df_gdn_rb_full_accept_ = false;
    df_pending_gdn_rb_tokens_ = 0;
    gdn_wy_pending_commit_ = false;
    gdn_wy_pending_len_ = 0u;
    df_conv_rb_active_ = false;
    df_pending_conv_rb_tokens_ = 0;
    if (need_df) {
        df_kv_len_ = df_pos + df_n;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
    }
}

void BlockGraphModel::encode_dflash_capture(id enc_id, id src_hid_buf, uint32_t src_row_off,
                                            uint32_t dst_row_off, uint32_t n_rows, int slot_idx) const {
    if (!dflash_loaded_ || !dflash_ || n_rows == 0u || slot_idx < 0) return;
    dflash_->encode_capture(enc_id, df_pso_.capture, src_hid_buf, buf_df_capture_,
                            src_row_off, dst_row_off, n_rows, static_cast<uint32_t>(slot_idx));
}

void BlockGraphModel::encode_dflash_context_commit(id enc_id, uint32_t cap_row_off, uint32_t n_rows,
                                                   uint32_t pos_start, int32_t rope_offset) const {
    if (!dflash_loaded_ || !dflash_ || n_rows == 0u) return;
    const DFlashContextCommitBuffers b{
        buf_df_capture_, buf_df_sk_part_, buf_df_ctx_fc_h_, buf_df_o_, buf_df_ctx_fc_x_,
        buf_df_ctx_k_, buf_df_ctx_v_, /*buf_k_single=*/nil, /*buf_v_single=*/nil,
        &df_k_cache_, &df_v_cache_,
        df_ctx_chunk_, /*fc_sk=*/0u, /*prefer_batched_kv_fused=*/true
    };
    dflash_->encode_context_commit(enc_id, df_pso_, df_lin_exec_, b, cap_row_off, n_rows, pos_start, rope_offset);
}

void BlockGraphModel::encode_dflash_context_commit_mrope(id enc_id, uint32_t cap_row_off, uint32_t n_rows,
                                                         uint32_t pos_start, const int* pos3d_cap,
                                                         int end_rope_delta, int32_t fallback_rope_delta) const {
    if (!dflash_loaded_ || !dflash_ || n_rows == 0u) return;
    const DFlashContextCommitBuffers b{
        buf_df_capture_, buf_df_sk_part_, buf_df_ctx_fc_h_, buf_df_o_, buf_df_ctx_fc_x_,
        buf_df_ctx_k_, buf_df_ctx_v_, /*buf_k_single=*/nil, /*buf_v_single=*/nil,
        &df_k_cache_, &df_v_cache_,
        df_ctx_chunk_, /*fc_sk=*/0u, /*prefer_batched_kv_fused=*/true
    };
    dflash_->encode_context_commit_mrope(enc_id, df_pso_, df_lin_exec_, b,
                                         cap_row_off, n_rows, pos_start,
                                         pos3d_cap, end_rope_delta, fallback_rope_delta);
}

void BlockGraphModel::encode_dflash_lmhead_topk(id enc_id, uint32_t P) const {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t V = static_cast<uint32_t>(plan_.vocab_size);
    const uint32_t D = static_cast<uint32_t>(plan_.hidden_size);
    uint32_t V_eff = (df_draft_vocab_size_ > 0u && df_draft_vocab_size_ < V) ? df_draft_vocab_size_ : V;

    // Tier 1: Direct fused raw Q4 LM head + top-K when Tile288 is absent (zero FP32 logits buffer).
    if (!lm_head_.has_tile288_any_n() &&
        lm_head_.is_q4_native() && lm_head_.w.buffer != nil &&
        lm_head_.s.buffer != nil && lm_head_.b.buffer != nil &&
        df_pso_.lmh_topk_p1 != nil && df_pso_.topk_p2 != nil) {
        DFlashGpuLmHeadArgs lha{};
        lha.x_f16_buf       = buf_df_x_;
        lha.part_cands_buf  = buf_df_topk_part_;
        lha.out_cands_buf   = buf_df_topk_out_;
        lha.num_rows        = P;
        lha.v_eff           = V_eff;
        lha.max_part_chunks = std::max<uint32_t>(256u, ceil_div(V, 2048u));
        lha.top_k           = df_sel_top_k_;
        dflash_->encode_lmhead_topk(enc, df_pso_.lmh_topk_p1, df_pso_.topk_p2,
                                    lm_head_.w, lm_head_.s, lm_head_.b, lha, ctx_.estimated_gpu_cores());
        return;
    }

    // Tier 2: Universal exact adaptive-vocab draft LM head for Tile288 + ALL 20 QuantKinds
    // (100% exact top-32 recall, 0B extra cache; V_eff=98,304 -> 2.53x less DRAM on 248k-vocab models,
    // automatically widening to full V on multilingual/CJK tokens!).
    if (lm_head_.has_tile288_any_n() && V_eff < V &&
        pso_head_t288_batch_dyn_ == nil && pso_head_t288_batch_max_ != nil) {
        V_eff = V;
    }
    const size_t need_bytes = static_cast<size_t>(P) * static_cast<size_t>(V_eff) * sizeof(float);
    if (buf_df_logits_ == nil || [(id<MTLBuffer>)buf_df_logits_ length] < need_bytes) {
        if (buf_df_logits_ != nil && ctx_.supports_residency_set()) {
            ctx_.remove_resident_allocations({buf_df_logits_}, /*commit_now=*/true);
        }
        buf_df_logits_ = ctx_.alloc_private(need_bytes);
        if (ctx_.supports_residency_set()) {
            ctx_.add_resident_allocations({buf_df_logits_}, /*commit_now=*/true, /*required=*/false);
        }
    }
    id t288_pso = (V_eff < V && pso_head_t288_batch_dyn_ != nil)
        ? pso_head_t288_batch_dyn_
        : ((V_eff == V) ? pso_head_t288_batch_max_ : nil);
    if (lm_head_.has_tile288_any_n() && t288_pso != nil) {
        const uint32_t n_parts = ceil_div(V_eff, 32u);
        const BlockHeadParamsHost bhp{P, V_eff, D, /*skip_store=*/0u, plan_.final_logit_softcap, 0u, 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)t288_pso];
        bind_buffers(enc, {lm_head_.tile, buf_df_x_, buf_df_logits_, buf_argmax_parts_});
        [enc setBytes:&bhp length:sizeof(bhp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        MatRef lm_eff = lm_head_;
        lm_eff.out_dim = V_eff;
        lin_exec_.encode_linear(enc, lm_eff, buf_df_x_, 0u, buf_df_logits_, 0u, P, /*add_res=*/false);
        if (plan_.final_logit_softcap > 0.0f && pso_softcap_f32_ != nil) {
            barrier(enc);
            const uint32_t total_elems = P * V_eff;
            const BlockHeadParamsHost bhp{1u, total_elems, D, 0u, plan_.final_logit_softcap, 0u, 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_softcap_f32_];
            bind_buffers(enc, {buf_df_logits_});
            [enc setBytes:&bhp length:sizeof(bhp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(total_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    barrier(enc);

    const uint32_t num_chunks = ceil_div(V_eff, 2048u);
    const DFlashTopKIndexedParamsHost p1{P, V_eff, df_sel_top_k_, num_chunks, 0u, V};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.topk_p1_idx];
    bind_buffers(enc, {buf_df_logits_, buf_dummy_, buf_df_topk_part_});
    [enc setBytes:&p1 length:sizeof(p1) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_chunks, P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);

    const DFlashTopKParamsHost p2{P, V_eff, df_sel_top_k_, num_chunks};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df_pso_.topk_p2];
    bind_buffers(enc, {buf_df_topk_part_, buf_df_topk_out_});
    [enc setBytes:&p2 length:sizeof(p2) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier(enc);
}

void BlockGraphModel::encode_dflash_draft_step(id enc_id, uint32_t start_pos) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t B   = static_cast<uint32_t>(dcfg.block_size);
    const uint32_t P   = B - 1u;
    const uint32_t H   = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(dcfg.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t Dh  = static_cast<uint32_t>(dcfg.head_dim);
    const int32_t rope_delta = seqs_[df_owner_seq_].rope_delta;

    // 0. Embed [anchor, MASK...] into buf_df_h_ (GPU MLX Q4 overlaps with deferred context commit; CPU embed pre-filled).
    const bool has_ctx_commit = (df_pending_commit_ > 0 && dcfg.num_layers > 0);
    if (embed_mode_ == EmbedMode::GPU_MLX_Q4 && pso_embed_gpu_ != nil) {
        const EmbedParams ep{B, H, static_cast<uint32_t>(plan_.vocab_size)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_gpu_];
        bind_buffers(enc, {embed_tokens_q4_.w, embed_tokens_q4_.s, embed_tokens_q4_.b, buf_df_ids_, buf_df_h_});
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(H / 8u, B, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256u, H / 8u), 1, 1)];
        if (!has_ctx_commit) barrier(enc);
    }

    // 1. Commit target hiddens deferred from previous round.
    if (df_pending_commit_ > 0) {
        encode_dflash_context_commit(enc, 0u, static_cast<uint32_t>(df_pending_commit_),
                                     static_cast<uint32_t>(df_pending_pos_), rope_delta);
        df_kv_len_ = df_pending_pos_ + df_pending_commit_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
    }

    // 2. DFlash decoder layers + selector hidden_proj.
    const int valid_ctx = std::max(0, df_kv_len_ - df_ring_valid_from_);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, dcfg.sliding_window));
    const uint32_t num_splits = choose_split_kv(
        eff_ctx + B, B, Hq, Hkv, Dh, 0u,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(df_max_splits_));
    const DFlashDraftCoreBuffers db{
        buf_df_h_, buf_df_x_, buf_df_x2_, buf_df_dyn_, buf_df_q_, buf_df_k_, buf_df_v_,
        buf_df_q_h_, buf_df_kn_, buf_df_vn_, buf_df_attn_out_, buf_df_split_o_, buf_df_split_lse_,
        buf_df_o_, buf_df_mlp_gate_, buf_df_sk_part_, buf_df_sel_h_, buf_dummy_,
        &df_k_cache_, &df_v_cache_
    };
    dflash_->encode_draft_core(enc, df_pso_, df_lin_exec_, db,
                               start_pos, static_cast<uint32_t>(df_kv_len_),
                               static_cast<uint32_t>(std::max(0, df_ring_valid_from_)),
                               rope_delta, num_splits, /*down_sk=*/0u);

    // 3. Universal multi-quant draft LM head top-K (FastLmHead / raw Q4 / Tile288 / all 19 non-Q4 quant kinds).
    encode_dflash_lmhead_topk(enc, P);
}

namespace {

static inline void blk_reorder_dag_spine_first(WideDag& dag) {
    const uint32_t M = dag.n_nodes;
    if (M <= 2u || M > 16u) return;

    uint8_t placed[16]{};
    uint16_t order[16]{};
    uint32_t ord_n = 0u;

    int32_t cur = 0;
    while (cur >= 0 && ord_n < M) {
        order[ord_n++] = static_cast<uint16_t>(cur);
        placed[cur] = 1u;
        int32_t next_sp = -1;
        for (uint32_t u = static_cast<uint32_t>(cur) + 1u; u < M; ++u) {
            if (dag.parent[u] == cur && dag.branch_id[u] == 0u) {
                next_sp = static_cast<int32_t>(u);
                break;
            }
        }
        cur = next_sp;
    }
    auto dfs_emit = [&](auto& self, uint32_t node) -> void {
        if (placed[node] || ord_n >= M) return;
        order[ord_n++] = static_cast<uint16_t>(node);
        placed[node] = 1u;
        for (uint32_t c = node + 1u; c < M; ++c) {
            if (!placed[c] && dag.parent[c] == static_cast<int16_t>(node)) {
                self(self, c);
            }
        }
    };
    for (uint32_t u = 0u; u < M; ++u) {
        if (!placed[u]) dfs_emit(dfs_emit, u);
    }
    if (ord_n != M) return;

    bool already_id = true;
    for (uint32_t i = 0u; i < M; ++i) {
        if (order[i] != i) { already_id = false; break; }
    }
    if (already_id) return;

    uint16_t old_to_new[16]{};
    for (uint32_t i = 0u; i < M; ++i) old_to_new[order[i]] = static_cast<uint16_t>(i);

    WideDag reordered;
    reordered.reset(dag.mask_base_pos);
    for (uint32_t i = 0u; i < M; ++i) {
        const uint16_t u = order[i];
        const int16_t np = (dag.parent[u] < 0) ? static_cast<int16_t>(-1)
                                               : static_cast<int16_t>(old_to_new[dag.parent[u]]);
        reordered.add_node(
            dag.token_id[u], np, dag.draft_dist_idx[u],
            dag.branch_id[u], dag.node_priority[u], dag.draft_node_kind[u], dag.wor_rank[u]
        );
    }
    dag = reordered;
}

static inline void blk_dflash_softmax_topW(const LogitCand* sorted, uint32_t n, float temp,
                                           float* out_p, int* out_id, int W) {
    for (int i = 0; i < W; ++i) { out_p[i] = 0.0f; out_id[i] = -1; }
    if (!sorted || n == 0u || W <= 0) return;
    const float inv_t = 1.0f / std::max(temp, 1e-4f);
    const float top_s = sorted[0].val;
    float w[32];
    const uint32_t m = std::min(n, 32u);
    float sum = 0.0f;
    for (uint32_t i = 0u; i < m; ++i) {
        float wi = std::exp((sorted[i].val - top_s) * inv_t);
        if (!std::isfinite(wi) || wi < 0.0f) wi = 0.0f;
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0f)) {
        out_p[0] = 1.0f;
        out_id[0] = static_cast<int>(sorted[0].id);
        return;
    }
    const float inv_s = 1.0f / sum;
    for (uint32_t i = 0u; i < m && i < static_cast<uint32_t>(W); ++i) {
        out_p[i] = w[i] * inv_s;
        out_id[i] = static_cast<int>(sorted[i].id);
    }
}

static inline void blk_fill_dag_masks(const WideDag& dag, uint32_t base_pos,
                                      uint32_t* out_masks, uint32_t* out_tree_pos) {
    const uint32_t M = std::min<uint32_t>(dag.n_nodes, 16u);
    uint32_t anc_mask[16]{};
    std::memset(out_masks, 0, static_cast<size_t>(M) * 8u * sizeof(uint32_t));
    for (uint32_t n = 0u; n < M; ++n) {
        const int16_t par = dag.parent[n];
        anc_mask[n] = (par >= 0 && static_cast<uint32_t>(par) < n)
            ? (anc_mask[par] | (1u << n))
            : (1u << n);
        const uint32_t seq_pos = base_pos + static_cast<uint32_t>(dag.depth[n]);
        out_tree_pos[n]        = seq_pos;
        out_masks[n * 8u + 0u] = base_pos + n;
        out_masks[n * 8u + 1u] = seq_pos;
        out_masks[n * 8u + 2u] = anc_mask[n];
    }
}

} // namespace

void BlockGraphModel::run_seq_dflash_impl(SeqId seq, int anchor_token, Sampler* sampler,
                                          std::vector<int>& out_tokens, StepStats* stats) {
    ensure_dflash_owner(seq);
    SeqSlot& slot = seqs_[seq];
    const DFlashConfig& dcfg = dflash_->config();
    const int B = dcfg.block_size;
    const int K = B - 1;
    const int room = max_seq_len_ - slot.pos;
    const int cap = (max_spec_tokens_ > 0) ? std::min(B, max_spec_tokens_) : B;
    const int verify_B = std::min(cap, room);
    const bool is_sampled = (sampler != nullptr);

    if (verify_B <= 1) {
        slot.suffix_cursor.on_non_suffix_step();
        slot.last_spec_acc = 0;
        if (is_sampled) {
            run_seq_forward(seq, &anchor_token, 1, /*compute_logits=*/true, /*want_logits=*/true, nullptr, stats);
            const float* lg = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            out_tokens.push_back(sampler->sample(lg, plan_.vocab_size));
        } else {
            int next_tok = 0;
            run_seq_forward(seq, &anchor_token, 1, /*compute_logits=*/true, /*want_logits=*/false, &next_tok, stats);
            out_tokens.push_back(next_tok);
        }
        if (stats != nullptr) {
            stats->mtp_drafted = 0;
            stats->mtp_accepted = 0;
            stats->pld_hits = 0;
        }
        return;
    }

    int verify_K = verify_B - 1;
    const int pre_pos  = slot.pos;
    const bool needs_full_logits = is_sampled || (!has_fast_lmhead() && !lm_head_.has_tile288_any_n());

    service_snapshot_pressure_and_volatility();
    ensure_spec_buffers(needs_full_logits ? verify_B : 0);

    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write_seq(seq, pre_pos, verify_B, cow_ops);

    const int  saved_df_pending_commit = df_pending_commit_;
    const int  saved_df_kv_len         = df_kv_len_;
    const int  saved_df_ring_max       = df_ring_max_written_;
    const bool saved_gdn_rb_active     = df_gdn_rb_active_;
    const bool saved_gdn_rb_full       = df_gdn_rb_full_accept_;
    const int  saved_gdn_rb_tokens     = df_pending_gdn_rb_tokens_;
    const uint32_t saved_wy_slot       = gdn_wy_slot_;
    const bool     saved_wy_pend       = gdn_wy_pending_commit_;
    const uint32_t saved_wy_len        = gdn_wy_pending_len_;
    const uint32_t saved_wy_pos        = gdn_wy_pending_pos_;
    const bool saved_conv_rb_active    = df_conv_rb_active_;
    const int  saved_conv_rb_tokens    = df_pending_conv_rb_tokens_;

    auto rollback_on_error = [&]() {
        df_pending_commit_         = saved_df_pending_commit;
        df_kv_len_                 = saved_df_kv_len;
        df_ring_max_written_       = saved_df_ring_max;
        df_gdn_rb_active_          = saved_gdn_rb_active;
        df_gdn_rb_full_accept_     = saved_gdn_rb_full;
        df_pending_gdn_rb_tokens_  = saved_gdn_rb_tokens;
        gdn_wy_slot_               = saved_wy_slot;
        gdn_wy_pending_commit_     = saved_wy_pend;
        gdn_wy_pending_len_        = saved_wy_len;
        gdn_wy_pending_pos_        = saved_wy_pos;
        df_conv_rb_active_         = saved_conv_rb_active;
        df_pending_conv_rb_tokens_ = saved_conv_rb_tokens;
        kv_pool_.rollback_cow_ops(slot.kv_pages, cow_ops);
        sync_page_table_gpu(seq);
    };

    const bool use_gdn_wy = (num_gdn_layers_ > 0 && gdn_exec_.has_tree_wy() && verify_B <= 8);
    const uint32_t wy_prev_slot = gdn_wy_slot_ & 1u;
    const uint32_t wy_cur_slot  = wy_prev_slot ^ 1u;

    bool rope_delta_tree_ok = (slot.rope_delta == 0);
    if (!rope_delta_tree_ok) {
        rope_delta_tree_ok = true;
        for (const auto& lw : layers_) {
            if (is_attn_mixer(lw.plan.mixer) && (!lw.plan.has_attn_output_gate || pso_q_gate_prep_ == nil)) {
                rope_delta_tree_ok = false;
                break;
            }
        }
    }
    const bool use_m8_tree =
        (verify_B >= 3) && (verify_B <= 8) &&
        (num_conv_layers_ == 0) &&
        (num_gdn_layers_ == 0 || use_gdn_wy) &&
        (num_attn_layers_ == 0 || (pso_kv_prep_tree_ != nil && pso_kv_compact_path_ != nil)) &&
        (buf_spec_tree_pos_ != nil && buf_spec_dag_masks_ != nil) &&
        rope_delta_tree_ok &&
        !options::get_bool(options::OptionId::Qwen4NoTree, false);

    SpecVerifyCtx sctx{};
    sctx.is_tree          = false;
    sctx.record_conv_tape = (num_conv_layers_ > 0);
    sctx.record_gdn_tape  = (num_gdn_layers_ > 0 && !use_gdn_wy);
    sctx.all_rows_head    = true;
    sctx.want_all_logits  = is_sampled;
    sctx.logits_buf       = needs_full_logits ? buf_spec_logits_ : nil;
    sctx.argmax_out_buf   = buf_spec_argmax_out_;
    sctx.df_cap.src_row   = 0u;
    sctx.df_cap.dst_row   = 0u;
    sctx.df_cap.n_rows    = static_cast<uint32_t>(verify_B);
    if (use_gdn_wy) {
        sctx.use_gdn_tree_wy    = true;
        sctx.gdn_wy_cur_slot    = wy_cur_slot;
        sctx.gdn_wy_prev_slot   = wy_prev_slot;
        sctx.gdn_wy_fold_commit = gdn_wy_pending_commit_ && (gdn_wy_pending_len_ > 0u);
        sctx.gdn_wy_fold_len    = gdn_wy_pending_len_;
        sctx.gdn_wy_fold_pos    = gdn_wy_pending_pos_;
        for (uint32_t j = 0u; j < 8u; ++j) sctx.gdn_wy_fold_path[j] = gdn_wy_pending_path_[j];
        sctx.gdn_tp.n_nodes = static_cast<uint32_t>(verify_B);
        for (int j = 0; j < 16; ++j) sctx.gdn_tp.parent[j] = j - 1;
        sctx.gdn_wyp.M        = static_cast<uint32_t>(verify_B);
        sctx.gdn_wyp.Hk       = gdn_hk_;
        sctx.gdn_wyp.Hv       = gdn_hv_;
        sctx.gdn_wyp.Dk       = gdn_dk_;
        sctx.gdn_wyp.Dv       = gdn_dv_;
        sctx.gdn_wyp.v_stride = gdn_conv_dim_;
        sctx.gdn_wyp.v_offset = 2u * gdn_hk_ * gdn_dk_;
        for (int j = 0; j < 8; ++j) {
            sctx.gdn_wyp.parent[j] = j - 1;
            sctx.gdn_wyp.mask[j]   = 0u;
        }
    }

    const float sel_rp = is_sampled ? sampler->config().repeat_penalty : 1.0f;
    const float sel_pp = is_sampled ? sampler->config().presence_penalty : 0.0f;
    const float df_temp = is_sampled ? sampler->config().temperature : 0.0f;
    const int   df_topk = is_sampled ? sampler->config().top_k : 0;
    const float df_topp = is_sampled ? sampler->config().top_p : 1.0f;
    const bool  sampled_sel = is_sampled && (df_temp > 0.0f);

    int draft[8] = {};
    DraftDist df_dists[8]{};
    const DraftDist* active_df_dists = df_dists;
    double gpu_ms = 0.0;
    double cb1_gpu_ms = 0.0;
    double cb2_gpu_ms = 0.0;
    double cmp_gpu_ms = 0.0;
    double sel_us = 0.0;
    int pre_hit_mode = 0;

    bool ran_m8_tree = false;
    WideDag m8_dag;
    DraftDist m8_btv_dists[16]{};
    int m8_btv_num_dists = 0;
    int m8_spine_len = verify_K;
    float m8_raw_d0_pred = -1.0f;
    int m8_d0_mode1_id = -1;

    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        uint32_t* df_ids = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_df_ids_ contents]);
        df_ids[0] = static_cast<uint32_t>(anchor_token);
        for (int i = 1; i < B; ++i) df_ids[i] = static_cast<uint32_t>(dcfg.mask_token_id);

        if (use_m8_tree) {
            // Universal M=8 Adaptive BTV Tree + CB1/CB2 overlap pre-encoding (all architectures & 20 quants).
            if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                gather_embeddings_cpu(&anchor_token, 1, df_h);
                const size_t Hs = static_cast<size_t>(plan_.hidden_size);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * Hs, df_mask_embed_.data(), Hs * sizeof(float));
                }
            }

            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (df_gdn_rb_active_) {
                encode_gdn_spec_rollback(enc1, seq, static_cast<uint32_t>(df_pending_gdn_rb_tokens_), df_gdn_rb_full_accept_);
                df_gdn_rb_active_ = false;
                df_gdn_rb_full_accept_ = false;
                df_pending_gdn_rb_tokens_ = 0;
            }
            encode_dflash_draft_step(enc1, static_cast<uint32_t>(pre_pos));
            [enc1 endEncoding];
            [cb1 commit];

            // Overlap CPU pre-encoding of candidate verify CB2(s) while GPU executes CB1!
            const uint64_t saved_flm_calls = fast_lmhead_calls_;
            auto encode_pre_cb2 = [&](int cand_M) -> id<MTLCommandBuffer> {
                fast_lmhead_calls_ = saved_flm_calls;
                SpecVerifyCtx ps = sctx;
                ps.is_tree             = true;
                ps.dag_masks           = nullptr;
                ps.dag_masks_buf       = buf_spec_dag_masks_;
                ps.gdn_tree_wy_use_buf = use_gdn_wy;
                ps.df_cap.n_rows       = static_cast<uint32_t>(cand_M);
                id<MTLCommandBuffer> cbc = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cbc computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!cow_ops.empty()) {
                    encode_cow_page_copies(enc2, cow_ops);
                }
                encode_chunk(enc2, seq, static_cast<uint32_t>(cand_M), static_cast<uint32_t>(pre_pos),
                             /*compute_logits=*/true, /*compute_argmax=*/!is_sampled, /*skip_logits=*/!is_sampled,
                             /*runner=*/nullptr, &ps, /*mm=*/nullptr);
                [enc2 endEncoding];
                return cbc;
            };

            const int pre_a_M = std::clamp(df_last_m8_chosen_, 2, verify_B);
            const int pre_b_M = (pre_a_M == verify_B) ? std::max(2, verify_B / 2) : verify_B;
            id<MTLCommandBuffer> cb2_pre_a = encode_pre_cb2(pre_a_M);
            const uint64_t flm_after_a = fast_lmhead_calls_;
            id<MTLCommandBuffer> cb2_pre_b = (pre_b_M != pre_a_M) ? encode_pre_cb2(pre_b_M) : nil;
            const uint64_t flm_after_b = fast_lmhead_calls_;
            fast_lmhead_calls_ = saved_flm_calls;

            mi::CompletionSync::wait(cb1, /*low_latency_spin=*/true);
            if (cb1.error || cb1.status != MTLCommandBufferStatusCompleted) {
                rollback_on_error();
                MetalContext::check_command_buffer(cb1, "block_graph dflash_tree_cb1");
            }
            cb1_gpu_ms = std::max(0.0, (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0);
            gpu_ms += cb1_gpu_ms;

            // Build calibrated DraftDist rows on CPU and construct optimal BTV tree.
            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t*  sel_h_f16  = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const uint32_t   df_K       = df_sel_top_k_;

            const float rel_raw  = std::clamp(df_ema_d0_hit_ / std::max(df_ema_d0_pred_, 0.15f), 0.30f, 1.0f);
            const float rel_norm = (sampled_sel && df_ema_acc_ >= 0.28f)
                ? 1.0f
                : std::clamp(rel_raw / 0.85f, 0.35f, 1.0f);
            const float gamma_cal   = rel_norm * rel_norm;
            const float base_plan_t = sampled_sel ? std::max(df_temp, 0.1f) : 0.70f;
            const float cal_temp    = std::clamp(base_plan_t / std::max(gamma_cal, 0.28f), base_plan_t, 2.50f);

            auto build_row_dist = [&](int row_d, int parent_tok, float temp_use, DraftDist& out_q) -> bool {
                out_q = DraftDist{};
                if (row_d < 0 || row_d >= K) return false;
                LogitCand scored[32];
                const uint32_t nv = dflash_->score_bigram_row(
                    parent_tok, row_d, df_K, topk_cands, sel_h_f16, scored);
                if (nv == 0u) return false;
                float ps[32]{};
                int ids[32]{};
                blk_dflash_softmax_topW(scored, nv, temp_use, ps, ids, static_cast<int>(nv));
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < nv; ++j) {
                    if (ids[j] >= 0 && std::isfinite(ps[j]) && ps[j] > 0.0f) {
                        out_q.cands[cnt++] = LogitCand{ps[j], static_cast<uint32_t>(ids[j])};
                    }
                }
                if (cnt == 0u) return false;
                out_q.count      = cnt;
                out_q.q_top1     = out_q.cands[0].val;
                out_q.sampled_id = out_q.cands[0].id;
                out_q.sampled_q  = out_q.cands[0].val;
                out_q.alt_count  = 0u;
                for (uint32_t j = 1u; j < cnt && out_q.alt_count < 3u; ++j) {
                    out_q.alt_id[out_q.alt_count++] = out_q.cands[j].id;
                }
                return true;
            };

            if (sampled_sel) {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists, df_topk, df_topp,
                                        sel_rp, sel_pp, nullptr, 0u,
                                        static_cast<int>(df_K), K);
                if (df_dists[0].count > 0u) {
                    m8_raw_d0_pred = df_dists[0].cands[0].val;
                    m8_d0_mode1_id = static_cast<int>(df_dists[0].cands[0].id);
                }
            } else {
                int cur_pred = anchor_token;
                for (int d = 0; d < K; ++d) {
                    if (d == 0) {
                        DraftDist ref_q{};
                        if (build_row_dist(0, cur_pred, 0.70f, ref_q)) {
                            m8_raw_d0_pred = ref_q.q_top1;
                            m8_d0_mode1_id = static_cast<int>(ref_q.cands[0].id);
                        }
                    }
                    if (build_row_dist(d, cur_pred, cal_temp, df_dists[d])) {
                        draft[d] = static_cast<int>(df_dists[d].cands[0].id);
                        cur_pred = draft[d];
                    } else {
                        draft[d] = 0;
                    }
                }
            }

            const float child_dist_t = sampled_sel ? std::max(df_temp, 1e-3f) : cal_temp;
            auto bigram_dist_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
                return build_row_dist(child_depth_idx, parent_tok, child_dist_t, out_q);
            };

            // Universal bandwidth-bound cost curve for Apple Silicon (M=1..8 nearly flat due to weight read floor).
            const uint32_t dp_m_max = static_cast<uint32_t>(verify_B);
            const uint32_t dp_m_min = std::min<uint32_t>(2u, dp_m_max);
            float T_ms_m8[17]{};
            T_ms_m8[0] = 1.0f;
            T_ms_m8[1] = 1.0f;
            for (uint32_t m = 2u; m <= dp_m_max && m <= 16u; ++m) {
                T_ms_m8[m] = (m <= 4u)
                    ? (1.0f + 0.030f * static_cast<float>(m - 1u))
                    : (1.090f + 0.015f * static_cast<float>(m - 4u));
            }

            SubmodularTreeDP dp_m8;
            const BtvTreeResult btr = dp_m8.build_dflash_btv_tree(
                m8_dag, anchor_token, static_cast<uint32_t>(pre_pos), K,
                T_ms_m8, sampled_sel, sampler,
                df_dists, m8_btv_dists, 16,
                bigram_dist_fn,
                dp_m_max, dp_m_min,
                /*extra_det_toks=*/nullptr, 0,
                pld_enabled_ ? &suffix_cache_ : nullptr,
                pld_enabled_ ? &slot.tokens : nullptr,
                /*cursor_hint=*/-1, /*cursor_from_sess=*/true,
                sampled_sel ? BtvTreeMode::AUTO : BtvTreeMode::GREEDY_PQ,
                sampled_sel ? &df_temp_cal_ : nullptr,
                df_ema_acc_);
            m8_btv_num_dists = btr.num_dists;
            if (m8_dag.n_nodes < 2u && verify_B >= 2) {
                m8_dag.add_node(std::clamp(draft[0], 0, plan_.vocab_size - 1), 0, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
            }
            blk_reorder_dag_spine_first(m8_dag);

            const int M8 = static_cast<int>(m8_dag.n_nodes);
            df_last_m8_chosen_ = M8;

            int tree_toks[16]{};
            for (int i = 0; i < M8; ++i) {
                tree_toks[i] = std::clamp(static_cast<int>(m8_dag.token_id[i]), 0, plan_.vocab_size - 1);
                m8_dag.token_id[i] = tree_toks[i];
            }
            if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
                float* dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_embed_stage_ contents]);
                gather_embeddings_cpu(tree_toks, M8, dst);
            } else {
                uint32_t* dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
                for (int i = 0; i < M8; ++i) dst[i] = static_cast<uint32_t>(tree_toks[i]);
            }

            blk_fill_dag_masks(
                m8_dag, static_cast<uint32_t>(pre_pos),
                reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_spec_dag_masks_ contents]),
                reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_spec_tree_pos_ contents]));

            if (use_gdn_wy) {
                GdnTreeParamsHost tp{};
                tp.is_tree       = 1u;
                tp.n_nodes       = static_cast<uint32_t>(M8);
                tp.mask_base_pos = static_cast<uint32_t>(pre_pos);
                for (int i = 0; i < 16; ++i) {
                    tp.parent[i] = (i < M8) ? static_cast<int32_t>(m8_dag.parent[i]) : -1;
                }
                std::memcpy([(id<MTLBuffer>)buf_gdn_tree_params_ contents], &tp, sizeof(tp));

                GdnTreeWyParamsHost wyp{};
                wyp.M        = static_cast<uint32_t>(M8);
                wyp.Hk       = gdn_hk_;
                wyp.Hv       = gdn_hv_;
                wyp.Dk       = gdn_dk_;
                wyp.Dv       = gdn_dv_;
                wyp.v_stride = gdn_conv_dim_;
                wyp.v_offset = 2u * gdn_hk_ * gdn_dk_;
                for (int i = 0; i < 8; ++i) {
                    wyp.parent[i] = (i < M8) ? static_cast<int32_t>(m8_dag.parent[i]) : -1;
                    wyp.mask[i]   = 0u;
                }
                std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wyp, sizeof(wyp));
            }

            id<MTLCommandBuffer> cb2 = nil;
            if (cb2_pre_a != nil && M8 == pre_a_M) {
                cb2 = cb2_pre_a;
                fast_lmhead_calls_ = flm_after_a;
                pre_hit_mode = 1;
            } else if (cb2_pre_b != nil && M8 == pre_b_M) {
                cb2 = cb2_pre_b;
                fast_lmhead_calls_ = flm_after_b;
                pre_hit_mode = 2;
            } else {
                cb2 = encode_pre_cb2(M8);
                pre_hit_mode = 0;
            }
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
            [cb2 commit];
            mi::CompletionSync::wait(cb2, /*low_latency_spin=*/true);
            if (cb2.error || cb2.status != MTLCommandBufferStatusCompleted) {
                kv_pool_.rollback_cow_ops(slot.kv_pages, cow_ops);
                sync_page_table_gpu(seq);
                MetalContext::check_command_buffer(cb2, "block_graph dflash_tree_cb2");
            }
            cb2_gpu_ms = std::max(0.0, (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0);
            gpu_ms += cb2_gpu_ms;
            ran_m8_tree = true;
            verify_K = std::max(1, M8 - 1);
            m8_spine_len = 0;
            for (int i = 1; i < M8; ++i) {
                if (m8_dag.branch_id[i] == 0u) ++m8_spine_len;
            }
            if (m8_spine_len <= 0) m8_spine_len = verify_K;
        } else if (df_use_1cb_) {
            // 1-CB zero-CPU-sync DFlash: deferred rollback + draft + GPU candidate select + target verify!
            DFlashGpuSelectArgs sargs{};
            sargs.topk_cands_buf      = buf_df_topk_out_;
            sargs.sel_h_f16_buf       = buf_df_sel_h_;
            sargs.out_token_ids_buf   = buf_token_ids_;
            sargs.out_draft_dists_buf = sampled_sel ? buf_df_draft_dists_ : nil;
            sargs.anchor_token        = anchor_token;
            sargs.sampled             = sampled_sel;
            sargs.write_anchor_at_0   = true;
            sargs.temperature         = df_temp;
            sargs.seed                = sampled_sel ? sampler->next_seed() : 0ull;
            sargs.top_k               = df_topk;
            sargs.top_p               = df_topp;
            sargs.repeat_penalty      = sel_rp;
            sargs.presence_penalty    = sel_pp;
            sargs.cand_k              = df_sel_top_k_;
            sargs.num_pos             = static_cast<uint32_t>(verify_K);

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (df_gdn_rb_active_) {
                encode_gdn_spec_rollback(enc, seq, static_cast<uint32_t>(df_pending_gdn_rb_tokens_), df_gdn_rb_full_accept_);
                df_gdn_rb_active_ = false;
                df_gdn_rb_full_accept_ = false;
                df_pending_gdn_rb_tokens_ = 0;
            }
            if (df_conv_rb_active_) {
                encode_conv_spec_rollback(enc, seq, static_cast<uint32_t>(df_pending_conv_rb_tokens_));
                df_conv_rb_active_ = false;
                df_pending_conv_rb_tokens_ = 0;
            }
            if (!cow_ops.empty()) {
                encode_cow_page_copies(enc, cow_ops);
            }
            encode_dflash_draft_step(enc, static_cast<uint32_t>(pre_pos));
            dflash_->encode_candidate_select(enc, df_pso_.cand_select, sargs);
            encode_chunk(enc, seq, static_cast<uint32_t>(verify_B), static_cast<uint32_t>(pre_pos),
                         /*compute_logits=*/true, /*compute_argmax=*/!is_sampled, /*skip_logits=*/!is_sampled,
                         /*runner=*/nullptr, &sctx, /*mm=*/nullptr);
            [enc endEncoding];
            [cb commit];
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                rollback_on_error();
                MetalContext::check_command_buffer(cb, "block_graph dflash_1cb");
            }
            gpu_ms = (cb.GPUEndTime > cb.GPUStartTime) ? ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0) : 0.0;

            const uint32_t* tid_ptr = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int d = 0; d < verify_K; ++d) draft[d] = static_cast<int>(tid_ptr[d + 1]);
            if (sampled_sel) {
                active_df_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_df_draft_dists_ contents]);
            }
        } else {
            // Universal 2-CB path (supports BF16/F16/FP8/GGUF/CPU-embed targets and CPU candidate selection).
            if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                gather_embeddings_cpu(&anchor_token, 1, df_h);
                const size_t Hs = static_cast<size_t>(plan_.hidden_size);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * Hs, df_mask_embed_.data(), Hs * sizeof(float));
                }
            }

            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (df_gdn_rb_active_) {
                encode_gdn_spec_rollback(enc1, seq, static_cast<uint32_t>(df_pending_gdn_rb_tokens_), df_gdn_rb_full_accept_);
                df_gdn_rb_active_ = false;
                df_gdn_rb_full_accept_ = false;
                df_pending_gdn_rb_tokens_ = 0;
            }
            if (df_conv_rb_active_) {
                encode_conv_spec_rollback(enc1, seq, static_cast<uint32_t>(df_pending_conv_rb_tokens_));
                df_conv_rb_active_ = false;
                df_pending_conv_rb_tokens_ = 0;
            }
            encode_dflash_draft_step(enc1, static_cast<uint32_t>(pre_pos));
            [enc1 endEncoding];
            [cb1 commit];
            mi::CompletionSync::wait(cb1, /*low_latency_spin=*/true);
            if (cb1.error || cb1.status != MTLCommandBufferStatusCompleted) {
                rollback_on_error();
                MetalContext::check_command_buffer(cb1, "block_graph dflash_cb1");
            }
            gpu_ms += std::max(0.0, (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0);

            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t*  sel_h_f16  = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            if (!sampled_sel) {
                dflash_->select_greedy(anchor_token, topk_cands, sel_h_f16, draft,
                                       sel_rp, sel_pp, nullptr, 0u,
                                       static_cast<int>(df_sel_top_k_), verify_K);
            } else {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists, df_topk, df_topp,
                                        sel_rp, sel_pp, nullptr, 0u,
                                        static_cast<int>(df_sel_top_k_), verify_K);
            }

            int verify_toks[8] = {};
            verify_toks[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) {
                draft[d] = std::clamp(draft[d], 0, plan_.vocab_size - 1);
                verify_toks[d + 1] = draft[d];
            }
            if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
                float* dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_embed_stage_ contents]);
                gather_embeddings_cpu(verify_toks, verify_B, dst);
            } else {
                uint32_t* dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
                for (int k = 0; k < verify_B; ++k) dst[k] = static_cast<uint32_t>(verify_toks[k]);
            }

            id<MTLCommandBuffer> cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!cow_ops.empty()) {
                encode_cow_page_copies(enc2, cow_ops);
            }
            encode_chunk(enc2, seq, static_cast<uint32_t>(verify_B), static_cast<uint32_t>(pre_pos),
                         /*compute_logits=*/true, /*compute_argmax=*/!is_sampled, /*skip_logits=*/!is_sampled,
                         /*runner=*/nullptr, &sctx, /*mm=*/nullptr);
            [enc2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error || cb2.status != MTLCommandBufferStatusCompleted) {
                kv_pool_.rollback_cow_ops(slot.kv_pages, cow_ops);
                sync_page_table_gpu(seq);
                MetalContext::check_command_buffer(cb2, "block_graph dflash_cb2");
            }
            gpu_ms += std::max(0.0, (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0);
        }
    }
    kv_pool_.finish_cow_ops(cow_ops);

    auto is_eos = [&](int t) -> bool {
        for (int e : plan_.eos_token_ids) {
            if (t == e) return true;
        }
        return false;
    };

    // Exact verification (greedy bit-exact OR mathematically lossless tree/block rejection sampling).
    int accepted = 0;
    int bonus_tok = 0;
    uint32_t win_path[16] = {};
    bool path_noncontig = false;
    std::vector<int> kept_toks;
    kept_toks.reserve(static_cast<size_t>(verify_B));
    kept_toks.push_back(anchor_token);
    win_path[0] = 0u;

    if (ran_m8_tree) {
        WideDagVerifyResult vr{};
        if (!is_sampled) {
            const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_spec_argmax_out_ contents]);
            int32_t i_preds[16]{};
            for (uint32_t i = 0u; i < m8_dag.n_nodes; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
            vr = verify_wide_dag_greedy_argmax(m8_dag, i_preds, &plan_.eos_token_ids);
        } else {
            const float* lg_base = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_spec_logits_ contents]);
            vr = verify_wide_dag_btv(
                m8_dag, *sampler, lg_base, plan_.vocab_size,
                nullptr, nullptr, 0u,
                (sampled_sel && m8_btv_num_dists > 0) ? m8_btv_dists : nullptr,
                sampled_sel ? m8_btv_num_dists : 0,
                /*observe_tokens=*/true, /*use_gumbel_clock=*/false,
                &plan_.eos_token_ids);
        }
        for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
            const int tok = vr.emitted_tokens[i];
            out_tokens.push_back(tok);
            if (i + 1u < vr.accepted_nodes.size() && !is_eos(tok)) {
                ++accepted;
                win_path[accepted] = static_cast<uint32_t>(vr.accepted_nodes[i + 1u]);
                kept_toks.push_back(static_cast<int>(m8_dag.token_id[win_path[accepted]]));
            } else {
                bonus_tok = tok;
                break;
            }
        }
        for (int j = 0; j <= accepted; ++j) {
            if (win_path[j] != static_cast<uint32_t>(j)) {
                path_noncontig = true;
                break;
            }
        }

        const int eff_denom = std::max(4, m8_spine_len);
        const float acc_rate = std::min(1.0f, static_cast<float>(accepted) / static_cast<float>(eff_denom));
        df_ema_acc_ = 0.75f * df_ema_acc_ + 0.25f * acc_rate;
        if (m8_raw_d0_pred >= 0.0f) {
            const int emitted_d0 = (accepted >= 1) ? kept_toks[1] : bonus_tok;
            const float d0_hit = (m8_d0_mode1_id >= 0 && emitted_d0 == m8_d0_mode1_id) ? 1.0f : 0.0f;
            df_ema_d0_hit_  = 0.80f * df_ema_d0_hit_  + 0.20f * d0_hit;
            df_ema_d0_pred_ = 0.80f * df_ema_d0_pred_ + 0.20f * m8_raw_d0_pred;
        }
        ++dflash_tree_rounds_;
    } else if (!is_sampled) {
        const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_spec_argmax_out_ contents]);
        bool hit_eos = false;
        for (int d = 0; d < verify_K; ++d) {
            if (static_cast<int>(preds[d]) == draft[d]) {
                if (is_eos(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    hit_eos = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                kept_toks.push_back(draft[d]);
                ++accepted;
                win_path[accepted] = static_cast<uint32_t>(accepted);
            } else {
                break;
            }
        }
        if (!hit_eos) {
            bonus_tok = static_cast<int>(preds[accepted]);
            out_tokens.push_back(bonus_tok);
        }
    } else {
        const float* lg_base = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_spec_logits_ contents]);
        const int V = plan_.vocab_size;
        const float* rows[8]{};
        for (int r = 0; r < verify_B; ++r) {
            rows[r] = lg_base + static_cast<size_t>(r) * static_cast<size_t>(V);
        }
        int eos_for_call = plan_.eos_token_ids.empty() ? -1 : plan_.eos_token_ids[0];
        for (int d = 0; d < verify_K; ++d) {
            if (is_eos(draft[d])) { eos_for_call = draft[d]; break; }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            verify_K, draft, sampled_sel ? active_df_dists : nullptr,
            rows, V, nullptr, nullptr, 0u, /*observe_tokens=*/true, eos_for_call);
        accepted = lbr.accepted_count;
        bonus_tok = lbr.bonus_token;
        for (int d = 0; d < accepted; ++d) {
            out_tokens.push_back(draft[d]);
            kept_toks.push_back(draft[d]);
            win_path[d + 1] = static_cast<uint32_t>(d + 1);
        }
        out_tokens.push_back(bonus_tok);
    }

    const int keep_tokens = accepted + 1;
    const int new_pos = pre_pos + keep_tokens;

    if (path_noncontig) {
        // Off-spine branch won: compact DFlash captures + paged KV + GDN Tree-WY + commit DFlash ctx in 1 CB
        // BEFORE kv_pool_.commit_tokens releases speculative pages past pre_pos + keep_tokens!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                     static_cast<size_t>(plan_.hidden_size) * sizeof(uint16_t);
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int j = 0; j < keep_tokens; ++j) {
                if (win_path[j] != static_cast<uint32_t>(j)) {
                    [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                            sourceOffset:static_cast<size_t>(win_path[j]) * row_bytes
                                toBuffer:(id<MTLBuffer>)buf_df_capture_
                       destinationOffset:static_cast<size_t>(j) * row_bytes
                                    size:row_bytes];
                }
            }
            [blit endEncoding];

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (num_attn_layers_ > 0) {
                uint32_t win_kv_slots[16]{};
                for (int j = 0; j < keep_tokens; ++j) {
                    win_kv_slots[j] = static_cast<uint32_t>(pre_pos) + win_path[j];
                }
                encode_kv_compact_path(enc, seq, static_cast<uint32_t>(pre_pos), win_kv_slots,
                                       static_cast<uint32_t>(keep_tokens));
            }
            if (use_gdn_wy) {
                encode_gdn_tree_wy_commit_all(enc, seq, wy_cur_slot, win_path,
                                              static_cast<uint32_t>(keep_tokens), static_cast<uint32_t>(pre_pos));
            }
            encode_dflash_context_commit(enc, 0u, static_cast<uint32_t>(keep_tokens),
                                         static_cast<uint32_t>(pre_pos), slot.rope_delta);
            [enc endEncoding];
            [cb commit];
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            MetalContext::check_command_buffer(cb, "block_graph dflash_tree_compact");
            cmp_gpu_ms = std::max(0.0, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
            gpu_ms += cmp_gpu_ms;
        }
        df_pending_commit_   = 0;
        df_kv_len_           = new_pos;
        df_ring_max_written_ = std::max(df_ring_max_written_, new_pos);
        if (use_gdn_wy) {
            gdn_wy_slot_           = wy_cur_slot;
            gdn_wy_pending_commit_ = false;
            gdn_wy_pending_len_    = 0u;
        }
    } else {
        // Contiguous spine won: ZERO extra CB — defer GDN commit + DFlash context commit into next round!
        df_pending_commit_ = keep_tokens;
        df_pending_pos_    = pre_pos;
        if (use_gdn_wy) {
            gdn_wy_slot_           = wy_cur_slot;
            gdn_wy_pending_commit_ = true;
            gdn_wy_pending_len_    = static_cast<uint32_t>(keep_tokens);
            gdn_wy_pending_pos_    = static_cast<uint32_t>(pre_pos);
            for (int j = 0; j < keep_tokens && j < 8; ++j) gdn_wy_pending_path_[j] = static_cast<uint32_t>(j);
        } else if (num_gdn_layers_ > 0) {
            df_gdn_rb_active_ = true;
            df_gdn_rb_full_accept_ = (keep_tokens == verify_B);
            df_pending_gdn_rb_tokens_ = keep_tokens;
        }
        if (num_conv_layers_ > 0 && keep_tokens < verify_B) {
            df_conv_rb_active_ = true;
            df_pending_conv_rb_tokens_ = keep_tokens;
        }
    }

    if (num_attn_layers_ > 0) {
        const size_t keep_pages = (static_cast<size_t>(new_pos) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (keep_pages < slot.kv_pages.size()) {
            std::vector<uint32_t> drop(slot.kv_pages.begin() + static_cast<std::ptrdiff_t>(keep_pages),
                                       slot.kv_pages.end());
            slot.kv_pages.resize(keep_pages);
            kv_pool_.release_pages(drop);
            sync_page_table_gpu(seq, keep_pages);
        }
        kv_pool_.commit_tokens(slot.kv_pages, pre_pos, kept_toks.data(), keep_tokens, slot.rope_delta, slot.img_sig);
    }
    if (seq == quest_owner_seq_) {
        invalidate_quest_bounds(path_noncontig ? (pre_pos / 32) : (new_pos / 32));
    }
    if (pld_enabled_) {
        suffix_cache_.push_session_tokens(kept_toks.data(), kept_toks.size());
    }
    slot.suffix_cursor.on_non_suffix_step();
    slot.last_spec_acc = accepted;
    slot.tokens.insert(slot.tokens.end(), kept_toks.begin(), kept_toks.end());
    slot.pos = new_pos;
    maybe_widen_dflash_vocab(bonus_tok);

    ++dflash_rounds_;
    dflash_accepted_tokens_ += static_cast<uint64_t>(accepted);

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static const bool kDfProf = options::get_bool(options::OptionId::Profile, false);
    if (kDfProf) {
        std::fprintf(stderr, "[blk_df_prof] pos=%d acc=%d/%d tree=%d nc=%d hit=%d cb1=%.2fms sel=%.1fus cb2=%.2fms cmp=%.2fms wall=%.2fms\n",
                     pre_pos, accepted, verify_K, ran_m8_tree ? 1 : 0, path_noncontig ? 1 : 0, pre_hit_mode,
                     cb1_gpu_ms, sel_us, cb2_gpu_ms, cmp_gpu_ms, wall_ms);
    }
    if (stats != nullptr) {
        stats->gpu_ms           = (gpu_ms > 0.0) ? gpu_ms : wall_ms;
        stats->tokens_processed = keep_tokens;
        stats->mtp_drafted      = verify_K;
        stats->mtp_accepted     = accepted;
        stats->pld_hits         = 0;
    }
}

void BlockGraphModel::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    run_seq_mtp_impl(kDefaultSeq, anchor_token, nullptr, out_tokens, stats);
}

void BlockGraphModel::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens,
                                          StepStats* stats) {
    run_seq_mtp_impl(kDefaultSeq, anchor_token, sampler.is_greedy() ? nullptr : &sampler, out_tokens, stats);
}

void BlockGraphModel::forward_seq_mtp_greedy(SeqId seq, int anchor_token, std::vector<int>& out_tokens,
                                             StepStats* stats) {
    run_seq_mtp_impl(seq, anchor_token, nullptr, out_tokens, stats);
}

void BlockGraphModel::forward_seq_mtp_sampled(SeqId seq, int anchor_token, Sampler& sampler,
                                              std::vector<int>& out_tokens, StepStats* stats) {
    run_seq_mtp_impl(seq, anchor_token, sampler.is_greedy() ? nullptr : &sampler, out_tokens, stats);
}

void BlockGraphModel::run_seq_mtp_impl(SeqId seq, int anchor_token, Sampler* sampler,
                                       std::vector<int>& out_tokens, StepStats* stats) {
    if (!valid_active_seq(seq)) {
        throw std::invalid_argument(plan_.arch + ": invalid SeqId " + std::to_string(seq));
    }
    if (anchor_token < 0 || anchor_token >= plan_.vocab_size) {
        throw std::invalid_argument(plan_.arch + ": anchor token id " + std::to_string(anchor_token) + " outside vocabulary");
    }

    const bool is_sampled = (sampler != nullptr);
    SeqSlot& slot = seqs_[seq];

    auto fallback_single = [&]() {
        slot.suffix_cursor.on_non_suffix_step();
        slot.last_spec_acc = 0;
        if (is_sampled) {
            run_seq_forward(seq, &anchor_token, 1, /*compute_logits=*/true, /*want_logits=*/true, nullptr, stats);
            const float* lg = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            out_tokens.push_back(sampler->sample(lg, plan_.vocab_size));
        } else {
            int next_tok = 0;
            run_seq_forward(seq, &anchor_token, 1, /*compute_logits=*/true, /*want_logits=*/false, &next_tok, stats);
            out_tokens.push_back(next_tok);
        }
        if (stats != nullptr) {
            stats->mtp_drafted = 0;
            stats->mtp_accepted = 0;
            stats->pld_hits = 0;
        }
    };

    const int room_after_anchor = max_seq_len_ - slot.pos - 1;
    const bool use_df = dflash_loaded_;
    if ((!pld_enabled_ && !use_df) || room_after_anchor <= 0 || (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        fallback_single();
        return;
    }
    if (use_df && !pld_enabled_) {
        run_seq_dflash_impl(seq, anchor_token, sampler, out_tokens, stats);
        return;
    }

    // 1. Query SuffixCache with O(1) edit-cursor tracking.
    slot.suffix_cursor.sync_epoch(suffix_cache_.compact_epoch());
    const bool needs_full_logits = is_sampled || (!has_fast_lmhead() && !lm_head_.has_tile288_any_n());
    int max_draft_cap = std::min(room_after_anchor, chunk_size_ - 1);
    if (max_spec_tokens_ > 0) {
        max_draft_cap = std::min(max_draft_cap, max_spec_tokens_ - 1);
    }
    if (is_sampled || num_gdn_layers_ > 0) {
        const int gdn_cap = (num_gdn_layers_ > 0 && gdn_exec_.has_tree_wy()) ? 7 : (kMaxSpecSampleM - 1);
        max_draft_cap = std::min(max_draft_cap, gdn_cap);
    } else {
        max_draft_cap = std::min(max_draft_cap, kMaxSpecVerifyM - 1);
        if (needs_full_logits) {
            const size_t row_bytes = static_cast<size_t>(plan_.vocab_size) * sizeof(float);
            const int mem_cap_m = std::max(9, static_cast<int>((32ull << 20) / std::max<size_t>(1u, row_bytes)));
            max_draft_cap = std::min(max_draft_cap, mem_cap_m - 1);
        }
    }
    if (max_draft_cap <= 0) {
        if (use_df) {
            run_seq_dflash_impl(seq, anchor_token, sampler, out_tokens, stats);
            return;
        }
        fallback_single();
        return;
    }

    SuffixResult res = suffix_cache_.lookup(
        slot.tokens, anchor_token, /*prefer_first=*/-1,
        std::min(max_draft_cap, SuffixBranch::MAX_CONT),
        slot.suffix_cursor.pos, slot.suffix_cursor.from_session);

    // Clamp draft branches strictly to valid vocabulary IDs.
    for (int bi = 0; bi < res.n_branches; ++bi) {
        int valid_len = 0;
        while (valid_len < res.b[bi].cont_len &&
               res.b[bi].cont[valid_len] >= 0 &&
               res.b[bi].cont[valid_len] < plan_.vocab_size) {
            ++valid_len;
        }
        res.b[bi].cont_len = valid_len;
    }
    if (use_df) {
        // Coexistence policy: strong exact suffix hit uses SuffixCache PLD; otherwise DFlash 2 drafts!
        const bool strong_pld = (res.n_branches >= 1 && res.b[0].cont_len >= 4) &&
                                ((res.b[0].match_len >= 8 && res.b[0].cont_len >= 5 &&
                                  (res.n_branches == 1 || res.b[0].match_len >= res.b[1].match_len + 2)) ||
                                 (slot.last_spec_acc >= 6 && res.b[0].match_len >= 4));
        if (!strong_pld) {
            run_seq_dflash_impl(seq, anchor_token, sampler, out_tokens, stats);
            return;
        }
        ensure_dflash_owner(seq);
        flush_pending_spec_state();
    } else if (res.n_branches == 0 || res.b[0].cont_len <= 0) {
        fallback_single();
        return;
    }

    auto is_eos = [&](int t) -> bool {
        for (int e : plan_.eos_token_ids) {
            if (t == e) return true;
        }
        return false;
    };

    // 2. Choose between 2-Branch Wide-DAG Tree (pure attention, uncertain 2-way branch)
    //    and Adaptive Linear Chain (up to 64 drafts, also works on hybrid ShortConv/GDN with exact rollback!).
    const bool rope_delta_tree_ok =
        (slot.rope_delta == 0) ||
        (pso_kv_prep_ex_ != nil && pso_q_prep_ex_ != nil &&
         (!has_attn_output_gate_ || pso_q_gate_prep_ != nil));
    const bool can_tree = (num_conv_layers_ == 0) &&
                          (num_gdn_layers_ == 0) &&
                          rope_delta_tree_ok &&
                          (pso_kv_prep_tree_ != nil) &&
                          (pso_kv_compact_path_ != nil) &&
                          (res.n_branches >= 2) &&
                          (res.b[1].cont_len > 0) &&
                          (res.b[0].cont[0] != res.b[1].cont[0]) &&
                          (res.b[0].match_len < 12) &&
                          (slot.last_spec_acc < 8) &&
                          (room_after_anchor >= 2) &&
                          (max_draft_cap >= 2);

    const uint32_t start_pos = static_cast<uint32_t>(slot.pos);
    std::vector<int> verify_toks;
    uint32_t tree_pos[kMaxSpecTreeM] = {};
    uint32_t dag_masks[kMaxSpecTreeM * 8] = {};
    int L0 = 0;
    int L1 = 0;
    bool is_tree = false;

    if (can_tree) {
        const int tree_budget = std::min({kMaxSpecTreeM - 1, room_after_anchor,
                                          is_sampled ? (kMaxSpecSampleM - 1) : (kMaxSpecTreeM - 1)});
        const int depth_cap = std::min(max_draft_cap, 8);
        L0 = std::min({res.b[0].cont_len, depth_cap, std::max(1, tree_budget - 1)});
        L1 = std::min({res.b[1].cont_len, depth_cap, tree_budget - L0});
        if (L0 > 0 && L1 > 0 && (1 + L0 + L1) <= kMaxSpecTreeM) {
            is_tree = true;
            const int M_tree = 1 + L0 + L1;
            verify_toks.resize(static_cast<size_t>(M_tree));
            verify_toks[0] = anchor_token;
            tree_pos[0] = start_pos;
            uint32_t node_mask[kMaxSpecTreeM] = {};
            node_mask[0] = 1u;

            for (int i = 0; i < L0; ++i) {
                const int idx = 1 + i;
                const int par = (i == 0) ? 0 : (idx - 1);
                verify_toks[static_cast<size_t>(idx)] = res.b[0].cont[i];
                tree_pos[idx] = start_pos + 1u + static_cast<uint32_t>(i);
                node_mask[idx] = node_mask[par] | (1u << idx);
            }
            for (int j = 0; j < L1; ++j) {
                const int idx = 1 + L0 + j;
                const int par = (j == 0) ? 0 : (idx - 1);
                verify_toks[static_cast<size_t>(idx)] = res.b[1].cont[j];
                tree_pos[idx] = start_pos + 1u + static_cast<uint32_t>(j);
                node_mask[idx] = node_mask[par] | (1u << idx);
            }
            for (int n = 0; n < M_tree; ++n) {
                dag_masks[n * 8 + 0] = start_pos + static_cast<uint32_t>(n);
                dag_masks[n * 8 + 1] = tree_pos[n];
                dag_masks[n * 8 + 2] = node_mask[n];
            }
        }
    }

    if (!is_tree) {
        int K_want = 8;
        if (res.b[0].match_len >= 16 && slot.last_spec_acc >= 12) {
            K_want = 64;
        } else if (res.b[0].match_len >= 10 || slot.last_spec_acc >= 6) {
            K_want = 32;
        } else if (res.b[0].match_len >= 6) {
            K_want = 16;
        }
        L0 = std::min({K_want, res.b[0].cont_len, max_draft_cap});
        if (L0 <= 0) {
            fallback_single();
            return;
        }
        verify_toks.resize(static_cast<size_t>(1 + L0));
        verify_toks[0] = anchor_token;
        for (int i = 0; i < L0; ++i) {
            verify_toks[static_cast<size_t>(1 + i)] = res.b[0].cont[i];
        }
    }

    const int M = static_cast<int>(verify_toks.size());
    const bool use_pld_gdn_wy = (num_gdn_layers_ > 0 && gdn_exec_.has_tree_wy() && M <= 8);
    service_snapshot_pressure_and_volatility();
    ensure_spec_buffers(needs_full_logits ? M : 0, /*need_gdn_legacy_tape=*/(num_gdn_layers_ > 0 && !use_pld_gdn_wy));

    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write_seq(seq, slot.pos, M, cow_ops);

    if (is_tree) {
        uint32_t* tp_dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_spec_tree_pos_ contents]);
        std::memcpy(tp_dst, tree_pos, static_cast<size_t>(M) * sizeof(uint32_t));
    }
    if (embed_mode_ != EmbedMode::GPU_MLX_Q4) {
        float* dst = reinterpret_cast<float*>([(id<MTLBuffer>)buf_embed_stage_ contents]);
        gather_embeddings_cpu(verify_toks.data(), M, dst);
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (int k = 0; k < M; ++k) dst[k] = static_cast<uint32_t>(verify_toks[static_cast<size_t>(k)]);
    }

    if (use_pld_gdn_wy && seq == df_owner_seq_ && gdn_wy_pending_commit_) {
        flush_pending_spec_state();
    }
    const uint32_t pld_wy_cur_slot = (gdn_wy_slot_ ^ 1u) & 1u;

    SpecVerifyCtx sctx{};
    sctx.is_tree          = is_tree;
    sctx.record_conv_tape = (num_conv_layers_ > 0);
    sctx.record_gdn_tape  = (num_gdn_layers_ > 0 && !use_pld_gdn_wy);
    sctx.all_rows_head    = true;
    sctx.want_all_logits  = is_sampled;
    sctx.dag_masks        = is_tree ? dag_masks : nullptr;
    sctx.logits_buf       = needs_full_logits ? buf_spec_logits_ : nil;
    sctx.argmax_out_buf   = buf_spec_argmax_out_;
    if (use_pld_gdn_wy) {
        sctx.use_gdn_tree_wy    = true;
        sctx.gdn_wy_cur_slot    = pld_wy_cur_slot;
        sctx.gdn_wy_prev_slot   = gdn_wy_slot_ & 1u;
        sctx.gdn_wy_fold_commit = false;
        sctx.gdn_tp.n_nodes     = static_cast<uint32_t>(M);
        for (int j = 0; j < 16; ++j) sctx.gdn_tp.parent[j] = j - 1;
        sctx.gdn_wyp.M          = static_cast<uint32_t>(M);
        sctx.gdn_wyp.Hk         = gdn_hk_;
        sctx.gdn_wyp.Hv         = gdn_hv_;
        sctx.gdn_wyp.Dk         = gdn_dk_;
        sctx.gdn_wyp.Dv         = gdn_dv_;
        sctx.gdn_wyp.v_stride   = gdn_conv_dim_;
        sctx.gdn_wyp.v_offset   = 2u * gdn_hk_ * gdn_dk_;
        for (int j = 0; j < 8; ++j) {
            sctx.gdn_wyp.parent[j] = j - 1;
            sctx.gdn_wyp.mask[j]   = 0u;
        }
    }
    if (use_df && !is_tree && static_cast<size_t>(M) <= df_cap_rows_) {
        sctx.df_cap.src_row = 0u;
        sctx.df_cap.dst_row = 0u;
        sctx.df_cap.n_rows  = static_cast<uint32_t>(M);
    }

    double gpu_ms = 0.0;
    @autoreleasepool {
        mi::exec::CutPolicy cut_pol{};
        cut_pol.first_after_visit = (M > 8 && plan_.num_layers >= 4) ? 2u : 0u;
        cut_pol.every_n_visits    = (M <= 8) ? 0u : 8u;
        cut_pol.unretained        = true;
        cut_pol.serial            = (M <= 16);
        cut_pol.wait_mode         = mi::exec::WaitMode::SharedEventSpin;
        id<MTLComputeCommandEncoder> enc = step_runner_.begin(ctx_, cut_pol);
        if (!cow_ops.empty()) {
            encode_cow_page_copies(enc, cow_ops);
        }
        encode_chunk(enc, seq, static_cast<uint32_t>(M), start_pos,
                     /*compute_logits=*/true, /*compute_argmax=*/!is_sampled, /*skip_logits=*/!is_sampled,
                     &step_runner_, &sctx);
        const uint64_t ticket = step_runner_.submit();
        const auto timing = step_runner_.wait(
            ticket, "block_graph spec_verify", /*span_gpu_time=*/true,
            [&]() {
                kv_pool_.rollback_cow_ops(slot.kv_pages, cow_ops);
                sync_page_table_gpu(seq);
            });
        gpu_ms = timing.gpu_ms;
    }

    kv_pool_.finish_cow_ops(cow_ops);
    if (is_tree) ++wide_dag_tree_rounds_;

    // 3. Verify speculative tokens (exact greedy OR lossless rejection sampling).
    int accepted = 0;
    int bonus_tok = 0;
    int win_branch = 0; // 0 = branch 0 (or miss), 1 = branch 1 (needs KV compaction if accepted > 0)
    std::vector<int> kept_toks;
    kept_toks.reserve(static_cast<size_t>(M));
    kept_toks.push_back(anchor_token);
    uint32_t win_kv_slots[kMaxSpecTreeM] = {};
    win_kv_slots[0] = start_pos;

    if (!is_sampled) {
        const uint32_t* am = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_spec_argmax_out_ contents]);
        if (!is_tree) {
            for (int i = 0; i < L0; ++i) {
                const int pred = static_cast<int>(am[i]);
                if (pred != res.b[0].cont[i] || is_eos(pred)) {
                    bonus_tok = pred;
                    goto greedy_done;
                }
                out_tokens.push_back(pred);
                kept_toks.push_back(pred);
                ++accepted;
            }
            bonus_tok = static_cast<int>(am[L0]);
        } else {
            const int pred0 = static_cast<int>(am[0]);
            if (pred0 == res.b[0].cont[0] && !is_eos(pred0)) {
                win_branch = 0;
                out_tokens.push_back(pred0);
                kept_toks.push_back(pred0);
                win_kv_slots[1] = start_pos + 1u;
                accepted = 1;
                for (int i = 1; i < L0; ++i) {
                    const int pred = static_cast<int>(am[i]);
                    if (pred != res.b[0].cont[i] || is_eos(pred)) {
                        bonus_tok = pred;
                        goto greedy_done;
                    }
                    out_tokens.push_back(pred);
                    kept_toks.push_back(pred);
                    win_kv_slots[1 + i] = start_pos + 1u + static_cast<uint32_t>(i);
                    ++accepted;
                }
                bonus_tok = static_cast<int>(am[L0]);
            } else if (pred0 == res.b[1].cont[0] && !is_eos(pred0)) {
                win_branch = 1;
                out_tokens.push_back(pred0);
                kept_toks.push_back(pred0);
                win_kv_slots[1] = start_pos + 1u + static_cast<uint32_t>(L0);
                accepted = 1;
                for (int j = 1; j < L1; ++j) {
                    const int pred = static_cast<int>(am[L0 + j]);
                    if (pred != res.b[1].cont[j] || is_eos(pred)) {
                        bonus_tok = pred;
                        goto greedy_done;
                    }
                    out_tokens.push_back(pred);
                    kept_toks.push_back(pred);
                    win_kv_slots[1 + j] = start_pos + 1u + static_cast<uint32_t>(L0 + j);
                    ++accepted;
                }
                bonus_tok = static_cast<int>(am[L0 + L1]);
            } else {
                win_branch = 0;
                bonus_tok = pred0;
            }
        }
    greedy_done:
        out_tokens.push_back(bonus_tok);
    } else {
        const float* lg_base = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_spec_logits_ contents]);
        const int V = plan_.vocab_size;
        const int primary_eos = plan_.eos_token_ids.empty() ? -1 : plan_.eos_token_ids[0];
        if (!is_tree) {
            const float* rows[kMaxSpecSampleM];
            for (int r = 0; r < M; ++r) {
                rows[r] = lg_base + static_cast<size_t>(r) * static_cast<size_t>(V);
            }
            int eos_for_call = primary_eos;
            for (int i = 0; i < L0; ++i) {
                if (is_eos(res.b[0].cont[i])) {
                    eos_for_call = res.b[0].cont[i];
                    break;
                }
            }
            const LinearBlockVerifyResult vr = sampler->verify_linear_block(
                L0, res.b[0].cont, /*draft_dists=*/nullptr, rows, V,
                nullptr, nullptr, 0u, /*observe_tokens=*/true, eos_for_call);
            accepted = vr.accepted_count;
            bonus_tok = vr.bonus_token;
            for (int i = 0; i < accepted; ++i) {
                out_tokens.push_back(res.b[0].cont[i]);
                kept_toks.push_back(res.b[0].cont[i]);
            }
            out_tokens.push_back(bonus_tok);
        } else {
            const int root_children[2] = {res.b[0].cont[0], res.b[1].cont[0]};
            int chosen = -1;
            const int tok0 = sampler->verify_tree_node_dist(
                nullptr, 0u, 0u, lg_base, V, root_children, 2, nullptr, chosen);
            if (chosen < 0 || is_eos(tok0)) {
                win_branch = 0;
                bonus_tok = tok0;
                out_tokens.push_back(bonus_tok);
            } else {
                win_branch = chosen;
                const SuffixBranch& wb = res.b[chosen];
                const int wlen = (chosen == 0) ? L0 : L1;
                const int node_base = (chosen == 0) ? 1 : (1 + L0);
                sampler->observe(tok0);
                out_tokens.push_back(tok0);
                kept_toks.push_back(tok0);
                win_kv_slots[1] = start_pos + static_cast<uint32_t>(node_base);
                accepted = 1;
                bool stopped = false;
                for (int d = 1; d < wlen; ++d) {
                    const float* row = lg_base + static_cast<size_t>(node_base + d - 1) * static_cast<size_t>(V);
                    bool acc_d = false;
                    const int tok_d = sampler->sample_or_accept_draft_dist(
                        nullptr, 0u, 0u, row, V, wb.cont[d], nullptr, acc_d);
                    if (!acc_d || is_eos(tok_d)) {
                        bonus_tok = tok_d;
                        out_tokens.push_back(bonus_tok);
                        stopped = true;
                        break;
                    }
                    sampler->observe(tok_d);
                    out_tokens.push_back(tok_d);
                    kept_toks.push_back(tok_d);
                    win_kv_slots[1 + d] = start_pos + static_cast<uint32_t>(node_base + d);
                    ++accepted;
                }
                if (!stopped) {
                    const float* leaf_row = lg_base + static_cast<size_t>(node_base + wlen - 1) * static_cast<size_t>(V);
                    bonus_tok = sampler->sample(leaf_row, V);
                    out_tokens.push_back(bonus_tok);
                }
            }
        }
    }

    // 4. Commit kept state + exact GPU rollback / compaction if needed.
    const int keep_tokens = accepted + 1;
    const bool need_conv_rb = (num_conv_layers_ > 0 && keep_tokens < M);
    const bool need_gdn_rb  = (num_gdn_layers_ > 0);
    const bool need_kv_comp = (is_tree && win_branch == 1 && accepted > 0);

    if (need_conv_rb || need_gdn_rb || need_kv_comp) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (need_gdn_rb) {
                if (use_pld_gdn_wy) {
                    uint32_t lin_path[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
                    encode_gdn_tree_wy_commit_all(enc, seq, pld_wy_cur_slot, lin_path,
                                                  static_cast<uint32_t>(keep_tokens), start_pos);
                } else {
                    encode_gdn_spec_rollback(enc, seq, static_cast<uint32_t>(keep_tokens), /*full_accept=*/(keep_tokens == M));
                }
            }
            if (need_conv_rb) {
                encode_conv_spec_rollback(enc, seq, static_cast<uint32_t>(keep_tokens));
            }
            if (need_kv_comp) {
                encode_kv_compact_path(enc, seq, start_pos, win_kv_slots, static_cast<uint32_t>(keep_tokens));
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "block_graph spec_rollback");
        }
    }

    const int new_pos = static_cast<int>(start_pos) + keep_tokens;
    if (num_attn_layers_ > 0) {
        const size_t keep_pages = (static_cast<size_t>(new_pos) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (keep_pages < slot.kv_pages.size()) {
            std::vector<uint32_t> drop(slot.kv_pages.begin() + static_cast<std::ptrdiff_t>(keep_pages),
                                       slot.kv_pages.end());
            slot.kv_pages.resize(keep_pages);
            kv_pool_.release_pages(drop);
            sync_page_table_gpu(seq, keep_pages);
        }
        kv_pool_.commit_tokens(slot.kv_pages, static_cast<int>(start_pos), kept_toks.data(), keep_tokens,
                               slot.rope_delta, slot.img_sig);
    }
    if (seq == quest_owner_seq_) {
        invalidate_quest_bounds(need_kv_comp ? (static_cast<int>(start_pos) / 32) : (new_pos / 32));
    }

    const uint64_t pre_ep = suffix_cache_.compact_epoch();
    suffix_cache_.push_session_tokens(kept_toks.data(), kept_toks.size());
    const uint64_t post_ep = suffix_cache_.compact_epoch();

    const SuffixBranch& used_b = res.b[win_branch];
    if (accepted > 0) {
        slot.suffix_cursor.on_branch_verified(used_b.best_pos, used_b.from_session, accepted, pre_ep, post_ep);
    } else {
        slot.suffix_cursor.on_non_suffix_step();
    }
    slot.last_spec_acc = accepted;
    slot.tokens.insert(slot.tokens.end(), kept_toks.begin(), kept_toks.end());
    slot.pos = new_pos;
    if (use_df) {
        maybe_widen_dflash_vocab(bonus_tok);
        if (!is_tree && static_cast<size_t>(M) <= df_cap_rows_) {
            df_pending_commit_ = keep_tokens;
            df_pending_pos_    = static_cast<int>(start_pos);
        } else {
            reset_dflash_ring(new_pos, /*invalidate_history=*/true);
        }
    }

    if (stats != nullptr) {
        stats->gpu_ms           = gpu_ms;
        stats->tokens_processed = keep_tokens;
        stats->mtp_drafted      = is_tree ? (L0 + L1) : L0;
        stats->mtp_accepted     = accepted;
        stats->pld_hits         = 1;
    }
}

void BlockGraphModel::service_snapshot_pressure_and_volatility() {
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };
    const uint8_t shed = pending_pressure_shed_.exchange(0u, std::memory_order_acq_rel);
    if (shed >= 2u) {
        clear_ram_snapshots();
        return;
    }
    if (shed == 1u) {
        size_t victim = ram_snapshots_.size();
        for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
            if (!ram_snapshots_[i].valid) continue;
            if (victim == ram_snapshots_.size() ||
                ram_snapshots_[i].pin_priority < ram_snapshots_[victim].pin_priority ||
                (ram_snapshots_[i].pin_priority == ram_snapshots_[victim].pin_priority &&
                 ram_snapshots_[i].last_used_seq < ram_snapshots_[victim].last_used_seq)) {
                victim = i;
            }
        }
        if (victim < ram_snapshots_.size()) {
            if (ram_snapshots_[victim].save_cb != nil) {
                [(id<MTLCommandBuffer>)ram_snapshots_[victim].save_cb waitUntilCompleted];
                ram_snapshots_[victim].save_cb = nil;
            }
            invalidate_slot(ram_snapshots_[victim]);
        }
    }
    for (auto& s : ram_snapshots_) {
        if (!s.valid || s.save_cb == nil) continue;
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
        if (scb.status >= MTLCommandBufferStatusCompleted) {
            if (mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) {
                if (s.pin_priority < 2) mi::state_bank::mark_buffer_volatile(s.conv_buf);
            }
        }
    }
}

bool BlockGraphModel::save_seq_ram_snapshot(SeqId seq, const std::vector<int>& tokens, int pin_priority) {
    if (!valid_active_seq(seq)) return false;
    if (seq == df_owner_seq_) flush_pending_spec_state();
    const SeqSlot& src = seqs_[seq];
    if (src.pos <= 0 || static_cast<int>(tokens.size()) != src.pos) return false;

    service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };

    const size_t slot_bytes = total_conv_state_bytes_ + total_gdn_state_bytes_;
    const size_t max_slots = mi::state_bank::max_snapshot_slots(
        ctx_.recommended_max_working_set_size(), slot_bytes, MAX_RAM_SNAPSHOTS);
    if (max_slots == 0u) return false;

    for (auto& s : ram_snapshots_) {
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position == src.pos && s.rope_delta == src.rope_delta &&
            s.tokens == tokens && s.image_hashes == src.image_hashes) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            return true;
        }
    }

    const size_t target_idx = mi::state_bank::select_capture_slot(
        ram_snapshots_, max_slots, [](const RamSnapshot& s) { return s.valid; });
    RamSnapshot& slot = ram_snapshots_[target_idx];
    if (slot.save_cb != nil) {
        [(id<MTLCommandBuffer>)slot.save_cb waitUntilCompleted];
        slot.save_cb = nil;
    }

    if (slot_bytes > 0) {
        if (slot.conv_buf != nil &&
            ([(id<MTLBuffer>)slot.conv_buf length] < slot_bytes ||
             !mi::state_bank::pin_buffer_nonvolatile(slot.conv_buf))) {
            mi::state_bank::discard_and_release_buffer(slot.conv_buf);
        }
        if (slot.conv_buf == nil) {
            slot.conv_buf = ctx_.alloc_private(slot_bytes);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < plan_.num_layers; ++i) {
                const LayerState& st = states_[static_cast<size_t>(i)];
                if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                    const NSUInteger src_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.conv_slot_stride_bytes);
                    [blit copyFromBuffer:(id<MTLBuffer>)st.conv_state
                            sourceOffset:src_off
                                toBuffer:(id<MTLBuffer>)slot.conv_buf
                       destinationOffset:off
                                    size:st.conv_state_bytes];
                    off += st.conv_state_bytes;
                }
                if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                    const NSUInteger src_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_conv_slot_stride_bytes);
                    [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_conv_state
                            sourceOffset:src_off
                                toBuffer:(id<MTLBuffer>)slot.conv_buf
                       destinationOffset:off
                                    size:st.gdn_conv_state_bytes];
                    off += st.gdn_conv_state_bytes;
                }
                if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                    const NSUInteger src_off = static_cast<NSUInteger>(seq) * static_cast<NSUInteger>(st.gdn_ssm_slot_stride_bytes);
                    [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_ssm_state
                            sourceOffset:src_off
                                toBuffer:(id<MTLBuffer>)slot.conv_buf
                       destinationOffset:off
                                    size:st.gdn_ssm_state_bytes];
                    off += st.gdn_ssm_state_bytes;
                }
            }
            [blit endEncoding];
            slot.save_cb = cb;
            [cb commit];
        }
    }

    kv_pool_.release_pages(slot.page_slots);
    slot.page_slots = src.kv_pages;
    kv_pool_.retain_pages(slot.page_slots);
    slot.tokens = tokens;
    slot.image_hashes = src.image_hashes;
    slot.position = src.pos;
    slot.rope_delta = src.rope_delta;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq_;
    slot.valid = true;
    return true;
}

bool BlockGraphModel::save_ram_snapshot(const std::vector<int>& tokens,
                                        const std::vector<uint64_t>& image_hashes,
                                        int pin_priority) {
    if (image_hashes.empty()) {
        return save_seq_ram_snapshot(kDefaultSeq, tokens, pin_priority);
    }
    if (!valid_active_seq(kDefaultSeq)) return false;
    if (kDefaultSeq == df_owner_seq_) flush_pending_spec_state();
    const SeqSlot& src = seqs_[kDefaultSeq];
    if (src.pos <= 0 || static_cast<int>(tokens.size()) != src.pos) return false;

    service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };

    const size_t slot_bytes = total_conv_state_bytes_ + total_gdn_state_bytes_;
    const size_t max_slots = mi::state_bank::max_snapshot_slots(
        ctx_.recommended_max_working_set_size(), slot_bytes, MAX_RAM_SNAPSHOTS);
    if (max_slots == 0u) return false;

    for (auto& s : ram_snapshots_) {
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position == src.pos && s.rope_delta == src.rope_delta &&
            s.tokens == tokens && s.image_hashes == image_hashes) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            return true;
        }
    }

    const size_t target_idx = mi::state_bank::select_capture_slot(
        ram_snapshots_, max_slots, [](const RamSnapshot& s) { return s.valid; });
    RamSnapshot& slot = ram_snapshots_[target_idx];
    if (slot.save_cb != nil) {
        [(id<MTLCommandBuffer>)slot.save_cb waitUntilCompleted];
        slot.save_cb = nil;
    }
    if (slot_bytes > 0u) {
        if (slot.conv_buf != nil &&
            ([(id<MTLBuffer>)slot.conv_buf length] < slot_bytes ||
             !mi::state_bank::pin_buffer_nonvolatile(slot.conv_buf))) {
            mi::state_bank::discard_and_release_buffer(slot.conv_buf);
        }
        if (slot.conv_buf == nil) slot.conv_buf = ctx_.alloc_private(slot_bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0u;
            for (int i = 0; i < plan_.num_layers; ++i) {
                const LayerState& st = states_[static_cast<size_t>(i)];
                if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)st.conv_state sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.conv_buf destinationOffset:off size:st.conv_state_bytes];
                    off += st.conv_state_bytes;
                }
                if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_conv_state sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.conv_buf destinationOffset:off size:st.gdn_conv_state_bytes];
                    off += st.gdn_conv_state_bytes;
                }
                if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)st.gdn_ssm_state sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.conv_buf destinationOffset:off size:st.gdn_ssm_state_bytes];
                    off += st.gdn_ssm_state_bytes;
                }
            }
            [blit endEncoding];
            slot.save_cb = cb;
            [cb commit];
        }
    }

    kv_pool_.release_pages(slot.page_slots);
    slot.page_slots = src.kv_pages;
    kv_pool_.retain_pages(slot.page_slots);
    slot.tokens = tokens;
    slot.image_hashes = image_hashes;
    slot.position = src.pos;
    slot.rope_delta = src.rope_delta;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq_;
    slot.valid = true;
    return true;
}

int BlockGraphModel::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                               std::vector<int>& out_tokens,
                                               const std::vector<uint64_t>& target_image_hashes,
                                               std::vector<uint64_t>* out_image_hashes) {
    if (out_image_hashes) out_image_hashes->clear();
    if (target_tokens.size() <= 1 || ram_snapshots_.empty()) return 0;

    service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [this](RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
        s.valid = false;
    };

    std::vector<size_t> cands;
    cands.reserve(ram_snapshots_.size());
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (num_attn_layers_ > 0)
            ? ((static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT)
            : 0u;
        if (s.page_slots.size() < need_pages) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if ((!target_image_hashes.empty() || !s.image_hashes.empty()) &&
            !mi::state_bank::prefix_image_spans_match(target_tokens, s.position, plan_.image_token_id, s.image_hashes.size())) {
            continue;
        }
        cands.push_back(i);
    }
    if (cands.empty()) return 0;
    mi::state_bank::sort_restore_candidates(ram_snapshots_, cands);

    int best_idx = -1;
    for (size_t idx : cands) {
        RamSnapshot& cand = ram_snapshots_[idx];
        if (!mi::state_bank::wait_and_pin_candidate(cand.save_cb, cand.conv_buf, [&]() { invalidate_slot(cand); })) {
            continue;
        }
        best_idx = static_cast<int>(idx);
        break;
    }
    if (best_idx < 0) return 0;

    RamSnapshot& best = ram_snapshots_[static_cast<size_t>(best_idx)];
    const size_t total_rec_bytes = total_conv_state_bytes_ + total_gdn_state_bytes_;
    if (total_rec_bytes > 0u && best.conv_buf != nil) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < plan_.num_layers; ++i) {
                const LayerState& st = states_[static_cast<size_t>(i)];
                if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.conv_buf
                            sourceOffset:off
                                toBuffer:(id<MTLBuffer>)st.conv_state
                       destinationOffset:0
                                    size:st.conv_state_bytes];
                    off += st.conv_state_bytes;
                }
                if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.conv_buf
                            sourceOffset:off
                                toBuffer:(id<MTLBuffer>)st.gdn_conv_state
                       destinationOffset:0
                                    size:st.gdn_conv_state_bytes];
                    off += st.gdn_conv_state_bytes;
                }
                if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.conv_buf
                            sourceOffset:off
                                toBuffer:(id<MTLBuffer>)st.gdn_ssm_state
                       destinationOffset:0
                                    size:st.gdn_ssm_state_bytes];
                    off += st.gdn_ssm_state_bytes;
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                if (best.pin_priority < 2) mi::state_bank::mark_buffer_volatile(best.conv_buf);
                return 0;
            }
        }
        if (best.pin_priority < 2) mi::state_bank::mark_buffer_volatile(best.conv_buf);
    }

    best.last_used_seq = ++ram_snap_seq_;
    out_tokens = best.tokens;
    if (out_image_hashes) *out_image_hashes = best.image_hashes;

    SeqSlot& def = seqs_[kDefaultSeq];
    kv_pool_.release_pages(def.kv_pages);
    def.kv_pages = best.page_slots;
    kv_pool_.retain_pages(def.kv_pages);
    def.synced_pt.clear();
    sync_page_table_gpu(kDefaultSeq);

    def.pos = best.position;
    def.rope_delta = best.rope_delta;
    def.image_hashes = best.image_hashes;
    def.img_sig = compute_img_sig_blk(best.image_hashes);
    def.suffix_cursor.reset();
    def.last_spec_acc = 0;
    max_spec_tokens_ = 0;
    if (kDefaultSeq == quest_owner_seq_) invalidate_quest_bounds(0);
    def.tokens = best.tokens;
    if (pld_enabled_) {
        suffix_cache_.ingest_restored_prefix(def.tokens.data(), def.tokens.size());
    }
    if (df_owner_seq_ == kDefaultSeq) {
        df_pending_commit_ = 0;
        df_pending_pos_ = 0;
        df_gdn_rb_active_ = false;
        df_gdn_rb_full_accept_ = false;
        df_pending_gdn_rb_tokens_ = 0;
        gdn_wy_pending_commit_ = false;
        gdn_wy_pending_len_ = 0u;
        gdn_wy_slot_ = 0u;
        df_conv_rb_active_ = false;
        df_pending_conv_rb_tokens_ = 0;
        df_ema_acc_ = 0.45f;
        df_ema_d0_hit_ = 0.65f;
        df_ema_d0_pred_ = 0.65f;
        df_last_m8_chosen_ = dflash_ ? dflash_->config().block_size : 8;
        df_temp_cal_.reset();
        df_draft_vocab_size_ = df_draft_vocab_base_;
        df_draft_miss_mask_  = 0u;
        observe_dflash_prompt_vocab(def.tokens.data(), static_cast<int>(def.tokens.size()));
        reset_dflash_ring(def.pos, /*invalidate_history=*/true);
    }
    prefill_cancelled_ = false;
    return best.position;
}

void BlockGraphModel::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
        mi::state_bank::discard_and_release_buffer(s.conv_buf);
        kv_pool_.release_pages(s.page_slots);
    }
    ram_snapshots_.clear();
    if (kv_pool_.total_token_capacity() > 8192u) {
        trim_empty_kv_slabs(1u);
    }
}

void BlockGraphModel::keep_warm() {
    if (ctx_.supports_residency_set()) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!keep_warm_bufs_.empty()) {
            std::vector<__unsafe_unretained id<MTLResource>> res;
            res.reserve(keep_warm_bufs_.size());
            for (id b : keep_warm_bufs_) res.push_back((id<MTLBuffer>)b);
            [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
        }
        const uint32_t n = 1u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
        bind_buffers(enc, {buf_hidden_, buf_branch_out_});
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
    }
}

bool BlockGraphModel::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    return save_state_to_file(path, tokens, {});
}

bool BlockGraphModel::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                         const std::vector<uint64_t>& image_hashes) {
    flush_pending_spec_state();
    const int cur_pos = seqs_[kDefaultSeq].pos;
    if (cur_pos <= 0 || static_cast<int>(tokens.size()) != cur_pos) return false;

    size_t conv_padded_total = 0u;
    size_t max_rec_pad = 0u;
    for (const auto& st : states_) {
        if (st.conv_state_bytes > 0u) {
            const size_t p = align16_sz(st.conv_state_bytes);
            conv_padded_total += p;
            max_rec_pad = std::max(max_rec_pad, p);
        }
        if (st.gdn_conv_state_bytes > 0u) {
            const size_t p = align16_sz(st.gdn_conv_state_bytes);
            conv_padded_total += p;
            max_rec_pad = std::max(max_rec_pad, p);
        }
        if (st.gdn_ssm_state_bytes > 0u) {
            const size_t p = align16_sz(st.gdn_ssm_state_bytes);
            conv_padded_total += p;
            max_rec_pad = std::max(max_rec_pad, p);
        }
    }

    const size_t row_bytes = (kv_bits_ == 16)
        ? (static_cast<size_t>(plan_.head_dim) * 2ull)
        : ((kv_bits_ == 8) ? static_cast<size_t>(plan_.head_dim) : (static_cast<size_t>(plan_.head_dim) >> 1u));
    const size_t kv_tok_bytes = static_cast<size_t>(plan_.num_kv_heads) * row_bytes;
    const size_t sb_tok_bytes = (kv_bits_ < 16)
        ? (static_cast<size_t>(plan_.num_kv_heads) * static_cast<size_t>(plan_.head_dim / 64) * 2ull * sizeof(uint16_t))
        : 0ull;

    const size_t kv_plane_bytes = static_cast<size_t>(cur_pos) * kv_tok_bytes;
    const size_t kv_plane_pad   = align16_sz(kv_plane_bytes);
    const size_t sb_plane_bytes = static_cast<size_t>(cur_pos) * sb_tok_bytes;
    const size_t sb_plane_pad   = align16_sz(sb_plane_bytes);
    const size_t per_attn_bytes = 2ull * kv_plane_pad + ((kv_bits_ < 16) ? (2ull * sb_plane_pad) : 0ull);
    const size_t total_state    = conv_padded_total + static_cast<size_t>(num_attn_layers_) * per_attn_bytes;

    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash  = compute_model_hash(info_);
    hdr.pos         = static_cast<uint32_t>(cur_pos);
    hdr.reserved    = MICACHE_FLAG_ALIGNED16;
    hdr.state_bytes = static_cast<uint64_t>(total_state);

    MultimodalCacheMeta meta{static_cast<int32_t>(seqs_[kDefaultSeq].rope_delta),
                             static_cast<uint32_t>(image_hashes.size())};
    MicacheV3Ext v3_ext{};
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

    state_io::MicacheStreamWriter writer;
    const uint64_t seq = save_tmp_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (!writer.open(path, seq)) return false;

    uint64_t v3_ext_off = 0, state_base_off = 0;
    if (!writer.write_v3_prefix(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off)) {
        return false;
    }

    const size_t staging_cap = std::max<size_t>(
        4ull << 20,
        std::min<size_t>(state_io::micache_staging_threshold_bytes(ctx_.recommended_max_working_set_size()), 32ull << 20));
    uint64_t file_cursor = state_base_off;

    if (conv_padded_total > 0u) {
        const size_t conv_stage_sz = std::min(std::max(staging_cap, max_rec_pad), conv_padded_total);
        id conv_stage = ctx_.alloc_shared(conv_stage_sz);
        const uint8_t* sp = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)conv_stage contents]);
        state_io::BlitStreamBatcher batcher(ctx_, (id<MTLBuffer>)conv_stage, sp, conv_stage_sz, writer);
        for (const auto& st : states_) {
            if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                const size_t pad_sz = align16_sz(st.conv_state_bytes);
                if (!batcher.enqueue(st.conv_state, st.conv_state_bytes, pad_sz, file_cursor)) return false;
                file_cursor += pad_sz;
            }
            if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                const size_t pad_sz = align16_sz(st.gdn_conv_state_bytes);
                if (!batcher.enqueue(st.gdn_conv_state, st.gdn_conv_state_bytes, pad_sz, file_cursor)) return false;
                file_cursor += pad_sz;
            }
            if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                const size_t pad_sz = align16_sz(st.gdn_ssm_state_bytes);
                if (!batcher.enqueue(st.gdn_ssm_state, st.gdn_ssm_state_bytes, pad_sz, file_cursor)) return false;
                file_cursor += pad_sz;
            }
        }
        if (!batcher.flush()) return false;
    }

    if (num_attn_layers_ > 0) {
        const size_t bytes_per_tok = 2ull * kv_tok_bytes + 2ull * sb_tok_bytes;
        const uint32_t strip_toks = std::max<uint32_t>(
            32u, static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(cur_pos), staging_cap / std::max<size_t>(1ull, bytes_per_tok))));
        id stage_k  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_v  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_ks = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;
        id stage_vs = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;

        const uint8_t* pk_ptr  = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_k contents]);
        const uint8_t* pv_ptr  = reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_v contents]);
        const uint8_t* pks_ptr = (kv_bits_ < 16) ? reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_ks contents]) : nullptr;
        const uint8_t* pvs_ptr = (kv_bits_ < 16) ? reinterpret_cast<const uint8_t*>([(id<MTLBuffer>)stage_vs contents]) : nullptr;

        for (int i = 0; i < plan_.num_layers; ++i) {
            if (!is_attn_mixer(layers_[static_cast<size_t>(i)].plan.mixer)) continue;
            const uint64_t layer_base = file_cursor;
            const uint64_t off_k  = layer_base;
            const uint64_t off_v  = off_k + kv_plane_pad;
            const uint64_t off_ks = off_v + kv_plane_pad;
            const uint64_t off_vs = off_ks + sb_plane_pad;

            uint32_t done = 0u;
            while (done < static_cast<uint32_t>(cur_pos)) {
                const uint32_t take = std::min(strip_toks, static_cast<uint32_t>(cur_pos) - done);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    use_kv_slab_resources(enc, i, /*write=*/false);
                    const KvPagedTransferParams tp{
                        done, take, static_cast<uint32_t>(plan_.num_kv_heads), static_cast<uint32_t>(plan_.head_dim),
                        static_cast<uint32_t>(kv_bits_), /*dir=*/0u, /*flat_offset=*/0u, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_transfer_];
                    bind_buffers(enc, {states_[static_cast<size_t>(i)].buf_slab_table, buf_seq_page_tables_,
                                       stage_k, stage_v, stage_ks, stage_vs});
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(plan_.num_kv_heads), take, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
                }
                const size_t k_chunk = static_cast<size_t>(take) * kv_tok_bytes;
                if (!writer.pwrite_all(pk_ptr, k_chunk, off_k + static_cast<uint64_t>(done) * kv_tok_bytes)) return false;
                if (!writer.pwrite_all(pv_ptr, k_chunk, off_v + static_cast<uint64_t>(done) * kv_tok_bytes)) return false;
                if (kv_bits_ < 16) {
                    const size_t s_chunk = static_cast<size_t>(take) * sb_tok_bytes;
                    if (!writer.pwrite_all(pks_ptr, s_chunk, off_ks + static_cast<uint64_t>(done) * sb_tok_bytes)) return false;
                    if (!writer.pwrite_all(pvs_ptr, s_chunk, off_vs + static_cast<uint64_t>(done) * sb_tok_bytes)) return false;
                }
                done += take;
            }
            if (kv_plane_pad > kv_plane_bytes) {
                const size_t pad = kv_plane_pad - kv_plane_bytes;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_k + kv_plane_bytes)) return false;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_v + kv_plane_bytes)) return false;
            }
            if (kv_bits_ < 16 && sb_plane_pad > sb_plane_bytes) {
                const size_t pad = sb_plane_pad - sb_plane_bytes;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_ks + sb_plane_bytes)) return false;
                if (!writer.pwrite_all(state_io::kZeroPad16, pad, off_vs + sb_plane_bytes)) return false;
            }
            file_cursor += per_attn_bytes;
        }
    }

    return writer.finalize_and_rename(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off, total_state);
}

bool BlockGraphModel::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    return load_state_from_file_impl(path, out_tokens, nullptr, /*allow_images=*/false);
}

bool BlockGraphModel::load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                           std::vector<uint64_t>& out_image_hashes) {
    return load_state_from_file_impl(path, out_tokens, &out_image_hashes, /*allow_images=*/true);
}

bool BlockGraphModel::load_state_from_file_impl(const std::string& path, std::vector<int>& out_tokens,
                                                std::vector<uint64_t>* out_image_hashes, bool allow_images) {
    if (out_image_hashes) out_image_hashes->clear();
    state_io::MicacheMmapReader reader;
    state_io::ParsedMicacheFile pf;
    if (!reader.open_and_parse(path, compute_model_hash(info_), static_cast<uint32_t>(max_seq_len_),
                               /*require_v3=*/true, allow_images, /*log_errors=*/true, pf)) {
        return false;
    }
    if (!allow_images && (pf.img_count != 0u || pf.meta.rope_delta != 0)) {
        return false;
    }

    const int load_pos = static_cast<int>(pf.hdr.pos);
    size_t conv_padded_total = 0u;
    size_t max_rec_bytes = 0u;
    for (const auto& st : states_) {
        if (st.conv_state_bytes > 0u) {
            conv_padded_total += align16_sz(st.conv_state_bytes);
            max_rec_bytes = std::max(max_rec_bytes, st.conv_state_bytes);
        }
        if (st.gdn_conv_state_bytes > 0u) {
            conv_padded_total += align16_sz(st.gdn_conv_state_bytes);
            max_rec_bytes = std::max(max_rec_bytes, st.gdn_conv_state_bytes);
        }
        if (st.gdn_ssm_state_bytes > 0u) {
            conv_padded_total += align16_sz(st.gdn_ssm_state_bytes);
            max_rec_bytes = std::max(max_rec_bytes, st.gdn_ssm_state_bytes);
        }
    }

    const size_t row_bytes = (kv_bits_ == 16)
        ? (static_cast<size_t>(plan_.head_dim) * 2ull)
        : ((kv_bits_ == 8) ? static_cast<size_t>(plan_.head_dim) : (static_cast<size_t>(plan_.head_dim) >> 1u));
    const size_t kv_tok_bytes = static_cast<size_t>(plan_.num_kv_heads) * row_bytes;
    const size_t sb_tok_bytes = (kv_bits_ < 16)
        ? (static_cast<size_t>(plan_.num_kv_heads) * static_cast<size_t>(plan_.head_dim / 64) * 2ull * sizeof(uint16_t))
        : 0ull;

    const size_t kv_plane_bytes = static_cast<size_t>(load_pos) * kv_tok_bytes;
    const size_t kv_plane_pad   = align16_sz(kv_plane_bytes);
    const size_t sb_plane_bytes = static_cast<size_t>(load_pos) * sb_tok_bytes;
    const size_t sb_plane_pad   = align16_sz(sb_plane_bytes);
    const size_t per_attn_bytes = 2ull * kv_plane_pad + ((kv_bits_ < 16) ? (2ull * sb_plane_pad) : 0ull);
    const size_t expected_state = conv_padded_total + static_cast<size_t>(num_attn_layers_) * per_attn_bytes;
    if (pf.hdr.state_bytes != expected_state) return false;

    std::vector<int> loaded_tokens(static_cast<size_t>(load_pos));
    std::memcpy(loaded_tokens.data(), reader.data() + sizeof(PrefixCacheHeader), pf.tok_bytes);
    std::vector<uint64_t> loaded_image_hashes(pf.img_count);
    if (pf.img_count > 0u) {
        std::memcpy(loaded_image_hashes.data(), reader.data() + pf.img_off, pf.img_count * sizeof(uint64_t));
    }

    reset();
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    try {
        prepare_kv_write_seq(kDefaultSeq, 0, load_pos, cow_ops);
    } catch (...) {
        reset();
        return false;
    }

    const uint8_t* state_ptr = reader.data() + pf.data_off;
    size_t cursor = 0;

    const size_t total_rec_bytes = total_conv_state_bytes_ + total_gdn_state_bytes_;
    if (total_rec_bytes > 0u) {
        struct RecCopyItem {
            id dst_buf;
            size_t bytes;
            size_t src_off;
        };
        std::vector<RecCopyItem> items;
        items.reserve(states_.size() * 2u);
        for (const auto& st : states_) {
            if (st.conv_state != nil && st.conv_state_bytes > 0u) {
                items.push_back(RecCopyItem{st.conv_state, st.conv_state_bytes, cursor});
                cursor += align16_sz(st.conv_state_bytes);
            }
            if (st.gdn_conv_state != nil && st.gdn_conv_state_bytes > 0u) {
                items.push_back(RecCopyItem{st.gdn_conv_state, st.gdn_conv_state_bytes, cursor});
                cursor += align16_sz(st.gdn_conv_state_bytes);
            }
            if (st.gdn_ssm_state != nil && st.gdn_ssm_state_bytes > 0u) {
                items.push_back(RecCopyItem{st.gdn_ssm_state, st.gdn_ssm_state_bytes, cursor});
                cursor += align16_sz(st.gdn_ssm_state_bytes);
            }
        }
        const size_t stage_cap = std::min(total_rec_bytes, std::max<size_t>(16ull << 20, max_rec_bytes));
        id stage = ctx_.alloc_shared(stage_cap);
        uint8_t* sp = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage contents]);
        size_t idx = 0u;
        while (idx < items.size()) {
            size_t used = 0u;
            const size_t batch_start = idx;
            while (idx < items.size() && (used == 0u || used + items[idx].bytes <= stage_cap)) {
                std::memcpy(sp + used, state_ptr + items[idx].src_off, items[idx].bytes);
                used += items[idx].bytes;
                ++idx;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t b_off = 0u;
                for (size_t k = batch_start; k < idx; ++k) {
                    [blit copyFromBuffer:(id<MTLBuffer>)stage
                            sourceOffset:b_off
                                toBuffer:(id<MTLBuffer>)items[k].dst_buf
                       destinationOffset:0
                                    size:items[k].bytes];
                    b_off += items[k].bytes;
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                    reset();
                    return false;
                }
            }
        }
    }

    if (num_attn_layers_ > 0) {
        const size_t staging_cap = 16ull << 20;
        const size_t bytes_per_tok = 2ull * kv_tok_bytes + 2ull * sb_tok_bytes;
        const uint32_t strip_toks = std::max<uint32_t>(
            32u, static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(load_pos), staging_cap / std::max<size_t>(1ull, bytes_per_tok))));
        id stage_k  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_v  = ctx_.alloc_shared(static_cast<size_t>(strip_toks) * kv_tok_bytes);
        id stage_ks = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;
        id stage_vs = (kv_bits_ < 16) ? ctx_.alloc_shared(static_cast<size_t>(strip_toks) * sb_tok_bytes) : buf_dummy_;

        uint8_t* pk_ptr  = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_k contents]);
        uint8_t* pv_ptr  = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_v contents]);
        uint8_t* pks_ptr = (kv_bits_ < 16) ? reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_ks contents]) : nullptr;
        uint8_t* pvs_ptr = (kv_bits_ < 16) ? reinterpret_cast<uint8_t*>([(id<MTLBuffer>)stage_vs contents]) : nullptr;

        for (int i = 0; i < plan_.num_layers; ++i) {
            if (!is_attn_mixer(layers_[static_cast<size_t>(i)].plan.mixer)) continue;
            const uint8_t* fk_base  = state_ptr + cursor;
            const uint8_t* fv_base  = fk_base + kv_plane_pad;
            const uint8_t* fks_base = fv_base + kv_plane_pad;
            const uint8_t* fvs_base = fks_base + sb_plane_pad;

            uint32_t done = 0u;
            while (done < static_cast<uint32_t>(load_pos)) {
                const uint32_t take = std::min(strip_toks, static_cast<uint32_t>(load_pos) - done);
                const size_t k_chunk = static_cast<size_t>(take) * kv_tok_bytes;
                std::memcpy(pk_ptr, fk_base + static_cast<size_t>(done) * kv_tok_bytes, k_chunk);
                std::memcpy(pv_ptr, fv_base + static_cast<size_t>(done) * kv_tok_bytes, k_chunk);
                if (kv_bits_ < 16) {
                    const size_t s_chunk = static_cast<size_t>(take) * sb_tok_bytes;
                    std::memcpy(pks_ptr, fks_base + static_cast<size_t>(done) * sb_tok_bytes, s_chunk);
                    std::memcpy(pvs_ptr, fvs_base + static_cast<size_t>(done) * sb_tok_bytes, s_chunk);
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    use_kv_slab_resources(enc, i, /*write=*/true);
                    const KvPagedTransferParams tp{
                        done, take, static_cast<uint32_t>(plan_.num_kv_heads), static_cast<uint32_t>(plan_.head_dim),
                        static_cast<uint32_t>(kv_bits_), /*dir=*/1u, /*flat_offset=*/0u, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_transfer_];
                    bind_buffers(enc, {states_[static_cast<size_t>(i)].buf_slab_table, buf_seq_page_tables_,
                                       stage_k, stage_v, stage_ks, stage_vs});
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(plan_.num_kv_heads), take, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                        reset();
                        return false;
                    }
                }
                done += take;
            }
            cursor += per_attn_bytes;
        }
        const int loaded_rope_delta = static_cast<int>(pf.meta.rope_delta);
        const uint64_t loaded_img_sig = compute_img_sig_blk(loaded_image_hashes);
        kv_pool_.finish_cow_ops(cow_ops);
        kv_pool_.commit_tokens(seqs_[kDefaultSeq].kv_pages, 0, loaded_tokens.data(), load_pos,
                               loaded_rope_delta, loaded_img_sig);
    }

    seqs_[kDefaultSeq].pos = load_pos;
    seqs_[kDefaultSeq].rope_delta = static_cast<int>(pf.meta.rope_delta);
    seqs_[kDefaultSeq].image_hashes = loaded_image_hashes;
    seqs_[kDefaultSeq].img_sig = compute_img_sig_blk(loaded_image_hashes);
    seqs_[kDefaultSeq].tokens = loaded_tokens;
    seqs_[kDefaultSeq].suffix_cursor.reset();
    seqs_[kDefaultSeq].last_spec_acc = 0;
    max_spec_tokens_ = 0;
    if (pld_enabled_) {
        suffix_cache_.ingest_restored_prefix(loaded_tokens.data(), loaded_tokens.size());
    }
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    df_gdn_rb_active_ = false;
    df_gdn_rb_full_accept_ = false;
    df_pending_gdn_rb_tokens_ = 0;
    gdn_wy_pending_commit_ = false;
    gdn_wy_pending_len_ = 0u;
    gdn_wy_slot_ = 0u;
    df_conv_rb_active_ = false;
    df_pending_conv_rb_tokens_ = 0;
    df_ema_acc_ = 0.45f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_last_m8_chosen_ = dflash_ ? dflash_->config().block_size : 8;
    df_temp_cal_.reset();
    df_draft_vocab_size_ = df_draft_vocab_base_;
    df_draft_miss_mask_  = 0u;
    observe_dflash_prompt_vocab(loaded_tokens.data(), static_cast<int>(loaded_tokens.size()));
    reset_dflash_ring(load_pos, /*invalidate_history=*/true);
    prefill_cancelled_ = false;
    out_tokens = std::move(loaded_tokens);
    if (out_image_hashes) *out_image_hashes = std::move(loaded_image_hashes);
    return true;
}

} // namespace mi::blocks
