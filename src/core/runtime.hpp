#pragma once

// Pure-C++20 runtime configuration, autorelease scope, and model-loading ABI
// (zero ObjC++ / zero Metal headers / zero `typedef void* id` ODR hazards).
#include "ane_builder.hpp"
#include "model.hpp"
#include "sampler.hpp"
#include "stt.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace mi {

struct LoopAdapterOptions {
    std::string dir;          // "" / "off" / "none" = disabled; "auto" = discover; else path to bundle or repo root
    int depth = 0;            // 0 = adapter default; 1 = disable looping; 2..num_passes = override pass count
    float cd_omega = std::numeric_limits<float>::quiet_NaN(); // NaN = adapter default; >= 0 overrides loop_cd_omega
    std::string cd_ref;       // "" = adapter default; "first" | "prev"
};

struct EditAdapterOptions {
    std::string path;   // "" / "off" / "none" = disabled; else .safetensors path or directory with edit.safetensors
    float scale = std::numeric_limits<float>::quiet_NaN(); // NaN = tensor's own `s`; finite = override `s`
};

struct ModelLoadConfig {
    std::string model_dir;
    std::string mtp_path         = "auto";
    std::string dflash_dir       = "auto";
    std::string ane_dir          = "auto";
    std::string ane_tag          = "auto";
    std::string dyn_prec_mode    = "off"; // "off" | "hq" | "q4" | "fast" (Qwen4 MoE dynamic precision)
    int         ane_split_inter  = -2;    // Horizontal Dense-ANE MLP split (-2 = policy auto, -1 = forced auto, 0 = off, >0 = width)
    int         max_seq_len      = 32768;
    bool        max_seq_explicit = false;
    int         kv_bits          = 8;     // 16, 8, or 4
    bool        kv_bits_explicit = false;
    int         sparse_kv_budget = 0;     // Quest sparse KV token budget (0 = disabled)
    int         mtp_depth        = 0;     // 0 = auto per arch (Inkling2)
    bool        mtp_explicit     = false;
    bool        enable_pld       = true;
    int         ane_rows         = 256;
    bool        ane_rows_explicit = false;
    bool        ane_sync_init    = false; // wait synchronously for ANE pack build/load (eval --compare-ane / bench)
    bool        dflash_explicit  = false;
    bool        exact_nvfp4_act  = true;
    bool        allow_lossy_q4   = false;
    LoopAdapterOptions loop_opt;
    EditAdapterOptions edit_opt;
};

struct GpuDeviceSummary {
    std::string device_name;
    int         gpu_tier = 0;
    int         estimated_gpu_cores = 0;
    double      estimated_bandwidth_gbs = 0.0;
    uint64_t    recommended_max_working_set_size = 0;
};

// Pure-C++20 RAII bridge to an Objective-C autorelease pool (implemented in runtime.mm).
class ScopedAutoreleasePool {
public:
    ScopedAutoreleasePool() noexcept;
    ~ScopedAutoreleasePool() noexcept;
    ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
    ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
private:
    void* pool_ = nullptr;
};

// Pure-C++20 configuration and results for Model-Agnostic Feynman-Kac Twisted SMC decoding.
struct SmcRunConfig {
    int      num_particles = 8;
    float    temperature   = 1.0f;
    float    twist_beta    = 1.5f;
    double   ess_threshold = 0.5;
    uint64_t seed          = 42ull;
    int      max_tokens    = 128;
    bool     select_map    = true; // true = highest cumulative log-prob particle; false = weighted draw
};

struct SmcRunResult {
    std::vector<int> best_tokens;
    double           elapsed_ms      = 0.0;
    double           ms_per_step     = 0.0;
    double           log_z           = 0.0;
    double           best_mean_nll   = 0.0;
    double           best_ppl        = 0.0;
    double           mean_ess        = 0.0;
    int              resamples       = 0;
    int              total_clones    = 0;
    int              steps           = 0;
};

// Pure-C++20 PIMPL owning the MetalContext and model factory without exposing ObjC++ headers.
class RuntimeContext {
public:
    RuntimeContext();
    ~RuntimeContext();
    RuntimeContext(const RuntimeContext&) = delete;
    RuntimeContext& operator=(const RuntimeContext&) = delete;

    GpuDeviceSummary gpu_summary() const;
    std::unique_ptr<Model> load_model(const ModelLoadConfig& cfg);
    std::unique_ptr<SttEngine> load_stt(const std::string& model_dir);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    friend SmcRunResult run_feynman_kac_smc(RuntimeContext& rt, Model& model, int first_token, const SmcRunConfig& cfg);
};

// Runs Model-Agnostic Feynman-Kac Twisted SMC across N_p parallel worlds via Model::fork_seq +
// Model::forward_batch_decode + GPU SmcController. Caller must have prefilled the shared prompt
// prefix into Model::kDefaultSeq, leaving `first_token` as the next token to consume at step 0.
SmcRunResult run_feynman_kac_smc(RuntimeContext& rt, Model& model, int first_token, const SmcRunConfig& cfg);

// Discovers Qwen4 CoreML linear projection packs for `mometal build-ane` without exposing qwen4.hpp.
std::vector<AneLinearPack> discover_qwen4_ane_linear_packs(const std::string& model_dir);

} // namespace mi
