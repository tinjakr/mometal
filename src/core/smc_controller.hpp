// Feynman-Kac Twisted Sequential Monte Carlo (SMC) Controller & Runtime-Loaded GPU Twist Kernel.
//
// Exploits Apple Silicon's free parallel batch window (M_ridge ~ 8..16 on M4 Max) to evolve
// N_p in {2, 4, 8, 16} parallel autoregressive worlds at ~1.10x M=1 latency:
//   - Self-Twisted / Tempered Potential: psi_t(y) = exp((beta - 1) * log p_t(y)), with locally
//     optimal twisted proposal q_t(y) proportional to p_t(y)^beta and zero-variance-per-draw
//     incremental log-weight delta_log_w = log(sum_v p_t(v)^beta).
//   - Pluggable External Verifier / Log-Potential Hook:
//       std::function<void(const SmcParticleBatch&, float* log_psi_out)>
//     for CFG / format-grammar / math-verifier / reward steering.
//   - Exact Effective Sample Size (ESS = 1 / sum w_i^2) adaptive resampling trigger.
//   - Deterministic Low-Variance Systematic Resampling + Provably Optimal Minimal-Copy Ancestor
//     Assignment (maximizes in-place survivors a_i == i, producing disjoint dst <- src clone ops
//     with ZERO write-after-read hazards for 1-CB batched GDN/KV blit!).
//   - Exact running log Z normalizing-constant estimator (Feynman-Kac unbiased estimator).
#pragma once

#include "model.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
#error "smc_controller.hpp requires Objective-C++ (.mm); do not include from pure C++ (.cpp) to prevent ARC id ODR UB"
#endif

namespace mi {

static constexpr uint32_t SMC_FLAG_USE_CAND_IDS = 1u << 0u;
static constexpr uint32_t SMC_FLAG_GREEDY       = 1u << 1u;

// Constant parameters passed to Metal kernels (matches shaders/smc_twist.metal).
struct alignas(16) SmcTwistParams {
    uint32_t V          = 0u;
    uint32_t n_chunks   = 1u;
    float    inv_temp   = 1.0f;
    float    twist_beta = 2.0f;
    uint32_t step       = 0u;
    uint32_t seed_lo    = 0u;
    uint32_t seed_hi    = 0u;
    uint32_t flags      = 0u;
};
static_assert(sizeof(SmcTwistParams) == 32, "SmcTwistParams ABI must be 32 bytes");

// Pass-1 per-chunk partial reduction record (matches shaders/smc_twist.metal).
struct alignas(16) SmcPass1Out {
    float    max_z       = 0.0f;
    float    sum_exp1    = 0.0f;
    float    sum_exp_b   = 0.0f;
    uint32_t argmax_idx  = 0u;
    float    gumbel_max  = 0.0f;
    float    gumbel_z    = 0.0f;
    uint32_t gumbel_idx  = 0u;
    uint32_t valid_count = 0u;
};
static_assert(sizeof(SmcPass1Out) == 32, "SmcPass1Out ABI must be 32 bytes");

// Per-particle GPU twist output (matches shaders/smc_twist.metal).
struct alignas(16) SmcTwistOut {
    float    max_z         = 0.0f;
    float    log_z1        = 0.0f;
    float    log_z_beta    = 0.0f;
    float    delta_log_w   = 0.0f;
    uint32_t sampled_id    = 0u;
    uint32_t argmax_id     = 0u;
    float    sampled_log_p = 0.0f;
    float    sampled_log_q = 0.0f;
};
static_assert(sizeof(SmcTwistOut) == 32, "SmcTwistOut ABI must be 32 bytes");

struct SmcConfig {
    uint32_t num_particles    = 8u;     // Supported: 1..16 (typically {2, 4, 8, 16})
    float    temperature      = 1.0f;   // <= 0 selects deterministic argmax
    float    twist_beta       = 2.0f;   // Self-twist exponent (>= 0; 1.0 = untwisted, 2.0 = P^2)
    double   ess_threshold    = 0.5;    // Resample when ESS < ess_threshold * N_p (<=0 never, >=1 always)
    bool     resample_on_dead = false;  // If true, also resample when any particle gets -INF while another survives
    uint64_t seed             = 42ull;  // Deterministic PRNG seed for Gumbel sampling & systematic resampling
};

// Read-only view of the current particle batch passed to an external verifier / log-potential hook.
struct SmcParticleBatch {
    uint32_t                               step            = 0u;
    uint32_t                               num_particles   = 0u;
    uint32_t                               vocab_size      = 0u;
    const std::vector<Model::SeqId>*       seq_ids         = nullptr;
    const std::vector<int>*                sampled_tokens  = nullptr; // newly sampled token per particle
    const std::vector<std::vector<int>>*   token_histories = nullptr; // full history including sampled_tokens[i]
    const std::vector<float>*              sampled_log_p   = nullptr;
    const std::vector<float>*              sampled_log_q   = nullptr;
    const std::vector<double>*             cum_log_p       = nullptr;
    const std::vector<double>*             log_weights     = nullptr;
    const float*                           logits          = nullptr; // optional [N_p, vocab_size] host pointer
};

// Pluggable external verifier / CFG / reward log-potential hook.
// Writes additive log_psi_out[i] for each particle i in [0, batch.num_particles).
// Setting log_psi_out[i] = -INFINITY kills particle i cleanly (zero NaN propagation).
using ExternalPotentialFn = std::function<void(const SmcParticleBatch&, float* log_psi_out)>;

// Single disjoint slot-overwrite clone operation (dst is dead, src is surviving -> 0 WAR hazards).
struct SmcCloneOp {
    int          dst_particle = -1;
    int          src_particle = -1;
    Model::SeqId dst_seq      = Model::kInvalidSeq;
    Model::SeqId src_seq      = Model::kInvalidSeq;
};

struct SmcResamplePlan {
    bool                    resampled     = false;
    double                  ess_before    = 0.0;
    int                     num_survivors = 0; // count of i with ancestors[i] == i
    int                     num_clones    = 0; // count of i with ancestors[i] != i (= clones.size())
    std::vector<int>        ancestors;         // [N_p], ancestors[i] == i for every surviving particle
    std::vector<SmcCloneOp> clones;            // disjoint dst <- src copy ops for 1-CB batched blit
};

struct SmcStepResult {
    uint32_t            step                = 0u;
    std::vector<int>    sampled_tokens;
    std::vector<int>    argmax_tokens;
    std::vector<double> delta_log_w;
    std::vector<double> ext_log_psi;
    std::vector<double> log_weights_after;
    double              ess_before_resample = 0.0;
    double              log_z               = 0.0;
    SmcResamplePlan     resample_plan;
    double              gpu_twist_ms        = 0.0;
};

struct SmcStats {
    uint32_t steps              = 0u;
    uint32_t resample_count     = 0u;
    uint64_t total_clones       = 0ull;
    double   mean_ess           = 0.0;
    double   min_ess            = 0.0;
    double   log_z              = 0.0;
    double   total_gpu_twist_ms = 0.0;
};

class SmcController {
public:
    static constexpr uint32_t kMaxParticles       = 16u;
    static constexpr uint32_t kMaxPass1Chunks     = 128u;
    static constexpr uint32_t kShortlistThreshold = 8192u;

    explicit SmcController(const SmcConfig& cfg = {});
    ~SmcController();

    SmcController(const SmcController&) = delete;
    SmcController& operator=(const SmcController&) = delete;

    // Runtime-loads shaders/smc_twist.metal (or precompiled .metallib) and allocates tiny scratch buffers.
    bool init_gpu(id device,
                  const std::string& shader_or_metallib_path,
                  uint32_t max_particles = kMaxParticles,
                  uint32_t max_vocab = 248320u);
    bool init_gpu_with_library(id device,
                               id mtl_library,
                               uint32_t max_particles = kMaxParticles,
                               uint32_t max_vocab = 248320u);
    void release_gpu();
    bool gpu_ready() const noexcept { return gpu_ready_; }

    // Configuration & lifecycle
    void set_config(const SmcConfig& cfg);
    const SmcConfig& config() const noexcept { return cfg_; }
    void reset(const std::vector<Model::SeqId>& seq_ids = {});
    void set_seq_ids(const std::vector<Model::SeqId>& seq_ids);

    // External verifier / CFG / reward potential hook
    void set_external_potential(ExternalPotentialFn fn) { ext_potential_fn_ = std::move(fn); }

    // ------------------------------------------------------------------------
    // GPU Twist Encoding & Standalone Execution
    // ------------------------------------------------------------------------

    // Encodes GPU twist + exact beta-twisted Gumbel-Max sampling directly into caller's
    // active MTLComputeCommandEncoder (appends right after lm_head in the SAME command buffer!).
    void encode_twist_gpu(id enc,
                          id logits_buf, size_t logits_off,
                          uint32_t num_particles,
                          uint32_t vocab_size,
                          uint32_t step_idx,
                          id cand_ids_buf = nil, size_t cand_ids_off = 0) const;

    // Runs `encode_twist_gpu` on `queue`, waits for completion, and copies SmcTwistOut[num_particles].
    bool run_twist_gpu(id queue,
                       id logits_buf, size_t logits_off,
                       uint32_t num_particles,
                       uint32_t vocab_size,
                       uint32_t step_idx,
                       std::vector<SmcTwistOut>& out,
                       id cand_ids_buf = nil, size_t cand_ids_off = 0,
                       double* out_ms = nullptr) const;

    std::vector<id> scratch_buffers() const;

    // ------------------------------------------------------------------------
    // Exact FP64 CPU Reference Twist (bit-identical Philox Gumbel-Max PRNG)
    // ------------------------------------------------------------------------
    void compute_twist_cpu(const float* logits,
                           uint32_t num_particles,
                           uint32_t vocab_size,
                           uint32_t step_idx,
                           std::vector<SmcTwistOut>& out,
                           const uint32_t* cand_ids = nullptr) const;

    // ------------------------------------------------------------------------
    // SMC Step APIs
    // ------------------------------------------------------------------------

    // Advances controller state by one step using precomputed GPU (or CPU) SmcTwistOut[N_p].
    SmcStepResult step_from_twist_out(const SmcTwistOut* twist_out,
                                      const float* optional_logits_host = nullptr,
                                      uint32_t vocab_size = 0u,
                                      double gpu_twist_ms = 0.0);

    // End-to-end CPU step from [N_p, vocab_size] logits.
    SmcStepResult step_from_logits_cpu(const float* logits,
                                       uint32_t vocab_size,
                                       const uint32_t* cand_ids = nullptr);

    // End-to-end GPU step from MTLBuffer logits (optional host pointer for external hook).
    SmcStepResult step_from_logits_gpu(id queue,
                                       id logits_buf, size_t logits_off,
                                       uint32_t vocab_size,
                                       id cand_ids_buf = nil, size_t cand_ids_off = 0,
                                       const float* optional_logits_host = nullptr);

    // Direct Feynman-Kac step with explicit incremental log-weights (e.g. HMM / custom proposal).
    SmcStepResult step_with_log_increments(const int* sampled_tokens,
                                           const double* delta_log_w,
                                           const double* sampled_log_p = nullptr,
                                           const double* sampled_log_q = nullptr);

    // ------------------------------------------------------------------------
    // Diagnostics, Normalizing Constant & Trajectory Selection
    // ------------------------------------------------------------------------
    uint32_t num_particles() const noexcept { return cfg_.num_particles; }
    uint32_t current_step() const noexcept { return step_; }
    double ess() const noexcept;
    double log_z() const noexcept;
    std::vector<double> normalized_weights() const;

    // Returns particle index maximizing cumulative log target density (cum_log_p + cum_log_psi).
    int best_particle_map() const noexcept;

    // Deterministically draws a final trajectory index from `normalized_weights()` (exact SMC sample).
    int sample_final_particle() const noexcept;

    const std::vector<int>& particle_tokens(uint32_t i) const { return token_histories_[i]; }
    const std::vector<double>& log_weights() const noexcept { return log_w_; }
    const std::vector<double>& cum_log_p() const noexcept { return cum_log_p_; }
    const std::vector<Model::SeqId>& seq_ids() const noexcept { return seq_ids_; }
    SmcStats stats() const noexcept;

    // ------------------------------------------------------------------------
    // Pure Mathematical & PRNG Primitives (independently testable)
    // ------------------------------------------------------------------------
    static double compute_ess(const double* log_w, uint32_t n, double* out_norm_w = nullptr) noexcept;
    static double log_sum_exp(const double* x, uint32_t n) noexcept;
    static void systematic_resample_counts(const double* norm_w, uint32_t n, double u0,
                                           std::vector<uint32_t>& out_counts);
    static SmcResamplePlan build_minimal_copy_plan(const std::vector<uint32_t>& counts,
                                                   const std::vector<Model::SeqId>* seq_ids = nullptr,
                                                   double ess_before = 0.0);
    static float philox_gumbel_f32(uint32_t token_idx, uint32_t particle_idx,
                                   uint32_t step, uint64_t seed) noexcept;
    static double deterministic_u01(uint64_t seed, uint64_t stream, uint64_t step) noexcept;

private:
    SmcConfig cfg_{};
    ExternalPotentialFn ext_potential_fn_;

    // Particle state
    uint32_t step_ = 0u;
    double log_z_checkpoint_ = 0.0;
    std::vector<Model::SeqId> seq_ids_;
    std::vector<double> log_w_;
    std::vector<double> cum_log_p_;
    std::vector<double> cum_log_psi_;
    std::vector<std::vector<int>> token_histories_;

    // Running statistics
    uint32_t resample_count_ = 0u;
    uint64_t total_clones_ = 0ull;
    double ess_sum_ = 0.0;
    double min_ess_ = 0.0;
    double total_gpu_twist_ms_ = 0.0;

    // GPU runtime-loaded pipelines & tiny scratch buffers
    bool gpu_ready_ = false;
    uint32_t max_particles_ = 0u;
    id pso_pass1_     = nil;
    id pso_pass2_     = nil;
    id pso_shortlist_ = nil;
    id buf_parts_     = nil; // private SmcPass1Out[max_particles * 128]
    id buf_out_       = nil; // shared  SmcTwistOut[max_particles]
    id buf_dummy_u32_ = nil; // shared  uint32[16] placeholder when cand_ids_buf == nil
};

} // namespace mi
