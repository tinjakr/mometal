#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "runtime.hpp"
#include "ane_builder.hpp"
#include "cohere_asr.hpp"
#include "metal_ctx.hpp"
#include "model_registry.hpp"
#include "options.hpp"
#include "qwen4.hpp"
#include "safetensors.hpp"
#include "smc_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
void* objc_autoreleasePoolPush(void);
void  objc_autoreleasePoolPop(void* pool);
}

namespace mi {

namespace {

bool is_eos_id(int tok, const std::vector<int>& eos_ids) noexcept {
    for (int e : eos_ids) {
        if (tok == e) return true;
    }
    return false;
}

} // namespace

ScopedAutoreleasePool::ScopedAutoreleasePool() noexcept
    : pool_(objc_autoreleasePoolPush()) {}

ScopedAutoreleasePool::~ScopedAutoreleasePool() noexcept {
    if (pool_) {
        objc_autoreleasePoolPop(pool_);
        pool_ = nullptr;
    }
}

struct RuntimeContext::Impl {
    MetalContext ctx;
    std::unique_ptr<SmcController> smc;
    bool smc_gpu_attempted = false;
    id<MTLBuffer> smc_logits_buf = nil;
    size_t smc_logits_bytes = 0u;

    SmcController& ensure_smc_controller(uint32_t vocab_size) {
        if (!smc) {
            smc = std::make_unique<SmcController>();
        }
        if (!smc->gpu_ready() && !smc_gpu_attempted) {
            smc_gpu_attempted = true;
            id smc_lib = MetalContext::load_embedded_library(ctx.device(), "smc_twist_m30.metallib");
            if (smc_lib) {
                const uint32_t cap_v = std::max<uint32_t>(248320u, vocab_size);
                if (!smc->init_gpu_with_library(ctx.device(), smc_lib, SmcController::kMaxParticles, cap_v)) {
                    std::fprintf(stderr,
                                 "[smc] Warning: failed to initialize GPU twist kernel; falling back to exact CPU twist.\n");
                }
            } else {
                std::fprintf(stderr,
                             "[smc] Warning: smc_twist_m30.metallib / shaders/smc_twist.metal not found; falling back to exact CPU twist.\n");
            }
        }
        return *smc;
    }

    id<MTLBuffer> ensure_smc_logits_buffer(size_t needed_bytes) {
        if (smc_logits_buf == nil || smc_logits_bytes < needed_bytes) {
            smc_logits_buf = (id<MTLBuffer>)ctx.alloc_shared_uninit(needed_bytes);
            smc_logits_bytes = needed_bytes;
        }
        return smc_logits_buf;
    }
};

RuntimeContext::RuntimeContext() : impl_(std::make_unique<Impl>()) {}
RuntimeContext::~RuntimeContext() = default;

GpuDeviceSummary RuntimeContext::gpu_summary() const {
    GpuDeviceSummary s;
    s.device_name = impl_->ctx.device_name();
    s.gpu_tier = static_cast<int>(impl_->ctx.gpu_tier());
    s.estimated_gpu_cores = impl_->ctx.estimated_gpu_cores();
    s.estimated_bandwidth_gbs = impl_->ctx.estimated_bandwidth_gbs();
    s.recommended_max_working_set_size = impl_->ctx.recommended_max_working_set_size();
    return s;
}

std::unique_ptr<Model> RuntimeContext::load_model(const ModelLoadConfig& cfg) {
    return ModelRegistry::load(impl_->ctx, cfg);
}

std::unique_ptr<SttEngine> RuntimeContext::load_stt(const std::string& model_dir) {
    return load_cohere_asr_v2(impl_->ctx, model_dir);
}

SmcRunResult run_feynman_kac_smc(RuntimeContext& rt, Model& model, int first_token, const SmcRunConfig& cfg) {
    SmcRunResult out{};
    if (cfg.max_tokens <= 0) {
        return out;
    }

    const ModelInfo& info = model.info();
    if (!model.supports_batched_decode()) {
        throw std::runtime_error(
            "run_feynman_kac_smc: model does not support batched decode (arch=" + info.arch + ")");
    }
    const int model_max_b = std::min(model.max_batch_seqs(), static_cast<int>(SmcController::kMaxParticles));
    if (model_max_b < 2) {
        throw std::runtime_error(
            "run_feynman_kac_smc: model max_batch_seqs (" + std::to_string(model.max_batch_seqs()) +
            ") is < 2 (arch=" + info.arch + ")");
    }
    if (cfg.num_particles < 2) {
        throw std::invalid_argument(
            "run_feynman_kac_smc: num_particles must be >= 2 (got " + std::to_string(cfg.num_particles) + ")");
    }
    int N_p = cfg.num_particles;
    if (N_p > model_max_b) {
        std::fprintf(stderr, "[smc] Clamping num_particles from %d to model max_batch_seqs=%d\n", N_p, model_max_b);
        N_p = model_max_b;
    }

    const int V = info.vocab_size;
    if (V <= 0) {
        throw std::runtime_error("run_feynman_kac_smc: invalid model vocab_size " + std::to_string(V));
    }
    if (first_token < 0 || first_token >= V) {
        throw std::invalid_argument(
            "run_feynman_kac_smc: first_token " + std::to_string(first_token) +
            " out of range [0, " + std::to_string(V) + ")");
    }
    if (info.max_seq_len > 0 && model.seq_position(Model::kDefaultSeq) >= info.max_seq_len) {
        return out;
    }

    @autoreleasepool {
        // Initialize GPU twist kernel & reusable shared logits buffer BEFORE timing the decode steps.
        SmcController& smc = rt.impl_->ensure_smc_controller(static_cast<uint32_t>(V));
        const size_t logits_bytes = static_cast<size_t>(N_p) * static_cast<size_t>(V) * sizeof(float);
        id<MTLBuffer> logits_buf = smc.gpu_ready() ? rt.impl_->ensure_smc_logits_buffer(logits_bytes) : nil;

        SmcConfig smc_cfg{};
        smc_cfg.num_particles    = static_cast<uint32_t>(N_p);
        smc_cfg.temperature      = cfg.temperature;
        smc_cfg.twist_beta       = cfg.twist_beta;
        smc_cfg.ess_threshold    = cfg.ess_threshold;
        smc_cfg.resample_on_dead = false;
        smc_cfg.seed             = cfg.seed;
        smc.set_config(smc_cfg);

        // Fork N_p - 1 parallel worlds from Model::kDefaultSeq (all sharing prefill KV via COW).
        // Slot 0 starts on kDefaultSeq; slots 1..N_p-1 hold dynamically forked sequence IDs.
        // RAII cleanup guarantees every non-default sequence ID is freed on normal exit or throw.
        std::vector<Model::SeqId> seq_ids(static_cast<size_t>(N_p), Model::kInvalidSeq);
        seq_ids[0] = Model::kDefaultSeq;
        struct SeqCleanup {
            Model& m;
            std::vector<Model::SeqId>& ids;
            ~SeqCleanup() {
                bool default_in_use = false;
                for (Model::SeqId sid : ids) {
                    if (sid == Model::kDefaultSeq) {
                        default_in_use = true;
                    } else if (sid != Model::kInvalidSeq) {
                        m.free_seq(sid);
                    }
                }
                if (!default_in_use) {
                    m.reset_seq(Model::kDefaultSeq);
                }
            }
        } cleanup{model, seq_ids};

        for (int i = 1; i < N_p; ++i) {
            const Model::SeqId forked = model.fork_seq(Model::kDefaultSeq);
            if (forked == Model::kInvalidSeq) {
                throw std::runtime_error(
                    "run_feynman_kac_smc: model.fork_seq failed while initializing particle " + std::to_string(i));
            }
            seq_ids[static_cast<size_t>(i)] = forked;
        }
        smc.reset(seq_ids);

        std::vector<int> cur_tokens(static_cast<size_t>(N_p), first_token);
        std::vector<uint8_t> finished(static_cast<size_t>(N_p), 0u);
        std::vector<int> gen_len(static_cast<size_t>(N_p), 0);
        std::vector<SmcTwistOut> twist_out(static_cast<size_t>(N_p));

        const auto t0 = std::chrono::steady_clock::now();
        int steps_done = 0;

        for (int t = 0; t < cfg.max_tokens; ++t) {
            if (info.max_seq_len > 0 && model.seq_position(seq_ids[0]) >= info.max_seq_len) {
                break;
            }

            // 1. Lockstep batched decode across all N_p parallel worlds in ONE single weight pass.
            const float* batch_logits = model.forward_batch_decode(
                seq_ids.data(), cur_tokens.data(), N_p, /*want_logits=*/true, nullptr, nullptr);
            if (!batch_logits) {
                throw std::runtime_error("run_feynman_kac_smc: forward_batch_decode returned null logits");
            }

            // 2. GPU Feynman-Kac twist + exact deterministic Philox Gumbel-Max sampling (~0.065 ms).
            double twist_ms = 0.0;
            bool gpu_ok = false;
            if (smc.gpu_ready() && logits_buf != nil) {
                std::memcpy([logits_buf contents], batch_logits, logits_bytes);
                gpu_ok = smc.run_twist_gpu(
                    rt.impl_->ctx.queue(), logits_buf, 0u,
                    static_cast<uint32_t>(N_p), static_cast<uint32_t>(V),
                    smc.current_step(), twist_out, nil, 0u, &twist_ms);
            }
            if (!gpu_ok) {
                smc.compute_twist_cpu(
                    batch_logits, static_cast<uint32_t>(N_p), static_cast<uint32_t>(V),
                    smc.current_step(), twist_out, nullptr);
            }

            // Absorbing EOS state: particles that already emitted EOS on an earlier step stay frozen
            // with P(EOS | EOS) = 1 -> log_p = 0, delta_log_w = 0 (unbiased variable-length SMC).
            for (int i = 0; i < N_p; ++i) {
                if (finished[static_cast<size_t>(i)]) {
                    SmcTwistOut& tw = twist_out[static_cast<size_t>(i)];
                    tw.sampled_id    = static_cast<uint32_t>(cur_tokens[static_cast<size_t>(i)]);
                    tw.argmax_id     = tw.sampled_id;
                    tw.sampled_log_p = 0.0f;
                    tw.sampled_log_q = 0.0f;
                    tw.delta_log_w   = 0.0f;
                }
            }

            // 3. Advance SmcController weights, trajectories, cum_log_p, ESS & minimal-copy resample plan.
            const SmcStepResult step_res = smc.step_from_twist_out(
                twist_out.data(), batch_logits, static_cast<uint32_t>(V), twist_ms);
            ++steps_done;

            for (int i = 0; i < N_p; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (!finished[idx]) {
                    const int tok = step_res.sampled_tokens[idx];
                    cur_tokens[idx] = tok;
                    gen_len[idx] += 1;
                    if (is_eos_id(tok, info.eos_token_ids)) {
                        finished[idx] = 1u;
                    }
                }
            }

            // 4. Apply resampling to driver-side particle state (dst and src sets are strictly disjoint).
            if (step_res.resample_plan.resampled && !step_res.resample_plan.clones.empty()) {
                for (const SmcCloneOp& op : step_res.resample_plan.clones) {
                    const size_t dst = static_cast<size_t>(op.dst_particle);
                    const size_t src = static_cast<size_t>(op.src_particle);
                    cur_tokens[dst] = cur_tokens[src];
                    finished[dst]   = finished[src];
                    gen_len[dst]    = gen_len[src];
                }
            }

            // 5. Stop early when all particles have hit EOS or no further step will run.
            bool all_finished = true;
            for (int i = 0; i < N_p; ++i) {
                if (!finished[static_cast<size_t>(i)]) {
                    all_finished = false;
                    break;
                }
            }
            const bool has_next_step =
                !all_finished &&
                (t + 1 < cfg.max_tokens) &&
                (info.max_seq_len <= 0 || model.seq_position(seq_ids[0]) < info.max_seq_len);

            if (!has_next_step) {
                break;
            }

            // Execute minimal-copy GPU KV/GDN sequence clones ONLY for dead slots when continuing.
            // Pass 1 frees all dead non-default slots BEFORE Pass 2 forks from surviving sources,
            // guaranteeing zero slot exhaustion even when N_p == max_batch_seqs() and zero WAR hazards.
            if (step_res.resample_plan.resampled && !step_res.resample_plan.clones.empty()) {
                for (const SmcCloneOp& op : step_res.resample_plan.clones) {
                    const size_t dst = static_cast<size_t>(op.dst_particle);
                    const Model::SeqId old_sid = seq_ids[dst];
                    if (old_sid == Model::kDefaultSeq) {
                        model.reset_seq(Model::kDefaultSeq);
                    } else if (old_sid != Model::kInvalidSeq) {
                        model.free_seq(old_sid);
                    }
                    seq_ids[dst] = Model::kInvalidSeq;
                }
                for (const SmcCloneOp& op : step_res.resample_plan.clones) {
                    const size_t dst = static_cast<size_t>(op.dst_particle);
                    const size_t src = static_cast<size_t>(op.src_particle);
                    const Model::SeqId new_sid = model.fork_seq(seq_ids[src]);
                    if (new_sid == Model::kInvalidSeq) {
                        throw std::runtime_error(
                            "run_feynman_kac_smc: model.fork_seq failed during resampling at step " +
                            std::to_string(t));
                    }
                    seq_ids[dst] = new_sid;
                }
                smc.set_seq_ids(seq_ids);
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Select winning trajectory: MAP (highest cumulative log-prob) or weighted categorical SMC sample.
        int win = 0;
        const std::vector<double>& clp = smc.cum_log_p();
        if (cfg.select_map) {
            double best_lp = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < N_p; ++i) {
                const double lp = clp[static_cast<size_t>(i)];
                if (std::isfinite(lp) && lp > best_lp) {
                    best_lp = lp;
                    win = i;
                }
            }
        } else {
            win = smc.sample_final_particle();
        }

        const std::vector<int>& win_hist = smc.particle_tokens(static_cast<uint32_t>(win));
        const int scored_len = std::min(gen_len[static_cast<size_t>(win)], static_cast<int>(win_hist.size()));
        out.best_tokens.reserve(static_cast<size_t>(scored_len));
        for (int k = 0; k < scored_len; ++k) {
            const int tok = win_hist[static_cast<size_t>(k)];
            if (is_eos_id(tok, info.eos_token_ids)) break;
            out.best_tokens.push_back(tok);
        }

        const SmcStats st = smc.stats();
        const double win_lp = (win >= 0 && win < N_p) ? clp[static_cast<size_t>(win)] : 0.0;
        const double mean_nll = (scored_len > 0 && std::isfinite(win_lp))
            ? (-win_lp / static_cast<double>(scored_len))
            : 0.0;

        out.elapsed_ms    = elapsed_ms;
        out.ms_per_step   = (steps_done > 0) ? (elapsed_ms / static_cast<double>(steps_done)) : 0.0;
        out.log_z         = st.log_z;
        out.best_mean_nll = mean_nll;
        out.best_ppl      = (scored_len > 0 && std::isfinite(mean_nll)) ? std::exp(mean_nll) : 1.0;
        out.mean_ess      = st.mean_ess;
        out.resamples     = static_cast<int>(st.resample_count);
        out.total_clones  = static_cast<int>(st.total_clones);
        out.steps         = steps_done;
        return out;
    }
}

std::vector<AneLinearPack> discover_qwen4_ane_linear_packs(const std::string& model_dir) {
    return qwen4_ane_linear_packs(model_dir);
}

} // namespace mi
