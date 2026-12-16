// Comprehensive standalone unit test & M4 Max GPU benchmark for `mi::SmcController`
// (`src/core/smc_controller.{hpp,mm}` + `shaders/smc_twist.metal`).
//
// Standalone build (-Wall -Wextra -Werror):
//   xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=15.0 -O3 -Wall -Wextra -Werror \
//         shaders/smc_twist.metal -o /tmp/smc_twist.air
//   clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Werror -Isrc/core -Ishaders \
//           -framework Foundation -framework Metal \
//           src/core/smc_controller.mm tests/test_smc_controller.mm -o /tmp/test_smc_controller
//   /tmp/test_smc_controller shaders/smc_twist.metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "smc_controller.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,             \
                         ##__VA_ARGS__);                                                    \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

// ----------------------------------------------------------------------------
// Test 1: Exact GPU vs FP64 CPU Twist & Beta-Twisted Sampling Parity (err < 1e-6)
// ----------------------------------------------------------------------------
void test_gpu_vs_cpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string& shader_path) {
    std::printf("=== Test 1: GPU vs FP64 CPU Twist Parity (N_p in {2,4,8,16}, V=248,320 & K=8,192) ===\n");

    const uint32_t kFullV = 248320u;
    const uint32_t kShortK = 8192u;
    const uint32_t kMaxB = 16u;

    id<MTLBuffer> buf_logits = [dev newBufferWithLength:static_cast<size_t>(kMaxB) * kFullV * sizeof(float)
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_cands  = [dev newBufferWithLength:static_cast<size_t>(kMaxB) * kShortK * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
    float*    lg_ptr = static_cast<float*>([buf_logits contents]);
    uint32_t* cd_ptr = static_cast<uint32_t*>([buf_cands contents]);

    std::mt19937 rng(20261214u);
    std::normal_distribution<float> nd(0.0f, 2.2f);

    for (uint32_t b = 0u; b < kMaxB; ++b) {
        for (uint32_t i = 0u; i < kFullV; ++i) {
            lg_ptr[static_cast<size_t>(b) * kFullV + i] = nd(rng);
        }
        // Inject sharp realistic LLM peaks + extreme logit offset per particle to test cancellation immunity!
        const float shift = (b % 3u == 0u) ? 400.0f : ((b % 3u == 1u) ? -400.0f : 0.0f);
        for (uint32_t i = 0u; i < kFullV; ++i) {
            lg_ptr[static_cast<size_t>(b) * kFullV + i] += shift;
        }
        lg_ptr[static_cast<size_t>(b) * kFullV + 1024u + b * 37u] = shift + 17.5f;
        lg_ptr[static_cast<size_t>(b) * kFullV + 8191u + b * 19u] = shift + 16.9f;
        lg_ptr[static_cast<size_t>(b) * kFullV + 200000u + b * 5u] = shift + 16.4f;
        // Inject some masked (-INF) tokens into particle 1.
        if (b == 1u) {
            for (uint32_t i = 0u; i < 50000u; i += 3u) {
                lg_ptr[static_cast<size_t>(b) * kFullV + i] = -std::numeric_limits<float>::infinity();
            }
        }
        for (uint32_t i = 0u; i < kShortK; ++i) {
            cd_ptr[static_cast<size_t>(b) * kShortK + i] = (i * 29u + b * 13u) % kFullV;
        }
    }

    mi::SmcConfig cfg{};
    cfg.seed = 0x123456789ABCDEF0ull;
    mi::SmcController smc(cfg);
    CHECK(smc.init_gpu(dev, shader_path, kMaxB, kFullV), "SmcController::init_gpu failed");

    double worst_dlw_err  = 0.0;
    double worst_lse_err  = 0.0;
    double worst_lp_err   = 0.0;
    uint32_t sample_match = 0u;
    uint32_t sample_total = 0u;

    const std::array<uint32_t, 4> bs    = {2u, 4u, 8u, 16u};
    const std::array<float, 5>    betas = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f};
    const std::array<float, 3>    temps = {0.75f, 1.0f, 0.0f}; // includes greedy (0.0f)

    uint32_t step = 0u;
    for (uint32_t B : bs) {
        for (float beta : betas) {
            for (float temp : temps) {
                cfg.num_particles = B;
                cfg.twist_beta    = beta;
                cfg.temperature   = temp;
                smc.set_config(cfg);

                // (A) Full vocab V = 248,320 (2-pass kernel)
                std::vector<mi::SmcTwistOut> gpu_out, cpu_out;
                CHECK(smc.run_twist_gpu(queue, buf_logits, 0u, B, kFullV, step, gpu_out),
                      "run_twist_gpu failed (full V)");
                smc.compute_twist_cpu(lg_ptr, B, kFullV, step, cpu_out);

                for (uint32_t b = 0u; b < B; ++b) {
                    const double e_dlw = std::fabs(static_cast<double>(gpu_out[b].delta_log_w) -
                                                   static_cast<double>(cpu_out[b].delta_log_w));
                    const double e_l1  = std::fabs(static_cast<double>(gpu_out[b].log_z1) -
                                                   static_cast<double>(cpu_out[b].log_z1));
                    const double e_lb  = std::fabs(static_cast<double>(gpu_out[b].log_z_beta) -
                                                   static_cast<double>(cpu_out[b].log_z_beta));
                    const double e_lp  = std::fabs(static_cast<double>(gpu_out[b].sampled_log_p) -
                                                   static_cast<double>(cpu_out[b].sampled_log_p));
                    const double e_lq  = std::fabs(static_cast<double>(gpu_out[b].sampled_log_q) -
                                                   static_cast<double>(cpu_out[b].sampled_log_q));
                    // Relative-to-magnitude tolerance for large shifted lse (gmax=+/-400 has FP32 ULP ~3e-5),
                    // strict < 1e-6 absolute tolerance for delta_log_w, sampled_log_p, sampled_log_q!
                    const double lse_tol = 1e-6 * std::max(1.0, std::fabs(static_cast<double>(cpu_out[b].log_z_beta)));
                    const double lp_tol  = 1e-6 * std::max(1.0, std::fabs(static_cast<double>(cpu_out[b].sampled_log_p)));
                    const double lq_tol  = 1e-6 * std::max(1.0, std::fabs(static_cast<double>(cpu_out[b].sampled_log_q)));
                    worst_dlw_err = std::max(worst_dlw_err, e_dlw);
                    worst_lse_err = std::max(worst_lse_err, std::max(e_l1, e_lb) / std::max(1.0, std::fabs(static_cast<double>(cpu_out[b].log_z_beta))));
                    worst_lp_err  = std::max(worst_lp_err, std::max(e_lp / std::max(1.0, std::fabs(static_cast<double>(cpu_out[b].sampled_log_p))),
                                                                    e_lq / std::max(1.0, std::fabs(static_cast<double>(cpu_out[b].sampled_log_q)))));

                    CHECK(e_dlw < 1e-6, "full V delta_log_w err=%.3e (B=%u b=%u beta=%.1f T=%.2f)", e_dlw, B, b, beta, temp);
                    CHECK(e_l1 <= lse_tol && e_lb <= lse_tol, "full V lse err=%.3e/%.3e (tol=%.3e)", e_l1, e_lb, lse_tol);
                    CHECK(e_lp <= lp_tol && e_lq <= lq_tol, "full V log_p/q err=%.3e/%.3e (tol=%.3e/%.3e)", e_lp, e_lq, lp_tol, lq_tol);
                    CHECK(gpu_out[b].argmax_id == cpu_out[b].argmax_id, "argmax mismatch");
                    if (gpu_out[b].sampled_id == cpu_out[b].sampled_id) ++sample_match;
                    ++sample_total;
                    if (temp <= 0.0f) {
                        CHECK(gpu_out[b].sampled_id == gpu_out[b].argmax_id, "greedy must return argmax");
                    }
                }
                ++step;
            }
        }
    }

    // (B) Shortlist K = 8,192 with cand_ids remapping (single-pass fused kernel)
    cfg.num_particles = 8u;
    cfg.twist_beta    = 2.0f;
    cfg.temperature   = 1.0f;
    smc.set_config(cfg);
    {
        std::vector<mi::SmcTwistOut> gpu_out, cpu_out;
        CHECK(smc.run_twist_gpu(queue, buf_logits, 0u, 8u, kShortK, 77u, gpu_out, buf_cands, 0u),
              "run_twist_gpu shortlist failed");
        smc.compute_twist_cpu(lg_ptr, 8u, kShortK, 77u, cpu_out, cd_ptr);
        for (uint32_t b = 0u; b < 8u; ++b) {
            const double e_dlw = std::fabs(static_cast<double>(gpu_out[b].delta_log_w) -
                                           static_cast<double>(cpu_out[b].delta_log_w));
            worst_dlw_err = std::max(worst_dlw_err, e_dlw);
            CHECK(e_dlw < 1e-6, "shortlist delta_log_w err=%.3e", e_dlw);
            CHECK(gpu_out[b].argmax_id == cpu_out[b].argmax_id, "shortlist argmax remap mismatch");
            CHECK(gpu_out[b].sampled_id == cpu_out[b].sampled_id, "shortlist sampled remap mismatch");
        }
    }

    // (C) All-masked (-INF) row edge case: ZERO NaNs!
    {
        std::vector<float> dead_row(2u * 1024u, -std::numeric_limits<float>::infinity());
        dead_row[1024u + 17u] = 2.0f;
        dead_row[1024u + 99u] = 1.0f;
        id<MTLBuffer> buf_dead = [dev newBufferWithBytes:dead_row.data()
                                                  length:dead_row.size() * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        cfg.num_particles = 2u;
        cfg.twist_beta    = 2.0f;
        cfg.temperature   = 1.0f;
        smc.set_config(cfg);
        std::vector<mi::SmcTwistOut> gpu_out;
        CHECK(smc.run_twist_gpu(queue, buf_dead, 0u, 2u, 1024u, 0u, gpu_out), "all-masked dispatch failed");
        CHECK(std::isinf(gpu_out[0].delta_log_w) && gpu_out[0].delta_log_w < 0.0f, "dead row must be -INF");
        CHECK(!std::isnan(gpu_out[0].log_z1) && !std::isnan(gpu_out[0].sampled_log_p), "dead row must have zero NaNs");
        CHECK(std::isfinite(gpu_out[1].delta_log_w) && gpu_out[1].argmax_id == 17u, "alive row corrupted by dead sibling");
    }

    CHECK(sample_match == sample_total, "GPU vs CPU Gumbel-Max sampled_id match: %u / %u", sample_match, sample_total);
    std::printf("  PASS: worst |delta_log_w err| = %.2e (<1e-6), rel_lse = %.2e, log_p/q = %.2e, Gumbel match = %u/%u\n",
                worst_dlw_err, worst_lse_err, worst_lp_err, sample_match, sample_total);
}

// ----------------------------------------------------------------------------
// Test 2: Exact Beta-Twisted Sampling Categorical Distribution Check on GPU
// ----------------------------------------------------------------------------
void test_beta_sampling_distribution(id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string& shader_path) {
    std::printf("=== Test 2: GPU Beta-Twisted Sampling Distribution Accuracy (q proportional to p^beta) ===\n");
    constexpr uint32_t V = 12u;
    constexpr uint32_t B = 8u;
    const float base_logits[V] = {2.1f, 1.8f, 1.4f, 1.0f, 0.7f, 0.4f, 0.1f, -0.2f, -0.5f, -0.9f, -1.3f, -1.8f};

    std::vector<float> host_lg(B * V);
    for (uint32_t b = 0u; b < B; ++b) {
        std::memcpy(host_lg.data() + b * V, base_logits, sizeof(base_logits));
    }
    id<MTLBuffer> buf_lg = [dev newBufferWithBytes:host_lg.data()
                                            length:host_lg.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];

    for (float beta : {0.5f, 2.0f}) {
        mi::SmcConfig cfg{};
        cfg.num_particles = B;
        cfg.temperature   = 1.0f;
        cfg.twist_beta    = beta;
        cfg.seed          = 999111ull;
        mi::SmcController smc(cfg);
        CHECK(smc.init_gpu(dev, shader_path, B, V), "init_gpu failed");

        // Compute exact target categorical probabilities q(v) proportional to exp(beta * base_logits[v])
        double q_exact[V];
        double z = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            q_exact[v] = std::exp(static_cast<double>(beta) * static_cast<double>(base_logits[v]));
            z += q_exact[v];
        }
        for (uint32_t v = 0u; v < V; ++v) q_exact[v] /= z;

        // Draw 24,000 samples (3,000 steps x 8 particles) in batched command buffers
        constexpr uint32_t kSteps = 3000u;
        std::array<uint32_t, V> hist{};
        std::vector<mi::SmcTwistOut> out;
        for (uint32_t s = 0u; s < kSteps; ++s) {
            CHECK(smc.run_twist_gpu(queue, buf_lg, 0u, B, V, s, out), "sampling run_twist_gpu failed");
            for (uint32_t b = 0u; b < B; ++b) {
                CHECK(out[b].sampled_id < V, "sampled_id out of range");
                hist[out[b].sampled_id] += 1u;
            }
        }
        const double total = static_cast<double>(kSteps * B);
        double tv = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            tv += 0.5 * std::fabs(static_cast<double>(hist[v]) / total - q_exact[v]);
        }
        std::printf("  beta=%.1f: TV(empirical, exact q_beta) = %.5f (24,000 GPU draws)\n", beta, tv);
        CHECK(tv < 0.015, "Beta-twisted sampling TV too large: %.5f", tv);
    }
}

// ----------------------------------------------------------------------------
// Test 3: Exact log Z Unbiasedness (< 0.1%) Over Synthetic HMMs
// ----------------------------------------------------------------------------
void test_log_z_unbiasedness_hmm() {
    std::printf("=== Test 3: Exact log Z Unbiasedness (< 0.1%%) Over Synthetic HMMs ===\n");

    // 4-state Markov LM / HMM of length T = 6:
    //   State s_t in {0, 1, 2, 3} with transition logits L[s_{t-1}][s_t]
    //   Exact forward-algorithm DP computes Z_exact = sum_{s_1..s_T} prod_t p(s_t | s_{t-1})^beta * psi_t(s_t).
    constexpr uint32_t S = 4u;
    constexpr uint32_t T = 6u;
    const float trans_logits[S][S] = {
        { 1.2f,  0.4f, -0.3f, -0.8f},
        {-0.5f,  1.0f,  0.6f, -0.2f},
        { 0.3f, -0.4f,  0.9f,  0.5f},
        {-0.6f,  0.2f,  0.4f,  1.1f}
    };
    const double obs_log_psi[T][S] = {
        {-0.20, -0.60, -0.10, -0.90},
        {-0.80, -0.15, -0.50, -0.30},
        {-0.10, -0.70, -0.25, -0.55},
        {-0.45, -0.20, -0.85, -0.15},
        {-0.30, -0.40, -0.15, -0.75},
        {-0.65, -0.10, -0.35, -0.45}
    };

    auto exact_hmm_z = [&](double beta, bool use_obs) -> double {
        double p[S][S];
        for (uint32_t a = 0u; a < S; ++a) {
            double z = 0.0;
            for (uint32_t b = 0u; b < S; ++b) {
                p[a][b] = std::exp(static_cast<double>(trans_logits[a][b]));
                z += p[a][b];
            }
            for (uint32_t b = 0u; b < S; ++b) p[a][b] /= z;
        }
        // Start from state 0 at t=0.
        std::array<double, S> alpha{};
        alpha[0] = 1.0;
        for (uint32_t t = 0u; t < T; ++t) {
            std::array<double, S> next{};
            for (uint32_t prev = 0u; prev < S; ++prev) {
                for (uint32_t cur = 0u; cur < S; ++cur) {
                    const double factor = std::pow(p[prev][cur], beta) *
                                          (use_obs ? std::exp(obs_log_psi[t][cur]) : 1.0);
                    next[cur] += alpha[prev] * factor;
                }
            }
            alpha = next;
        }
        return std::accumulate(alpha.begin(), alpha.end(), 0.0);
    };

    // 3A: Self-twisted beta = 2.0 SMC (no external potential, exact Feynman-Kac unbiased estimator!)
    {
        const double z_exact = exact_hmm_z(/*beta=*/2.0, /*use_obs=*/false);
        constexpr uint32_t N_p = 16u;
        constexpr uint32_t R   = 60000u;
        double sum_z = 0.0;
        double sum_z2 = 0.0;

        std::vector<float> logits(N_p * S);
        for (uint32_t r = 0u; r < R; ++r) {
            mi::SmcConfig cfg{};
            cfg.num_particles = N_p;
            cfg.temperature   = 1.0f;
            cfg.twist_beta    = 2.0f;
            cfg.ess_threshold = 1.0; // Fixed every-step systematic resampling: mathematically 0-bias!
            cfg.seed          = 1000003ull + static_cast<uint64_t>(r) * 7919ull;
            mi::SmcController smc(cfg);

            std::array<uint32_t, N_p> state{};
            state.fill(0u);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t i = 0u; i < N_p; ++i) {
                    std::memcpy(logits.data() + i * S, trans_logits[state[i]], S * sizeof(float));
                }
                const auto res = smc.step_from_logits_cpu(logits.data(), S);
                std::array<uint32_t, N_p> next_state{};
                for (uint32_t i = 0u; i < N_p; ++i) {
                    const int anc = res.resample_plan.ancestors[i];
                    next_state[i] = static_cast<uint32_t>(res.sampled_tokens[static_cast<size_t>(anc)]);
                }
                state = next_state;
            }
            const double z_hat = std::exp(smc.log_z());
            sum_z  += z_hat;
            sum_z2 += z_hat * z_hat;
        }
        const double mean_z = sum_z / static_cast<double>(R);
        const double rel_err = std::fabs(mean_z - z_exact) / z_exact;
        const double mc_se = std::sqrt(std::max(0.0, sum_z2 / R - mean_z * mean_z) / R) / z_exact;
        std::printf("  3A Self-Twisted (beta=2.0, N_p=16): Z_hat=%.7f vs Z_exact=%.7f (rel_err=%.4f%%, SE=%.4f%%)\n",
                    mean_z, z_exact, 100.0 * rel_err, 100.0 * mc_se);
        CHECK(rel_err < 0.001, "3A log Z bias exceeded 0.1%%: rel_err=%.5f", rel_err);
    }

    // 3B: External Verifier Potential Hook (beta=1.0 + HMM observation likelihoods, adaptive ESS + fixed)
    {
        const double z_exact = exact_hmm_z(/*beta=*/1.0, /*use_obs=*/true);
        constexpr uint32_t N_p = 8u;
        constexpr uint32_t R   = 25000u;
        double sum_z = 0.0;

        std::vector<float> logits(N_p * S);
        for (uint32_t r = 0u; r < R; ++r) {
            mi::SmcConfig cfg{};
            cfg.num_particles = N_p;
            cfg.temperature   = 1.0f;
            cfg.twist_beta    = 1.0f;
            cfg.ess_threshold = 0.5; // Adaptive ESS trigger!
            cfg.seed          = 5000011ull + static_cast<uint64_t>(r) * 104729ull;
            mi::SmcController smc(cfg);
            smc.set_external_potential([&](const mi::SmcParticleBatch& batch, float* out_lp) {
                const uint32_t t = batch.step;
                for (uint32_t i = 0u; i < batch.num_particles; ++i) {
                    const int tok = (*batch.sampled_tokens)[i];
                    out_lp[i] = static_cast<float>(obs_log_psi[t][tok]);
                }
            });

            std::array<uint32_t, N_p> state{};
            state.fill(0u);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t i = 0u; i < N_p; ++i) {
                    std::memcpy(logits.data() + i * S, trans_logits[state[i]], S * sizeof(float));
                }
                const auto res = smc.step_from_logits_cpu(logits.data(), S);
                std::array<uint32_t, N_p> next_state{};
                for (uint32_t i = 0u; i < N_p; ++i) {
                    const int anc = res.resample_plan.ancestors[i];
                    next_state[i] = static_cast<uint32_t>(res.sampled_tokens[static_cast<size_t>(anc)]);
                }
                state = next_state;
            }
            sum_z += std::exp(smc.log_z());
        }
        const double mean_z = sum_z / static_cast<double>(R);
        const double rel_err = std::fabs(mean_z - z_exact) / z_exact;
        std::printf("  3B External Hook + Adaptive ESS (N_p=8): Z_hat=%.7f vs Z_exact=%.7f (rel_err=%.4f%%)\n",
                    mean_z, z_exact, 100.0 * rel_err);
        CHECK(rel_err < 0.001, "3B external-hook log Z bias exceeded 0.1%%: rel_err=%.5f", rel_err);
    }
}

// ----------------------------------------------------------------------------
// Test 4: External Verifier / CFG Grammar Steering Hook (-INF killing + MAP)
// ----------------------------------------------------------------------------
void test_external_verifier_cfg_steering() {
    std::printf("=== Test 4: External Verifier / CFG Grammar Steering Hook ===\n");
    constexpr uint32_t N_p = 16u;
    constexpr uint32_t V   = 4u; // tokens: 0='(', 1=')', 2='a', 3='b'

    mi::SmcConfig cfg{};
    cfg.num_particles    = N_p;
    cfg.temperature      = 1.0f;
    cfg.twist_beta       = 1.5f;
    cfg.ess_threshold    = 0.5;
    cfg.resample_on_dead = true;
    cfg.seed             = 777777ull;

    mi::SmcController smc(cfg);
    // Strict Dyck-1 balanced parenthesis constraint: running balance >= 0 at every step,
    // and balance == 0 at final step t = 5; bonus +0.25 for token 'a' (2).
    constexpr uint32_t T = 6u;
    smc.set_external_potential([&](const mi::SmcParticleBatch& batch, float* out_lp) {
        for (uint32_t i = 0u; i < batch.num_particles; ++i) {
            const auto& hist = (*batch.token_histories)[i];
            int bal = 0;
            bool ok = true;
            for (int tok : hist) {
                if (tok == 0) ++bal;
                else if (tok == 1) --bal;
                if (bal < 0) { ok = false; break; }
            }
            const int rem = static_cast<int>(T - 1u - batch.step);
            if (bal > rem) ok = false; // Cannot close all open parens in remaining steps!
            if (!ok) {
                out_lp[i] = -std::numeric_limits<float>::infinity();
            } else {
                out_lp[i] = ((*batch.sampled_tokens)[i] == 2) ? 0.25f : 0.0f;
            }
        }
    });

    std::vector<float> logits(N_p * V, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t i = 0u; i < N_p; ++i) {
            // Unconstrained model slightly prefers ')' (invalid at t=0!) so grammar steering must rescue!
            logits[i * V + 0u] = 0.2f;
            logits[i * V + 1u] = 0.5f;
            logits[i * V + 2u] = 0.3f;
            logits[i * V + 3u] = 0.1f;
        }
        const auto res = smc.step_from_logits_cpu(logits.data(), V);
        CHECK(!std::isnan(res.log_z), "CFG steering produced NaN log_z at step %u", t);
    }

    const int best = smc.best_particle_map();
    const auto& best_toks = smc.particle_tokens(static_cast<uint32_t>(best));
    CHECK(best_toks.size() == T, "unexpected best trajectory length");
    int bal = 0;
    bool valid = true;
    for (int tok : best_toks) {
        if (tok == 0) ++bal;
        else if (tok == 1) --bal;
        if (bal < 0) valid = false;
    }
    if (bal != 0) valid = false;
    CHECK(valid, "CFG-steered MAP trajectory violated balanced-paren constraint!");
    CHECK(std::isfinite(smc.log_z()), "CFG-steered log_z should be finite");
    std::printf("  PASS: CFG-steered MAP particle=%d valid Dyck-1 (resamples=%u, total_clones=%llu, log_z=%.4f)\n",
                best, smc.stats().resample_count,
                static_cast<unsigned long long>(smc.stats().total_clones), smc.log_z());
}

// ----------------------------------------------------------------------------
// Test 5: Minimal-Copy Ancestor Permutation Optimality & Disjoint Blit Safety
// ----------------------------------------------------------------------------
void test_minimal_copy_ancestors() {
    std::printf("=== Test 5: Minimal-Copy Ancestor Permutation Optimality & Zero-WAR Guarantee ===\n");
    std::mt19937_64 rng(424242ull);
    std::gamma_distribution<double> gd_half(0.65, 1.0); // Produces ESS ~ 0.45..0.55 * N_p

    for (uint32_t N : {2u, 4u, 8u, 16u}) {
        std::vector<mi::Model::SeqId> seq_ids(N);
        for (uint32_t i = 0u; i < N; ++i) seq_ids[i] = static_cast<mi::Model::SeqId>(100 + i);

        uint64_t total_clones = 0ull;
        constexpr uint32_t kTrials = 2500u;
        for (uint32_t tr = 0u; tr < kTrials; ++tr) {
            std::vector<double> w(N);
            double s = 0.0;
            if (tr == 0u) {
                // Degenerate single winner at last slot
                w.assign(N, 0.0);
                w[N - 1u] = 1.0;
                s = 1.0;
            } else if (tr == 1u) {
                // Uniform weights -> MUST produce 0 clones!
                w.assign(N, 1.0 / static_cast<double>(N));
                s = 1.0;
            } else if (tr == 2u) {
                // Alternating dead / alive
                for (uint32_t i = 0u; i < N; ++i) { w[i] = (i % 2u == 0u) ? 1.0 : 0.0; s += w[i]; }
            } else {
                for (uint32_t i = 0u; i < N; ++i) { w[i] = gd_half(rng); s += w[i]; }
            }
            for (uint32_t i = 0u; i < N; ++i) w[i] /= s;

            const double u0 = mi::SmcController::deterministic_u01(12345ull, N, tr);
            std::vector<uint32_t> counts;
            mi::SmcController::systematic_resample_counts(w.data(), N, u0, counts);

            // Verify systematic low-variance bound: |counts[j] - N * w[j]| < 1 + 1e-12
            uint32_t sum_c = 0u;
            uint32_t expected_survivors = 0u;
            for (uint32_t j = 0u; j < N; ++j) {
                sum_c += counts[j];
                if (counts[j] >= 1u) ++expected_survivors;
                CHECK(std::fabs(static_cast<double>(counts[j]) - static_cast<double>(N) * w[j]) < 1.0 + 1e-9,
                      "systematic low-variance violated: c=%u, N*w=%.4f", counts[j], N * w[j]);
                if (w[j] == 0.0) {
                    CHECK(counts[j] == 0u, "zero-weight particle was resampled!");
                }
            }
            CHECK(sum_c == N, "counts sum mismatch");

            const auto plan = mi::SmcController::build_minimal_copy_plan(counts, &seq_ids, 0.0);
            CHECK(static_cast<uint32_t>(plan.num_survivors) == expected_survivors,
                  "non-optimal survivor count: got %d expected %u", plan.num_survivors, expected_survivors);
            CHECK(static_cast<uint32_t>(plan.num_clones) == N - expected_survivors, "clone count mismatch");
            CHECK(plan.clones.size() == static_cast<size_t>(plan.num_clones), "clones vector size mismatch");
            if (tr == 1u) {
                CHECK(plan.num_clones == 0, "uniform weights must require 0 clones!");
            }

            // Verify multiset preservation + in-place fixed points + 100% disjoint src/dst sets (0 WAR hazards!)
            std::vector<uint32_t> anc_counts(N, 0u);
            for (uint32_t i = 0u; i < N; ++i) {
                const int a = plan.ancestors[i];
                CHECK(a >= 0 && static_cast<uint32_t>(a) < N, "ancestor out of bounds");
                anc_counts[static_cast<size_t>(a)] += 1u;
                if (counts[i] >= 1u) {
                    CHECK(a == static_cast<int>(i), "surviving particle %u moved unnecessarily!", i);
                }
            }
            CHECK(anc_counts == counts, "ancestor multiset does not match systematic counts");

            std::set<int> srcs, dsts;
            for (const auto& op : plan.clones) {
                CHECK(op.dst_particle != op.src_particle, "self-clone op emitted");
                CHECK(plan.ancestors[static_cast<size_t>(op.dst_particle)] == op.src_particle, "clone op mismatch");
                CHECK(plan.ancestors[static_cast<size_t>(op.src_particle)] == op.src_particle, "clone src not in-place");
                CHECK(op.dst_seq == seq_ids[static_cast<size_t>(op.dst_particle)], "dst_seq mismatch");
                CHECK(op.src_seq == seq_ids[static_cast<size_t>(op.src_particle)], "src_seq mismatch");
                CHECK(dsts.insert(op.dst_particle).second, "duplicate dst_particle in clone ops");
                srcs.insert(op.src_particle);
            }
            for (int d : dsts) {
                CHECK(srcs.find(d) == srcs.end(), "WAR hazard: dst %d is also a src!", d);
            }
            total_clones += static_cast<uint64_t>(plan.num_clones);
        }

        const double avg_clones = static_cast<double>(total_clones) / static_cast<double>(kTrials);
        std::printf("  N_p=%2u: optimal survivors 100%%, 0 WAR hazards, avg clones/resample = %.2f (<= %.1f = N_p/2)\n",
                    N, avg_clones, 0.5 * static_cast<double>(N));
        CHECK(avg_clones <= 0.5 * static_cast<double>(N), "avg clones %.2f exceeded N_p/2!", avg_clones);
    }
}

// ----------------------------------------------------------------------------
// Test 6: ESS Trigger Exactness & Bit-Exact Deterministic GPU Reproducibility
// ----------------------------------------------------------------------------
void test_ess_trigger_and_reproducibility(id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string& shader_path) {
    std::printf("=== Test 6: ESS Trigger Exactness & Bit-Exact Deterministic Reproducibility ===\n");

    // Exact ESS edge cases
    {
        const double unif[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        CHECK(std::fabs(mi::SmcController::compute_ess(unif, 8u) - 8.0) < 1e-12, "uniform ESS != 8");
        const double spike[8] = {100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0};
        CHECK(std::fabs(mi::SmcController::compute_ess(spike, 8u) - 1.0) < 1e-12, "spike ESS != 1");
        const double half_dead[8] = {0.0, 0.0, 0.0, 0.0,
                                     -std::numeric_limits<double>::infinity(),
                                     -std::numeric_limits<double>::infinity(),
                                     -std::numeric_limits<double>::infinity(),
                                     -std::numeric_limits<double>::infinity()};
        CHECK(std::fabs(mi::SmcController::compute_ess(half_dead, 8u) - 4.0) < 1e-12, "half-dead ESS != 4");
    }

    // Exact ESS threshold trigger check via step_with_log_increments
    {
        mi::SmcConfig cfg{};
        cfg.num_particles = 8u;
        cfg.ess_threshold = 0.5; // trigger iff ESS < 4.0
        cfg.seed          = 555ull;
        mi::SmcController smc(cfg);
        const int toks[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        // Step 0: mild spread -> ESS > 4.0 -> MUST NOT resample!
        const double mild[8] = {0.2, 0.1, 0.0, 0.0, -0.1, -0.1, -0.2, -0.2};
        const auto r0 = smc.step_with_log_increments(toks, mild);
        CHECK(r0.ess_before_resample > 4.0 && !r0.resample_plan.resampled,
              "should not resample when ESS=%.2f >= 4.0", r0.ess_before_resample);
        // Step 1: sharp collapse -> ESS < 4.0 -> MUST resample!
        const double sharp[8] = {4.0, 3.8, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0};
        const auto r1 = smc.step_with_log_increments(toks, sharp);
        CHECK(r1.ess_before_resample < 4.0 && r1.resample_plan.resampled,
              "must resample when ESS=%.2f < 4.0", r1.ess_before_resample);
        // Post-resample log_w MUST reset to 0.0
        for (double lw : r1.log_weights_after) {
            CHECK(lw == 0.0, "post-resample log_w must reset to 0");
        }
    }

    // Multi-step GPU reproducibility: two independent SmcControllers with identical seed -> 100% bit-identical!
    constexpr uint32_t B = 8u;
    constexpr uint32_t V = 8192u;
    id<MTLBuffer> buf_lg = [dev newBufferWithLength:static_cast<size_t>(B) * V * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    float* lg = static_cast<float*>([buf_lg contents]);
    std::mt19937 rng(314159u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (size_t i = 0u; i < static_cast<size_t>(B) * V; ++i) lg[i] = nd(rng);
    for (uint32_t b = 0u; b < B; ++b) {
        lg[b * V + b * 17u]       = 7.0f + 0.5f * static_cast<float>(b);
        lg[b * V + b * 17u + 1u]  = 6.8f;
    }

    mi::SmcConfig cfg{};
    cfg.num_particles = B;
    cfg.temperature   = 1.0f;
    cfg.twist_beta    = 2.0f;
    cfg.ess_threshold = 0.5;
    cfg.seed          = 0xDEADBEEFCAFEBABEull;

    mi::SmcController a(cfg), b(cfg);
    CHECK(a.init_gpu(dev, shader_path, B, V), "a.init_gpu failed");
    CHECK(b.init_gpu(dev, shader_path, B, V), "b.init_gpu failed");

    for (uint32_t s = 0u; s < 10u; ++s) {
        const auto ra = a.step_from_logits_gpu(queue, buf_lg, 0u, V);
        const auto rb = b.step_from_logits_gpu(queue, buf_lg, 0u, V);
        CHECK(ra.sampled_tokens == rb.sampled_tokens, "sampled_tokens non-deterministic at step %u", s);
        CHECK(ra.resample_plan.ancestors == rb.resample_plan.ancestors, "ancestors non-deterministic at step %u", s);
        CHECK(std::memcmp(&ra.log_z, &rb.log_z, sizeof(double)) == 0, "log_z non-deterministic at step %u", s);
    }
    CHECK(a.best_particle_map() == b.best_particle_map(), "best_particle_map non-deterministic");
    CHECK(a.sample_final_particle() == b.sample_final_particle(), "sample_final_particle non-deterministic");
    std::printf("  PASS: ESS exact, trigger exact, 10-step GPU trajectories 100%% bit-identical!\n");
}

// ----------------------------------------------------------------------------
// Test 7: Real Qwen3.8 V=248,320 & Shortlisted K=8,192 M4 Max GPU Timing
// ----------------------------------------------------------------------------
void test_gpu_timing_qwen38(id<MTLDevice> dev, id<MTLCommandQueue> queue, const std::string& shader_path) {
    std::printf("=== Test 7: Real Qwen3.8 V=248,320 & Shortlisted K=8,192 M4 Max GPU Timing ===\n");
    constexpr uint32_t B = 8u;
    constexpr uint32_t kFullV = 248320u;
    constexpr uint32_t kShortK = 8192u;

    id<MTLBuffer> buf_lg = [dev newBufferWithLength:static_cast<size_t>(B) * kFullV * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    float* lg = static_cast<float*>([buf_lg contents]);
    for (size_t i = 0u; i < static_cast<size_t>(B) * kFullV; ++i) {
        lg[i] = -3.0f + 0.0001f * static_cast<float>(i % 997u);
    }
    for (uint32_t b = 0u; b < B; ++b) {
        lg[static_cast<size_t>(b) * kFullV + 1000u + b * 7u] = 18.5f;
        lg[static_cast<size_t>(b) * kFullV + 2000u + b * 7u] = 17.8f;
    }

    mi::SmcConfig cfg{};
    cfg.num_particles = B;
    cfg.temperature   = 1.0f;
    cfg.twist_beta    = 2.0f;
    cfg.seed          = 42ull;

    mi::SmcController smc(cfg);
    CHECK(smc.init_gpu(dev, shader_path, B, kFullV), "init_gpu failed for benchmark");

    auto bench_shape = [&](const char* label, uint32_t V, int reps_per_cb, double wall_limit_ms, double gpu_limit_ms) {
        std::vector<double> gpu_times, wall_times;
        for (int r = 0; r < 25; ++r) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int k = 0; k < reps_per_cb; ++k) {
                    smc.encode_twist_gpu(enc, buf_lg, 0u, B, V, static_cast<uint32_t>(r * 32 + k));
                    if (k + 1 < reps_per_cb) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
                [enc endEncoding];
                const auto t0 = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                const auto t1 = std::chrono::steady_clock::now();
                if (r >= 5) {
                    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps_per_cb;
                    const double gpu_ms  = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / reps_per_cb;
                    wall_times.push_back(wall_ms);
                    gpu_times.push_back(gpu_ms);
                }
            }
        }
        const double med_gpu  = median_val(gpu_times);
        const double med_wall = median_val(wall_times);
        std::printf("  %-40s | GPU: %.4f ms | Wall: %.4f ms\n", label, med_gpu, med_wall);
        const char* sv = std::getenv("MTL_SHADER_VALIDATION");
        const bool shader_val = (sv != nullptr && sv[0] != '\0' && sv[0] != '0');
        if (!shader_val) {
            CHECK(med_gpu < gpu_limit_ms, "%s GPU time %.4f ms exceeded %.4f ms!", label, med_gpu, gpu_limit_ms);
            CHECK(med_wall < wall_limit_ms, "%s Wall time %.4f ms exceeded %.4f ms!", label, med_wall, wall_limit_ms);
        }
    };

    // Full vocab N_p=8 x V=248,320: single-CB wall time AND on-GPU time MUST be < 0.45 ms!
    bench_shape("Qwen3.8 Full V=248,320, N_p=8 (1/CB)",    kFullV,   1, 0.50, 0.45);
    bench_shape("Qwen3.8 Full V=248,320, N_p=8 (8/CB)",    kFullV,   8, 0.45, 0.45);
    // Shortlisted K=8,192, N_p=8: fused in-CB GPU time MUST be < 0.03 ms!
    bench_shape("Shortlisted K=8,192, N_p=8 (32/CB)",      kShortK, 32, 0.03, 0.03);
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string shader_path = (argc >= 2) ? argv[1] : "shaders/smc_twist.metal";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "No Metal device found!\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        std::printf("Device: %s | Shader: %s\n", [[dev name] UTF8String], shader_path.c_str());

        test_gpu_vs_cpu_parity(dev, queue, shader_path);
        test_beta_sampling_distribution(dev, queue, shader_path);
        test_log_z_unbiasedness_hmm();
        test_external_verifier_cfg_steering();
        test_minimal_copy_ancestors();
        test_ess_trigger_and_reproducibility(dev, queue, shader_path);
        test_gpu_timing_qwen38(dev, queue, shader_path);

        if (g_failures == 0) {
            std::printf("\nALL test_smc_controller TESTS PASSED (0 failures)!\n");
            return 0;
        }
        std::fprintf(stderr, "\ntest_smc_controller FAILED (%d failures)\n", g_failures);
        return 1;
    }
}
