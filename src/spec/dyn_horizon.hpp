#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace mi::spec {

// Bayes-optimal dimensionless dynamic verify horizon planner (100% lossless & deterministic).
// By dimensional analysis, argmax_k (1 + sum S_j) / (T_draft + T_verify(k+1)) depends only on the
// dimensionless architecture ratios rho_draft = T_draft / T_verify(8) and scale(M) = T_verify(M) / T_verify(8),
// making it hardware-invariant (M1-M5) and free of wall-clock jitter across seeded runs.
struct DynHorizon {
    static constexpr int kBins = 16;

    bool  enabled = true;
    float cal_acc[kBins] = {};
    float cal_tot[kBins] = {};
    float rho_draft = 0.095f;  // dimensionless T_draft / T_verify(8)
    float scale_lut[9] = {0.0f, 0.420f, 0.517f, 0.602f, 0.681f, 0.757f, 0.830f, 0.901f, 1.000f};

    float scale_m(int m) const noexcept {
        return scale_lut[std::clamp(m, 1, 8)];
    }

    void init_priors(int n_visits, int n_layers, bool enable_dyn = true) noexcept {
        enabled = enable_dyn;
        const float visit_ratio = float(std::max(n_visits, n_layers)) / float(std::max(n_layers, 1));
        rho_draft = 0.095f / visit_ratio;
        reset_cal();
    }

    void set_dense_profile() noexcept {
        // Dense models (e.g. Qwen3.8-27B) have flatter M=1..8 verify cost scaling than MoE.
        static constexpr float kDense[9] = {0.0f, 0.76f, 0.80f, 0.84f, 0.88f, 0.91f, 0.94f, 0.97f, 1.00f};
        for (int i = 0; i <= 8; ++i) scale_lut[i] = kDense[i];
    }

    void reset_cal() noexcept {
        for (int b = 0; b < kBins; ++b) {
            const float p0 = 0.18f + 0.74f * ((b + 0.5f) / float(kBins));
            cal_acc[b] = 4.0f * p0;
            cal_tot[b] = 4.0f;
        }
    }

    static int bin_of(float conf) noexcept {
        if (!std::isfinite(conf)) return 0;
        const int b = static_cast<int>(std::clamp(conf, 0.0f, 0.9999f) * kBins);
        return std::clamp(b, 0, kBins - 1);
    }

    int choose_k(int max_k, const float* confs) const noexcept {
        if (!enabled || max_k <= 1 || confs == nullptr) return max_k;
        float S = 1.0f;
        float exp_tok = 1.0f;
        int best_k = 1;
        float best_rate = -1.0f;
        const int lim = std::min(max_k, 7);
        for (int k = 1; k <= lim; ++k) {
            const int b = bin_of(confs[k - 1]);
            const float p = std::clamp(cal_acc[b] / std::max(cal_tot[b], 1e-4f), 0.02f, 0.99f);
            S *= p;
            exp_tok += S;
            const float rate = exp_tok / (rho_draft + scale_m(k + 1));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    void observe(int k_ver, int n_acc, const float* confs) noexcept {
        if (confs == nullptr) return;
        const int n_obs = std::min(k_ver, n_acc + 1);
        for (int j = 0; j < n_obs; ++j) {
            const int b = bin_of(confs[j]);
            const float y = (j < n_acc) ? 1.0f : 0.0f;
            cal_acc[b] = cal_acc[b] * 0.96f + y;
            cal_tot[b] = cal_tot[b] * 0.96f + 1.0f;
        }
    }
};

} // namespace mi::spec
