// Pure-C++20 canonical attention parameter flags and split-KV roofline model.
// Struct layouts (mi::FullAttnParams, mi::UnifiedAttnParams) come directly from shaders/mometal_abi.h.
#pragma once

#include "mometal_abi.h"

#include <algorithm>
#include <cstdint>

namespace mi::blocks {

using mi::FullAttnParams;
using mi::UnifiedAttnParams;

enum UnifiedAttnFlags : uint32_t {
    UATTN_FLAG_HAS_GATE         = 1u << 0,
    UATTN_FLAG_OUT_F16          = 1u << 1,
    UATTN_FLAG_Q_HALF_H8        = 1u << 2,
    UATTN_FLAG_PAGE_COUNTS      = 1u << 3,
    UATTN_FLAG_Q_F16            = 1u << 4,
    UATTN_FLAG_QUEST_PER_QBLOCK = 1u << 5,
};

inline constexpr uint32_t kv_bits_to_quant_mode(uint32_t kv_bits) noexcept {
    return (kv_bits == 16u) ? 0u : ((kv_bits == 8u) ? 1u : 2u);
}

// Roofline model choosing the FlashDecoding KV split count S for pass-1 + combine pass-2.
inline uint32_t choose_split_kv(
    uint32_t effective_kv_len,
    uint32_t Q_batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t kv_quant_mode,
    uint32_t gpu_cores,
    double   bw_gbs,
    uint32_t max_split_slots,
    uint32_t bq_override = 0u,
    uint32_t bk_override = 0u
) noexcept {
    const uint32_t BQ  = (bq_override > 0u) ? bq_override : ((head_dim == 256u) ? 24u : 16u);
    const uint32_t BK  = (bk_override > 0u) ? bk_override : ((head_dim == 256u) ? 16u : 32u);
    const uint32_t gqa = std::max(1u, num_q_heads / std::max(1u, num_kv_heads));
    const uint32_t G_q = num_kv_heads * ((Q_batch * gqa + BQ - 1u) / BQ);

    const uint32_t T = (effective_kv_len + BK - 1u) / BK;
    if (T <= 4u) return 1u;

    const uint32_t S_ws_max   = std::max(1u, max_split_slots / std::max(1u, Q_batch * num_q_heads));
    const uint32_t S_tile_max = (T + 2u) / 4u;
    const uint32_t S_hard_max = std::min({128u, S_ws_max, S_tile_max});
    if (S_hard_max <= 1u) return 1u;

    const uint32_t target_slots = 4u * std::max(1u, gpu_cores);
    if (G_q >= 2u * target_slots) return 1u;

    const double kv_row_bytes = (kv_quant_mode == 0u)
        ? (static_cast<double>(head_dim) * 2.0)
        : ((kv_quant_mode == 1u)
            ? (static_cast<double>(head_dim) + 16.0)
            : (static_cast<double>(head_dim) * 0.5 + 16.0));
    const double bytes_kv_total = 2.0 * static_cast<double>(num_kv_heads) * static_cast<double>(effective_kv_len) * kv_row_bytes;
    const double flops_total    = 4.0 * static_cast<double>(Q_batch) * static_cast<double>(num_q_heads) *
                                  static_cast<double>(effective_kv_len) * static_cast<double>(head_dim);

    const double bw_bytes_per_us  = std::max(50.0, bw_gbs) * 820.0;
    const double alu_flops_per_us = static_cast<double>(std::max(1u, gpu_cores)) * 410.0e3 * 0.55;
    const double T_ideal_us       = std::max(bytes_kv_total / bw_bytes_per_us, flops_total / alu_flops_per_us);

    const double bytes_combine_per_s = static_cast<double>(Q_batch) * static_cast<double>(num_q_heads) *
                                       (static_cast<double>(head_dim) * 2.0 + 4.0);
    const double bytes_q_per_s       = static_cast<double>(Q_batch) * static_cast<double>(num_q_heads) *
                                       static_cast<double>(head_dim) * 4.0;
    const uint32_t p2_waves          = (Q_batch * num_q_heads + target_slots - 1u) / target_slots;

    uint32_t best_S     = 1u;
    double best_cost_us = 1e30;
    double min_ratio    = 1e30;

    for (uint32_t S = 1u; S <= S_hard_max; ++S) {
        const uint32_t total_tgs = G_q * S;
        const uint32_t waves     = (total_tgs + target_slots - 1u) / target_slots;
        const double eff_waves   = static_cast<double>(waves) + 0.06;
        const double ratio       = eff_waves / static_cast<double>(S);
        if (S > 1u && ratio >= min_ratio - 1e-12) continue;
        min_ratio = ratio;

        const double eff_parallel = (static_cast<double>(total_tgs) / eff_waves) / static_cast<double>(target_slots);
        const double T_p1_us      = T_ideal_us / std::max(0.05, eff_parallel);
        const double split_dram   = static_cast<double>(S) * (2.0 * bytes_combine_per_s + bytes_q_per_s);
        const double T_p2_us      = (S == 1u)
            ? 0.0
            : (5.5 + split_dram / bw_bytes_per_us + static_cast<double>(S) * (0.25 + 0.50 * static_cast<double>(p2_waves)));
        if (T_p1_us + T_p2_us < best_cost_us) {
            best_cost_us = T_p1_us + T_p2_us;
            best_S = S;
        }
    }
    return best_S;
}

} // namespace mi::blocks
