#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "metal_ctx.hpp"
#endif

namespace mi::spec {

// Unified BitScreen draft-head kernel-name helpers shared across P=1 (MTP) and P=1..8 (DFlash 2).
struct BitScreenHeadConfig {
    static uint32_t clamp_batch_p(uint32_t p) noexcept {
        return std::clamp(p, 1u, 8u);
    }

    static std::string score_kernel_name(uint32_t hidden_size, uint32_t batch_p) {
        const uint32_t p = clamp_batch_p(batch_p);
        const uint32_t nsg = ((hidden_size / 32u) + 31u) / 32u;
        const uint32_t cap = (nsg <= 2u) ? 2u : ((nsg <= 4u) ? 4u : 8u);
        return "tfc_bs_score_p" + std::to_string(p) + "_nsg" + std::to_string(cap);
    }
};

#ifdef __OBJC__
// Unified offline tfc_head_m30.metallib BitScreen engine (P=1..8) shared across Qwen3.8 and Qwen4
// for both MTP (argmax / candidate rescore) and DFlash 2 (exact top-K rescore).
class BitScreenHead {
public:
    static constexpr uint32_t MAX_BATCH_P = 8u;
    static constexpr uint32_t MAX_EXTRA   = 128u;
    static constexpr uint32_t MAX_CANDS   = 256u;

    BitScreenHead() = default;
    ~BitScreenHead() = default;

    BitScreenHead(const BitScreenHead&) = delete;
    BitScreenHead& operator=(const BitScreenHead&) = delete;

    struct InitOptions {
        uint32_t hidden_size = 0u;
        uint32_t bs_vocab    = 0u;    // multiple of 2048
        uint32_t bs_small    = 0u;    // optional smaller table (multiple of 2048, 0 = disabled)
        uint32_t max_batch_p = 1u;    // 1..8
        bool     need_topk    = false; // compile tfc_df_bs_topk for encode_topk()
        uint32_t p_mask       = 0u;    // bit (p-1) set to compile score PSO for batch size p; 0 = compile 1..max_batch_p
        uint32_t quant_scheme = 0u;    // 0 = Q4_g64 (default), 2 = MLX_Q8_G64
    };

    void init(MetalContext& ctx,
              id lm_w, size_t lm_w_off,
              id lm_s, size_t lm_s_off,
              id lm_b, size_t lm_b_off,
              const InitOptions& opts);

    bool ready() const noexcept { return ready_; }
    uint32_t hidden_size() const noexcept { return hidden_size_; }
    uint32_t bs_vocab() const noexcept { return bs_vocab_; }
    uint32_t bs_small() const noexcept { return bs_small_; }
    uint32_t max_batch() const noexcept { return max_batch_p_; }
    bool has_small_table() const noexcept { return buf_w_small_ != nil; }

    // Host pointer into shared extra-IDs buffer.
    uint32_t* extra_ids_host() const noexcept;

    std::vector<id> buffers() const;

    // Runs quant_x -> score -> select -> rescore(Q4) writing candidate logits to `out_y` (or internal buf_y_ if nil)
    // and 64-part maxima to `out_parts` (or internal buf_parts_ if nil). Returns `buf_cands_`.
    id encode_rescore(id enc_id, id x_f16,
                      id lm_w, size_t lm_w_off,
                      id lm_s, size_t lm_s_off,
                      id lm_b, size_t lm_b_off,
                      uint32_t B, bool use_small, uint32_t n_extra,
                      id out_y = nil, id out_parts = nil,
                      size_t x_f16_off = 0u) const;

    // Runs encode_rescore() into internal buffers + tfc_df_bs_topk into `out_topk` (LogitCand[P * top_k]).
    void encode_topk(id enc_id, id x_f16,
                     id lm_w, size_t lm_w_off,
                     id lm_s, size_t lm_s_off,
                     id lm_b, size_t lm_b_off,
                     uint32_t P, bool use_small, uint32_t n_extra,
                     uint32_t top_k, id out_topk,
                     size_t x_f16_off = 0u, size_t out_topk_off = 0u) const;

private:
    bool ready_ = false;
    uint32_t hidden_size_ = 0u;
    uint32_t bs_vocab_ = 0u;
    uint32_t bs_small_ = 0u;
    uint32_t max_batch_p_ = 1u;

    id pso_quant_ = nil;
    id pso_score_[MAX_BATCH_P] = {};
    id pso_select_ = nil;
    id pso_rescore_ = nil;
    id pso_topk_ = nil;

    id buf_w_ = nil;
    id buf_meta_ = nil;
    id buf_w_small_ = nil;
    id buf_meta_small_ = nil;
    id buf_xbp_ = nil;
    id buf_xpc_ = nil;
    id buf_top2_ = nil;
    id buf_cands_ = nil;
    id buf_cnt_ = nil;
    id buf_extra_ = nil;
    id buf_y_ = nil;
    id buf_parts_ = nil;
};
#endif

} // namespace mi::spec
