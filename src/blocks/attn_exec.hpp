// Shared Attention execution block backed by offline unified_attn_m30.metallib + qwen38_m30.metallib.
// Unifies FlashDecoding P1 (scalar/2D/BQ48/M1-reg/reg4d), P2 combine, and Q/KV prep across Qwen3.8 and Qwen4.
#pragma once

#include "attn_params.hpp"
#include "../core/metal_ctx.hpp"
#include "../core/safetensors.hpp"

#include <cstdint>
#include <string>

namespace mi::blocks {

struct AttnExecConfig {
    uint32_t Hq = 0;
    uint32_t Hkv = 0;
    uint32_t Dh = 256;
    uint32_t kv_bits = 16;
    bool enable_p1_scalar = false;
    bool enable_p1_2d     = true;
    bool enable_p1_bq48   = false;
    bool enable_p1_m1_reg = false;
    bool enable_p1_reg4d  = false;
    bool enable_prep      = false;
    bool enable_mrope     = false;
    bool paged_kv         = true;
    std::string cache_tag = "uattn";
};

class AttnExec {
public:
    AttnExec() = default;
    ~AttnExec() = default;

    void init(id dev, const AttnExecConfig& cfg);
    bool initialized() const noexcept { return pso_combine_ != nil; }
    const AttnExecConfig& config() const noexcept { return cfg_; }

    // Encode P2 split-KV reduction (out = combine(split_o, split_lse) * sigmoid(z_gate)).
    void encode_combine(id enc, id split_o, id split_lse, id z_gate, id out_buf,
                        const UnifiedAttnParams& up) const;

    // Encode 2D FlashDecoding P1 (+ automatic barrier & P2 combine when up.num_splits > 1).
    void encode_2d_with_combine(id enc, id q_buf, id kv0, id kv1, id k_sb, id v_sb,
                                id z_gate, id out_buf, id split_o, id split_lse, id dummy,
                                const UnifiedAttnParams& up, uint32_t bq = 24u,
                                id dag_masks = nil, const void* dag_bytes = nullptr, size_t dag_bytes_len = 0,
                                id quest_pages = nil, id quest_counts = nil) const;

    // Encode Q/KV prep (RoPE + QK-norm + gate split + flat/paged KV write) using qwen38_m30.metallib.
    void encode_q_prep(id enc, id qp_buf, const TensorView& q_norm, id q_out, id gate_out,
                       const FullAttnParams& fp, id pos3d = nil, size_t pos3d_off = 0) const;
    void encode_kv_prep(id enc, id kp_buf, id vp_buf, const TensorView& k_norm,
                        const FullAttnParams& fp, id kv0, id kv1, bool is_paged,
                        id pos3d = nil, size_t pos3d_off = 0) const;

    id pso_p1() const noexcept { return pso_p1_; }
    id pso_p1_2d() const noexcept { return pso_p1_2d_; }
    id pso_p1_2d_bq48() const noexcept { return pso_p1_2d_bq48_; }
    id pso_p1_m1_reg() const noexcept { return pso_p1_m1_reg_; }
    id pso_p1_reg4d(int idx) const noexcept { return (idx >= 0 && idx < 3) ? pso_p1_reg4d_[idx] : nil; }
    id pso_combine() const noexcept { return pso_combine_; }
    id pso_q_prep() const noexcept { return pso_q_prep_; }
    id pso_kv_prep() const noexcept { return pso_kv_prep_; }

private:
    AttnExecConfig cfg_{};
    id pso_p1_          = nil;
    id pso_p1_2d_       = nil;
    id pso_p1_2d_bq48_  = nil;
    id pso_p1_m1_reg_   = nil;
    id pso_p1_reg4d_[3] = {nil, nil, nil};
    id pso_combine_     = nil;
    id pso_q_prep_      = nil;
    id pso_kv_prep_     = nil;
    id pso_q_prep_mrope_  = nil;
    id pso_kv_prep_mrope_ = nil;
};

} // namespace mi::blocks
