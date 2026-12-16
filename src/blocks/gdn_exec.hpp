// Shared GatedDeltaNet (GDN) execution block backed by offline tfc_gdn_m30.metallib.
// Unifies prework, conv update, tokenwise recurrence, chunkwise WY recurrence, gated norm,
// and tree-WY commit across Qwen3.8 (BF16 state / SiLU gate) and Qwen4 (FP32 state / sigmoid gate).
#pragma once

#include "../core/metal_ctx.hpp"
#include "../core/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace mi::blocks {

struct GdnTreeParamsHost {
    uint32_t is_tree = 0;
    uint32_t n_nodes = 0;
    uint32_t mask_base_pos = 0;
    uint32_t pad0 = 0;
    uint32_t mask[16] = {};
    uint32_t depth[16] = {};
    int32_t  parent[16] = {};
    int32_t  gdn_load[16] = {};
    int32_t  gdn_save[16] = {};
};
static_assert(sizeof(GdnTreeParamsHost) == 336u, "GdnTreeParamsHost ABI must match TfcGdnTreeParams");

struct GdnTreeWyParamsHost {
    uint32_t M = 0, Hk = 0, Hv = 0, Dk = 0, Dv = 0;
    uint32_t v_stride = 0, v_offset = 0, slot_base = 0, out_base = 0;
    uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
    int32_t  parent[8] = {};
    uint32_t mask[8] = {};
};
static_assert(sizeof(GdnTreeWyParamsHost) == 112u, "GdnTreeWyParamsHost ABI must match TfcGdnTreeWyParams");

struct GdnPrevConvParamsHost {
    uint32_t prev_len = 0, pad0 = 0, pad1 = 0, pad2 = 0;
    uint32_t prev_path[8] = {};
};
static_assert(sizeof(GdnPrevConvParamsHost) == 48u, "GdnPrevConvParamsHost ABI must match TfcGdnPrevConvParams");

struct GdnFusedCommitParamsHost {
    uint32_t prev_len = 0, sr_salt = 0;
    float    norm_eps = 1e-6f;
    uint32_t pad0 = 0;
    uint32_t prev_path[8] = {};
};
static_assert(sizeof(GdnFusedCommitParamsHost) == 48u, "GdnFusedCommitParamsHost ABI must match TfcGdnFusedCommitParams");

struct GdnExecConfig {
    uint32_t Hk = 0;
    uint32_t Hv = 0;
    uint32_t Dk = 128;
    uint32_t Dv = 128;
    bool gate_sigmoid = false;
    bool state_f32 = false;      // false = BF16 state (Qwen3.8), true = FP32 state (Qwen4)
    bool need_f16_path = false;  // true = build f16 activation prework/rec/norm/wy PSOs
    bool need_f32_path = true;   // true = build f32 activation prework/rec/norm PSOs
    bool need_wy = true;
    bool need_tree_commit = false;
    bool need_tree_wy = false;   // true = build tree prework, fused Tree-WY commit+verify+norm, and rank-L commit PSOs
    std::string cache_tag = "tfc_gdn";
};

class GdnExec {
public:
    GdnExec() = default;
    ~GdnExec() = default;

    void init(id dev, const GdnExecConfig& cfg);
    bool initialized() const noexcept { return cfg_.Hv > 0u; }
    const GdnExecConfig& config() const noexcept { return cfg_; }
    uint32_t conv_dim() const noexcept { return 2u * cfg_.Hk * cfg_.Dk + cfg_.Hv * cfg_.Dv; }

    // Shared encoders (work identically for both Qwen3.8 and Qwen4).
    void encode_prework(id enc, id qkv, const TensorView& conv_w, id conv_state,
                        id qkvc, id q, id k, id a, id b,
                        const TensorView& A_log, const TensorView& dt_bias,
                        id g, id beta, uint32_t M, float eps_qknorm,
                        bool use_f16 = false, size_t conv_state_off = 0u) const;

    void encode_conv_update(id enc, id qkv, id conv_state, uint32_t M,
                            size_t conv_state_off = 0u) const;

    void encode_recurrence(id enc, id q, id k, id qkvc, id g, id beta,
                           id ssm_in, id ssm_out, id y_buf, size_t y_off,
                           uint32_t M, bool use_f16 = false,
                           size_t ssm_in_off = 0u, size_t ssm_out_off = 0u) const;

    void encode_wy_factor(id enc, id q, id k, id v_buf, size_t v_off,
                          id g, id beta, id w_buf, size_t w_off,
                          id u_buf, size_t u_off, id m_buf, size_t m_off,
                          id decay_buf, size_t decay_off,
                          uint32_t M, uint32_t sr_salt = 0u, uint32_t flags = 0u) const;

    void encode_wy_recurrence(id enc, id q, id k,
                              id w_buf, size_t w_off, id u_buf, size_t u_off,
                              id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                              id ssm_in, id y_buf, size_t y_off, id ssm_out,
                              uint32_t M, uint32_t sr_salt = 0u, uint32_t flags = 0u,
                              size_t ssm_in_off = 0u, size_t ssm_out_off = 0u) const;

    void encode_gated_norm(id enc, id y_buf, size_t y_off, id z_buf,
                           const TensorView& norm_w, id out_f16,
                           uint32_t M, float eps, bool use_f16 = false) const;

    // Universal Tree-WY speculative verification + fused commit encoders (Dk == 128, Dv == 128).
    bool has_tree_wy() const noexcept {
        return pso_prework_tree_ != nil && pso_prework_tree_commit_ != nil &&
               pso_tree_wy_verify_norm_m8_ != nil && pso_tree_wy_commit_verify_norm_m8_ != nil &&
               pso_tree_wy_commit_ != nil;
    }

    void encode_prework_tree(id enc, id qkv, size_t qkv_off, const TensorView& conv_w,
                             id conv_state, size_t conv_state_off,
                             id qkvc, id q, id k_out, size_t k_out_off,
                             id a, id b, const TensorView& A_log, const TensorView& dt_bias,
                             id g, id beta, uint32_t M, float eps_qknorm,
                             const GdnTreeParamsHost* tp_inline, id tp_buf, size_t tp_off,
                             bool fuse_prev_conv = false, id prev_qkv = nil, size_t prev_qkv_off = 0u,
                             const GdnPrevConvParamsHost* prev_conv_p = nullptr) const;

    void encode_conv_commit_path(id enc, id prev_qkv, size_t prev_qkv_off,
                                 const TensorView& conv_w, id conv_state, size_t conv_state_off,
                                 const TensorView& A_log, const TensorView& dt_bias,
                                 id dummy_buf, const GdnPrevConvParamsHost& prev_conv_p) const;

    void encode_tree_wy_verify_norm_m8(id enc, id q, id k_in, size_t k_in_off,
                                       id v_in, id g, id beta,
                                       id ssm_io, size_t ssm_io_off,
                                       id z_in, const TensorView& norm_w, id norm_out_f16,
                                       const GdnTreeWyParamsHost* wy_inline, id wy_buf, size_t wy_off,
                                       id u_out, size_t u_out_off, id gamma_out, size_t gamma_out_off,
                                       bool fuse_prev_commit,
                                       id prev_k, size_t prev_k_off,
                                       id prev_u, size_t prev_u_off,
                                       id prev_gamma, size_t prev_gamma_off,
                                       const GdnFusedCommitParamsHost& commit_p) const;

    void encode_tree_wy_commit(id enc, id wy_k, size_t wy_k_off,
                               id wy_u, size_t wy_u_off,
                               id wy_gamma, size_t wy_gamma_off,
                               id ssm_in, size_t ssm_in_off,
                               id ssm_out, size_t ssm_out_off,
                               const uint32_t* path, uint32_t len, uint32_t sr_salt) const;

    // Direct PSO accessors for specialized callers (e.g. Tree-WY commit or custom scratch paths).
    id pso_prework_f16() const noexcept { return pso_prework_f16_; }
    id pso_prework_f32() const noexcept { return pso_prework_f32_; }
    id pso_wy_factor() const noexcept { return pso_wy_factor_; }
    id pso_wy_rec() const noexcept { return pso_wy_rec_; }
    id pso_tree_wy_commit() const noexcept { return pso_tree_wy_commit_; }

private:
    GdnExecConfig cfg_{};
    id pso_prework_f16_                  = nil;
    id pso_prework_f32_                  = nil;
    id pso_conv_upd_                     = nil;
    id pso_rec_f16_                      = nil;
    id pso_rec_f32_                      = nil;
    id pso_norm_f16_                     = nil;
    id pso_norm_f32_                     = nil;
    id pso_wy_factor_                    = nil;
    id pso_wy_rec_                       = nil;
    id pso_tree_wy_commit_               = nil;
    id pso_prework_tree_                 = nil;
    id pso_prework_tree_commit_          = nil;
    id pso_tree_wy_verify_norm_m8_       = nil;
    id pso_tree_wy_commit_verify_norm_m8_ = nil;
};

} // namespace mi::blocks
