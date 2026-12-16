#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gdn_exec.hpp"
#include "../core/metal_bind.hpp"
#include "mometal_fc.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace mi::blocks {

namespace {

struct GdnPrepRtHost {
    uint32_t M, Hk, Dk, Hv, C;
    float eps;
};

struct GdnConvRtHost {
    uint32_t M, C;
};

struct GdnRecRtHost {
    uint32_t M, Hk, Hv, Dk, Dv, C;
};

struct GdnNormRtHost {
    uint32_t M, Hv, Dv;
    float eps;
};

struct GdnWyRtHost {
    uint32_t M, Hk, Hv, Dk, Dv, nc, sr_salt, flags;
};

struct GdnTreeWyCommitRtHost {
    uint32_t len = 0, Hk = 0, Hv = 0, Dk = 0, Dv = 0, k_slot_base = 0, u_slot_base = 0, sr_salt = 0;
    uint16_t path[192] = {};
};
static_assert(sizeof(GdnTreeWyCommitRtHost) == 416u, "GdnTreeWyCommitRtHost ABI mismatch");

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

} // namespace

void GdnExec::init(id dev_id, const GdnExecConfig& cfg) {
    cfg_ = cfg;
    pso_prework_f16_ = nil;
    pso_prework_f32_ = nil;
    pso_conv_upd_ = nil;
    pso_rec_f16_ = nil;
    pso_rec_f32_ = nil;
    pso_norm_f16_ = nil;
    pso_norm_f32_ = nil;
    pso_wy_factor_ = nil;
    pso_wy_rec_ = nil;
    pso_tree_wy_commit_ = nil;
    pso_prework_tree_ = nil;
    pso_prework_tree_commit_ = nil;
    pso_tree_wy_verify_norm_m8_ = nil;
    pso_tree_wy_commit_verify_norm_m8_ = nil;

    if (cfg.Hv == 0u) return;
    if (!(cfg.Hk > 0u && cfg.Hv > 0u && (cfg.Hv % cfg.Hk) == 0u &&
          cfg.Dk == 128u && cfg.Dv > 0u && cfg.Dv <= 128u && (cfg.Dv % 32u) == 0u)) {
        throw std::runtime_error("GdnExec: GDN shape unsupported by offline tfc_gdn_m30.metallib");
    }
    if (cfg.state_f32 && cfg.need_f16_path) {
        throw std::runtime_error(
            "GdnExec: state_f32=true is incompatible with need_f16_path=true "
            "(offline tfc_gdn_m30.metallib has no FP32-state f16 recurrence kernel)");
    }
    if (cfg.need_wy && !cfg.state_f32 && !cfg.need_f16_path) {
        throw std::runtime_error(
            "GdnExec: BF16-state WY requires need_f16_path=true "
            "(offline tfc_gdn_m30.metallib has no BF16-state f32 WY recurrence kernel)");
    }

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)dev_id;
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_gdn_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("GdnExec: embedded tfc_gdn_m30.metallib unavailable");
        }
        const std::vector<std::pair<uint32_t, uint32_t>> gdn_u32 = {
            {mi::fc::FC_GDN_HK, cfg.Hk}, {mi::fc::FC_GDN_HV, cfg.Hv}, {mi::fc::FC_HEAD_DIM, cfg.Dv}
        };
        const std::vector<std::pair<uint32_t, uint32_t>> norm_u32 = {
            {mi::fc::FC_GDN_HV, cfg.Hv}, {mi::fc::FC_HEAD_DIM, cfg.Dv}
        };
        const std::vector<std::pair<uint32_t, bool>> norm_bool = {
            {mi::fc::FC_GATE_SIGMOID, cfg.gate_sigmoid}
        };

        auto make = [&](const char* fn,
                        const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                        const std::vector<std::pair<uint32_t, bool>>& bs,
                        uint32_t imm, bool mult32) -> id {
            return MetalContext::pipeline_fc_cached(
                dev, cfg.cache_tag, lib, fn, u32s, bs,
                PipelineHints::immutable_buffers(imm, mult32));
        };

        pso_conv_upd_ = make("tfc_gdn_conv_update", gdn_u32, {}, 0x0u, false);

        if (cfg.need_f16_path) {
            pso_prework_f16_ = make("tfc_gdn_prework_prefill_f16", gdn_u32, {}, 0x2u, true);
            pso_rec_f16_     = make("tfc_gdn_recurrence_f16_bf16", gdn_u32, {}, 0x0u, true);
            pso_norm_f16_    = make("tfc_gdn_gated_norm_f16", norm_u32, norm_bool, 0x4u, true);
        }
        if (cfg.need_f32_path) {
            pso_prework_f32_ = make("tfc_gdn_prework_prefill_f32", gdn_u32, {}, 0x2u, true);
            pso_rec_f32_     = make(cfg.state_f32 ? "tfc_gdn_recurrence_f32_f32" : "tfc_gdn_recurrence_f32_bf16",
                                    gdn_u32, {}, 0x0u, true);
            pso_norm_f32_    = make("tfc_gdn_gated_norm_f32", norm_u32, norm_bool, 0x4u, true);
        }
        if (cfg.need_wy) {
            const bool wy_f16 = (!cfg.state_f32 && cfg.need_f16_path);
            pso_wy_factor_ = make(wy_f16 ? "tfc_gdn_wy_factor_f16" : "tfc_gdn_wy_factor_f32",
                                  gdn_u32, {}, 0x0u, true);
            pso_wy_rec_    = make(wy_f16 ? "tfc_gdn_wy_recurrence_f16_bf16" : "tfc_gdn_wy_recurrence_f32_f32",
                                  gdn_u32, {}, 0x0u, true);
            if (cfg.need_tree_commit || cfg.need_tree_wy) {
                pso_tree_wy_commit_ = make("tfc_gdn_tree_wy_commit", gdn_u32,
                                           {{mi::fc::FC_GDN_STATE_BF16, !cfg.state_f32}}, 0x0u, true);
            }
        }
        if (cfg.need_tree_wy && cfg.Dk == 128u && cfg.Dv == 128u) {
            if (pso_tree_wy_commit_ == nil) {
                pso_tree_wy_commit_ = make("tfc_gdn_tree_wy_commit", gdn_u32,
                                           {{mi::fc::FC_GDN_STATE_BF16, !cfg.state_f32}}, 0x0u, true);
            }
            pso_prework_tree_        = make("tfc_gdn_prework_tree", gdn_u32,
                                            {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x0602u, true);
            pso_prework_tree_commit_ = make("tfc_gdn_prework_tree", gdn_u32,
                                            {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x0602u, true);
            const std::vector<std::pair<uint32_t, bool>> b_vn = {
                {mi::fc::FC_GATE_SIGMOID, cfg.gate_sigmoid},
                {mi::fc::FC_ADD_RESIDUAL, false},
                {mi::fc::FC_GDN_STATE_BF16, !cfg.state_f32}
            };
            const std::vector<std::pair<uint32_t, bool>> b_cvn = {
                {mi::fc::FC_GATE_SIGMOID, cfg.gate_sigmoid},
                {mi::fc::FC_ADD_RESIDUAL, true},
                {mi::fc::FC_GDN_STATE_BF16, !cfg.state_f32}
            };
            id p_vn  = make("tfc_gdn_tree_wy_verify_norm_m8", gdn_u32, b_vn,  0x80u, true);
            id p_cvn = make("tfc_gdn_tree_wy_verify_norm_m8", gdn_u32, b_cvn, 0x80u, true);
            if (p_vn != nil && [(id<MTLComputePipelineState>)p_vn maxTotalThreadsPerThreadgroup] >= 256u) {
                pso_tree_wy_verify_norm_m8_ = p_vn;
            }
            if (p_cvn != nil && [(id<MTLComputePipelineState>)p_cvn maxTotalThreadsPerThreadgroup] >= 256u) {
                pso_tree_wy_commit_verify_norm_m8_ = p_cvn;
            }
        }
    }
}

void GdnExec::encode_prework(id enc_id, id qkv, const TensorView& conv_w, id conv_state,
                             id qkvc, id q, id k, id a, id b,
                             const TensorView& A_log, const TensorView& dt_bias,
                             id g, id beta, uint32_t M, float eps_qknorm,
                             bool use_f16, size_t conv_state_off) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnPrepRtHost pp{M, cfg_.Hk, cfg_.Dk, cfg_.Hv, conv_dim(), eps_qknorm};
    id pso = use_f16 ? pso_prework_f16_ : pso_prework_f32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {qkv, conv_w, {conv_state, conv_state_off}});
    bind_buffers(enc, {qkvc, q, k, a, b, A_log, dt_bias, g, beta}, 4);
    [enc setBytes:&pp length:sizeof(pp) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(2u * cfg_.Hk + cfg_.Hv, ceil_div(M, 8u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_conv_update(id enc_id, id qkv, id conv_state, uint32_t M,
                                 size_t conv_state_off) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t C = conv_dim();
    const GdnConvRtHost cp{M, C};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_conv_upd_];
    bind_buffers(enc, {qkv, {conv_state, conv_state_off}});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GdnExec::encode_recurrence(id enc_id, id q, id k, id qkvc, id g, id beta,
                                id ssm_in, id ssm_out, id y_buf, size_t y_off,
                                uint32_t M, bool use_f16,
                                size_t ssm_in_off, size_t ssm_out_off) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnRecRtHost rp{M, cfg_.Hk, cfg_.Hv, cfg_.Dk, cfg_.Dv, conv_dim()};
    id pso = use_f16 ? pso_rec_f16_ : pso_rec_f32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {q, k, qkvc, g, beta, {ssm_in, ssm_in_off}, {y_buf, y_off}});
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)ssm_out offset:ssm_out_off atIndex:8];
    [enc dispatchThreads:MTLSizeMake(32, cfg_.Dv / 4u, cfg_.Hv)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void GdnExec::encode_wy_factor(id enc_id, id q, id k, id v_buf, size_t v_off,
                               id g, id beta, id w_buf, size_t w_off,
                               id u_buf, size_t u_off, id m_buf, size_t m_off,
                               id decay_buf, size_t decay_off,
                               uint32_t M, uint32_t sr_salt, uint32_t flags) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t nc = ceil_div(M, 64u);
    const GdnWyRtHost wp{M, cfg_.Hk, cfg_.Hv, cfg_.Dk, cfg_.Dv, nc, sr_salt, flags};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wy_factor_];
    bind_buffers(enc, {q, k, {v_buf, v_off}, g, beta,
                       {w_buf, w_off}, {u_buf, u_off}, {m_buf, m_off}, {decay_buf, decay_off}});
    [enc setBytes:&wp length:sizeof(wp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.Hv, nc, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_wy_recurrence(id enc_id, id q, id k,
                                   id w_buf, size_t w_off, id u_buf, size_t u_off,
                                   id m_buf, size_t m_off, id decay_buf, size_t decay_off,
                                   id ssm_in, id y_buf, size_t y_off, id ssm_out,
                                   uint32_t M, uint32_t sr_salt, uint32_t flags,
                                   size_t ssm_in_off, size_t ssm_out_off) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t nc = ceil_div(M, 64u);
    const GdnWyRtHost wp{M, cfg_.Hk, cfg_.Hv, cfg_.Dk, cfg_.Dv, nc, sr_salt, flags};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wy_rec_];
    bind_buffers(enc, {q, k, {w_buf, w_off}, {u_buf, u_off}, {m_buf, m_off},
                       {decay_buf, decay_off}, {ssm_in, ssm_in_off}, {y_buf, y_off},
                       {ssm_out, ssm_out_off}});
    [enc setBytes:&wp length:sizeof(wp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg_.Dv, 32u), cfg_.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_gated_norm(id enc_id, id y_buf, size_t y_off, id z_buf,
                                const TensorView& norm_w, id out_f16,
                                uint32_t M, float eps, bool use_f16) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnNormRtHost np{M, cfg_.Hv, cfg_.Dv, eps};
    id pso = use_f16 ? pso_norm_f16_ : pso_norm_f32_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {{y_buf, y_off}, z_buf, norm_w, out_f16});
    [enc setBytes:&np length:sizeof(np) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.Hv, M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void GdnExec::encode_prework_tree(id enc_id, id qkv, size_t qkv_off, const TensorView& conv_w,
                                  id conv_state, size_t conv_state_off,
                                  id qkvc, id q, id k_out, size_t k_out_off,
                                  id a, id b, const TensorView& A_log, const TensorView& dt_bias,
                                  id g, id beta, uint32_t M, float eps_qknorm,
                                  const GdnTreeParamsHost* tp_inline, id tp_buf, size_t tp_off,
                                  bool fuse_prev_conv, id prev_qkv, size_t prev_qkv_off,
                                  const GdnPrevConvParamsHost* prev_conv_p) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnPrepRtHost pp{M, cfg_.Hk, cfg_.Dk, cfg_.Hv, conv_dim(), eps_qknorm};
    id pso = fuse_prev_conv ? pso_prework_tree_commit_ : pso_prework_tree_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {{qkv, qkv_off}, conv_w, {conv_state, conv_state_off}, {conv_state, conv_state_off},
                       qkvc, q, {k_out, k_out_off}, a, b, A_log, dt_bias, g, beta});
    [enc setBytes:&pp length:sizeof(pp) atIndex:13];
    if (tp_buf != nil) {
        [enc setBuffer:(id<MTLBuffer>)tp_buf offset:tp_off atIndex:14];
    } else if (tp_inline != nullptr) {
        [enc setBytes:tp_inline length:sizeof(GdnTreeParamsHost) atIndex:14];
    } else {
        GdnTreeParamsHost lin_tp{};
        lin_tp.n_nodes = M;
        for (uint32_t i = 0u; i < 16u; ++i) lin_tp.parent[i] = static_cast<int32_t>(i) - 1;
        [enc setBytes:&lin_tp length:sizeof(lin_tp) atIndex:14];
    }
    if (fuse_prev_conv) {
        GdnPrevConvParamsHost zero_cp{};
        const GdnPrevConvParamsHost* cp = prev_conv_p ? prev_conv_p : &zero_cp;
        [enc setBuffer:(id<MTLBuffer>)prev_qkv offset:prev_qkv_off atIndex:15];
        [enc setBytes:cp length:sizeof(GdnPrevConvParamsHost) atIndex:16];
    }
    [enc dispatchThreadgroups:MTLSizeMake(2u * cfg_.Hk + cfg_.Hv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_conv_commit_path(id enc_id, id prev_qkv, size_t prev_qkv_off,
                                      const TensorView& conv_w, id conv_state, size_t conv_state_off,
                                      const TensorView& A_log, const TensorView& dt_bias,
                                      id dummy_buf, const GdnPrevConvParamsHost& prev_conv_p) const {
    if (prev_conv_p.prev_len == 0u) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const GdnPrepRtHost pp{0u, cfg_.Hk, cfg_.Dk, cfg_.Hv, conv_dim(), 1e-6f};
    const GdnTreeParamsHost zero_tp{};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_prework_tree_commit_];
    bind_buffers(enc, {{prev_qkv, prev_qkv_off}, conv_w, {conv_state, conv_state_off}, {conv_state, conv_state_off},
                       dummy_buf, dummy_buf, dummy_buf, dummy_buf, dummy_buf, A_log, dt_bias, dummy_buf, dummy_buf});
    [enc setBytes:&pp length:sizeof(pp) atIndex:13];
    [enc setBytes:&zero_tp length:sizeof(zero_tp) atIndex:14];
    [enc setBuffer:(id<MTLBuffer>)prev_qkv offset:prev_qkv_off atIndex:15];
    [enc setBytes:&prev_conv_p length:sizeof(prev_conv_p) atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(2u * cfg_.Hk + cfg_.Hv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void GdnExec::encode_tree_wy_verify_norm_m8(id enc_id, id q, id k_in, size_t k_in_off,
                                            id v_in, id g, id beta,
                                            id ssm_io, size_t ssm_io_off,
                                            id z_in, const TensorView& norm_w, id norm_out_f16,
                                            const GdnTreeWyParamsHost* wy_inline, id wy_buf, size_t wy_off,
                                            id u_out, size_t u_out_off, id gamma_out, size_t gamma_out_off,
                                            bool fuse_prev_commit,
                                            id prev_k, size_t prev_k_off,
                                            id prev_u, size_t prev_u_off,
                                            id prev_gamma, size_t prev_gamma_off,
                                            const GdnFusedCommitParamsHost& commit_p) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = fuse_prev_commit ? pso_tree_wy_commit_verify_norm_m8_ : pso_tree_wy_verify_norm_m8_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {q, {k_in, k_in_off}, v_in, g, beta, {ssm_io, ssm_io_off}, z_in, norm_w, norm_out_f16});
    if (wy_buf != nil) {
        [enc setBuffer:(id<MTLBuffer>)wy_buf offset:wy_off atIndex:9];
    } else if (wy_inline != nullptr) {
        [enc setBytes:wy_inline length:sizeof(GdnTreeWyParamsHost) atIndex:9];
    } else {
        throw std::runtime_error("GdnExec::encode_tree_wy_verify_norm_m8: neither wy_buf nor wy_inline provided");
    }
    bind_buffers(enc, {{u_out, u_out_off}, {gamma_out, gamma_out_off},
                       {prev_k, prev_k_off}, {prev_u, prev_u_off}, {prev_gamma, prev_gamma_off}}, 10);
    [enc setBytes:&commit_p length:sizeof(commit_p) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(1, cfg_.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void GdnExec::encode_tree_wy_commit(id enc_id, id wy_k, size_t wy_k_off,
                                    id wy_u, size_t wy_u_off,
                                    id wy_gamma, size_t wy_gamma_off,
                                    id ssm_in, size_t ssm_in_off,
                                    id ssm_out, size_t ssm_out_off,
                                    const uint32_t* path, uint32_t len, uint32_t sr_salt) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    GdnTreeWyCommitRtHost cp{};
    cp.len         = std::min<uint32_t>(len, 192u);
    cp.Hk          = cfg_.Hk;
    cp.Hv          = cfg_.Hv;
    cp.Dk          = cfg_.Dk;
    cp.Dv          = cfg_.Dv;
    cp.k_slot_base = 0u;
    cp.u_slot_base = 0u;
    cp.sr_salt     = sr_salt;
    for (uint32_t j = 0u; j < cp.len; ++j) {
        cp.path[j] = static_cast<uint16_t>(path ? path[j] : j);
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_tree_wy_commit_];
    bind_buffers(enc, {{wy_k, wy_k_off}, {wy_u, wy_u_off}, {wy_gamma, wy_gamma_off},
                       {ssm_in, ssm_in_off}, {ssm_out, ssm_out_off}});
    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(cfg_.Dv, 32u), cfg_.Hv, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

} // namespace mi::blocks
