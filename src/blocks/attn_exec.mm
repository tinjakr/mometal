#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "attn_exec.hpp"
#include "../core/metal_bind.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mi::blocks {

namespace {

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline void barrier_if_concurrent(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

} // namespace

void AttnExec::init(id dev_id, const AttnExecConfig& cfg) {
    cfg_ = cfg;
    pso_p1_ = nil;
    pso_p1_2d_ = nil;
    pso_p1_2d_bq48_ = nil;
    pso_p1_m1_reg_ = nil;
    pso_p1_reg4d_[0] = pso_p1_reg4d_[1] = pso_p1_reg4d_[2] = nil;
    pso_combine_ = nil;
    pso_q_prep_ = nil;
    pso_kv_prep_ = nil;
    pso_q_prep_mrope_ = nil;
    pso_kv_prep_mrope_ = nil;

    if (cfg.Hq == 0u || cfg.Hkv == 0u || (cfg.Hq % cfg.Hkv) != 0u) {
        throw std::runtime_error("AttnExec: invalid Hq/Hkv configuration");
    }
    if (cfg.Dh != 64u && cfg.Dh != 128u && cfg.Dh != 256u) {
        throw std::runtime_error("AttnExec: unsupported head_dim " + std::to_string(cfg.Dh) +
                                 " (unified_attn supports 64, 128, or 256)");
    }
    if (!cfg.paged_kv) {
        throw std::runtime_error("AttnExec: flat (non-paged) KV cache is not supported");
    }

    const uint32_t gqa = cfg.Hq / cfg.Hkv;
    const uint32_t qm  = kv_bits_to_quant_mode(cfg.kv_bits);

    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)dev_id;
        id<MTLLibrary> uattn_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "unified_attn_m30.metallib");
        if (uattn_lib == nil) {
            throw std::runtime_error("AttnExec: embedded unified_attn_m30.metallib unavailable");
        }

        const std::vector<std::pair<uint32_t, uint32_t>> p1_u32 = {
            {20u, cfg.Dh}, {21u, gqa}, {22u, qm}
        };
        const PipelineHints h_tg32 = PipelineHints::immutable_buffers(0x0u, true);

        if (cfg.enable_p1_scalar) {
            pso_p1_ = MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, uattn_lib, "mometal_unified_attn_p1", p1_u32, {}, h_tg32);
        }
        if (cfg.Dh == 256u) {
            if (cfg.enable_p1_2d) {
                pso_p1_2d_ = MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, uattn_lib, "mometal_unified_attn_p1_2d", p1_u32, {}, h_tg32);
                if ([(id<MTLComputePipelineState>)pso_p1_2d_ maxTotalThreadsPerThreadgroup] < 192u) {
                    throw std::runtime_error("AttnExec: mometal_unified_attn_p1_2d needs 192 threads/TG");
                }
            }
            if (cfg.enable_p1_bq48) {
                pso_p1_2d_bq48_ = MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, uattn_lib, "mometal_unified_attn_p1_2d_bq48", p1_u32, {}, h_tg32);
            }
            if (cfg.enable_p1_m1_reg) {
                pso_p1_m1_reg_ = MetalContext::pipeline_fc_cached(dev, cfg.cache_tag, uattn_lib, "mometal_unified_attn_p1_m1_reg", p1_u32, {}, h_tg32);
            }
            if (cfg.enable_p1_reg4d) {
                const PipelineHints reg4d_h{true, 128u, 0u};
                constexpr const char* kReg4dFn[3] = {
                    "mometal_unified_attn_p1_reg4d_nq1",
                    "mometal_unified_attn_p1_reg4d_nq2",
                    "mometal_unified_attn_p1_reg4d_nq3"
                };
                const std::vector<std::pair<uint32_t, uint32_t>> r_u32 = {
                    {20u, 256u}, {21u, gqa}, {22u, qm}
                };
                for (int ri = 0; ri < 3; ++ri) {
                    pso_p1_reg4d_[ri] = MetalContext::pipeline_fc_cached(
                        dev, cfg.cache_tag, uattn_lib, kReg4dFn[ri], r_u32, {}, reg4d_h);
                }
            }
        }
        pso_combine_ = MetalContext::pipeline_fc_cached(
            dev, cfg.cache_tag, uattn_lib, "mometal_unified_attn_combine_p2", {{20u, cfg.Dh}}, {}, h_tg32);

        if (cfg.enable_prep) {
            id<MTLLibrary> q38_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "qwen38_m30.metallib");
            if (q38_lib == nil) {
                throw std::runtime_error("AttnExec: embedded qwen38_m30.metallib unavailable");
            }
            pso_q_prep_ = MetalContext::pipeline_fc_cached(
                dev, cfg.cache_tag, q38_lib, "qwen_full_attn_q_prep_unified",
                {{1u, 0u}}, {{3u, false}}, PipelineHints::immutable_buffers(0x2u, true));
            pso_kv_prep_ = MetalContext::pipeline_fc_cached(
                dev, cfg.cache_tag, q38_lib, "qwen_full_attn_kv_prep_unified",
                {{0u, cfg.kv_bits}, {1u, 0u}}, {}, PipelineHints::immutable_buffers(0x4u, true));
            if (cfg.enable_mrope) {
                pso_q_prep_mrope_ = MetalContext::pipeline_fc_cached(
                    dev, cfg.cache_tag, q38_lib, "qwen_full_attn_q_prep_unified",
                    {{1u, 1u}}, {{3u, false}}, PipelineHints::immutable_buffers(0x2u, true));
                pso_kv_prep_mrope_ = MetalContext::pipeline_fc_cached(
                    dev, cfg.cache_tag, q38_lib, "qwen_full_attn_kv_prep_unified",
                    {{0u, cfg.kv_bits}, {1u, 1u}}, {}, PipelineHints::immutable_buffers(0x4u, true));
            }
        }
    }
}

void AttnExec::encode_combine(id enc_id, id split_o, id split_lse, id z_gate, id out_buf,
                              const UnifiedAttnParams& up) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_combine_];
    bind_buffers(enc, {split_o, split_lse, z_gate, out_buf});
    [enc setBytes:&up length:sizeof(up) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(up.num_q_heads, up.Q_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void AttnExec::encode_2d_with_combine(id enc_id, id q_buf, id kv0, id kv1, id k_sb, id v_sb,
                                      id z_gate, id out_buf, id split_o, id split_lse, id dummy,
                                      const UnifiedAttnParams& up, uint32_t bq,
                                      id dag_masks, const void* dag_bytes, size_t dag_bytes_len,
                                      id quest_pages, id quest_counts) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t gqa = up.num_q_heads / std::max(1u, up.num_kv_heads);
    const uint32_t q_rows = up.Q_batch * gqa;
    const uint32_t splits = std::max(1u, up.num_splits);
    id pso = (bq == 48u && pso_p1_2d_bq48_ != nil) ? pso_p1_2d_bq48_ : pso_p1_2d_;
    const uint32_t eff_bq = (pso == pso_p1_2d_bq48_) ? 48u : 24u;
    const uint32_t tg_p1  = (pso == pso_p1_2d_bq48_) ? 384u : 192u;

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    bind_buffers(enc, {q_buf, kv0, kv1,
                       k_sb ? k_sb : dummy,
                       v_sb ? v_sb : dummy,
                       z_gate ? z_gate : dummy,
                       (splits == 1u) ? out_buf : split_o,
                       (splits == 1u) ? dummy : split_lse});
    [enc setBytes:&up length:sizeof(up) atIndex:8];
    if (dag_masks != nil) {
        [enc setBuffer:(id<MTLBuffer>)dag_masks offset:0 atIndex:9];
    } else if (dag_bytes != nullptr && dag_bytes_len > 0u) {
        [enc setBytes:dag_bytes length:dag_bytes_len atIndex:9];
    } else {
        [enc setBuffer:(id<MTLBuffer>)dummy offset:0 atIndex:9];
    }
    bind_buffers(enc, {quest_pages ? quest_pages : dummy,
                       quest_counts ? quest_counts : dummy,
                       dummy, dummy}, 10);
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(q_rows, eff_bq), up.num_kv_heads, splits)
        threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

    if (splits > 1u) {
        barrier_if_concurrent(enc);
        encode_combine(enc, split_o, split_lse, z_gate ? z_gate : dummy, out_buf, up);
    }
}

void AttnExec::encode_q_prep(id enc_id, id qp_buf, const TensorView& q_norm,
                             id q_out, id gate_out, const FullAttnParams& fp,
                             id pos3d, size_t pos3d_off) const {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool use_mrope = (pos3d != nil && pso_q_prep_mrope_ != nil);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_mrope ? pso_q_prep_mrope_ : pso_q_prep_)];
    bind_buffers(enc, {qp_buf, q_norm, q_out, gate_out});
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (use_mrope) {
        [enc setBuffer:(id<MTLBuffer>)pos3d offset:pos3d_off atIndex:5];
    }
    [enc dispatchThreadgroups:MTLSizeMake(fp.Hq, fp.M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void AttnExec::encode_kv_prep(id enc_id, id kp_buf, id vp_buf, const TensorView& k_norm,
                              const FullAttnParams& fp, id kv0, id kv1, bool is_paged,
                              id pos3d, size_t pos3d_off) const {
    if (!is_paged) {
        throw std::runtime_error("AttnExec::encode_kv_prep: flat (non-paged) KV cache is not supported");
    }
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool use_mrope = (pos3d != nil && pso_kv_prep_mrope_ != nil);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_mrope ? pso_kv_prep_mrope_ : pso_kv_prep_)];
    bind_buffers(enc, {kp_buf, vp_buf, k_norm});
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)kv0 offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)kv1 offset:0 atIndex:9];
    if (use_mrope) {
        [enc setBuffer:(id<MTLBuffer>)pos3d offset:pos3d_off atIndex:10];
    }
    [enc dispatchThreadgroups:MTLSizeMake(fp.Hkv, fp.M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

} // namespace mi::blocks
