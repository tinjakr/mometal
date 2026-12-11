#import <Metal/Metal.h>

#include "bitscreen_head.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"

#include <algorithm>
#include <stdexcept>

namespace mi::spec {

namespace {

struct TfcBsParamsHost {
    uint32_t V;
    uint32_t B;
    uint32_t n_extra;
    uint32_t R;
};

struct TfcBsTopkParamsHost {
    uint32_t P;
    uint32_t K;
};

inline void enc_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

} // namespace

void BitScreenHead::init(MetalContext& ctx,
                         id lm_w, size_t lm_w_off,
                         id lm_s, size_t lm_s_off,
                         id lm_b, size_t lm_b_off,
                         const InitOptions& opts) {
    ready_ = false;
    hidden_size_ = opts.hidden_size;
    bs_vocab_    = (opts.bs_vocab / 2048u) * 2048u;
    bs_small_    = (opts.bs_small / 2048u) * 2048u;
    if (bs_small_ >= bs_vocab_) bs_small_ = 0u;
    max_batch_p_ = BitScreenHeadConfig::clamp_batch_p(opts.max_batch_p);

    if (hidden_size_ == 0u || (hidden_size_ % 64u) != 0u || hidden_size_ > 8192u || bs_vocab_ < 4096u) {
        throw std::invalid_argument("BitScreenHead::init: unsupported hidden_size or bs_vocab");
    }

    const uint32_t KW = hidden_size_ / 32u;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
        if (lib == nil) {
            throw std::runtime_error("BitScreenHead: embedded tfc_head_m30.metallib unavailable");
        }
        const PipelineHints mult32 = PipelineHints::immutable_buffers(0u, true);
        pso_quant_ = MetalContext::pipeline_fc_cached(
            dev, "tfc_head", lib, "tfc_bs_quant_x", {{fc::FC_DIM_D, hidden_size_}}, {}, mult32);
        const uint32_t mask = (opts.p_mask != 0u) ? opts.p_mask : ((1u << max_batch_p_) - 1u);
        for (uint32_t p = 1u; p <= max_batch_p_; ++p) {
            if ((mask & (1u << (p - 1u))) == 0u) continue;
            pso_score_[p - 1u] = MetalContext::pipeline_fc_cached(
                dev, "tfc_head", lib,
                BitScreenHeadConfig::score_kernel_name(hidden_size_, p),
                {{fc::FC_DIM_D, hidden_size_}}, {}, mult32);
        }
        pso_select_ = MetalContext::pipeline_cached(dev, "tfc_head", lib, "tfc_bs_select", mult32);
        std::vector<std::pair<uint32_t, uint32_t>> rescore_u32 = {{fc::FC_DIM_K, hidden_size_}};
        if (opts.lm_qscheme != 0u) rescore_u32.push_back({fc::FC_QUANT_SCHEME, opts.lm_qscheme});
        pso_rescore_ = MetalContext::pipeline_fc_cached(
            dev, "tfc_head", lib, "tfc_bs_rescore", rescore_u32, {}, mult32);
        if (opts.need_argmax) {
            pso_argmax_ = MetalContext::pipeline_cached(dev, "tfc_head", lib, "tfc_argmax2", mult32);
        }
        if (opts.need_topk) {
            pso_topk_ = MetalContext::pipeline_cached(dev, "tfc_head", lib, "tfc_df_bs_topk", mult32);
        }

        buf_w_    = ctx.alloc_private(static_cast<size_t>(bs_vocab_) * KW * sizeof(uint32_t));
        buf_meta_ = ctx.alloc_private(static_cast<size_t>(bs_vocab_) * 2ull * sizeof(float));
        table_bytes_ = static_cast<size_t>(bs_vocab_) * (static_cast<size_t>(KW) * 4ull + 8ull);
        if (bs_small_ != 0u) {
            buf_w_small_    = ctx.alloc_private(static_cast<size_t>(bs_small_) * KW * sizeof(uint32_t));
            buf_meta_small_ = ctx.alloc_private(static_cast<size_t>(bs_small_) * 2ull * sizeof(float));
            table_bytes_ += static_cast<size_t>(bs_small_) * (static_cast<size_t>(KW) * 4ull + 8ull);
        }
        buf_xbp_   = ctx.alloc_private(static_cast<size_t>(max_batch_p_) * 3ull * KW * sizeof(uint32_t));
        buf_xpc_   = ctx.alloc_private(std::max<size_t>(16u, static_cast<size_t>(max_batch_p_) * sizeof(float)));
        buf_top2_  = ctx.alloc_private(static_cast<size_t>(max_batch_p_) * 4096ull * 8ull);
        buf_cands_ = ctx.alloc_private(static_cast<size_t>(max_batch_p_) * MAX_CANDS * sizeof(uint32_t));
        buf_cnt_   = opts.shared_rescore_out
            ? ctx.alloc_shared(std::max<size_t>(16u, static_cast<size_t>(max_batch_p_) * sizeof(uint32_t)))
            : ctx.alloc_private(std::max<size_t>(16u, static_cast<size_t>(max_batch_p_) * sizeof(uint32_t)));
        buf_extra_ = ctx.alloc_shared(static_cast<size_t>(MAX_EXTRA) * sizeof(uint32_t));
        buf_y_     = opts.shared_rescore_out
            ? ctx.alloc_shared(static_cast<size_t>(max_batch_p_) * MAX_CANDS * sizeof(float))
            : ctx.alloc_private(static_cast<size_t>(max_batch_p_) * MAX_CANDS * sizeof(float));
        buf_parts_ = ctx.alloc_private(static_cast<size_t>(max_batch_p_) * 64ull * 8ull);

        std::vector<std::pair<uint32_t, uint32_t>> build_u32 = {{fc::FC_DIM_D, hidden_size_}};
        if (opts.lm_qscheme != 0u) build_u32.push_back({fc::FC_QUANT_SCHEME, opts.lm_qscheme});
        id<MTLComputePipelineState> p_build = (id<MTLComputePipelineState>)MetalContext::pipeline_fc_cached(
            dev, "tfc_head", lib, "tfc_bs_build", build_u32, {}, mult32);
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_build];
        for (int t = 0; t < (bs_small_ != 0u ? 2 : 1); ++t) {
            const uint32_t rows = (t == 0) ? bs_vocab_ : bs_small_;
            bind_buffers(enc, {{lm_w, lm_w_off}, {lm_s, lm_s_off}, {lm_b, lm_b_off},
                               (t == 0) ? buf_w_ : buf_w_small_,
                               (t == 0) ? buf_meta_ : buf_meta_small_});
            [enc setBytes:&rows length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "BitScreenHead build");
    }
    ready_ = true;
}

uint32_t* BitScreenHead::extra_ids_host() const noexcept {
    return (buf_extra_ != nil)
        ? static_cast<uint32_t*>([(id<MTLBuffer>)buf_extra_ contents])
        : nullptr;
}

const uint32_t* BitScreenHead::counts_host() const noexcept {
    return (buf_cnt_ != nil)
        ? static_cast<const uint32_t*>([(id<MTLBuffer>)buf_cnt_ contents])
        : nullptr;
}

const float* BitScreenHead::y_host() const noexcept {
    return (buf_y_ != nil)
        ? static_cast<const float*>([(id<MTLBuffer>)buf_y_ contents])
        : nullptr;
}

std::vector<id> BitScreenHead::buffers() const {
    std::vector<id> out;
    for (id b : {buf_w_, buf_meta_, buf_w_small_, buf_meta_small_,
                 buf_xbp_, buf_xpc_, buf_top2_, buf_cands_, buf_cnt_, buf_extra_, buf_y_, buf_parts_}) {
        if (b != nil) out.push_back(b);
    }
    return out;
}

id BitScreenHead::encode_rescore(id enc_id, id x_f16,
                                 id lm_w, size_t lm_w_off,
                                 id lm_s, size_t lm_s_off,
                                 id lm_b, size_t lm_b_off,
                                 uint32_t B, bool use_small, uint32_t n_extra,
                                 id out_y, id out_parts) const {
    if (!ready_ || B == 0u || B > max_batch_p_ || pso_score_[B - 1u] == nil) {
        throw std::logic_error("BitScreenHead::encode_rescore: uninitialized or unsupported batch size");
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t KW = hidden_size_ / 32u;
    const uint32_t quant_tg = std::min<uint32_t>(256u, (KW + 31u) & ~31u);

    // 1. Quantize X into 3 bitplanes + weighted popcount.
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quant_];
    bind_buffers(enc, {x_f16, buf_xbp_, buf_xpc_});
    [enc setBytes:&B length:sizeof(B) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(quant_tg, 1, 1)];
    enc_barrier(enc);

    // 2. Popcount screen over sign(W); each of 2048 simdgroups emits its top 2.
    const bool small = use_small && (buf_w_small_ != nil) && (bs_small_ != 0u);
    const uint32_t rows = small ? bs_small_ : bs_vocab_;
    const TfcBsParamsHost bp{rows, B, std::min(n_extra, MAX_EXTRA), rows >> 11u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_score_[B - 1u]];
    bind_buffers(enc, {small ? buf_w_small_ : buf_w_, small ? buf_meta_small_ : buf_meta_,
                       buf_xbp_, buf_xpc_, buf_top2_});
    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    enc_barrier(enc);

    // 3. Select up to 256 candidates per row (including extra IDs).
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_select_];
    bind_buffers(enc, {buf_top2_, buf_extra_, buf_cands_, buf_cnt_});
    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    enc_barrier(enc);

    // 4. Exact Q4_g64 rescore of selected candidates.
    const QmmParams qp{B, MAX_CANDS, hidden_size_, 0u};
    id y_dst = (out_y != nil) ? out_y : buf_y_;
    id p_dst = (out_parts != nil) ? out_parts : buf_parts_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rescore_];
    bind_buffers(enc, {{lm_w, lm_w_off}, {lm_s, lm_s_off}, {lm_b, lm_b_off},
                       x_f16, buf_cands_, buf_cnt_, y_dst, p_dst});
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(64u, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    enc_barrier(enc);
    return buf_cands_;
}

void BitScreenHead::encode_argmax(id enc_id, id x_f16,
                                  id lm_w, size_t lm_w_off,
                                  id lm_s, size_t lm_s_off,
                                  id lm_b, size_t lm_b_off,
                                  uint32_t B, bool use_small, uint32_t n_extra,
                                  id out_argmax) const {
    (void)encode_rescore(enc_id, x_f16, lm_w, lm_w_off, lm_s, lm_s_off, lm_b, lm_b_off,
                         B, use_small, n_extra, buf_y_, buf_parts_);
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t n_parts = 64u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax_];
    bind_buffers(enc, {buf_parts_, out_argmax});
    [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, B, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
}

void BitScreenHead::encode_topk(id enc_id, id x_f16,
                                id lm_w, size_t lm_w_off,
                                id lm_s, size_t lm_s_off,
                                id lm_b, size_t lm_b_off,
                                uint32_t P, bool use_small, uint32_t n_extra,
                                uint32_t top_k, id out_topk) const {
    (void)encode_rescore(enc_id, x_f16, lm_w, lm_w_off, lm_s, lm_s_off, lm_b, lm_b_off,
                         P, use_small, n_extra, buf_y_, buf_parts_);
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const TfcBsTopkParamsHost tkp{P, top_k};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_topk_];
    bind_buffers(enc, {buf_y_, buf_cands_, buf_cnt_, out_topk});
    [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, P, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
    enc_barrier(enc);
}

} // namespace mi::spec
