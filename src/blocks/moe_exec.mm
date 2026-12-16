#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moe_exec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace mi::blocks {

namespace {

struct UnivLinParamsHost {
    uint32_t M = 0u;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t add_residual = 0u;
    uint32_t row_bytes = 0u;
    uint32_t group_size = 64u;
    uint32_t scale_block_n = 0u;
    uint32_t scale_dtype = 3u;
    uint32_t num_splits = 1u;
    float    softcap = 0.0f;
    uint32_t k_blocks = 0u;
    uint32_t shift_pack = 0xFFFFu;
};
static_assert(sizeof(UnivLinParamsHost) == 48u);

struct UnivMoeTopKParamsHost {
    uint32_t M = 0u;
    uint32_t E = 0u;
    uint32_t K = 0u;
    uint32_t router_kind = 0u;
    uint32_t norm_topk_prob = 1u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(UnivMoeTopKParamsHost) == 32u);

struct UnivMoeSortParamsHost {
    uint32_t M = 0u;
    uint32_t E = 0u;
    uint32_t K = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(UnivMoeSortParamsHost) == 16u);

struct UnivMoeExecParamsHost {
    UnivLinParamsHost lin{};
    uint32_t E = 0u;
    uint32_t K_topk = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(UnivMoeExecParamsHost) == 64u);

struct UnivMoeReduceParamsHost {
    uint32_t M = 0u;
    uint32_t D = 0u;
    uint32_t K_topk = 0u;
    uint32_t add_residual = 0u;
};
static_assert(sizeof(UnivMoeReduceParamsHost) == 16u);

struct UnivMoeSharedParamsHost {
    uint32_t M = 0u;
    uint32_t D = 0u;
    uint32_t has_gate = 0u;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(UnivMoeSharedParamsHost) == 16u);

inline uint32_t moe_pow2_shift_or_ff(uint32_t v) noexcept {
    if (v == 0u || (v & (v - 1u)) != 0u) return 0xFFu;
    return static_cast<uint32_t>(__builtin_ctz(v));
}

inline void append_unique_buf(std::vector<id>& vec, id buf) {
    if (buf == nil) return;
    for (id existing : vec) {
        if (existing == buf) return;
    }
    vec.push_back(buf);
}

id<MTLLibrary> load_universal_moe_library(id<MTLDevice> dev) {
    id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "universal_moe_m30.metallib");
    if (!lib) {
        throw std::runtime_error("MoeExec: failed to load universal_moe_m30.metallib / universal_moe.metal");
    }
    return lib;
}

id<MTLComputePipelineState> make_moe_pso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                         const char* fn_name,
                                         bool with_quant_fc, uint32_t qk_val) {
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        NSError* err = nil;
        id<MTLFunction> fn = nil;
        if (with_quant_fc) {
            MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&qk_val type:MTLDataTypeUInt atIndex:0];
            fn = [lib newFunctionWithName:name constantValues:fc error:&err];
        } else {
            fn = [lib newFunctionWithName:name];
        }
        if (fn == nil) {
            throw std::runtime_error(std::string("MoeExec: missing shader function ") + fn_name +
                                     (err ? (": " + std::string([[err localizedDescription] UTF8String])) : ""));
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            throw std::runtime_error(std::string("MoeExec: PSO creation failed for ") + fn_name +
                                     (err ? (": " + std::string([[err localizedDescription] UTF8String])) : ""));
        }
        return pso;
    }
}

} // namespace

struct MoeExec::Cache {
    std::mutex mu;
    std::array<QuantPsoSet, static_cast<size_t>(QuantKind::COUNT)> sets{};
    std::array<bool, static_cast<size_t>(QuantKind::COUNT)> ready{};
};

void MoeExec::init(MetalContext& ctx,
                   uint32_t max_E,
                   uint32_t max_K,
                   uint32_t max_D,
                   uint32_t max_I,
                   const std::vector<QuantKind>& quant_kinds) {
    if (max_E == 0u || max_E > kMaxExperts) {
        throw std::runtime_error("MoeExec: num_experts out of range (1..1024): " + std::to_string(max_E));
    }
    if (max_K == 0u || max_K > kMaxTopK || max_K > max_E) {
        throw std::runtime_error("MoeExec: top_k out of range (1..min(32, E)): " + std::to_string(max_K));
    }
    if (max_D == 0u || max_I == 0u) {
        throw std::runtime_error("MoeExec: hidden_size and moe_inter_size must be > 0");
    }

    dev_   = ctx.device();
    lib_   = load_universal_moe_library((id<MTLDevice>)dev_);
    max_E_ = max_E;
    max_K_ = max_K;
    max_D_ = max_D;
    max_I_ = max_I;
    cache_ = std::make_shared<Cache>();

    id<MTLDevice> dev = (id<MTLDevice>)dev_;
    id<MTLLibrary> lib = (id<MTLLibrary>)lib_;

    pso_topk_        = make_moe_pso(dev, lib, "univ_moe_topk",            false, 0u);
    pso_bucket_sort_ = make_moe_pso(dev, lib, "univ_moe_bucket_sort",     false, 0u);
    pso_reduce_      = make_moe_pso(dev, lib, "univ_moe_weighted_reduce", false, 0u);
    pso_add_shared_  = make_moe_pso(dev, lib, "univ_moe_add_shared",      false, 0u);

    buf_dummy_ = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    std::memset([(id<MTLBuffer>)buf_dummy_ contents], 0, 256u);

    // Pre-allocate decode + chunk scratch buffers in Private storage (zero CPU mapping needed).
    const size_t router_bytes = static_cast<size_t>(kMaxChunkM) * max_E_ * sizeof(float);
    const size_t topk_i_bytes = static_cast<size_t>(kMaxChunkM) * max_K_ * sizeof(uint32_t);
    const size_t topk_w_bytes = static_cast<size_t>(kMaxChunkM) * max_K_ * sizeof(float);
    const size_t mid_bytes    = static_cast<size_t>(kMaxChunkM) * max_K_ * max_I_ * sizeof(uint16_t);
    const size_t sh_l_bytes   = static_cast<size_t>(kMaxChunkM) * sizeof(float);

    buf_router_f32_ = [dev newBufferWithLength:std::max<size_t>(256u, router_bytes) options:MTLResourceStorageModePrivate];
    buf_topk_ids_   = [dev newBufferWithLength:std::max<size_t>(256u, topk_i_bytes) options:MTLResourceStorageModePrivate];
    buf_topk_wts_   = [dev newBufferWithLength:std::max<size_t>(256u, topk_w_bytes) options:MTLResourceStorageModePrivate];
    buf_mid_f16_    = [dev newBufferWithLength:std::max<size_t>(256u, mid_bytes)    options:MTLResourceStorageModePrivate];
    buf_sh_logit_   = [dev newBufferWithLength:std::max<size_t>(256u, sh_l_bytes)   options:MTLResourceStorageModePrivate];

    buf_sorted_slots_   = nil;
    buf_slot_to_sorted_ = nil;
    buf_work_items_     = nil;
    buf_item_count_     = nil;
    buf_slots_f32_      = nil;
    grouped_cap_m_      = 0u;

    for (QuantKind qk : quant_kinds) {
        (void)resolve_quant_psos(qk);
    }
}

const MoeExec::QuantPsoSet& MoeExec::resolve_quant_psos(QuantKind qk) const {
    const size_t idx = static_cast<size_t>(qk);
    if (idx >= static_cast<size_t>(QuantKind::COUNT)) {
        throw std::runtime_error("MoeExec: invalid QuantKind");
    }
    std::lock_guard<std::mutex> lk(cache_->mu);
    if (!cache_->ready[idx]) {
        id<MTLDevice> dev  = (id<MTLDevice>)dev_;
        id<MTLLibrary> lib = (id<MTLLibrary>)lib_;
        const uint32_t qv = static_cast<uint32_t>(qk);
        QuantPsoSet s;
        s.swiglu_m1      = make_moe_pso(dev, lib, "univ_moe_swiglu_m1",       true, qv);
        s.down_m1        = make_moe_pso(dev, lib, "univ_moe_down_combine_m1", true, qv);
        s.swiglu_grouped = make_moe_pso(dev, lib, "univ_moe_swiglu_grouped",  true, qv);
        s.down_grouped   = make_moe_pso(dev, lib, "univ_moe_down_grouped",    true, qv);
        cache_->sets[idx]  = s;
        cache_->ready[idx] = true;
    }
    return cache_->sets[idx];
}

void MoeExec::ensure_grouped_scratch(uint32_t chunk_m) const {
    std::lock_guard<std::mutex> lk(cache_->mu);
    if (grouped_cap_m_ >= chunk_m && buf_slots_f32_ != nil) return;
    const uint32_t cap = std::min<uint32_t>(kMaxChunkM, std::max<uint32_t>(chunk_m, 64u));
    id<MTLDevice> dev = (id<MTLDevice>)dev_;
    const size_t slots = static_cast<size_t>(cap) * max_K_;
    buf_sorted_slots_   = [dev newBufferWithLength:std::max<size_t>(256u, slots * sizeof(uint32_t))      options:MTLResourceStorageModePrivate];
    buf_slot_to_sorted_ = [dev newBufferWithLength:std::max<size_t>(256u, slots * sizeof(uint32_t))      options:MTLResourceStorageModePrivate];
    buf_work_items_     = [dev newBufferWithLength:std::max<size_t>(256u, slots * sizeof(uint32_t) * 4u) options:MTLResourceStorageModePrivate];
    buf_item_count_     = [dev newBufferWithLength:256u                                                   options:MTLResourceStorageModePrivate];
    buf_slots_f32_      = [dev newBufferWithLength:std::max<size_t>(256u, slots * max_D_ * sizeof(float)) options:MTLResourceStorageModePrivate];
    grouped_cap_m_      = cap;
}

id MoeExec::build_addr_table_from_mats(const std::vector<MatRef>& experts,
                                       std::vector<id>& backing_bufs_out) const {
    if (!initialized() || experts.empty()) {
        throw std::runtime_error("MoeExec::build_addr_table_from_mats: not initialized or empty");
    }
    id<MTLDevice> dev = (id<MTLDevice>)dev_;
    const uint64_t dummy_addr = [(id<MTLBuffer>)buf_dummy_ gpuAddress];
    append_unique_buf(backing_bufs_out, buf_dummy_);

    const size_t bytes = experts.size() * sizeof(MoeExpertAddrHost);
    id<MTLBuffer> tbl = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    auto* dst = reinterpret_cast<MoeExpertAddrHost*>([tbl contents]);

    for (size_t e = 0; e < experts.size(); ++e) {
        const MatRef& m = experts[e];
        if (m.w.buffer == nil) {
            throw std::runtime_error("MoeExec: expert " + std::to_string(e) + " has null weight buffer");
        }
        MoeExpertAddrHost a{};
        a.w = [(id<MTLBuffer>)m.w.buffer gpuAddress] + static_cast<uint64_t>(m.w.offset);
        append_unique_buf(backing_bufs_out, m.w.buffer);
        if (m.s.buffer != nil) {
            a.s = [(id<MTLBuffer>)m.s.buffer gpuAddress] + static_cast<uint64_t>(m.s.offset);
            append_unique_buf(backing_bufs_out, m.s.buffer);
        } else {
            a.s = dummy_addr;
        }
        if (m.b.buffer != nil) {
            a.b = [(id<MTLBuffer>)m.b.buffer gpuAddress] + static_cast<uint64_t>(m.b.offset);
            append_unique_buf(backing_bufs_out, m.b.buffer);
        } else {
            a.b = dummy_addr;
        }
        dst[e] = a;
    }
    return tbl;
}

id MoeExec::build_addr_table_stacked(const TensorView& w, size_t w_expert_stride,
                                     const TensorView& s, size_t s_expert_stride,
                                     const TensorView& b, size_t b_expert_stride,
                                     uint32_t num_experts,
                                     std::vector<id>& backing_bufs_out) const {
    if (!initialized() || w.buffer == nil || num_experts == 0u) {
        throw std::runtime_error("MoeExec::build_addr_table_stacked: invalid arguments");
    }
    id<MTLDevice> dev = (id<MTLDevice>)dev_;
    const uint64_t dummy_addr = [(id<MTLBuffer>)buf_dummy_ gpuAddress];
    append_unique_buf(backing_bufs_out, buf_dummy_);

    const uint64_t w_base = [(id<MTLBuffer>)w.buffer gpuAddress] + static_cast<uint64_t>(w.offset);
    append_unique_buf(backing_bufs_out, w.buffer);

    uint64_t s_base = dummy_addr;
    if (s.buffer != nil) {
        s_base = [(id<MTLBuffer>)s.buffer gpuAddress] + static_cast<uint64_t>(s.offset);
        append_unique_buf(backing_bufs_out, s.buffer);
    }
    uint64_t b_base = dummy_addr;
    if (b.buffer != nil) {
        b_base = [(id<MTLBuffer>)b.buffer gpuAddress] + static_cast<uint64_t>(b.offset);
        append_unique_buf(backing_bufs_out, b.buffer);
    }

    const size_t bytes = static_cast<size_t>(num_experts) * sizeof(MoeExpertAddrHost);
    id<MTLBuffer> tbl = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    auto* dst = reinterpret_cast<MoeExpertAddrHost*>([tbl contents]);

    for (uint32_t e = 0u; e < num_experts; ++e) {
        MoeExpertAddrHost a{};
        a.w = w_base + static_cast<uint64_t>(e) * static_cast<uint64_t>(w_expert_stride);
        a.s = (s.buffer != nil) ? (s_base + static_cast<uint64_t>(e) * static_cast<uint64_t>(s_expert_stride)) : dummy_addr;
        a.b = (b.buffer != nil) ? (b_base + static_cast<uint64_t>(e) * static_cast<uint64_t>(b_expert_stride)) : dummy_addr;
        dst[e] = a;
    }
    return tbl;
}

void MoeExec::encode(id enc_id,
                     const LinearExec& lin_exec,
                     const MoeLayerWeights& lw,
                     id x_f16, size_t x_off_bytes,
                     id y_f32, size_t y_off_bytes,
                     uint32_t M_total,
                     bool add_res,
                     id scratch_sh_gate_f32,
                     id scratch_sh_up_f32,
                     id scratch_sh_mid_f16,
                     id scratch_sh_out_f32,
                     bool skip_shared) const {
    if (M_total == 0u || !lw.valid()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;

    // Declare residency for all backing weight buffers referenced through GPU address tables.
    if (!lw.backing_bufs.empty()) {
        std::vector<id<MTLResource>> res;
        res.reserve(lw.backing_bufs.size());
        for (id b : lw.backing_bufs) {
            if (b != nil) res.push_back((id<MTLResource>)b);
        }
        if (!res.empty()) {
            [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
        }
    }

    const QuantPsoSet& gu_psos = resolve_quant_psos(lw.gu_quant);
    const QuantPsoSet& dn_psos = resolve_quant_psos(lw.down_quant);

    const uint32_t E = lw.num_experts;
    const uint32_t K = lw.top_k;
    const uint32_t D = lw.hidden_size;
    const uint32_t I = lw.moe_inter_size;
    if (E == 0u || E > max_E_ || K == 0u || K > E || K > max_K_ ||
        D == 0u || D > max_D_ || I == 0u || I > max_I_) {
        throw std::runtime_error(
            "MoeExec::encode: layer dimensions (E=" + std::to_string(E) +
            ", K=" + std::to_string(K) + ", D=" + std::to_string(D) +
            ", I=" + std::to_string(I) + ") exceed initialized scratch bounds (max_E=" +
            std::to_string(max_E_) + ", max_K=" + std::to_string(max_K_) +
            ", max_D=" + std::to_string(max_D_) + ", max_I=" + std::to_string(max_I_) + ")");
    }

    for (uint32_t m_off = 0u; m_off < M_total; m_off += kMaxChunkM) {
        const uint32_t M = std::min<uint32_t>(kMaxChunkM, M_total - m_off);
        const size_t x_chunk_off = x_off_bytes + static_cast<size_t>(m_off) * D * sizeof(uint16_t);
        const size_t y_chunk_off = y_off_bytes + static_cast<size_t>(m_off) * D * sizeof(float);

        // 1. Router GEMM: logits [M, E] = x [M, D] * W_router^T
        const bool router_bar = lin_exec.encode_linear(
            enc, lw.router, x_f16, x_chunk_off, buf_router_f32_, 0u, M, false);
        if (!router_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Top-K selection: SoftmaxTopK or SigmoidTopK -> topk_ids [M, K], topk_wts [M, K]
        {
            UnivMoeTopKParamsHost tp{};
            tp.M              = M;
            tp.E              = E;
            tp.K              = K;
            tp.router_kind    = lw.router_kind;
            tp.norm_topk_prob = lw.norm_topk_prob ? 1u : 0u;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_topk_];
            [enc setBuffer:(id<MTLBuffer>)buf_router_f32_ offset:0u atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_topk_ids_   offset:0u atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_topk_wts_   offset:0u atIndex:2];
            [enc setBytes:&tp length:sizeof(tp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Common exec params for gate/up and down projections
        UnivMoeExecParamsHost gu_p{};
        gu_p.lin.M             = M;
        gu_p.lin.N             = I;
        gu_p.lin.K             = D;
        gu_p.lin.add_residual  = 0u;
        gu_p.lin.row_bytes     = (lw.gu_row_bytes != 0u) ? lw.gu_row_bytes : quant_kind_row_bytes(lw.gu_quant, D);
        gu_p.lin.group_size    = lw.gu_group_size;
        gu_p.lin.scale_block_n = lw.gu_scale_block_n;
        gu_p.lin.scale_dtype   = lw.gu_scale_dtype;
        gu_p.lin.num_splits    = 1u;
        gu_p.lin.k_blocks      = (lw.gu_group_size > 0u) ? ((D + lw.gu_group_size - 1u) / lw.gu_group_size) : 0u;
        gu_p.lin.shift_pack    = moe_pow2_shift_or_ff(lw.gu_group_size) |
                                 (moe_pow2_shift_or_ff(lw.gu_scale_block_n) << 8u);
        gu_p.E      = E;
        gu_p.K_topk = K;

        UnivMoeExecParamsHost dn_p{};
        dn_p.lin.M             = M;
        dn_p.lin.N             = D;
        dn_p.lin.K             = I;
        dn_p.lin.add_residual  = add_res ? 1u : 0u;
        dn_p.lin.row_bytes     = (lw.dn_row_bytes != 0u) ? lw.dn_row_bytes : quant_kind_row_bytes(lw.down_quant, I);
        dn_p.lin.group_size    = lw.dn_group_size;
        dn_p.lin.scale_block_n = lw.dn_scale_block_n;
        dn_p.lin.scale_dtype   = lw.dn_scale_dtype;
        dn_p.lin.num_splits    = 1u;
        dn_p.lin.k_blocks      = (lw.dn_group_size > 0u) ? ((I + lw.dn_group_size - 1u) / lw.dn_group_size) : 0u;
        dn_p.lin.shift_pack    = moe_pow2_shift_or_ff(lw.dn_group_size) |
                                 (moe_pow2_shift_or_ff(lw.dn_scale_block_n) << 8u);
        dn_p.E      = E;
        dn_p.K_topk = K;

        if (M <= 8u) {
            // 3a. Decode / small-batch fused SwiGLU + weighted Down combine
            const uint32_t total_slots = M * K;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gu_psos.swiglu_m1];
            [enc setBuffer:(id<MTLBuffer>)x_f16             offset:x_chunk_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.buf_gate_addrs offset:0u          atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.buf_up_addrs   offset:0u          atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_topk_ids_     offset:0u          atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_mid_f16_      offset:0u          atIndex:4];
            [enc setBytes:&gu_p length:sizeof(gu_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((I + 7u) / 8u, total_slots, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)dn_psos.down_m1];
            [enc setBuffer:(id<MTLBuffer>)buf_mid_f16_      offset:0u          atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.buf_down_addrs offset:0u          atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_topk_ids_     offset:0u          atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_topk_wts_     offset:0u          atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)y_f32             offset:y_chunk_off atIndex:4];
            [enc setBytes:&dn_p length:sizeof(dn_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((D + 7u) / 8u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            // 3b. Prefill GPU bucket-sorted grouped expert execution (up to 8 tokens per weight stream)
            ensure_grouped_scratch(M);
            const uint32_t S = M * K;
            const uint32_t max_items = std::min<uint32_t>(S, (S + 7u * E) / 8u);

            {
                UnivMoeSortParamsHost sp{M, E, K, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bucket_sort_];
                [enc setBuffer:(id<MTLBuffer>)buf_topk_ids_       offset:0u atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_sorted_slots_   offset:0u atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_slot_to_sorted_ offset:0u atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_work_items_     offset:0u atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_item_count_     offset:0u atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)gu_psos.swiglu_grouped];
                [enc setBuffer:(id<MTLBuffer>)x_f16             offset:x_chunk_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.buf_gate_addrs offset:0u          atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.buf_up_addrs   offset:0u          atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_sorted_slots_ offset:0u          atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_work_items_   offset:0u          atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_item_count_   offset:0u          atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_mid_f16_      offset:0u          atIndex:6];
                [enc setBytes:&gu_p length:sizeof(gu_p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((I + 7u) / 8u, max_items, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)dn_psos.down_grouped];
                [enc setBuffer:(id<MTLBuffer>)buf_mid_f16_      offset:0u atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.buf_down_addrs offset:0u atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_work_items_   offset:0u atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_item_count_   offset:0u atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_slots_f32_    offset:0u atIndex:4];
                [enc setBytes:&dn_p length:sizeof(dn_p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7u) / 8u, max_items, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            {
                UnivMoeReduceParamsHost rp{M, D, K, add_res ? 1u : 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_reduce_];
                [enc setBuffer:(id<MTLBuffer>)buf_slots_f32_      offset:0u          atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_slot_to_sorted_ offset:0u          atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_topk_wts_       offset:0u          atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)y_f32               offset:y_chunk_off atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        // 4. Optional always-on shared expert (+ optional sigmoid shared gate)
        if (!skip_shared && lw.has_shared && lw.sh_gate.valid() &&
            (lw.sh_gate.has_tile576() || lw.sh_up.valid()) && lw.sh_down.valid()) {
            id sh_mid = (scratch_sh_mid_f16 != nil) ? scratch_sh_mid_f16 : buf_mid_f16_;
            if (sh_mid == buf_mid_f16_ && lw.sh_gate.out_dim > max_K_ * max_I_) {
                throw std::runtime_error("MoeExec::encode: scratch_sh_mid_f16 required when shared_inter > K * moe_inter");
            }
            lin_exec.encode_swiglu(enc, lw.sh_gate, lw.sh_up,
                                   x_f16, x_chunk_off, sh_mid, M, false,
                                   scratch_sh_gate_f32, scratch_sh_up_f32);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (lw.has_shared_gate && lw.sh_router.valid()) {
                if (scratch_sh_out_f32 == nil) {
                    throw std::runtime_error("MoeExec::encode: scratch_sh_out_f32 required for gated shared expert");
                }
                const bool s_bar = lin_exec.encode_linear(
                    enc, lw.sh_down, sh_mid, 0u, scratch_sh_out_f32, 0u, M, false);
                if (!s_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                const bool g_bar = lin_exec.encode_linear(
                    enc, lw.sh_router, x_f16, x_chunk_off, buf_sh_logit_, 0u, M, false);
                if (!g_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                UnivMoeSharedParamsHost shp{M, D, 1u, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_add_shared_];
                [enc setBuffer:(id<MTLBuffer>)scratch_sh_out_f32 offset:0u          atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_sh_logit_      offset:0u          atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)y_f32              offset:y_chunk_off atIndex:2];
                [enc setBytes:&shp length:sizeof(shp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                // Direct residual add into y_f32!
                const bool s_bar = lin_exec.encode_linear(
                    enc, lw.sh_down, sh_mid, 0u, y_f32, y_chunk_off, M, true);
                if (!s_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
    }
}

void MoeExec::encode_add_gated_shared(id enc_id,
                                      const LinearExec& lin_exec,
                                      const MoeLayerWeights& lw,
                                      id x_f16, size_t x_off_bytes,
                                      id sh_out_f32, size_t sh_off_bytes,
                                      id y_f32, size_t y_off_bytes,
                                      uint32_t M_total) const {
    if (M_total == 0u || !lw.has_shared_gate || !lw.sh_router.valid()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t D = lw.hidden_size;
    for (uint32_t m_off = 0u; m_off < M_total; m_off += kMaxChunkM) {
        const uint32_t M = std::min<uint32_t>(kMaxChunkM, M_total - m_off);
        const size_t x_c = x_off_bytes  + static_cast<size_t>(m_off) * D * sizeof(uint16_t);
        const size_t s_c = sh_off_bytes + static_cast<size_t>(m_off) * D * sizeof(float);
        const size_t y_c = y_off_bytes  + static_cast<size_t>(m_off) * D * sizeof(float);

        const bool g_bar = lin_exec.encode_linear(enc, lw.sh_router, x_f16, x_c, buf_sh_logit_, 0u, M, false);
        if (!g_bar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        UnivMoeSharedParamsHost shp{M, D, 1u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_add_shared_];
        [enc setBuffer:(id<MTLBuffer>)sh_out_f32    offset:s_c atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_logit_ offset:0u  atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_f32         offset:y_c atIndex:2];
        [enc setBytes:&shp length:sizeof(shp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

} // namespace mi::blocks
