// Shared universal multi-quant sparse MoE execution block:
//   - Any (E <= 1024, K <= 32, D, I) across ALL 20 QuantKinds via universal_moe_m30.metallib
//   - Supports stacked 3D (switch_mlp / GGUF ffn_*_exps) AND per-expert 2D (experts.{e}.*) layouts
//   - Supports heterogeneous gate/up vs down QuantKinds (e.g., GGUF Q4_K gate/up + Q6_K down)
//   - M <= 8 fused decode GEMV + M > 8 GPU bucket-sorted grouped prefill + optional shared expert & gate
#pragma once

#include "linear_exec.hpp"
#include "../core/metal_ctx.hpp"
#include "../core/quant_kind.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mi::blocks {

struct MoeExpertAddrHost {
    uint64_t w   = 0u;
    uint64_t s   = 0u;
    uint64_t b   = 0u;
    uint64_t pad = 0u;
};
static_assert(sizeof(MoeExpertAddrHost) == 32u);

struct MoeLayerWeights {
    MatRef    router;                                     // [E, D] router projection (any QuantKind)
    QuantKind gu_quant   = QuantKind::Q4_G64_MLX;         // gate/up expert QuantKind
    QuantKind down_quant = QuantKind::Q4_G64_MLX;         // down expert QuantKind (may differ in GGUF Q4_K_M!)
    uint32_t  num_experts    = 0u;
    uint32_t  top_k          = 0u;
    uint32_t  hidden_size    = 0u;
    uint32_t  moe_inter_size = 0u;
    uint8_t   router_kind    = 0u;                        // 0 = SoftmaxTopK, 1 = SigmoidTopK
    bool      norm_topk_prob = true;

    // Quant metadata shared across experts for gate/up and down projections
    uint32_t  gu_row_bytes     = 0u;
    uint32_t  gu_group_size    = 64u;
    uint32_t  gu_scale_block_n = 0u;
    uint8_t   gu_scale_dtype   = 3u;

    uint32_t  dn_row_bytes     = 0u;
    uint32_t  dn_group_size    = 64u;
    uint32_t  dn_scale_block_n = 0u;
    uint8_t   dn_scale_dtype   = 3u;

    // GPU tables of E MoeExpertAddrHost entries each (zero-copy pointers into backing_bufs)
    id        buf_gate_addrs = nil;
    id        buf_up_addrs   = nil;
    id        buf_down_addrs = nil;

    // Unique Metal buffers referenced by the address tables (passed to [enc useResources:...])
    std::vector<id> backing_bufs;

    // Optional always-on shared expert + optional scalar sigmoid shared gate ([1, D])
    bool      has_shared      = false;
    bool      has_shared_gate = false;
    MatRef    sh_gate;
    MatRef    sh_up;
    MatRef    sh_down;
    MatRef    sh_router; // [1, D]

    bool valid() const noexcept {
        return router.valid() && num_experts > 0u && top_k > 0u &&
               hidden_size > 0u && moe_inter_size > 0u &&
               buf_gate_addrs != nil && buf_up_addrs != nil && buf_down_addrs != nil;
    }
};

class MoeExec {
public:
    static constexpr uint32_t kMaxExperts = 1024u;
    static constexpr uint32_t kMaxTopK    = 32u;
    static constexpr uint32_t kMaxChunkM  = 256u;

    MoeExec() = default;
    ~MoeExec() = default;

    void init(MetalContext& ctx,
              uint32_t max_E,
              uint32_t max_K,
              uint32_t max_D,
              uint32_t max_I,
              const std::vector<QuantKind>& quant_kinds);

    bool initialized() const noexcept { return dev_ != nil && lib_ != nil; }

    // Helper: build MoeExpertAddrHost GPU buffer from E MatRefs (unstacked per-expert 2D or sliced).
    // Automatically registers all unique backing MTLBuffers into `backing_bufs_out`.
    id build_addr_table_from_mats(const std::vector<MatRef>& experts,
                                  std::vector<id>& backing_bufs_out) const;

    // Helper: build MoeExpertAddrHost GPU buffer from a stacked 3D weight tensor (GGUF or MLX switch_mlp).
    id build_addr_table_stacked(const TensorView& w, size_t w_expert_stride,
                                const TensorView& s, size_t s_expert_stride,
                                const TensorView& b, size_t b_expert_stride,
                                uint32_t num_experts,
                                std::vector<id>& backing_bufs_out) const;

    // Encode full sparse MoE (+ optional shared expert & shared gate):
    //   y_f32 [M, D] = (add_res ? y_f32 : 0) + MoE(x_f16 [M, D]) (+ shared_gate * SharedMLP(x_f16))
    // Set skip_shared=true when the shared expert is executed concurrently on ANE.
    // Automatically sub-chunks M > kMaxChunkM and lazily allocates grouped scratch on M > 8.
    void encode(id enc,
                const LinearExec& lin_exec,
                const MoeLayerWeights& lw,
                id x_f16, size_t x_off_bytes,
                id y_f32, size_t y_off_bytes,
                uint32_t M,
                bool add_res,
                id scratch_sh_gate_f32 = nil,
                id scratch_sh_up_f32   = nil,
                id scratch_sh_mid_f16  = nil,
                id scratch_sh_out_f32  = nil,
                bool skip_shared       = false) const;

    // Apply sigmoid(sh_router(x_f16)) * sh_out_f32 and accumulate into y_f32 (chunked by kMaxChunkM).
    // Used to merge an ANE-computed shared expert into the GPU-computed routed MoE output.
    void encode_add_gated_shared(id enc,
                                 const LinearExec& lin_exec,
                                 const MoeLayerWeights& lw,
                                 id x_f16, size_t x_off_bytes,
                                 id sh_out_f32, size_t sh_off_bytes,
                                 id y_f32, size_t y_off_bytes,
                                 uint32_t M) const;

private:
    struct QuantPsoSet {
        id swiglu_m1      = nil;
        id down_m1        = nil;
        id swiglu_grouped = nil;
        id down_grouped   = nil;
    };

    struct Cache;
    const QuantPsoSet& resolve_quant_psos(QuantKind qk) const;
    void ensure_grouped_scratch(uint32_t chunk_m) const;

    id dev_ = nil;
    id lib_ = nil;
    id buf_dummy_ = nil;

    id pso_topk_        = nil;
    id pso_bucket_sort_ = nil;
    id pso_reduce_      = nil;
    id pso_add_shared_  = nil;

    uint32_t max_E_ = 0u;
    uint32_t max_K_ = 0u;
    uint32_t max_D_ = 0u;
    uint32_t max_I_ = 0u;

    // Always-present decode scratch (sized for kMaxChunkM for router/topk/mid_f16)
    id buf_router_f32_  = nil; // [kMaxChunkM, max_E]
    id buf_topk_ids_    = nil; // [kMaxChunkM, max_K] uint32
    id buf_topk_wts_    = nil; // [kMaxChunkM, max_K] float32
    id buf_mid_f16_     = nil; // [kMaxChunkM * max_K, max_I] half
    id buf_sh_logit_    = nil; // [kMaxChunkM] float32

    // Lazily allocated on first M > 8 prefill chunk
    mutable id       buf_sorted_slots_   = nil;
    mutable id       buf_slot_to_sorted_ = nil;
    mutable id       buf_work_items_     = nil;
    mutable id       buf_item_count_     = nil;
    mutable id       buf_slots_f32_      = nil;
    mutable uint32_t grouped_cap_m_      = 0u;

    std::shared_ptr<Cache> cache_;
};

} // namespace mi::blocks
