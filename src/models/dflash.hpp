#pragma once

#include "metal_ctx.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mi {

struct DFlashMmapOwner;

struct DFlashConfig {
    int num_layers = 5;
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int num_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;
    int vocab_size = 248320;
    int sliding_window = 2048;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    int block_size = 8;          // 1 anchor + (block_size - 1) MASK tokens
    int mask_token_id = 248070;
    int conv_group_size = 16;
    int conv_kernel_size = 2;
    int selector_rank = 256;
    int selector_top_k = 16;
    bool is_causal = false;
    std::vector<int> target_layer_ids; // 0-indexed target layer IDs, e.g. {5, 19, 33, 47, 61}
};

// MLX Q4_AFFINE_G64 weight layout, as read by the Q4 kernels in common.metal:
//   w: DType::U32  [out_dim, in_dim / 8]  (eight 4-bit unsigned values per uint32)
//   s: DType::BF16 [out_dim, in_dim / 64] (one scale per group of 64)
//   b: DType::BF16 [out_dim, in_dim / 64] (one bias per group of 64)
struct DFlashQ4Weight {
    TensorView w;
    TensorView s;
    TensorView b;
    TensorView tile;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
};

struct DFlashLayerWeights {
    // FP16 (half, DType::F16) Metal buffers
    TensorView input_layernorm;          // F16 [hidden_size]
    TensorView post_attention_layernorm; // F16 [hidden_size]
    TensorView q_norm;                   // F16 [head_dim]
    TensorView k_norm;                   // F16 [head_dim]
    TensorView attn_base_kernel;         // F16 [2, 2, hidden_size] (stage, tap, ch)
    TensorView mlp_base_kernel;          // F16 [2, 2, hidden_size] (stage, tap, ch)

    // Q4_AFFINE_G64 weights: mapped from a native MLX Q4 checkpoint, or quantized from BF16/F16/F32
    DFlashQ4Weight attn_kernel_proj;     // Q4_g64 [2 * conv_kernel_size * (H / conv_group_size), H] = [1280, 5120]
    DFlashQ4Weight mlp_kernel_proj;      // Q4_g64 [1280, 5120]
    DFlashQ4Weight q_proj;               // Q4_g64 [num_heads * head_dim, H] = [4096, 5120]
    DFlashQ4Weight k_proj;               // Q4_g64 [num_kv_heads * head_dim, H] = [1024, 5120]
    DFlashQ4Weight v_proj;               // Q4_g64 [num_kv_heads * head_dim, H] = [1024, 5120]
    DFlashQ4Weight o_proj;               // Q4_g64 [H, num_heads * head_dim] = [5120, 4096]
    DFlashQ4Weight gate_proj;            // Q4_g64 [intermediate_size, H]
    DFlashQ4Weight up_proj;              // Q4_g64 [intermediate_size, H]
    DFlashQ4Weight down_proj;            // Q4_g64 [H, intermediate_size]
};

struct DFlashGpuLmHeadArgs {
    id       x_f16_buf       = nil; // half [P, H] (e.g. buf_df_x_)
    size_t   x_f16_off       = 0;
    id       row_map_buf     = nil; // optional uint32 [v_eff]; nil -> contiguous [0..v_eff-1]
    size_t   row_map_off     = 0;
    id       logits_buf      = nil; // float [P, v_eff] scratch for encode_lmhead_topk_fast only (e.g. buf_mtp_logits_)
    size_t   logits_off      = 0;
    id       part_cands_buf  = nil; // LogitCand [P, max_part_chunks, top_k] (e.g. buf_df_topk_part_)
    size_t   part_cands_off  = 0;
    id       out_cands_buf   = nil; // LogitCand [P, top_k] (e.g. buf_df_topk_out_)
    size_t   out_cands_off   = 0;
    uint32_t num_rows        = 0;   // 0 -> cfg.block_size - 1
    uint32_t v_eff           = 0;   // 0 -> cfg.vocab_size; larger values are clamped to it
    uint32_t max_part_chunks = 256; // capacity of part_cands_buf per row, in lists of top_k
    uint32_t top_k           = 0;   // 0 -> cfg.selector_top_k; valid range 1..32
};

struct DFlashGpuSelectArgs {
    id       topk_cands_buf      = nil; // LogitCand [P, K] (output of dflash_lmhead_topk16_p2)
    size_t   topk_cands_off      = 0;
    id       sel_h_f16_buf       = nil; // half [P, R] (output of dflash_hidden_proj_f16)
    size_t   sel_h_f16_off       = 0;
    id       out_token_ids_buf   = nil; // int [P] or [P+1] when write_anchor_at_0=true
    size_t   out_token_ids_off   = 0;
    id       out_draft_dists_buf = nil; // optional DraftDist [P] (written iff non-nil)
    size_t   out_draft_dists_off = 0;
    id       seen_mask_buf       = nil; // optional packed uint32 SeenBitset [(seen_mask_len + 31) / 32]
    size_t   seen_mask_off       = 0;
    uint32_t seen_mask_len       = 0;   // vocab size (in bits) covered by seen_mask_buf
    int      anchor_token        = 0;
    bool     sampled             = false;
    bool     write_anchor_at_0   = true;
    float    temperature         = 0.0f;
    uint64_t seed                = 0;
    int      top_k               = 0;
    float    top_p               = 1.0f;
    float    repeat_penalty      = 1.0f;
    float    presence_penalty    = 0.0f;
    uint32_t cand_k              = 0u;  // candidates per row in topk_cands_buf; 0 -> cfg.selector_top_k
};

// Specialized offline Metal pipelines for a loaded DFlashEngine (from embedded dflash_m30.metallib).
struct DFlashPipelines {
    uint32_t fc_sk = 2u;
    uint32_t down_sk = 2u;

    id rmsnorm          = nil; // dflash_rmsnorm_f16
    id rms_apply        = nil; // dflash_rmsnorm_apply_f16
    id sk_sq_fc         = nil; // dflash_sk_reduce_sq_p1 (SK = fc_sk)
    id sk_sq_2          = nil; // dflash_sk_reduce_sq_p1 (SK = 2)
    id sk_conv_add      = nil; // dflash_sk_reduce_conv_fin_add_p1 (SK = down_sk)
    id sk_rmsnorm_fc    = nil; // dflash_sk_reduce_rmsnorm_f16 (SK = fc_sk)
    id sk_rmsnorm_2     = nil; // dflash_sk_reduce_rmsnorm_f16 (SK = 2)
    id conv_prep        = nil; // dflash_conv_prepare_f16
    id conv_fin_norm    = nil; // dflash_conv_finish_add_rmsnorm_f16
    id sk_conv_fin_norm = nil; // dflash_sk_reduce_conv_fin_norm_f16 (SK = down_sk)
    id qkv_prep         = nil; // dflash_qkv_prep
    id kv_write         = nil; // dflash_context_kv_write
    id capture          = nil; // dflash_capture_hidden (FP32 -> FP16)
    id capture_f16      = nil; // dflash_capture_hidden_f16 (FP16 -> FP16)
    id hidden_proj      = nil; // dflash_hidden_proj_f16
    id topk_p2          = nil; // dflash_lmhead_topk16_p2
    id kp_conv          = nil; // dflash_kernel_proj_conv_prep_f16
    id qkv_fused        = nil; // dflash_qkv_fused_q4_f16x (Q+K+V)
    id kv_fused         = nil; // dflash_qkv_fused_q4_f16x (K+V only)
    id oproj_conv       = nil; // dflash_o_proj_conv_fin_add_f16x
    id lmh_topk_p1      = nil; // dflash_lmhead_q4_topk16_p1
    id attn_p1          = nil; // dflash_attn_p1 (bidir or causal)
    id attn_p2          = nil; // dflash_attn_p2
    id lmh_q4           = nil; // dflash_lmhead_q4_f16x
    id topk_p1_idx      = nil; // dflash_lmhead_topk16_p1_indexed
    id cand_select      = nil; // dflash_candidate_select
};

class DFlashEngine {
public:
    DFlashEngine(MetalContext& ctx, const std::string& dflash_dir);
    ~DFlashEngine();

    DFlashEngine(const DFlashEngine&) = delete;
    DFlashEngine& operator=(const DFlashEngine&) = delete;

    bool ready() const { return ready_; }
    const DFlashConfig& config() const { return cfg_; }

    // Global weights
    const DFlashQ4Weight& fc() const { return fc_; }                              // Q4_g64 [H, num_target * H]
    const TensorView& hidden_norm() const { return hidden_norm_; }                // F16 [H]
    const TensorView& norm() const { return norm_; }                              // F16 [H]
    const TensorView& selector_hidden_proj() const { return sel_hidden_proj_; }   // F16 [selector_rank, H]
    const DFlashLayerWeights& layer(int i) const { return layers_[static_cast<size_t>(i)]; }

    // Codebooks as no-copy Metal buffers over the checkpoint mmap. encode_candidate_select requires them.
    bool has_gpu_codebooks() const { return pred_cb_tv_.buffer != nil && succ_cb_tv_.buffer != nil; }
    const TensorView& pred_codebook() const { return pred_cb_tv_; }               // BF16 [V, R]
    const TensorView& succ_codebook() const { return succ_cb_tv_; }               // BF16 [V, R]
    size_t gpu_codebook_bytes() const { return pred_cb_tv_.nbytes + succ_cb_tv_.nbytes; }

    // Returns the capture slot, 0..target_layer_ids.size()-1, or -1 if target_layer_idx is not captured.
    int target_capture_slot(int target_layer_idx) const;

    size_t gpu_weight_bytes() const { return gpu_weight_bytes_; }
    double load_time_ms() const { return load_time_ms_; }
    uint64_t fingerprint() const { return fingerprint_; }
    bool has_tiled_mlp() const noexcept { return has_tiled_mlp_; }

    // Builds all AIR-specialized pipelines from the embedded dflash_m30.metallib (backed by MTLBinaryArchive).
    // sel_top_k == 0 uses cfg.selector_top_k (clamped to 1..32).
    DFlashPipelines build_pipelines(MetalContext& ctx,
                                    const TensorView& lm_head_w,
                                    const TensorView& lm_head_s,
                                    const TensorView& lm_head_b,
                                    uint32_t sel_top_k = 0u,
                                    uint32_t lm_head_qscheme = 0u) const;

    // GPU encode helpers. Each appends dispatches to the caller's compute encoder and does not wait on the GPU.
    static uint32_t recommended_lmhead_tgs(uint32_t v_eff, uint32_t top_k,
                                           uint32_t max_part_chunks = 256u, int gpu_cores = 16);

    // Bytes of part_sq scratch: one float per row and 32-column tile. The caller may pass buf_df_o_ for it.
    static size_t part_sq_bytes(uint32_t max_rows, uint32_t hidden_size) {
        return static_cast<size_t>(max_rows) * ((static_cast<size_t>(hidden_size) + 31u) >> 5) * sizeof(float);
    }

    // Fused kernel_projection (Q4_g64 [4*G, H]) and stage-0 conv prepare. Writes dyn [M, 4*G] and y [M, H].
    //   Requires M <= 8 and conv_kernel_size == 2.
    //   pso_kp_conv: pipeline("dflash", "dflash_kernel_proj_conv_prep_f16")
    void encode_kernel_proj_conv_prep(id enc,
                                      id pso_kp_conv,
                                      const DFlashQ4Weight& kernel_proj,
                                      const TensorView& base_kernel,
                                      id x_f16_buf, size_t x_f16_off,
                                      id dyn_f32_buf, size_t dyn_f32_off,
                                      id y_f16_buf, size_t y_f16_off,
                                      uint32_t M) const;

    // Q, K and V projections (Q4_g64) in one grid. Pass q_proj == nullptr to project K and V only.
    //   pso_qkv_fused: pipeline("dflash", "dflash_qkv_fused_q4_f16x")
    void encode_qkv_fused(id enc,
                          id pso_qkv_fused,
                          const DFlashQ4Weight* q_proj,
                          const DFlashQ4Weight& k_proj,
                          const DFlashQ4Weight& v_proj,
                          id x_f16_buf, size_t x_f16_off,
                          id yq_f32_buf, size_t yq_off,
                          id yk_f32_buf, size_t yk_off,
                          id yv_f32_buf, size_t yv_off,
                          uint32_t M,
                          bool trailing_barrier = true) const;

    // Fused o_proj, stage-1 attn_conv finish and residual add into h, then RMSNorm of rows norm_row_start..M-1
    //   into y. part_sq_buf needs part_sq_bytes(M, H) bytes and may be buf_df_o_.
    //   pso_oproj_conv: pipeline("dflash", "dflash_o_proj_conv_fin_add_f16x")
    //   pso_norm_apply: pipeline("dflash", "dflash_rmsnorm_apply_f16")
    void encode_o_proj_conv_fin_norm(id enc,
                                     id pso_oproj_conv,
                                     id pso_norm_apply,
                                     const DFlashQ4Weight& o_proj,
                                     const TensorView& base_kernel,
                                     const TensorView& next_norm_w,
                                     id attn_out_f16_buf, size_t attn_out_off,
                                     id dyn_f32_buf, size_t dyn_off,
                                     id h_f32_buf, size_t h_off,
                                     id part_sq_buf, size_t part_sq_off,
                                     id y_f16_buf, size_t y_off,
                                     uint32_t M,
                                     uint32_t norm_row_start = 0u) const;

    // Split-K reduce of part_y [sk, M, H], mlp_conv finish and residual add into h, then RMSNorm as above.
    //   pso_sk_conv:    pipeline("dflash", "dflash_sk_reduce_conv_fin_add_p1")
    //   pso_norm_apply: pipeline("dflash", "dflash_rmsnorm_apply_f16")
    void encode_sk_reduce_conv_fin_norm(id enc,
                                        id pso_sk_conv,
                                        id pso_norm_apply,
                                        const TensorView& base_kernel,
                                        const TensorView& next_norm_w,
                                        id part_y_buf, size_t part_y_off,
                                        id dyn_f32_buf, size_t dyn_off,
                                        id h_f32_buf, size_t h_off,
                                        id part_sq_buf, size_t part_sq_off,
                                        id y_f16_buf, size_t y_off,
                                        uint32_t M,
                                        uint32_t sk,
                                        uint32_t norm_row_start = 0u) const;

    // Split-K reduce of part_y [sk, M, H] into tmp_h, then RMSNorm into y. Used for the fc context commit.
    //   pso_sk_sq:      pipeline("dflash", "dflash_sk_reduce_sq_p1")
    //   pso_norm_apply: pipeline("dflash", "dflash_rmsnorm_apply_f16")
    void encode_sk_reduce_rmsnorm(id enc,
                                  id pso_sk_sq,
                                  id pso_norm_apply,
                                  const TensorView& norm_w,
                                  id part_y_buf, size_t part_y_off,
                                  id tmp_h_f32_buf, size_t tmp_h_off,
                                  id part_sq_buf, size_t part_sq_off,
                                  id y_f16_buf, size_t y_off,
                                  uint32_t M,
                                  uint32_t sk) const;

    // Q4_g64 lm_head over v_eff rows (or a row_map) into args.logits_buf, then two-pass top-K. M <= 8, K <= 32.
    //   pso_lmhead_q4:       pipeline("dflash", "dflash_lmhead_q4_f16x")
    //   pso_topk_p1_indexed: pipeline("dflash", "dflash_lmhead_topk16_p1_indexed")
    //   pso_topk_p2:         pipeline("dflash", "dflash_lmhead_topk16_p2")
    void encode_lmhead_topk_fast(id enc,
                                 id pso_lmhead_q4,
                                 id pso_topk_p1_indexed,
                                 id pso_topk_p2,
                                 const TensorView& lm_w,
                                 const TensorView& lm_s,
                                 const TensorView& lm_b,
                                 const DFlashGpuLmHeadArgs& args) const;

    // Fused Q4_g64 lm_head and top-K pass 1 over v_eff rows (or a row_map), then pass 2. Ignores logits_buf.
    //   pso_q4_topk_p1: pipeline("dflash", "dflash_lmhead_q4_topk16_p1")
    //   pso_topk_p2:    pipeline("dflash", "dflash_lmhead_topk16_p2")
    void encode_lmhead_topk(id enc,
                            id pso_q4_topk_p1,
                            id pso_topk_p2,
                            const TensorView& lm_w,
                            const TensorView& lm_s,
                            const TensorView& lm_b,
                            const DFlashGpuLmHeadArgs& args,
                            int gpu_cores = 16) const;

    // CandidateSelector on the GPU, greedy or sampled. Requires has_gpu_codebooks().
    //   pso_select: pipeline("dflash", "dflash_candidate_select")
    void encode_candidate_select(id enc,
                                 id pso_select,
                                 const DFlashGpuSelectArgs& args,
                                 bool trailing_barrier = true) const;

    // Greedy CandidateSelector on the CPU (NEON). Reads the codebooks through the checkpoint mmap.
    //   n_pos = config().block_size - 1 (7 proposal positions), topk = cand_k, or config().selector_top_k if 0.
    //   topk_cands: flat [n_pos * topk] LogitCand{val = unary_logit, id = token_id}.
    //   sel_h_f16:  flat [n_pos * selector_rank] FP16 (uint16_t) from dflash_hidden_proj_f16.
    //   out_draft_ids: [n_pos] selected draft token IDs.
    void select_greedy(int anchor_token,
                       const LogitCand* topk_cands,
                       const uint16_t* sel_h_f16,
                       int* out_draft_ids,
                       float repeat_penalty = 1.0f,
                       float presence_penalty = 0.0f,
                       const uint32_t* seen_bitset = nullptr,
                       size_t seen_bitset_bits = 0,
                       int cand_k = 0) const;

    // Sampled CandidateSelector on the CPU (greedy when temperature <= 0):
    //   Samples n_pos draft tokens autoregressively from softmax(score / (0.85 * temperature)) over each
    //   row's top_k candidates, truncated by top_p. Writes out_draft_ids[0..n_pos-1] and, if non-null,
    //   out_draft_dists[0..n_pos-1] with the proposal probabilities q(x) for
    //   Sampler::sample_or_accept_draft_dist().
    void select_sampled(int anchor_token,
                        const LogitCand* topk_cands,
                        const uint16_t* sel_h_f16,
                        float temperature,
                        uint64_t seed,
                        int* out_draft_ids,
                        DraftDist* out_draft_dists = nullptr,
                        int top_k = 0,
                        float top_p = 1.0f,
                        float repeat_penalty = 1.0f,
                        float presence_penalty = 0.0f,
                        const uint32_t* seen_bitset = nullptr,
                        size_t seen_bitset_bits = 0,
                        int cand_k = 0) const;

private:
    bool ready_ = false;
    DFlashConfig cfg_;
    std::vector<int> target_slot_lut_; // [max_target_layer + 1] -> capture slot or -1

    // Metal buffers that back the Q4 weights:
    //   - native MLX Q4 checkpoint: q4_sub_bufs_ (no-copy sub-ranges of shard_mmaps_)
    //   - BF16/F16/F32 checkpoint with a disk cache: buf_q4_arena_ (no-copy over q4_mmap_)
    //   - fallback when the cache cannot be written: buf_q4_arena_ (in-memory alloc_shared)
    id buf_q4_arena_ = nil;
    std::vector<id> q4_sub_bufs_;
    std::vector<id> cb_sub_bufs_; // no-copy Metal buffers over shard_mmaps_ for pred_cb and succ_cb
    id buf_f16_arena_ = nil;
    id buf_dummy_ = nil; // sizeof(DraftDist) placeholder bound for nil optional buffers (for MTL_DEBUG_LAYER=1)
    size_t gpu_weight_bytes_ = 0;
    double load_time_ms_ = 0.0;

    DFlashQ4Weight fc_;
    TensorView hidden_norm_;
    TensorView norm_;
    TensorView sel_hidden_proj_;
    TensorView pred_cb_tv_;
    TensorView succ_cb_tv_;
    std::vector<DFlashLayerWeights> layers_;

    // mmap owners. The deallocator block of each no-copy MTLBuffer holds a reference, so ::munmap
    // cannot run while a buffer or an in-flight command buffer still uses the pages.
    std::vector<std::shared_ptr<DFlashMmapOwner>> shard_mmaps_;
    // Read-only mmap of the cached Q4 arena (default ~/.cache/mometal/dflash/*.q4bin), when one is in use.
    std::shared_ptr<DFlashMmapOwner> q4_mmap_;
    const uint8_t* pred_cb_bytes_ = nullptr; // [vocab_size, selector_rank] BF16, may be unaligned
    const uint8_t* succ_cb_bytes_ = nullptr; // [vocab_size, selector_rank] BF16, may be unaligned
    uint64_t fingerprint_ = 0;
    bool has_tiled_mlp_ = false;
};

} // namespace mi
