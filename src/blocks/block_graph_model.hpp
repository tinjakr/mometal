#pragma once

// Unified declarative BlockGraphModel engine: executes any BlockPlan architecture
// (Llama, Mistral, Mixtral, Qwen2/2-MoE, Qwen3/3-MoE/3.5-MoE/3.8, Gemma2/3, Liquid LFM3)
// from Safetensors (MLX Q4/Q6/Q8, FP8, MXFP4, HF BF16/F16/F32) or GGUF v2/v3
// (single or multi-part shards) over shared LinearExec, AttnExec, GdnExec, MoeExec,
// TileQ4Cache, 32-slab 1M RadixKvPool, COW RAM snapshots, and MICACHE3 disk checkpoints.

#include "attn_exec.hpp"
#include "exec/step_runner.hpp"
#include "block_plan.hpp"
#include "gdn_exec.hpp"
#include "linear_exec.hpp"
#include "moe_exec.hpp"
#include "../ane/ane_split.hpp"
#include "../core/fast_lmhead_cache.hpp"
#include "../core/gguf.hpp"
#include "../core/gguf_store.hpp"
#include "../core/metal_arena.hpp"
#include "../core/metal_ctx.hpp"
#include "../core/model.hpp"
#include "../core/radix_kv.hpp"
#include "../core/safetensors.hpp"
#include "../core/sampler.hpp"
#include "../core/suffix_cache.hpp"
#include "../core/tile_cache.hpp"
#include "../core/vision.hpp"
#include "../core/wide_dag.hpp"
#include "../models/dflash.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mi::blocks {

struct BlockGraphConfig {
    int max_seq_len = 0;
    int kv_bits = 0;
    const GgufFile* preloaded_gguf = nullptr;
    bool allow_lossy_q4 = false;
    bool enable_pld = true;
    int sparse_kv_budget = 0;
    std::string fast_lmhead_mode = "auto"; // "auto", "off", "slc_q2", "slc_q4", "hq_q2", "hq_q4"
    std::string fast_lmhead_cache_dir;     // optional override (primarily for tests)
    std::string ane_dir = "off";           // "off", "none", "auto", or custom dir
    int ane_rows = 256;
    int ane_split_inter = -2;              // -2 = policy auto, -1 = forced auto, 0 = off, >0 = explicit I_ane
    std::string ane_cal_cache_file;        // optional calibration cache JSON path override (primarily for tests)
    std::string dflash_dir = "off";        // "off", "none", "auto", or custom DFlash 2 checkpoint directory
    bool dflash_explicit = false;
};

class BlockGraphModel final : public Model {
public:
    BlockGraphModel(MetalContext& ctx,
                    const std::string& model_path,
                    BlockPlan plan,
                    const BlockGraphConfig& cfg);
    BlockGraphModel(MetalContext& ctx,
                    const std::string& model_path,
                    BlockPlan plan,
                    int max_seq_len = 0,
                    int kv_bits = 0,
                    const GgufFile* preloaded_gguf = nullptr,
                    bool allow_lossy_q4 = false);
    ~BlockGraphModel() override;

    // Gate 2 diagnostics (used by benchmarks and verification tests)
    uint64_t quest_sparse_dispatches() const noexcept { return quest_dispatches_; }
    void reset_quest_sparse_dispatches() noexcept { quest_dispatches_ = 0u; }
    bool has_fast_lmhead() const noexcept {
        return fast_lmhead_mode_ != FastLmHeadMode::Off && fast_lmhead_cache_.ready() && fast_lmhead_enc_.ready();
    }
    FastLmHeadMode fast_lmhead_mode() const noexcept { return fast_lmhead_mode_; }
    uint64_t fast_lmhead_calls() const noexcept { return fast_lmhead_calls_; }
    void reset_fast_lmhead_calls() noexcept { fast_lmhead_calls_ = 0u; }
    uint64_t wide_dag_tree_rounds() const noexcept { return wide_dag_tree_rounds_; }
    void reset_wide_dag_tree_rounds() noexcept { wide_dag_tree_rounds_ = 0u; }
    const AneSplitCalResult& ane_calibration_result() const noexcept { return ane_cal_result_; }
    bool has_dflash() const noexcept { return dflash_loaded_ && dflash_ != nullptr; }
    uint64_t dflash_rounds() const noexcept { return dflash_rounds_; }
    uint64_t dflash_tree_rounds() const noexcept { return dflash_tree_rounds_; }
    uint64_t dflash_accepted_tokens() const noexcept { return dflash_accepted_tokens_; }
    void reset_dflash_counters() noexcept {
        dflash_rounds_ = 0u;
        dflash_tree_rounds_ = 0u;
        dflash_accepted_tokens_ = 0u;
    }

    // Genuine Apple Neural Engine offload telemetry and runtime toggle (Move 1 Dynamic-INT8 FWHT ANE-Split)
    bool has_ane() const noexcept override { return ane_split_ != nullptr && ane_split_->ready(); }
    int preferred_prefill_chunk_tokens() const noexcept override {
        if (ane_enabled_ && has_ane()) {
            if (can_ane_2half_) {
                return std::min(chunk_size_, 2 * ane_split_->block_rows());
            }
            if (ane_split_->has_wide_prefill()) {
                return std::min(chunk_size_, ane_split_->wide_block_rows());
            }
            return std::min(chunk_size_, ane_split_->block_rows());
        }
        return chunk_size_;
    }
    void set_ane_enabled(bool enabled) noexcept override { ane_enabled_ = enabled; }
    uint64_t ane_offload_calls() const noexcept override {
        return ane_split_ ? ane_split_->offload_calls() : 0ull;
    }
    uint64_t ane_offload_tokens() const noexcept override {
        return ane_split_ ? ane_split_->offload_tokens() : 0ull;
    }
    void reset_ane_offload_counters() noexcept override {
        if (ane_split_) ane_split_->reset_offload_counters();
    }

    const ModelInfo& info() const override { return info_; }
    const BlockPlan& plan() const noexcept { return plan_; }

    void reset() override;
    bool rewind_to(int target_pos) override;
    int position() const override { return seqs_[kDefaultSeq].pos; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr,
                         StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    // Vision / multimodal input (Gate 3: QwenVisionTower + 3D MRoPE)
    bool has_vision() const override { return vision_ != nullptr && vision_->ready(); }
    int image_token_id() const override { return plan_.has_vision ? plan_.image_token_id : -1; }
    EncodedImage encode_image_url(const std::string& url) override;
    int count_image_tokens_url(const std::string& url) const override;
    IngestedFrameResult ingest_raw_frame_pair(const RawFramePairSpec& spec) override;
    const float* forward_multimodal(const int* tokens, int n_tokens,
                                    const std::vector<EncodedImage>& images,
                                    int* out_argmax = nullptr, StepStats* stats = nullptr) override;

    // Universal DFlash 2 + SuffixCache Speculative Decoding (Gate 2/3/4/5)
    spec::SpecCapabilities spec_capabilities() const override {
        return spec::SpecCapabilities{
            .supports_tree_gdn = (num_conv_layers_ == 0 && (num_gdn_layers_ == 0 || gdn_exec_.has_tree_wy())),
            .supports_dflash2  = dflash_loaded_,
            .supports_mtp      = false,
            .supports_pld      = pld_enabled_,
        };
    }
    bool has_mtp() const override { return dflash_loaded_ || pld_enabled_; }
    int mtp_depth() const override {
        if (dflash_loaded_ && dflash_) {
            return std::max(dflash_->config().block_size - 1, pld_enabled_ ? 16 : 0);
        }
        return pld_enabled_ ? 16 : 0;
    }
    bool supports_mtp_sampled() const override { return dflash_loaded_ || pld_enabled_; }
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }
    void add_suffix_corpus(const int* tokens, int n_tokens) override;
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens,
                             StepStats* stats = nullptr) override;
    bool supports_seq_mtp(SeqId seq) const override {
        if (!valid_active_seq(seq)) return false;
        return dflash_loaded_ || pld_enabled_;
    }
    bool supports_seq_mtp_sampled(SeqId seq) const override {
        if (!valid_active_seq(seq)) return false;
        return dflash_loaded_ || pld_enabled_;
    }
    void forward_seq_mtp_greedy(SeqId seq, int anchor_token, std::vector<int>& out_tokens,
                                StepStats* stats = nullptr) override;
    void forward_seq_mtp_sampled(SeqId seq, int anchor_token, Sampler& sampler, std::vector<int>& out_tokens,
                                 StepStats* stats = nullptr) override;

    // Multi-sequence continuous batching & COW shared-prefix tree decoding
    static constexpr int kMaxBatchSeqs  = 16;
    static constexpr int kTotalSeqSlots = kMaxBatchSeqs + 1; // slot 0 = kDefaultSeq, slots 1..16 = alloc_seq/fork_seq

    bool supports_batched_decode() const override { return true; }
    int max_batch_seqs() const override { return kMaxBatchSeqs; }
    SeqId alloc_seq() override;
    SeqId fork_seq(SeqId src_seq) override;
    void free_seq(SeqId seq) override;
    void reset_seq(SeqId seq) override;
    int seq_position(SeqId seq) const override;
    bool rewind_seq(SeqId seq, int target_pos) override;
    int attach_cached_prefix(SeqId seq, const std::vector<int>& tokens, bool allow_exact = false) override;
    bool save_seq_ram_snapshot(SeqId seq, const std::vector<int>& tokens, int pin_priority = 0) override;
    const float* prefill_seq_chunk(SeqId seq, const int* tokens, int n_tokens,
                                   bool compute_logits, int* out_argmax = nullptr,
                                   StepStats* stats = nullptr) override;
    const float* forward_batch_decode(const SeqId* seqs, const int* tokens, int B,
                                      bool want_logits, int* out_argmax = nullptr,
                                      StepStats* stats = nullptr) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override;
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                            const std::vector<uint64_t>& image_hashes) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                              std::vector<uint64_t>& out_image_hashes) override;

    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;
    size_t service_memory_pressure(MemoryPressureLevel lvl) override;
    uint64_t state_byte_budget() const noexcept override;
    uint64_t kv_bytes_per_token() const noexcept override;

    void keep_warm() override;
    void set_prefill_cancel_check(std::function<bool()> fn) override { prefill_cancel_fn_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return prefill_cancelled_; }

private:
    enum class EmbedMode : uint8_t {
        CPU_MLX_Q4    = 0,
        CPU_GGUF      = 1,
        CPU_DENSE     = 2,
        GPU_MLX_Q4    = 3,
        CPU_MLX_QUANT = 4
    };

    struct LayerWeights {
        LayerPlan plan;

        TensorView pre_mixer_norm;
        TensorView post_mixer_norm;
        TensorView pre_mlp_norm;
        TensorView post_mlp_norm;

        // Short depthwise conv1d
        Q4MatRef   conv_in_proj;
        Q4MatRef   conv_out_proj;
        TensorView conv_weight;
        TensorView conv_bias;

        // GatedDeltaNet (GDN) linear attention (Gate 3)
        Q4MatRef   gdn_in_qkv;
        Q4MatRef   gdn_in_z;
        Q4MatRef   gdn_in_a;
        Q4MatRef   gdn_in_b;
        Q4MatRef   gdn_out_proj;
        TensorView gdn_conv1d_w;
        TensorView gdn_a_log;
        TensorView gdn_dt_bias;
        TensorView gdn_norm;

        // Attention
        Q4MatRef   q_proj;
        Q4MatRef   k_proj;
        Q4MatRef   v_proj;
        Q4MatRef   o_proj;
        Q4MatRef   attn_gate_proj;
        TensorView q_bias;
        TensorView k_bias;
        TensorView v_bias;
        TensorView o_bias;
        TensorView q_norm;
        TensorView k_norm;

        // Dense MLP (SwiGLU or GeGLU) or Sparse MoE (Gate 3)
        Q4MatRef mlp_gate;
        Q4MatRef mlp_up;
        Q4MatRef mlp_down;
        MoeLayerWeights moe;
    };

    struct alignas(8) KvSlabTableHost {
        uint64_t k_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t v_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t ks_slab[RadixKvPool::MAX_SLABS] = {};
        uint64_t vs_slab[RadixKvPool::MAX_SLABS] = {};
    };

    struct LayerState {
        id conv_state = nil; // private f32 [kTotalSeqSlots, conv_slot_stride_f32] (conv layers only)
        size_t conv_state_bytes = 0u;        // active bytes for 1 slot: (conv_L - 1) * D * sizeof(float)
        size_t conv_slot_stride_f32 = 0u;    // 64-aligned float stride per slot (>= 256B aligned)
        size_t conv_slot_stride_bytes = 0u;  // conv_slot_stride_f32 * sizeof(float)

        id k_slabs[RadixKvPool::MAX_SLABS]  = {};
        id v_slabs[RadixKvPool::MAX_SLABS]  = {};
        id ks_slabs[RadixKvPool::MAX_SLABS] = {};
        id vs_slabs[RadixKvPool::MAX_SLABS] = {};
        KvSlabTableHost slab_table{};
        id buf_slab_table = nil;

        // Quest block-sparse K per-page (min, max) bounds [max_quest_pages, Hkv, Dh] half2
        id k_bounds = nil;
        mutable int quest_built_pages = 0;

        // Lazy speculative ShortConv rollback tape (conv layers only)
        id conv_spec_saved   = nil; // private f32 [(L-1) * D]
        id conv_spec_uv_tape = nil; // private f32 [kMaxSpecVerifyM * D]

        // GatedDeltaNet persistent state per slot (GDN layers only)
        id     gdn_conv_state = nil; // private f32 [kTotalSeqSlots, gdn_conv_slot_stride_f32]
        size_t gdn_conv_state_bytes = 0u;
        size_t gdn_conv_slot_stride_f32 = 0u;
        size_t gdn_conv_slot_stride_bytes = 0u;

        id     gdn_ssm_state = nil;  // private bf16 or f32 [kTotalSeqSlots, gdn_ssm_slot_stride_elems]
        size_t gdn_ssm_state_bytes = 0u;
        size_t gdn_ssm_slot_stride_elems = 0u;
        size_t gdn_ssm_slot_stride_bytes = 0u;

        // Lazy speculative GDN rollback save/replay buffers (GDN layers only)
        id     gdn_spec_conv_saved = nil;
        id     gdn_spec_ssm_saved  = nil;
        id     gdn_spec_qkv_tape   = nil;
        id     gdn_spec_a_tape     = nil;
        id     gdn_spec_b_tape     = nil;
    };

    struct SeqSlot {
        bool in_use = false;
        int pos = 0;
        int rope_delta = 0;
        std::vector<uint64_t> image_hashes;
        uint64_t img_sig = 0ull;
        std::vector<uint32_t> kv_pages;
        std::vector<uint32_t> synced_pt;
        std::vector<int> tokens;
        SuffixEditCursor suffix_cursor;
        int last_spec_acc = 0;
    };

    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        std::vector<uint32_t> page_slots;
        int position = 0;
        int rope_delta = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool valid = false;
        id conv_buf = nil;
        id save_cb = nil;
    };

    MetalContext& ctx_;
    BlockPlan plan_;
    SafetensorsStore store_;
    GgufFile gguf_;
    GgufMetalStore gguf_store_;
    TileQ4Cache tile_cache_;
    CpuMmapQ4Weight cpu_q4_embed_;
    GgufEmbedTable cpu_gguf_embed_;
    TensorView dense_embed_view_;
    EmbedMode embed_mode_ = EmbedMode::GPU_MLX_Q4;
    ModelInfo info_;

    int max_seq_len_ = 32768;
    int kv_bits_ = 8;
    int chunk_size_ = 512;
    size_t max_split_slots_ = 32768u;
    uint32_t pt_stride_ = 1024u; // 64-aligned uint32 page-table stride per slot (256B aligned)
    int num_conv_layers_ = 0;
    int num_gdn_layers_  = 0;
    int gdn_slot_cap_    = 0;
    int num_attn_layers_ = 0;
    int num_moe_layers_  = 0;
    size_t total_conv_state_bytes_ = 0u;
    size_t total_gdn_state_bytes_  = 0u;
    bool gdn_state_f32_      = false;
    uint32_t gdn_hk_         = 0u;
    uint32_t gdn_hv_         = 0u;
    uint32_t gdn_dk_         = 0u;
    uint32_t gdn_dv_         = 0u;
    uint32_t gdn_conv_dim_   = 0u;
    bool has_geglu_          = false;
    bool has_hetero_swiglu_  = false;
    bool has_scalar_gate_    = false;
    bool has_attn_output_gate_ = false;
    bool has_moe_shared_gate_  = false;
    bool has_o_bias_         = false;
    bool allow_lossy_q4_ = false;
    BlockGraphConfig cfg_{};
    int sparse_kv_budget_ = 0;
    uint32_t quest_score_stride_ = 0u;
    mutable SeqId quest_owner_seq_ = kInvalidSeq;
    mutable uint64_t quest_dispatches_ = 0u;

    Q4MatRef embed_tokens_q4_;
    TensorView final_norm_;
    Q4MatRef lm_head_;
    std::vector<LayerWeights> layers_;
    std::vector<LayerState> states_;

    // Paged COW KV pool & per-sequence slot table
    RadixKvPool kv_pool_;
    SeqSlot seqs_[kTotalSeqSlots];
    id buf_seq_page_tables_   = nil; // shared uint32 [kTotalSeqSlots, pt_stride_]
    id buf_batch_page_table_  = nil; // shared uint32 [kMaxBatchSeqs, pt_stride_]
    id buf_batch_pos_         = nil; // shared uint32 [kMaxBatchSeqs]
    id buf_batch_kv_len_      = nil; // shared uint32 [kMaxBatchSeqs]
    id buf_batch_slots_       = nil; // shared uint32 [kMaxBatchSeqs]
    id buf_batch_logits_      = nil; // lazily allocated shared float [kMaxBatchSeqs, vocab_size]

    // Shared execution blocks + unified submission layer (NORTH_STAR 4.3, M3 Slice 0, Gate 3)
    LinearExec lin_exec_;
    AttnExec attn_exec_;
    GdnExec gdn_exec_;
    MoeExec moe_exec_;
    std::unique_ptr<QwenVisionTower> vision_;
    mutable mi::exec::StepRunner step_runner_;

    // Universal Multi-Quant FastLmHead (Q4/Tile288 native + all 19 universal QuantKinds)
    FastLmHeadCache   fast_lmhead_cache_;
    FastLmHeadEncoder fast_lmhead_enc_;
    FastLmHeadMode    fast_lmhead_mode_ = FastLmHeadMode::Off;
    NativeLmHeadView  fast_lmhead_native_{};
    uint32_t          fast_lmhead_k_ = 0u;
    static constexpr int kMaxSpecVerifyM = 65; // 1 anchor + up to 64 speculative drafts
    static constexpr int kMaxSpecTreeM   = 16; // 1 root + 2-branch Wide-DAG tree up to 16 nodes
    static constexpr int kMaxSpecSampleM = 17; // 1 anchor + up to 16 sampled drafts

    bool pld_enabled_ = true;
    int max_spec_tokens_ = 0;
    SuffixCache suffix_cache_;
    mutable uint64_t wide_dag_tree_rounds_ = 0u;

    id buf_spec_logits_     = nil; // lazily allocated shared float [spec_logits_cap_m_, V]
    int spec_logits_cap_m_  = 0;
    id buf_spec_argmax_out_ = nil; // lazily allocated shared uint32 [kMaxSpecVerifyM]
    id buf_spec_tree_pos_   = nil; // lazily allocated shared uint32 [kMaxSpecTreeM]

    // Block pipelines
    id pso_embed_gpu_          = nil;
    id pso_embed_norm_f16_     = nil;
    id pso_residual_norm_      = nil;
    id pso_sk_reduce_norm_     = nil;
    id pso_sk_reduce_norm_mt_p1_ = nil;
    id pso_sk_reduce_norm_mt_p2_ = nil;
    id pso_tfc_sk_red_norm_sk2_  = nil;
    id pso_tfc_sk_red_norm_skm_  = nil;
    uint32_t tfc_sk_mlp_         = 2u;
    id pso_tfc_ab8_              = nil;
    id pso_tfc_ab16_             = nil;
    id pso_conv_seq_           = nil;
    id pso_conv_prefill_       = nil;
    id pso_conv_state_tail_    = nil;
    id pso_conv_batch_         = nil;
    id pso_gate_gemv_          = nil;
    id pso_gate_smalln_        = nil;
    id pso_q_prep_             = nil;
    id pso_q_prep_batch_       = nil;
    id pso_kv_prep_paged_      = nil;
    id pso_kv_prep_batch_      = nil;
    id pso_attn_batch_decode_  = nil;
    id pso_apply_head_gate_    = nil;
    id pso_add_bias_f32_       = nil;
    id pso_geglu_f16_          = nil;
    id pso_softcap_f32_        = nil;
    id pso_head_t288_max_      = nil;
    id pso_head_t288_batch_max_= nil;
    id pso_head_t288_batch_dyn_= nil;
    id pso_head_raw_max_       = nil;
    id pso_argmax2_            = nil;
    id pso_argmax2_batch_      = nil;
    id pso_row_argmax_f32_     = nil;
    id pso_kv_copy_page_       = nil;
    id pso_kv_transfer_        = nil;
    id pso_copy_               = nil;

    // Gate 2/3 companion pipelines (block_gate2_m30.metallib)
    id pso_quest_build_bounds_  = nil;
    id pso_quest_score_pages_   = nil;
    id pso_quest_select_topk_   = nil;
    id pso_kv_prep_tree_        = nil;
    id pso_kv_compact_path_     = nil;
    id pso_conv_spec_           = nil;
    id pso_conv_rollback_       = nil;
    id pso_ane_add_f16_f32_     = nil;
    id pso_q_gate_prep_         = nil;
    id pso_q_prep_ex_           = nil;
    id pso_kv_prep_ex_          = nil;
    id pso_apply_gate_f16_      = nil;
    id pso_scatter_embeds_      = nil;
    id pso_gdn_batch_prework_   = nil;
    id pso_gdn_batch_rec_       = nil;

    // Universal Model-Agnostic DFlash 2 Block-Diffusion Speculative Drafter (Gate 4)
    std::unique_ptr<DFlashEngine> dflash_;
    DFlashPipelines df_pso_{};
    LinearExec      df_lin_exec_;
    bool     dflash_loaded_     = false;
    bool     df_use_1cb_        = false;
    uint32_t df_sel_top_k_      = 32u;
    uint32_t df_ctx_chunk_      = 128u;
    size_t   df_cap_rows_       = 0u;
    size_t   df_max_splits_     = 4096u;
    SeqId    df_owner_seq_      = kDefaultSeq;
    int      df_kv_len_         = 0;
    int      df_ring_valid_from_= 0;
    int      df_ring_max_written_ = 0;
    int      df_pending_commit_ = 0;
    int      df_pending_pos_    = 0;
    bool     df_gdn_rb_active_  = false;
    bool     df_gdn_rb_full_accept_ = false;
    int      df_pending_gdn_rb_tokens_ = 0;
    bool     df_conv_rb_active_ = false;
    int      df_pending_conv_rb_tokens_ = 0;
    uint64_t dflash_rounds_     = 0u;
    uint64_t dflash_accepted_tokens_ = 0u;
    std::vector<float> df_mask_embed_; // pre-gathered CPU mask token embedding for non-GPU-Q4 embed modes
    std::vector<id> df_k_cache_;
    std::vector<id> df_v_cache_;
    id buf_df_capture_     = nil;
    id buf_df_ctx_fc_h_    = nil;
    id buf_df_ctx_fc_x_    = nil;
    id buf_df_ctx_k_       = nil;
    id buf_df_ctx_v_       = nil;
    id buf_df_ids_         = nil;
    id buf_df_h_           = nil;
    id buf_df_x_           = nil;
    id buf_df_x2_          = nil;
    id buf_df_dyn_         = nil;
    id buf_df_q_           = nil;
    id buf_df_k_           = nil;
    id buf_df_v_           = nil;
    id buf_df_q_h_         = nil;
    id buf_df_kn_          = nil;
    id buf_df_vn_          = nil;
    id buf_df_attn_out_    = nil;
    id buf_df_split_o_     = nil;
    id buf_df_split_lse_   = nil;
    id buf_df_o_           = nil;
    id buf_df_mlp_gate_    = nil;
    id buf_df_sk_part_     = nil;
    id buf_df_topk_part_   = nil;
    id buf_df_topk_out_    = nil;
    id buf_df_sel_h_       = nil;
    id buf_df_draft_dists_ = nil;
    mutable id buf_df_logits_ = nil; // lazily allocated only when non-FastLmHead / non-raw-Q4 draft LM head runs
    // Universal M=8 Adaptive BTV Tree state (Gate 5)
    float df_ema_acc_          = 0.45f;
    float df_ema_d0_hit_       = 0.65f;
    float df_ema_d0_pred_      = 0.65f;
    int   df_last_m8_chosen_   = 8;
    uint64_t dflash_tree_rounds_ = 0u;
    OnlineTempCalibrator df_temp_cal_;
    uint32_t df_draft_vocab_base_ = 0u;
    uint32_t df_draft_vocab_size_ = 0u;
    uint32_t df_draft_special_lo_ = 0u;
    uint32_t df_draft_miss_mask_  = 0u;

    // Move 1 Universal Zero-Wire Dynamic-INT8 FWHT ANE-Split (Gate 2/3)
    std::unique_ptr<AneSplitEngine> ane_split_;
    bool ane_enabled_ = true;
    bool can_ane_2half_ = false;
    bool ane_is_moe_shared_ = false;
    MlpKind ane_mlp_kind_ = MlpKind::SWIGLU;
    id buf_hidden_alt_ = nil;        // lazy second hidden buffer for 2-half double-buffered ANE-Split
    id buf_ane_br_[2]  = {nil, nil}; // lazy per-slot branch buffers for 2-half SANDWICH_NORM ANE-Split
    AneSplitCalResult ane_cal_result_{};
    id pso_ane_pack_dyn_i8_     = nil;
    id pso_ane_stage_gateup_i8_ = nil;
    id pso_ane_stage_down_i8_   = nil;

    // Scratch arena & shared I/O buffers
    PlacementArena scratch_arena_;
    id buf_hidden_        = nil;
    id buf_normed_        = nil;
    id buf_branch_out_    = nil;
    id buf_bcx_           = nil;
    id buf_conv_out_f16_  = nil;
    id buf_q_f32_         = nil;
    id buf_q_gate_raw_    = nil;
    id buf_attn_gate_f32_ = nil;
    id buf_k_f32_         = nil;
    id buf_v_f32_         = nil;
    id buf_gate_f32_      = nil;
    id buf_attn_out_f16_  = nil;
    id buf_split_o_       = nil;
    id buf_split_lse_     = nil;
    id buf_gdn_qkv_       = nil;
    id buf_gdn_qkvc_      = nil;
    id buf_gdn_z_         = nil;
    id buf_gdn_q_         = nil;
    id buf_gdn_k_         = nil;
    id buf_gdn_a_         = nil;
    id buf_gdn_b_         = nil;
    id buf_gdn_g_         = nil;
    id buf_gdn_beta_      = nil;
    id buf_gdn_y_         = nil;
    id buf_gdn_out_f16_   = nil;
    id buf_mlp_mid_f16_   = nil;
    id buf_mlp_gate_f32_  = nil;
    id buf_mlp_up_f32_    = nil;
    id buf_moe_sh_out_f32_= nil;
    id buf_sk_part_       = nil;
    id buf_sk_part_sq_    = nil;
    id buf_argmax_parts_  = nil;
    id buf_dummy_         = nil;

    // Lazy GDN WY chunked prefill scratch (allocated on first M >= 128 GDN prefill)
    mutable id       buf_gdn_wy_scratch_ = nil;
    mutable uint32_t gdn_wy_cap_chunks_  = 0u;
    mutable size_t   gdn_wy_off_W_       = 0u;
    mutable size_t   gdn_wy_off_Utilde_  = 0u;
    mutable size_t   gdn_wy_off_M_       = 0u;
    mutable size_t   gdn_wy_off_decay_   = 0u;

    // Shared GDN Tree-WY speculative ping-pong banks (Gate 5 — zero 75.5 MiB SSM copy + fused commit+verify+norm!)
    std::vector<int> gdn_layer_idx_;
    size_t gdn_wy_qkv_stride_ = 0u;
    size_t gdn_wy_k_stride_   = 0u;
    size_t gdn_wy_u_stride_   = 0u;
    size_t gdn_wy_g_stride_   = 0u;
    id buf_gdn_wy_qkv_[2]     = {nil, nil};
    id buf_gdn_wy_k_[2]       = {nil, nil};
    id buf_gdn_wy_u_[2]       = {nil, nil};
    id buf_gdn_wy_gamma_[2]   = {nil, nil};
    id buf_gdn_tree_params_    = nil;
    id buf_gdn_tree_wy_params_ = nil;
    id buf_spec_dag_masks_     = nil;
    uint32_t gdn_wy_slot_      = 0u;
    bool     gdn_wy_pending_commit_ = false;
    uint32_t gdn_wy_pending_len_    = 0u;
    uint32_t gdn_wy_pending_pos_    = 0u;
    uint32_t gdn_wy_pending_path_[8] = {};

    // Lazy multimodal 3D MRoPE & vision scatter staging buffers
    id buf_mrope_pos_     = nil;
    id buf_vis_embeds_    = nil;
    id buf_vis_rows_      = nil;

    id buf_embed_stage_   = nil;
    id buf_token_ids_     = nil;
    id buf_logits_        = nil;
    id buf_argmax_out_    = nil;
    id buf_quest_scores_  = nil;
    id buf_quest_pages_   = nil;
    id buf_quest_counts_  = nil;

    // Residency & RAM snapshot ring
    std::vector<id> keep_warm_bufs_;
    std::vector<id> resident_slab_bufs_;
    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    std::vector<RamSnapshot> ram_snapshots_;
    uint64_t ram_snap_seq_ = 0u;
    size_t mem_shedder_id_ = 0u;
    std::atomic<uint8_t> pending_pressure_shed_{0u};
    std::atomic<uint64_t> save_tmp_seq_{0u};

    std::function<bool()> prefill_cancel_fn_;
    bool prefill_cancelled_ = false;

    // Helpers
    TensorView load_bf16_1d(const std::string& name);
    MatRef load_q4_raw_from_store(const std::string& prefix, int expect_out, int expect_in);
    MatRef load_q4_quantized_from_gguf(const std::string& tensor_name, int expect_out, int expect_in);
    MatRef load_q4_or_tile(const std::string& tkey, const std::string& src_name, int expect_out, int expect_in);

    void gather_embeddings_cpu(const int* tokens, int M, float* dst_f32) const;

    bool valid_active_seq(SeqId seq) const noexcept {
        return seq >= 0 && seq < kTotalSeqSlots && seqs_[seq].in_use;
    }
    size_t seq_pt_byte_offset(SeqId seq) const noexcept {
        return static_cast<size_t>(seq) * static_cast<size_t>(pt_stride_) * sizeof(uint32_t);
    }

    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs = 1u);
    void sync_page_table_gpu(SeqId seq, size_t dirty_from = 0u);
    void use_kv_slab_resources(id enc, int layer_idx, bool write) const;
    bool evict_lru_ram_snapshot_for_kv();
    void prepare_kv_write_seq(SeqId seq, int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops);
    void encode_cow_page_copies(id enc, const std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    void collect_keep_warm_buffers();
    void cleanup_residency_allocations() noexcept;
    void service_snapshot_pressure_and_volatility();
    void clear_conv_state_slot(SeqId seq);
    void copy_conv_state_slot(SeqId src_seq, SeqId dst_seq);
    void ensure_gdn_multi_slot();
    void invalidate_quest_bounds(int keep_pages = 0) const noexcept;
    bool dequant_mat_rows_f32(const MatRef& m, uint32_t row_start, uint32_t row_count, float* dst_f32) const;
    void init_fast_lmhead(const std::string& model_path);
    void encode_fast_lmhead_argmax(id enc, id x_buf, size_t x_off, uint32_t M,
                                   id out_argmax_buf, size_t out_argmax_off = 0) const;

    mutable uint64_t  fast_lmhead_calls_ = 0u;

    struct DFlashCaptureCtx {
        uint32_t src_row = 0u;
        uint32_t dst_row = 0u;
        uint32_t n_rows  = 0u;
        bool     commit_after = false;
        uint32_t commit_pos_start = 0u;
        int32_t  commit_rope_offset = 0;
        const int* commit_pos3d = nullptr;
        int      commit_end_rope_delta = 0;
    };

    struct SpecVerifyCtx {
        bool is_tree = false;
        bool record_conv_tape = false;
        bool record_gdn_tape  = false;
        bool all_rows_head = true;
        bool want_all_logits = false;
        const uint32_t* dag_masks = nullptr; // [M * 8] when is_tree (inline bytes)
        id dag_masks_buf = nil;              // shared MTLBuffer [M * 8] when is_tree + pre-encoded CB2
        id logits_buf = nil;
        id argmax_out_buf = nil;
        DFlashCaptureCtx df_cap{};

        // GdnExec Tree-WY speculative verify + folded pending commit (Gate 5)
        bool     use_gdn_tree_wy = false;
        bool     gdn_tree_wy_use_buf = false;
        uint32_t gdn_wy_cur_slot = 0u;
        uint32_t gdn_wy_prev_slot = 0u;
        bool     gdn_wy_fold_commit = false;
        uint32_t gdn_wy_fold_len = 0u;
        uint32_t gdn_wy_fold_pos = 0u;
        uint32_t gdn_wy_fold_path[8] = {};
        GdnTreeParamsHost   gdn_tp{};
        GdnTreeWyParamsHost gdn_wyp{};
    };

    struct MultimodalChunkCtx {
        id       pos3d_buf   = nil; // shared int32 [M, 3]
        size_t   pos3d_off   = 0u;
        id       vis_emb_buf = nil; // shared float [vis_count, D] (for GPU_MLX_Q4 embed mode)
        id       vis_row_buf = nil; // shared uint32 [vis_count]
        uint32_t vis_count   = 0u;
    };

    void ensure_gdn_wy_scratch(uint32_t num_chunks) const;
    void load_moe_layer_weights(int layer_idx, const LayerPlan& lp, LayerWeights& lw,
                                bool is_gguf);
    bool load_state_from_file_impl(const std::string& path, std::vector<int>& out_tokens,
                                   std::vector<uint64_t>* out_image_hashes, bool allow_images);
    void ensure_spec_buffers(int need_logits_m, bool need_gdn_legacy_tape = false);
    void encode_conv_spec_rollback(id enc, SeqId seq, uint32_t acc_tokens) const;
    void encode_gdn_spec_rollback(id enc, SeqId seq, uint32_t acc_tokens, bool full_accept = false) const;
    void encode_gdn_tree_wy_commit_all(id enc, SeqId seq, uint32_t bank_slot,
                                       const uint32_t* path, uint32_t len, uint32_t commit_pos) const;
    void encode_kv_compact_path(id enc, SeqId seq, uint32_t dst_start,
                                const uint32_t* src_pos, uint32_t count) const;
    void run_seq_mtp_impl(SeqId seq, int anchor_token, Sampler* sampler,
                          std::vector<int>& out_tokens, StepStats* stats);
    void init_dflash(const std::string& model_path);
    void flush_pending_spec_state();
    void ensure_dflash_owner(SeqId seq);
    void reset_dflash_ring(int new_pos, bool invalidate_history);
    void maybe_widen_dflash_vocab(int tok) noexcept;
    void observe_dflash_prompt_vocab(const int* tokens, int n_tokens) noexcept;
    void encode_dflash_capture(id enc, id src_hid_buf, uint32_t src_row_off,
                               uint32_t dst_row_off, uint32_t n_rows, int slot_idx) const;
    void encode_dflash_context_commit(id enc, uint32_t cap_row_off, uint32_t n_rows,
                                      uint32_t pos_start, int32_t rope_offset) const;
    void encode_dflash_context_commit_mrope(id enc, uint32_t cap_row_off, uint32_t n_rows,
                                            uint32_t pos_start, const int* pos3d_cap,
                                            int end_rope_delta, int32_t fallback_rope_delta) const;
    void encode_dflash_lmhead_topk(id enc, uint32_t P) const;
    void encode_dflash_draft_step(id enc, uint32_t start_pos);
    void run_seq_dflash_impl(SeqId seq, int anchor_token, Sampler* sampler,
                             std::vector<int>& out_tokens, StepStats* stats);

    void encode_gate_proj(id enc, const Q4MatRef& w, id x_buf, id y_buf, uint32_t M) const;
    void encode_embeddings_and_l0_norm(id enc, uint32_t M,
                                       const MultimodalChunkCtx* mm = nullptr,
                                       id hid_buf_override = nil,
                                       size_t embed_row_off = 0u) const;
    bool can_fuse_sk_reduce_norm(const MatRef& w, const LayerPlan& lp, uint32_t M, bool do_next) const noexcept;
    void encode_sk_reduce_norm(id enc, const MatRef& w, id x_buf, size_t x_off, id hid_buf,
                               const TensorView& next_norm, uint32_t M) const;
    void encode_gdn_ab_proj(id enc, const LayerWeights& lw, id x_buf, id a_dst, id b_dst, uint32_t M) const;
    void encode_layer_mixer_and_pre_mlp_norm(id enc, int l, SeqId seq, uint32_t M, uint32_t start_pos,
                                             const SpecVerifyCtx* spec = nullptr,
                                             const MultimodalChunkCtx* mm = nullptr,
                                             id hid_buf_override = nil) const;
    bool encode_layer_mlp_gpu(id enc, int l, uint32_t M,
                              bool fuse_post_norm = false, bool compute_logits = true) const;
    void encode_layer_post_mlp_norm(id enc, int l, uint32_t M, bool compute_logits) const;
    void encode_single_row_head(id enc, uint32_t M, bool compute_argmax, bool skip_logits) const;
    void init_ane_split(const std::string& quant_key);
    bool ane_split_pipelines_ready() const noexcept;
    void encode_ane_split_pack(id enc, uint32_t M, int io_slot, bool wide) const;
    void encode_ane_stage_triplet(id enc, const MatRef& gate, const MatRef& up, const MatRef& down,
                                  uint32_t I_gpu, uint32_t n_br, uint32_t I_br,
                                  uint32_t fwht_in, uint32_t fwht_act, float act_inv_sc,
                                  const AneDynWeightSlot& ws) const;
    void encode_ane_split_stage_weights(id enc, const LayerWeights& lw, int w_slot) const;
    void encode_ane_gpu_mlp_prefix(id enc, const LayerWeights& lw, uint32_t M, uint32_t I_gpu,
                                   id dst_f32 = nil, bool add_res = false) const;
    bool forward_chunk_ane_split(SeqId seq, uint32_t M, uint32_t start_pos,
                                 const std::vector<RadixKvPool::CowCopyOp>& cow_ops,
                                 bool compute_logits, bool compute_argmax, bool skip_logits,
                                 bool use_wide, double& out_gpu_ms,
                                 const MultimodalChunkCtx* mm = nullptr,
                                 const DFlashCaptureCtx* df_cap = nullptr,
                                 uint32_t df_pos_start = 0u,
                                 const int* df_pos3d_cap = nullptr,
                                 int df_end_rope_delta = 0);
    bool forward_chunk_ane_split_2half(SeqId seq, uint32_t M_total, uint32_t start_pos,
                                       const std::vector<RadixKvPool::CowCopyOp>& cow_ops,
                                       bool compute_logits, bool compute_argmax, bool skip_logits,
                                       bool use_wide, double& out_gpu_ms,
                                       int df_cap_from = -1);
    void encode_chunk(id enc, SeqId seq, uint32_t M, uint32_t start_pos,
                      bool compute_logits, bool compute_argmax, bool skip_logits,
                      mi::exec::StepRunner* runner = nullptr,
                      const SpecVerifyCtx* spec = nullptr,
                      const MultimodalChunkCtx* mm = nullptr,
                      const DFlashCaptureCtx* df_cap = nullptr) const;
    void encode_batch_decode(id enc, uint32_t B, uint32_t max_kv_len,
                             bool want_logits, bool compute_argmax, id logits_buf,
                             mi::exec::StepRunner* runner = nullptr) const;
    void run_seq_forward(SeqId seq, const int* tokens, int n_tokens,
                         bool compute_logits, bool want_logits,
                         int* out_argmax, StepStats* stats,
                         const std::vector<EncodedImage>* images = nullptr);
};

} // namespace mi::blocks
