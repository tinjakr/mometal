// Qwen4-35B-A3B (qwen4_moe): 40 layers, every 4th full attention (3, 7, ..., 39) and the rest Gated DeltaNet, each followed
// by a sparse MoE block; a 4-stream hyper-connection residual (HyperConn), and an n-gram per-layer embedding at the
// layers in ple_layer_ids. The MoE, hyper-connection and PLE parts are behind src/models/qwen4/qwen4_parts.hpp; this file holds the
// recurrent and attention branches, the Q4 linear layers, the LM head and the model.
//
// The spec is mlx-lm's qwen4_exp (layers.py, model.py). The QSA indexer and sparse attention are in src/models/qwen4/qwen4_qsa.*: up
// to indexer_budget (2048) visible tokens per query the attention layers run their dense causal pass; past it, each query
// attends to its indexer_budget / indexer_compress_ratio best key blocks and its own partial block.
#pragma once

#include "metal_ctx.hpp"
#include "model.hpp"
#include "qwen4_loop.hpp"
#include "qwen4_parts.hpp"
#include "qwen4_qsa.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace q4m {

// Shapes of the recurrent and attention branches (config.json text_config).
struct BranchDims {
    uint32_t D = 2048;                                     // hidden_size
    uint32_t Hk = 16, Hv = 32, Dk = 128, Dv = 128;         // linear_num_{key,value}_heads, linear_{key,value}_head_dim
    uint32_t conv_kernel = 4;                              // linear_conv_kernel_dim
    uint32_t Hq = 16, Hkv = 2, Dh = 256, rotary_dim = 64;  // attention heads, head_dim, head_dim * partial_rotary_factor
    float rope_theta = 1e7f;
    float eps = 1e-6f;                                     // rms_norm_eps
    bool gate_sigmoid = true;                              // output_gate_type of RMSNormGated: sigmoid, else silu
    uint32_t max_rows = 512;                               // the largest M of any encode call
    uint32_t hc = 4;                                       // hc_count: streams of h the decode inject epilogues update
    uint32_t kv_bits = 16;                                 // 16 (FP16), 8 (Q8_G64), or 4 (Q4_G64)
    bool bkeys_f16 = false;                                // store QSA queries and block keys in FP16
    bool qsa = true;                                       // the attention layers have the QSA indexer
    QsaDims qsa_dims;                                      // its shapes (D, heads, rotary and max_rows are copied from here)
    uint32_t C() const { return 2 * Hk * Dk + Hv * Dv; }   // channels of in_proj_qkv and the conv
};

// GatedDeltaNet weights ("model.layers.<i>.linear_attn").
struct GdnWeights {
    Q4W qkv, z, a, b, out;        // in_proj_qkv [C, D], in_proj_z [Hv Dv, D], in_proj_a / in_proj_b [Hv, D], out_proj [D, Hv Dv]
    mi::TensorView conv_w;        // conv1d.weight bf16 [C, K, 1]
    mi::TensorView A_log, dt_bias;// bf16 [Hv]
    mi::TensorView norm;          // norm.weight bf16 [Dv] (RMSNormGated: used as stored)
};
GdnWeights load_gdn(const mi::SafetensorsStore& st, const std::string& prefix);

// Attention weights ("model.layers.<i>.self_attn"), with the QSA indexer's when the model has one.
struct AttnWeights {
    Q4W q, k, v, o;               // q_proj [2 Hq Dh, D] (per head: q then gate), k_proj / v_proj [Hkv Dh, D], o_proj [D, Hq Dh]
    mi::TensorView q_norm, k_norm;// bf16 [Dh], folded (1 + w)
    QsaWeights idx;               // "indexer.*" (idx.proj.out == 0: none)
};
AttnWeights load_attn(const mi::SafetensorsStore& st, const std::string& prefix);

// State of one recurrent layer: conv taps float32 [K - 1, C] (oldest first) and the delta-rule state float32 [Hv, Dv, Dk].
// conv_next is a second conv-tap buffer: encode_gdn for 1..8 rows writes the new taps there and swaps it with conv.
struct GdnState {
    id conv = nil;
    id ssm = nil;
    id conv_next = nil;
};
// Tree verification ABI structs matching shaders/tfc/tfc_gdn.metal and shaders/qwen38.metal.
struct TreeParams {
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
static_assert(sizeof(TreeParams) == 336, "q4m::TreeParams ABI must be 336 bytes");

struct GdnTreeWyParams {
    uint32_t M = 0, Hk = 0, Hv = 0, Dk = 0, Dv = 0;
    uint32_t v_stride = 0, v_offset = 0, slot_base = 0, out_base = 0;
    uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
    int32_t  parent[8] = {};
    uint32_t mask[8] = {};
};
static_assert(sizeof(GdnTreeWyParams) == 112, "q4m::GdnTreeWyParams ABI must be 112 bytes");

// One recurrent layer's verify-tape buffers for speculative verify (up to kVerifyRows rows):
//   qkv[2]:      float32 [kVerifyRows, C] (bank 0) and [kDecodeRows, C] (bank 1) for O(1) conv-tap advance
//   tape[2]:     float32 [kVerifyRows, Hk*Dk + Hv*Dv + 2*Hv] (bank 0) and [kDecodeRows, ...] (bank 1)
//                holding per-row (k_norm, v_silu, g, beta) for linear in-register replay.
//   wy_k[2]:     float32 [kDecodeRows, Hk*Dk] normalized keys for M<=8 Tree-WY rank-L commit
//   wy_u[2]:     float32 [kDecodeRows, Hv*Dv] WY u vectors for M<=8 Tree-WY rank-L commit
//   wy_gamma[2]: float2  [kDecodeRows, Hv]    cumulative log-decay + epoch for M<=8 Tree-WY commit
//   bank_is_wy:  true iff bank i holds Tree-WY data (vs linear tape).
//   cur:         active bank holding the last verify call's rows.
struct GdnVerify {
    id qkv[2] = {nil, nil};
    id tape[2] = {nil, nil};
    id wy_k[2] = {nil, nil};
    id wy_u[2] = {nil, nil};
    id wy_gamma[2] = {nil, nil};
    bool bank_is_wy[2] = {false, false};
    uint32_t cur = 0;
};
// GPU pointer table for one paged attention layer (binary-compatible prefix with KvSlabTableRW/RO, plus bk_slab).
struct Q4KvSlabTableHost {
    uint64_t k_slab[32] = {};
    uint64_t v_slab[32] = {};
    uint64_t ks_slab[32] = {};
    uint64_t vs_slab[32] = {};
    uint64_t bk_slab[32] = {};
};
// Paged RadixKvPool KV cache of one attention layer (Q4KvSlabTable + 32 slabs).
struct KvCache {
    QsaState idx;
    id buf_slab_table = nil;
    Q4KvSlabTableHost slab_table{};
    id k_slabs[32] = {};
    id v_slabs[32] = {};
    id ks_slabs[32] = {};
    id vs_slabs[32] = {};
    id bk_slabs[32] = {};
};

// Kernels and scratch of the recurrent and attention branches, the Q4 linear layers and the LM head, generated from the
// kgen templates for the model's shapes. encode_* record into a compute encoder the caller owns (serial or concurrent):
// they put a buffer barrier between their own dispatches but not before the first or after the last one.
class Branches {
public:
    Branches();
    ~Branches();
    Branches(const Branches&) = delete;
    Branches& operator=(const Branches&) = delete;

    // Generates and compiles the kernels: a Q4 linear set for the (out, in, 16-byte alignment) of each weight in `linears`
    // (in % 64 == 0 and out % 64 == 0; smaller out uses the a/b projection kernels), the recurrent and attention
    // branches, and the LM head argmax for `head` (nullptr: none). gpu_cores and bw_gbs tune the KV split count.
    void init(id<MTLDevice> dev, const BranchDims& d, const std::vector<const Q4W*>& linears, const Q4W* head,
              int gpu_cores, double bw_gbs, mi::MetalContext* opt_ctx = nullptr);
    const BranchDims& dims() const;

    // Shared-storage state buffers, zeroed.
    GdnState new_gdn_state();
    KvCache new_kv_cache();
    static size_t kv_bytes(const BranchDims& d, uint32_t tokens);
    GdnVerify new_gdn_verify();
    static void zero(const GdnState& s);   // CPU memset; the GPU must not be using the buffers
    Qsa& qsa();
    const Qsa& qsa() const;
    static constexpr uint32_t kVerifyRows = 32;  // rows of a speculative verify call (GdnVerify sizing)

    // y (float32 [M, D]) = GatedDeltaNet(x), x half [M, D]; advances the conv and delta-rule state by M tokens.
    // With h and inject (M <= 3), also h[s, :] += inject[s] * y (HyperConn::encode_inject) in the last dispatch.
    // With v (speculative verify, M <= kVerifyRows): s is left unchanged (except committing flush_keep from the
    // previous verify's tape in registers when flush_keep > 0), and the M new rows are recorded into v's tape.
    // With flush_keep > 0 and flush_v != nullptr (non-verify call): replays flush_keep rows from flush_v in registers
    // before running the M new rows.
    void encode_gdn(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M, id h = nil,
                    id inject = nil, GdnVerify* v = nullptr, uint32_t flush_keep = 0, GdnVerify* flush_v = nullptr);
    // Standalone tape flush after a verify call of M rows into v (for prefill, snapshots, or disk saves): replays the
    // first `keep` rows from v's tape into s.ssm and advances s.conv in O(1).
    void encode_gdn_commit(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, GdnVerify& v, uint32_t keep,
                           uint32_t M);
    // M <= 8 Tree-WY speculative GDN verify (exact FP32 SSM state): fuses optional previous Tree-WY rank-L commit
    // (when prev_commit_len > 0 and v.bank_is_wy[v.cur]) directly into prework + verify + gated RMSNorm.
    void encode_gdn_tree_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M,
                                GdnVerify& v, const TreeParams& tp, const GdnTreeWyParams& wyp, id h = nil, id inject = nil,
                                uint32_t prev_commit_len = 0, const uint32_t* prev_commit_path = nullptr);
    // Standalone Tree-WY rank-L commit (conv state + exact FP32 SSM state) along winning path `path[0..len-1]`.
    void encode_gdn_tree_commit(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, GdnVerify& v,
                                const uint32_t* path, uint32_t len);
    // M <= 8 Tree dense attention (tree RoPE Q/KV prep + DAG-masked 2D FlashDecoding + optional raw QSA key staging).
    void encode_attn_tree(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                          uint32_t pos, const TreeParams& tp, const uint32_t* dag_masks, uint32_t min_q_pos, uint32_t max_kv_pos,
                          id h = nil, id inject = nil, id phys_pt = nil, const RopeArgs& rope = {}, id qsa_k_out = nil);
    // Paged KV winning-path compaction (copies pre_pos + path[j] -> pre_pos + j for j in 0..len-1).
    void encode_kv_compact_path(id<MTLComputeCommandEncoder> enc, const KvCache& c, id phys_pt, uint32_t pre_pos,
                                const uint32_t* path, uint32_t len);
    // Commit winning-path raw QSA keys [len, ID] at pre_pos into c.idx.ring and paged bk_slab.
    void encode_qsa_commit_keys(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id qsa_k_buf,
                                uint32_t len, uint32_t pre_pos, id phys_pt, const RopeArgs& rope = {});
    bool supports_tree_verify() const noexcept;
    // y (float32 [M, D]) = Attention(x) for the M tokens at positions pos..pos+M-1 (causal over the cache, or over the QSA
    // selection once a token has more than topk complete blocks); writes their K and V into rows pos..pos+M-1 of the
    // cache and their indexer keys into c.idx. Throws when pos + M > c.cap. h and inject as in encode_gdn.
    void encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                     uint32_t pos, id h = nil, id inject = nil, id phys_pt = nil, const RopeArgs& rope = {});
    // The parts of encode_gdn and encode_attn between the projections, also for callers that compute the projections
    // elsewhere (the ANE). They read the projections from proj_buf(): GDN 0 = qkv float32 [M, C], 1 = z [M, Hv Dv];
    // attention 0 = q_proj [M, 2 Hq Dh], 1 = k_proj, 2 = v_proj [M, Hkv Dh]. encode_gdn_core also reads x (in_proj_a and
    // in_proj_b run here, and in_proj_z unless z_ready; z_ready is required up to kDecodeRows rows); encode_attn_core also
    // reads x (the QSA indexer projection runs here). proj_barrier: the q/k/v projections were recorded with no barrier
    // after them. Both leave the output projection's input, half [M, Hv Dv] or [M, Hq Dh], in core_out().
    void encode_gdn_core(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, uint32_t M, bool z_ready,
                         uint32_t flush_keep = 0, GdnVerify* flush_v = nullptr);
    void encode_attn_core(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, uint32_t M, uint32_t pos,
                          bool proj_barrier = false, bool idx_ready = false, id phys_pt = nil, const RopeArgs& rope = {});
    // Paged KV COW page copy and paged <-> flat transfer (for MICACHE3 disk checkpoints).
    void encode_kv_copy_page(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t src_entry, uint32_t dst_entry,
                             uint32_t num_tokens, bool copy_bkeys);
    void encode_kv_paged_transfer(id<MTLComputeCommandEncoder> enc, const KvCache& c, id phys_pt, id flat_buf, size_t k_off,
                                  size_t v_off, size_t ks_off, size_t vs_off, size_t bk_off, uint32_t start_tok,
                                  uint32_t num_tokens, bool load, bool has_bkeys);
    id proj_buf(bool attn, int i) const;
    id core_out() const;
    // Batched decode helpers: input/output projections, split-KV combine, and scratch buffer accessors.
    void encode_gdn_in_proj(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, id x, uint32_t M);
    void encode_attn_in_proj(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, id x, uint32_t M, bool sparse);
    void encode_out(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, id y, uint32_t M, id h, id inject);
    void encode_attn_combine(id<MTLComputeCommandEncoder> enc, uint32_t M, uint32_t splits);
    id buf_qkv() const;
    id buf_z() const;
    id buf_a() const;
    id buf_b() const;
    id buf_q() const;
    id buf_k() const;
    id buf_qkvc() const;
    id buf_g() const;
    id buf_beta() const;
    id buf_yg() const;
    id buf_gn() const;
    id buf_split_o() const;
    id buf_split_lse() const;
    id buf_dummy() const;
    // dst[c * ds + r] = src[r * ss + c] for r < R, c < C (byte offsets src_off, dst_off); src half, dst half or float32.
    void encode_transpose(id<MTLComputeCommandEncoder> enc, bool to_float, id src, size_t src_off, uint32_t ss, id dst, size_t dst_off,
                          uint32_t ds, uint32_t R, uint32_t C);
    // y (float32 [M, out]) = x W^T, x half [M, in] at x_off. One dispatch (two when M > 64 is not a multiple of 64).
    void encode_linear(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, size_t x_off, id y, size_t y_off, uint32_t M);
    // logits (float32 [V] at logits_off) of the one row x (half [D] at x_off), then their argmax into argmax_out (uint32
    // at argmax_off).
    void encode_head_argmax(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, id argmax_out,
                            size_t logits_off = 0, size_t argmax_off = 0, bool skip_logits = false);
    // The same for M <= kVerifyRows rows of x (half [M, D]): logits float32 [M, V] (skipped when !write_logits),
    // argmax uint32 [M] (gemv_rows specialized for MR in {2, 3, 4, 8}, reading weights once for all M rows).
    void encode_head_argmax_rows(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, id logits, id argmax_out, uint32_t M,
                                 bool write_logits = true);
    void encode_head_argmax_rows_at(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                    size_t logits_off, id argmax_out, size_t argmax_off, uint32_t M, bool write_logits = true);
    // FastLmHead Stage-2 exact shortlist dot products (supports MLX_Q8_G64 and any universal QuantKind).
    void encode_s2_gather(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, uint32_t M,
                          id cand_ids, id cand_vals, uint32_t K_sh) const;
    static constexpr uint32_t kRowsMax = 4;   // rows per chunk of the verify head (gemv_rows)
    // dst[0..n) = src[0..n) (float32, byte offsets).
    void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n);

    static constexpr uint32_t kDecodeRows = 8;      // the largest M of the 8-row decode / verify-bank path
    static constexpr uint32_t kFastBatchRows = 16;  // the largest M of the fused M=9..16 fast path (in/out/HC/MoE/head)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    // encode_gdn for a speculative verify call (see GdnVerify).
    void encode_gdn_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M,
                           GdnVerify& v, id h, id inject, uint32_t flush_keep);
    // encode_attn_core past the Q/KV/indexer prep of a chunk that selects: the selection and the sparse pass into core_out().
    void encode_attn_sparse(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t M, uint32_t pos, id phys_pt = nil);
};

// Runtime rank-r output projection applied in FP32 to branch and MoE outputs:
//   y <- y - s * B * (B^T * y)
// Reads a safetensors file (e.g. OpenUncensored edit.safetensors) containing per-layer (B [D, r], s [1]) pairs
// and applies exact FP32 projection at runtime without modifying Q4 weights.
struct EditOptions {
    std::string path;   // "" / "off" / "none" = disabled; else .safetensors path or directory with edit.safetensors
    float scale = std::numeric_limits<float>::quiet_NaN();   // NaN = tensor's own `s`; finite = override `s`
};

}  // namespace q4m

namespace mi {

// Prefill on the Neural Engine: the input projections of every layer (Gated DeltaNet in_proj_qkv and in_proj_z,
// attention q_proj, k_proj and v_proj) run as CoreML packs built by build_ane_linear_packs (qwen4_ane_linear_packs), a
// separate copy of those weights, with two prefill chunks in flight so the GPU works on one while the ANE runs the other's
// packs. Decode and everything else stay on the GPU's MLX 4-bit weights.
struct Qwen4AneConfig {
    std::string dir;              // pack directory; empty: GPU only
    std::string format;           // pack format (bundle suffix: f16, i8, or w8a8); empty: auto-detect in dir or env
    int min_tokens = 0;           // 0 = auto (1536 for 3-slot has_out; 640 aligned / 896 unaligned for 2-slot)
    bool verified = false;        // true when caller already verified bundles via verify_ane_linear_packs
    bool async_init = false;      // NORTH_STAR 4.8 (ANE-START): build/load packs in background; run GPU-only until ready
    bool auto_build = false;      // build packs in background if missing/stale
    std::string model_dir_for_build;
    int build_rows = 256;
};

class Qwen4Model : public Model {
public:
    // Loads config.json and the weights of model_dir (skipping the vision tower, embed_tokens, which is read on the CPU,
    // and the n-gram tables, which the PLE part opens), and compiles the kernels. The context is at most max_seq_len
    // tokens (<= 0: kDefaultMaxContext), and at most max_position_embeddings. The KV caches start at 4096 tokens and
    // grow with the context (each forward call reserves its tokens plus a quarter, at least 4096): about 20 KB per token
    // for the KV and 1.3 KB per token for the indexer block keys (5.7 GB at 262144 tokens). With ane.dir set, also loads
    // the ANE packs; if they cannot be loaded the model warns and runs on the GPU only.
    // mtp_dir / mtp_depth are kept for call-site compatibility (legacy 1-layer MTP was retired; use dflash_dir).
    // Defect #30 (NORTH_STAR.md 4.9): default context is 32,768 (backed by byte budget, covers 21k-25k agent turns);
    // explicit --max-seq / --max-context may request up to 1,048,576 tokens when backed by the byte budget.
    static constexpr int kDefaultMaxContext = 32768;
    Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = kDefaultMaxContext, const Qwen4AneConfig& ane = {},
               const std::string& mtp_dir = "", int mtp_depth = 0, bool enable_pld = true, int kv_bits = 8,
               const std::string& dflash_dir = "", const q4m::LoopOptions& loop_opt = {},
               const q4m::EditOptions& edit_opt = {}, const std::string& dyn_prec_mode = "off",
               bool dflash_explicit = false);
    ~Qwen4Model() override;

    const ModelInfo& info() const override;
    void reset() override;
    bool rewind_to(int target_pos) override;
    int position() const override;
    // Prefill in chunks of at most 2048 tokens; returns the logits of the last token (shared buffer, valid until the
    // next call) and its argmax. Throws when the context would pass the limit or a token id is outside the vocabulary
    // (the state unchanged). A call (this or an MTP round) that fails after it started changing the state waits for its
    // GPU and ANE work, then resets the model (position() 0) before the exception leaves it.
    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;
    bool has_vision() const override;
    void warmup_vision() override;
    int image_token_id() const override;
    EncodedImage encode_image_url(const std::string& url) override;
    int count_image_tokens_url(const std::string& url) const override;
    IngestedFrameResult ingest_raw_frame_pair(const RawFramePairSpec& spec) override;
    const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    // MTP speculative decoding (greedy): drafts from the MTP head, verified in one main-model call of up to kVerifyRows
    // rows; the emitted tokens are the verify's argmax rows (the accepted drafts and the token after them).
    bool has_mtp() const override;
    spec::SpecCapabilities spec_capabilities() const override;
    int mtp_depth() const override;
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    // Sampled speculative decoding: the same greedy drafts (a point-mass draft distribution), each verify row accepted
    // with probability p(draft) under the sampler's distribution and otherwise resampled from p without the draft
    // (Sampler::sample_or_accept_draft_dist), so the emitted tokens follow the sampler's distribution exactly.
    bool supports_mtp_sampled() const override;
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    void set_max_spec_tokens(int max_tokens) override;
    void set_dflash_tree_enabled(bool enabled) noexcept;
    bool dflash_tree_enabled() const noexcept;
    void add_suffix_corpus(const int* tokens, int n_tokens) override;
    bool ane_prefill() const;   // the ANE packs loaded (prefill calls of Qwen4AneConfig::min_tokens or more use them)
    bool has_ane() const noexcept override;
    int preferred_prefill_chunk_tokens() const noexcept override;
    void set_ane_enabled(bool enabled) noexcept override;
    void set_ane_unaligned(bool enabled) noexcept override;
    uint64_t ane_offload_calls() const noexcept override;
    uint64_t ane_offload_tokens() const noexcept override;
    void reset_ane_offload_counters() noexcept override;

    // Prefix caching (MICACHE3 on disk) and in-RAM COW snapshots.
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override {
        return save_state_to_file(path, tokens, {});
    }
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
        std::vector<uint64_t> ignored_imgs;
        return load_state_from_file(path, out_tokens, ignored_imgs);
    }
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                            const std::vector<uint64_t>& image_hashes) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                              std::vector<uint64_t>& out_image_hashes) override;
    bool has_pending_save() const override;
    void wait_pending_save() override;
    bool save_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens, std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;
    size_t service_memory_pressure(MemoryPressureLevel lvl) override;
    uint64_t state_byte_budget() const noexcept override;
    uint64_t kv_bytes_per_token() const noexcept override;
    uint64_t state_slot_bytes() const noexcept override;
    void keep_warm() override;
    void set_prefill_cancel_check(std::function<bool()> fn) override;
    bool was_prefill_cancelled() const override;

    // Multi-sequence continuous batching & COW shared-prefix tree decoding
    bool supports_batched_decode() const override;
    int max_batch_seqs() const override;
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
    const float* forward_batch_decode(const SeqId* seqs, const int* tokens, int batch_size,
                                      bool want_logits, int* out_argmax = nullptr,
                                      StepStats* stats = nullptr) override;
    bool supports_seq_mtp(SeqId seq) const override;
    bool supports_seq_mtp_sampled(SeqId seq) const override;
    void forward_seq_mtp_greedy(SeqId seq, int anchor_token, std::vector<int>& out_tokens,
                                StepStats* stats = nullptr) override;
    void forward_seq_mtp_sampled(SeqId seq, int anchor_token, Sampler& sampler,
                                 std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    bool supports_batch_spec() const override;
    int max_batch_spec_seqs() const override;
    void forward_batch_spec(const SeqId* seqs, const int* anchor_tokens,
                            Sampler* const* samplers, const int* max_tokens,
                            int batch_size, std::vector<int>* out_tokens,
                            StepStats* stats = nullptr) override;

    static std::string find_dflash(const std::string& model_dir);
    static std::string find_loop(const std::string& model_dir, int desired_depth = 0);

private:
    // One DFlash 2 speculative round; sampler null: greedy acceptance.
    void dflash_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mi
