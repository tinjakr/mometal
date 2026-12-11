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
    uint32_t kv_capacity = 2048;                           // tokens per KV cache at creation (grow_kv adds more)
    uint32_t hc = 4;                                       // hc_count: streams of h the decode inject epilogues update
    uint32_t kv_bits = 16;                                 // 16 (FP16), 8 (Q8_G64), or 4 (Q4_G64)
    bool paged_kv = false;                                 // paged RadixKvPool slabs (Q4KvSlabTable) + phys_pt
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
GdnWeights load_gdn(const mi::SafetensorsStore& st, const std::string& prefix,
                    const mi::QuantConfigMap* qcfg = nullptr, const BranchDims* bd = nullptr);

// Attention weights ("model.layers.<i>.self_attn"), with the QSA indexer's when the model has one.
struct AttnWeights {
    Q4W q, k, v, o;               // q_proj [2 Hq Dh, D] (per head: q then gate), k_proj / v_proj [Hkv Dh, D], o_proj [D, Hq Dh]
    mi::TensorView q_norm, k_norm;// bf16 [Dh], folded (1 + w)
    QsaWeights idx;               // "indexer.*" (idx.proj.out == 0: none)
};
AttnWeights load_attn(const mi::SafetensorsStore& st, const std::string& prefix,
                      const mi::QuantConfigMap* qcfg = nullptr, const BranchDims* bd = nullptr);

// State of one recurrent layer: conv taps float32 [K - 1, C] (oldest first) and the delta-rule state float32 [Hv, Dv, Dk].
// conv_next is a second conv-tap buffer: encode_gdn for 1..8 rows writes the new taps there and swaps it with conv.
struct GdnState {
    id conv = nil;
    id ssm = nil;
    id conv_next = nil;
};
// One recurrent layer's verify-tape buffers for speculative verify (up to kVerifyRows rows):
//   qkv[2]:  float32 [kVerifyRows, C] (bank 0) and [kDecodeRows, C] (bank 1) for O(1) conv-tap advance
//   tape[2]: float32 [kVerifyRows, Hk*Dk + Hv*Dv + 2*Hv] (bank 0) and [kDecodeRows, ...] (bank 1)
//            holding per-row (k_norm, v_silu, g, beta) for in-register replay at the start of the next call.
//   cur:     active bank holding the last verify call's rows.
struct GdnVerify {
    id qkv[2] = {nil, nil};
    id tape[2] = {nil, nil};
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
// KV cache of one attention layer: flat half [cap, Hkv, Dh] (paged_kv == false) or paged RadixKvPool slabs (paged_kv == true).
struct KvCache {
    id k = nil;
    id v = nil;
    uint32_t cap = 0;   // tokens (flat mode only)
    QsaState idx;
    // Paged mode (RadixKvPool):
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
    id scratch_heap() const;

    // Shared-storage state buffers, zeroed. new_kv_cache holds `tokens` tokens (0: kv_capacity); grow_kv reallocates for
    // `tokens` and records into `blit` (an MTLBlitCommandEncoder) the copy of the first `valid` tokens. The new rows are not
    // cleared: nothing reads a KV row or block key before it is written.
    GdnState new_gdn_state();
    KvCache new_kv_cache(uint32_t tokens = 0);
    void grow_kv(KvCache& c, uint32_t tokens, uint32_t valid, id blit);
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
    static constexpr uint32_t kRowsMax = 4;   // rows per chunk of the verify head (gemv_rows)
    // dst[0..n) = src[0..n) (float32, byte offsets).
    void encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n);

    static constexpr uint32_t kDecodeRows = 8;   // the largest M of the fused decode / speculative verify path

private:
    // Output projection y = x W^T of M rows; with h (M = 1 only), also h[s, :] += inject[s] * y.
    void encode_out(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, id y, uint32_t M, id h, id inject);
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
    std::string format;           // pack format (bundle suffix: f16 or i8); empty: the first of these found in dir
    int min_tokens = 640;         // forward calls run on the ANE while at least this many of their tokens remain
    bool verified = false;        // true when caller already verified bundles via verify_ane_linear_packs
};

class Qwen4Model : public Model {
public:
    // Loads config.json and the weights of model_dir (skipping the vision tower, embed_tokens, which is read on the CPU,
    // and the n-gram tables, which the PLE part opens), and compiles the kernels. The context is at most max_seq_len
    // tokens (<= 0: kDefaultMaxContext), and at most max_position_embeddings. The KV caches start at 4096 tokens and
    // grow with the context (each forward call reserves its tokens plus a quarter, at least 4096): about 20 KB per token
    // for the KV and 1.3 KB per token for the indexer block keys (5.7 GB at 262144 tokens). With ane.dir set, also loads
    // the ANE packs; if they cannot be loaded the model warns and runs on the GPU only.
    // mtp_dir: the MTP head (a directory of .safetensors or one file with the mtp.* tensors, 4-bit g64 as the model),
    // "auto" (see find_mtp) or "" / "off" (none); mtp_depth: draft tokens per round (0: 1).
    static constexpr int kDefaultMaxContext = 1048576;
    Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = kDefaultMaxContext, const Qwen4AneConfig& ane = {},
               const std::string& mtp_dir = "", int mtp_depth = 0, bool enable_pld = true, int kv_bits = 8,
               const std::string& dflash_dir = "", const q4m::LoopOptions& loop_opt = {},
               const q4m::EditOptions& edit_opt = {});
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
    int image_token_id() const override;
    EncodedImage encode_image_url(const std::string& url) override;
    int count_image_tokens_url(const std::string& url) const override;
    const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    // MTP speculative decoding (greedy): drafts from the MTP head, verified in one main-model call of up to kVerifyRows
    // rows; the emitted tokens are the verify's argmax rows (the accepted drafts and the token after them).
    bool has_mtp() const override;
    bool has_dflash() const override;
    spec::SpecCapabilities spec_capabilities() const override;
    int mtp_depth() const override;
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    // Sampled speculative decoding: the same greedy drafts (a point-mass draft distribution), each verify row accepted
    // with probability p(draft) under the sampler's distribution and otherwise resampled from p without the draft
    // (Sampler::sample_or_accept_draft_dist), so the emitted tokens follow the sampler's distribution exactly.
    bool supports_mtp_sampled() const override;
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    void set_max_spec_tokens(int max_tokens) override;
    void add_suffix_corpus(const int* tokens, int n_tokens) override;
    bool ane_prefill() const;   // the ANE packs loaded (prefill calls of Qwen4AneConfig::min_tokens or more use them)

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
    void keep_warm() override;
    void set_prefill_cancel_check(std::function<bool()> fn) override;
    bool was_prefill_cancelled() const override;

    // Where --mtp auto looks for the MTP head of the model in model_dir, in this order (the first that exists):
    //   model_dir/model-mtp.safetensors
    //   model_dir-mtp/                       (a sibling directory)
    //   ~/.cache/mometal/mtp/<name>/         (name: the Hugging Face repo name for a hub snapshot, such as
    //                                         Qwen4-35B-A3B-4bit, else the basename of model_dir)
    // scripts/qwen4_mtp_fetch.py and scripts/qwen4_mtp_quantize.py create the last one. Returns "" when none exists.
    static std::string find_mtp(const std::string& model_dir);
    static std::string mtp_cache_dir(const std::string& model_dir);   // the ~/.cache/mometal/mtp/<name> above
    static std::string find_dflash(const std::string& model_dir);
    static std::string find_loop(const std::string& model_dir, int desired_depth = 0);
    int loop_passes() const;

private:
    // One speculative round; sampler null: greedy acceptance.
    void mtp_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    void dflash_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mi
