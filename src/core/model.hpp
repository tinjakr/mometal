#pragma once

#include "../spec/spec_engine.hpp"
#include "memory_governor.hpp"
#include "sampler.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mi {

class Tokenizer;

struct EncodedImage {
    uint64_t content_hash = 0;
    int grid_t = 1;
    int grid_h = 0; // patch grid height (multiple of spatial_merge_size=2)
    int grid_w = 0; // patch grid width  (multiple of spatial_merge_size=2)
    int num_tokens() const { return grid_t * (grid_h / 2) * (grid_w / 2); }
    // Immutable float32 embeddings [num_tokens, out_hidden_size]. Copies of an EncodedImage share them.
    std::shared_ptr<const std::vector<float>> embeddings_shared;
    const float* embeddings_data() const { return embeddings_shared ? embeddings_shared->data() : nullptr; }
    size_t embeddings_size() const { return embeddings_shared ? embeddings_shared->size() : 0u; }
    bool embeddings_empty() const { return !embeddings_shared || embeddings_shared->empty(); }
};

struct RawFramePairSpec {
    // Mode A (zero-copy IOSurface): iosurface_id0 != 0. If iosurface_id1 != 0 && != iosurface_id0, packs true T=2 pair.
    uint32_t iosurface_id0 = 0;
    uint32_t iosurface_id1 = 0;
    // Mode B (raw linear BGRA/RGBA bytes): frame0_bytes != nullptr. If frame1_bytes != nullptr, packs true T=2 pair.
    const uint8_t* frame0_bytes = nullptr;
    size_t frame0_len = 0;
    const uint8_t* frame1_bytes = nullptr;
    size_t frame1_len = 0;
    uint32_t src_width = 0;
    uint32_t src_height = 0;
    uint32_t row_bytes0 = 0;
    uint32_t row_bytes1 = 0;
    uint32_t target_max_edge = 0; // 0 = default (1280); otherwise clamp output max edge to [256..2048]
    bool is_bgra = true;
    // Optional client-supplied 64-bit content key for Mode A (IOSurface) to avoid CPU IOSurfaceLock
    // + full-frame SHA-256 readback (~25 ms GPU->CPU sync). 0 = compute SHA-256 over IOSurface bytes.
    uint64_t client_hash = 0;
};

struct IngestedFrameResult {
    std::string miframe_url; // "miframe://<hex>" content-addressed URL usable in chat/responses API
    uint64_t content_hash = 0;
    int num_tokens = 0;
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    bool temporal_pair = false;
    bool zero_copy = false;
    bool cache_hit = false;
    double vis_ms = 0.0;
};

struct ModelInfo {
    std::string arch;         // "qwen38" or "inkling2"
    std::string model_dir;
    std::string quant_desc;
    int vocab_size = 0;
    int hidden_size = 0;
    int num_layers = 0;
    int num_visits = 0;
    int max_seq_len = 0;
    std::vector<int> eos_token_ids;
    size_t mapped_weight_bytes = 0;
    size_t kv_cache_bytes = 0;
    double load_time_ms = 0.0;
};

struct StepStats {
    double gpu_ms = 0.0;
    int tokens_processed = 0;
    int mtp_accepted = 0;
    int mtp_drafted = 0;
    int pld_hits = 0;
};

class Model {
public:
    virtual ~Model() = default;

    virtual const ModelInfo& info() const = 0;

    // Resets the KV, recurrent and conv caches to position 0.
    virtual void reset() = 0;

    // Rewinds model state to `target_pos` (default supports rewinding to 0 via reset()).
    virtual bool rewind_to(int target_pos) {
        if (target_pos == 0) {
            reset();
            return true;
        }
        return false;
    }

    // Current sequence position (number of tokens in the cache).
    virtual int position() const = 0;

    // Architectural speculative capabilities (gates Wide-DAG strictly on supports_tree_gdn).
    virtual spec::SpecCapabilities spec_capabilities() const { return {}; }

    // Runs the forward pass on tokens[0..n-1] and advances the cache by n.
    // Returns a pointer to a shared GPU buffer holding the logits [vocab_size] of the last token.
    // If out_argmax != nullptr, also computes the argmax on the GPU and writes the top token ID.
    virtual const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) = 0;

    // Greedy decode step: feeds one token and returns the next token ID. The argmax runs on the GPU,
    // so the logits are not read on the CPU.
    virtual int forward_greedy(int token, StepStats* stats = nullptr) = 0;

    // MTP / DFlash speculative decoding (optional, active when --mtp or --dflash is loaded)
    virtual bool has_mtp() const { return false; }
    virtual int mtp_depth() const { return 0; }

    // Runs one speculative draft-and-verify round starting from `anchor_token`, the most recently emitted
    // token, which has not yet been fed into the target cache.
    // Appends 1..(depth+1) tokens to `out_tokens`, each the target's greedy choice; the last is the bonus or
    // correction token. Advances the target and drafter caches and rolls back rejected draft tokens.
    virtual void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) {
        int next = forward_greedy(anchor_token, stats);
        out_tokens.push_back(next);
    }

    // Speculative draft-and-verify round with rejection sampling, for temperature > 0 or penalties.
    virtual bool supports_mtp_sampled() const { return false; }
    virtual void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) {
        (void)sampler;
        int next = forward_greedy(anchor_token, stats);
        out_tokens.push_back(next);
    }

    // Optional upper bound on tokens accepted in the next speculative round (<= 0 means unlimited).
    // It keeps a wide speculative round from advancing position() past max_tokens.
    virtual void set_max_spec_tokens(int max_tokens) { (void)max_tokens; }

    // Genuine Apple Neural Engine offload telemetry and runtime toggle (NORTH_STAR.md 4.8, M0 Item 8).
    // Offload counters increment only on completed forward-path CoreML predictions (never warm-up/ping).
    virtual bool has_ane() const noexcept { return false; }
    virtual int preferred_prefill_chunk_tokens() const noexcept { return 512; }
    virtual void set_ane_enabled(bool enabled) noexcept { (void)enabled; }
    virtual void set_ane_unaligned(bool enabled) noexcept { (void)enabled; }
    virtual uint64_t ane_offload_calls() const noexcept { return 0; }
    virtual uint64_t ane_offload_tokens() const noexcept { return 0; }
    virtual void reset_ane_offload_counters() noexcept {}

    // Vision / multimodal input (optional, active when the model has a vision_tower)
    virtual bool has_vision() const { return false; }
    virtual void warmup_vision() {}
    virtual int image_token_id() const { return -1; }
    virtual EncodedImage encode_image_url(const std::string& url) {
        (void)url;
        throw std::runtime_error("This model does not support vision inputs");
    }
    virtual int count_image_tokens_url(const std::string& url) const {
        (void)url;
        throw std::runtime_error("This model does not support vision inputs");
    }
    virtual IngestedFrameResult ingest_raw_frame_pair(const RawFramePairSpec& spec) {
        (void)spec;
        throw std::runtime_error("This model does not support raw vision frame ingest");
    }
    virtual const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr
    ) {
        (void)images;
        return forward(tokens, n_tokens, out_argmax, stats);
    }

    // Prefix-cache state files on disk (format in prefix_cache.hpp). Multimodal state carries its image hashes.
    virtual bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
        (void)path; (void)tokens;
        return false;
    }
    virtual bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
        (void)path; (void)out_tokens;
        return false;
    }
    virtual bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes) {
        return image_hashes.empty() ? save_state_to_file(path, tokens) : false;
    }
    virtual bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                      std::vector<uint64_t>& out_image_hashes) {
        out_image_hashes.clear();
        return load_state_from_file(path, out_tokens);
    }

    // A save may finish writing its file on another thread. Wait for it before scanning or reusing cache_dir.
    virtual bool has_pending_save() const { return false; }
    virtual void wait_pending_save() {}

    // In-RAM state snapshot ring, for rolling back or forking a conversation without a disk load
    virtual bool save_ram_snapshot(const std::vector<int>& tokens,
                                   const std::vector<uint64_t>& image_hashes = {},
                                   int pin_priority = 0) {
        (void)tokens; (void)image_hashes; (void)pin_priority;
        return false;
    }
    virtual int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                          std::vector<int>& out_tokens,
                                          const std::vector<uint64_t>& target_image_hashes = {},
                                          std::vector<uint64_t>* out_image_hashes = nullptr) {
        (void)target_tokens; (void)out_tokens; (void)target_image_hashes; (void)out_image_hashes;
        return 0;
    }
    virtual void clear_ram_snapshots() {}

    // Engine-thread memory pressure servicing & shared byte-budget metadata (Defects #16, #17).
    virtual size_t service_memory_pressure(MemoryPressureLevel lvl) {
        (void)lvl;
        return 0;
    }
    virtual uint64_t state_byte_budget() const noexcept { return 0; }
    virtual uint64_t kv_bytes_per_token() const noexcept { return 0; }
    virtual uint64_t state_slot_bytes() const noexcept { return 0; }

    // Keep-warm ping for the GPU and ANE between turns. It does not change model state.
    virtual void keep_warm() {}

    // Optional prefill cancellation hook, polled between prefill chunks
    virtual void set_prefill_cancel_check(std::function<bool()> fn) { (void)fn; }
    virtual bool was_prefill_cancelled() const { return false; }

    // Optional: adds workspace or repository tokens to the suffix corpus used for speculative drafting
    virtual void add_suffix_corpus(const int* tokens, int n_tokens) { (void)tokens; (void)n_tokens; }

    // -------------------------------------------------------------------------
    // Multi-sequence continuous batching & COW shared-prefix tree decoding
    // Default implementations expose a single default sequence (kDefaultSeq = 0)
    // with supports_batched_decode() == false.
    // -------------------------------------------------------------------------
    using SeqId = int;
    static constexpr SeqId kDefaultSeq = 0;
    static constexpr SeqId kInvalidSeq = -1;

    virtual bool supports_batched_decode() const { return false; }
    virtual int max_batch_seqs() const { return 1; }

    virtual SeqId alloc_seq() { return kInvalidSeq; }
    virtual SeqId fork_seq(SeqId src_seq) {
        (void)src_seq;
        return kInvalidSeq;
    }
    virtual void free_seq(SeqId seq) { (void)seq; }
    virtual void reset_seq(SeqId seq) {
        if (seq == kDefaultSeq) reset();
    }
    virtual int seq_position(SeqId seq) const {
        return (seq == kDefaultSeq) ? position() : -1;
    }
    virtual bool rewind_seq(SeqId seq, int target_pos) {
        return (seq == kDefaultSeq) ? rewind_to(target_pos) : false;
    }

    // Attempts zero-copy COW prefix attachment for an empty sequence `seq` from live radix pages / RAM snapshots.
    // Guarantees matched length < tokens.size() unless allow_exact is true, so at least 1 token remains to evaluate.
    virtual int attach_cached_prefix(SeqId seq, const std::vector<int>& tokens, bool allow_exact = false) {
        (void)seq; (void)tokens; (void)allow_exact;
        return 0;
    }

    virtual bool save_seq_ram_snapshot(SeqId seq, const std::vector<int>& tokens, int pin_priority = 0) {
        if (seq == kDefaultSeq) return save_ram_snapshot(tokens, {}, pin_priority);
        return false;
    }

    // Prefills a chunk of tokens on sequence `seq` without disturbing other active sequences.
    // When compute_logits is false, skips the LM head and returns nullptr.
    virtual const float* prefill_seq_chunk(SeqId seq, const int* tokens, int n_tokens,
                                           bool compute_logits, int* out_argmax = nullptr,
                                           StepStats* stats = nullptr) {
        if (seq == kDefaultSeq) {
            const float* lg = forward(tokens, n_tokens, out_argmax, stats);
            return compute_logits ? lg : nullptr;
        }
        throw std::runtime_error("Model does not support multi-sequence prefill_seq_chunk");
    }

    // Lockstep batched decode across B distinct active sequences in a single GPU pass.
    // Advances each seqs[b] by 1 token. When want_logits is true, returns [B, vocab_size] logits (row b = seqs[b]);
    // when false, skips logit store where supported and writes argmax[0..B-1] into out_argmax.
    virtual const float* forward_batch_decode(const SeqId* seqs, const int* tokens, int B,
                                              bool want_logits, int* out_argmax = nullptr,
                                              StepStats* stats = nullptr) {
        if (B == 1 && seqs && tokens && seqs[0] == kDefaultSeq) {
            if (!want_logits) {
                int am = forward_greedy(tokens[0], stats);
                if (out_argmax) out_argmax[0] = am;
                return nullptr;
            }
            return forward(tokens, 1, out_argmax, stats);
        }
        throw std::runtime_error("Model does not support forward_batch_decode");
    }

    // Single-active-sequence speculative fast-path for BatchScheduler (preserves full DFlash2/MTP
    // speed when B == 1 with no waiting/prefilling jobs, then seamlessly yields to forward_batch_decode
    // as soon as concurrent work arrives).
    virtual bool supports_seq_mtp(SeqId seq) const {
        return (seq == kDefaultSeq) && has_mtp();
    }
    virtual bool supports_seq_mtp_sampled(SeqId seq) const {
        return (seq == kDefaultSeq) && supports_mtp_sampled();
    }
    virtual void forward_seq_mtp_greedy(SeqId seq, int anchor_token, std::vector<int>& out_tokens,
                                        StepStats* stats = nullptr) {
        if (seq == kDefaultSeq) {
            forward_mtp_greedy(anchor_token, out_tokens, stats);
            return;
        }
        int next_tok = 0;
        (void)forward_batch_decode(&seq, &anchor_token, 1, /*want_logits=*/false, &next_tok, stats);
        out_tokens.push_back(next_tok);
    }
    virtual void forward_seq_mtp_sampled(SeqId seq, int anchor_token, Sampler& sampler,
                                         std::vector<int>& out_tokens, StepStats* stats = nullptr) {
        if (seq == kDefaultSeq) {
            forward_mtp_sampled(anchor_token, sampler, out_tokens, stats);
            return;
        }
        (void)sampler;
        int next_tok = 0;
        (void)forward_batch_decode(&seq, &anchor_token, 1, /*want_logits=*/false, &next_tok, stats);
        out_tokens.push_back(next_tok);
    }

    // Multi-sequence batched speculative decoding (e.g. DFlash 2 across B = 2..max_batch_spec_seqs()).
    // Each sequence `seqs[b]` advances from `anchor_tokens[b]` by 1..K verified tokens appended to
    // `out_tokens[b]` (clamped by `max_tokens[b]` when non-null and > 0). A null `samplers[b]` or
    // `samplers[b]->is_greedy()` selects exact greedy verification for that lane; otherwise lossless
    // rejection sampling is used (observing accepted tokens 0..n-2 on `samplers[b]` and leaving the
    // final emitted token unobserved for the caller, matching `forward_seq_mtp_sampled`).
    virtual bool supports_batch_spec() const { return false; }
    virtual int max_batch_spec_seqs() const { return 1; }
    virtual void forward_batch_spec(const SeqId* seqs,
                                    const int* anchor_tokens,
                                    Sampler* const* samplers,
                                    const int* max_tokens,
                                    int B,
                                    std::vector<int>* out_tokens,
                                    StepStats* stats = nullptr) {
        (void)max_tokens;
        if (B <= 0 || !seqs || !anchor_tokens || !out_tokens) return;
        bool all_greedy = true;
        if (samplers) {
            for (int b = 0; b < B; ++b) {
                if (samplers[b] && !samplers[b]->is_greedy()) {
                    all_greedy = false;
                    break;
                }
            }
        }
        std::vector<int> argmax_out(static_cast<size_t>(B), 0);
        const float* logits = forward_batch_decode(
            seqs, anchor_tokens, B, /*want_logits=*/!all_greedy, argmax_out.data(), stats);
        const int V = info().vocab_size;
        for (int b = 0; b < B; ++b) {
            const bool greedy = (!samplers || !samplers[b] || samplers[b]->is_greedy());
            const int tok = greedy
                ? argmax_out[static_cast<size_t>(b)]
                : samplers[b]->sample(logits + static_cast<size_t>(b) * static_cast<size_t>(V), V);
            out_tokens[b].push_back(tok);
        }
    }
};

} // namespace mi
