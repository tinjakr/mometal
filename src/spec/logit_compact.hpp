#pragma once

// Unified penalty-aware GPU logit compaction + 31 KiB packed SeenBitset mirror.
// Replaces legacy logit_compact_scan, Qwen4's duplicate tfc_vcompact_*, and decoupled 248 KiB
// uint8 seen masks across Qwen3.8 and Qwen4 with ONE single offline common.metallib implementation
// specialized via FC_HAS_PENALTIES (slot 38).

#include "metal_ctx.hpp"
#include "mometal_abi.h"
#include "sampler.hpp"
#include "spec_engine.hpp"

#include <cstdint>
#include <vector>

namespace mi::spec {

class LogitCompactor {
public:
    LogitCompactor() = default;
    ~LogitCompactor();

    LogitCompactor(const LogitCompactor&) = delete;
    LogitCompactor& operator=(const LogitCompactor&) = delete;
    LogitCompactor(LogitCompactor&&) = delete;
    LogitCompactor& operator=(LogitCompactor&&) = delete;

    // Allocates shared compaction & 31 KiB SeenBitset buffers and compiles FC_HAS_PENALTIES={0,1} PSOs
    // from the embedded `common` metallib.
    void init(MetalContext& ctx, uint32_t vocab_size, uint32_t max_rows, uint32_t max_cands);

    bool ready() const noexcept { return ready_; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t max_rows() const noexcept { return max_rows_; }
    uint32_t max_cands() const noexcept { return max_cands_; }
    uint32_t seen_words() const noexcept { return seen_words_; }

    // Synchronizes the 31 KiB packed uint32 GPU SeenBitset incrementally from `sampler`.
    void sync_seen(const Sampler* sampler);
    void reset_seen() noexcept;

    // Appends all owned Metal buffers so callers can register/remove them in MTLResidencySet.
    std::vector<id> buffers() const;

    // Direct accessors to shared host-visible results & bitset (also fed into DFlash candidate selector).
    id seen_bitset_buffer() const noexcept { return buf_seen_bitset_; }
    const uint32_t* seen_bitset_words() const noexcept;
    const LogitCand* cands_host() const noexcept;
    const uint32_t* counts_host() const noexcept;

    // Mode A (Qwen4): row_max extracted from precomputed argmax IDs (`v2_logit_compact_prep_argmax`).
    // Call `barrier()` between head argmax and this call (this method inserts its own barrier between prep & scan).
    void encode_from_argmax(id enc_id, id logits_buf, id argmax_ids_buf,
                            uint32_t M, const Sampler* sampler, uint32_t row_offset = 0u);

    // Mode B: caller-provided cands/counts/row_max buffers (reduces argmax_stage1 partials then scans).
    void encode_from_parts_into(id enc_id, id logits_buf, id argmax_parts_buf, uint32_t n_parts,
                                id row_max_buf, id cands_buf, id cnt_buf,
                                uint32_t M, const Sampler* sampler, uint32_t row_offset = 0u);

private:
    MetalContext* ctx_ = nullptr;
    bool ready_ = false;
    uint32_t vocab_size_ = 0u;
    uint32_t max_rows_ = 0u;
    uint32_t z_cap_rows_ = 0u;
    uint32_t max_cands_ = 0u;
    uint32_t seen_words_ = 0u;

    id pso_max2_fast_ = nil;
    id pso_max2_pen_  = nil;
    id pso_prep_fast_ = nil;
    id pso_prep_pen_  = nil;
    id pso_scan_fast_ = nil;
    id pso_scan_pen_  = nil;

    id buf_seen_bitset_ = nil; // shared uint32[seen_words_] (31 KiB for 248k vocab)
    id buf_row_max_     = nil; // private float[max_rows_]
    id buf_cands_       = nil; // shared LogitCand[max_rows_ * max_cands_]
    id buf_cnt_         = nil; // shared uint32[max_rows_]
    id buf_z_lo_        = nil; // private uint32[max_rows_]
    id buf_z_hi_        = nil; // private uint32[max_rows_]

    SeenBitsetMirror seen_mirror_;
};

} // namespace mi::spec
