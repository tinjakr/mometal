// QSA indexer and sparse attention of Qwen4's attention layers (mlx-lm qwen4_exp QSAIndexer and
// Attention._sparse_attention), on kernels generated from src/kgen/kgen_qsa.cpp.
//
// While a token has at most topk complete blocks before it (positions up to compress * topk + compress - 2: 2050 for
// budget 2048), the selection is every block and the model keeps its dense causal pass. Past that, each query attends to
// its topk best complete blocks and its own partial block. The block keys are kept for every token from the start, so
// the switch needs no recomputation.
#pragma once

#import <Metal/Metal.h>

#include "qwen4_parts.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace q4m {

struct QsaDims {
    uint32_t D = 2048;                                   // hidden_size
    uint32_t IH = 4, ID = 128, compress = 4;             // indexer_n_heads, indexer_head_dim, indexer_compress_ratio
    uint32_t topk = 512;                                 // indexer_budget / indexer_compress_ratio
    uint32_t Hq = 16, Hkv = 2, Dh = 256;                 // the attention's heads and head_dim
    uint32_t rotary_dim = 64;                            // head_dim * partial_rotary_factor (the indexer uses the same)
    float rope_theta = 1e7f, eps = 1e-6f;
    uint32_t max_rows = 512;                             // the largest M of any encode call
    uint32_t kv_bits = 16;                               // 16 (FP16), 8 (Q8_G64), or 4 (Q4_G64)
    bool bkeys_f16 = false;                              // store QSA queries and block keys in FP16
    // Calls of at most 8 rows split the top-k in two stages (slices of the row, then their candidates) from this many
    // complete blocks on; topk2_slice is the slice length in blocks (0: about sqrt(blocks x topk), at least 2 topk).
    uint32_t topk2_min_blocks = 16384, topk2_slice = 0;
};

// "model.layers.<i>.self_attn.indexer": index_qk_proj [(IH + 1) ID, D] (IH query heads, then the key), and its rows
// IH ID .. (IH + 1) ID as a key-only view; q_layernorm and k_layernorm bf16 [ID], folded (1 + w).
struct QsaWeights {
    Q4W proj, proj_k;
    mi::TensorView q_ln, k_ln;
};
QsaWeights load_qsa(const mi::SafetensorsStore& st, const std::string& prefix, const QsaDims& d);

// Position / 3D M-RoPE parameters for Qwen4 attention and QSA indexer prep.
struct RopeArgs {
    int32_t rope_offset = 0;               // 1D decode/text offset (logical_pos + rope_offset)
    id pos3d = nil;                        // optional shared int32 [M, 3] buffer for 3D M-RoPE
    size_t pos3d_off = 0;                  // byte offset into pos3d
    int32_t partial_pos3d[3] = {0, 0, 0};  // 3D (t, h, w) of logical token `pos - (pos % CR)` when pos % CR != 0
    bool has_partial_pos3d = false;        // override 1D `first + rope_offset` for the partial block crossing pos
};

// Indexer state of one attention layer: the raw keys of the last `ring` tokens (float32 [ring, ID], row t & (ring - 1))
// and the Q4KvSlabTable buffer holding paged block-key slabs in bkeys.
struct QsaState {
    id ring = nil;
    id bkeys = nil;
};

class Qsa {
public:
    Qsa();
    ~Qsa();
    Qsa(const Qsa&) = delete;
    Qsa& operator=(const Qsa&) = delete;

    void init(id<MTLDevice> dev, const QsaDims& d);
    const QsaDims& dims() const;

    // Paged QSA ring state (s.bkeys is set by the caller to the Q4KvSlabTable buffer).
    QsaState new_state();
    static size_t state_bytes(const QsaDims& d, uint32_t tokens);

    // Whether the M tokens at pos..pos+M-1 need the selection: the last one has more than topk complete blocks.
    bool sparse(uint32_t pos, uint32_t M) const;

    // float32 [max_rows, (IH + 1) ID]: where the caller's index_qk_proj (or key-only) projection goes.
    id proj() const;

    // q RMSNorm and RoPE (with_q: the projection is the full one), the raw keys into the ring, the keys of the blocks
    // this chunk completes. One dispatch, no barrier. In paged mode, s.bkeys holds the Q4KvSlabTable buffer and phys_pt
    // is the physical page table.
    void encode_prep(id<MTLComputeCommandEncoder> enc, const QsaWeights& w, const QsaState& s, uint32_t M, uint32_t pos,
                     bool with_q, id phys_pt = nil, const RopeArgs& rope = {});
    // Same as encode_prep, reading raw projection rows from caller-supplied proj_buf instead of internal proj().
    void encode_prep_from(id<MTLComputeCommandEncoder> enc, const QsaWeights& w, const QsaState& s, id proj_buf,
                          uint32_t M, uint32_t pos, bool with_q, id phys_pt = nil, const RopeArgs& rope = {});
    // Scores and top-k blocks of every row (needs encode_prep with with_q before it, then a barrier). Ends with the last
    // top-k dispatch; puts barriers between its own dispatches. steps (timing): 1 scores only, 2 top-k only, 3 both.
    void encode_select(id<MTLComputeCommandEncoder> enc, const QsaState& s, uint32_t M, uint32_t pos, int steps = 3,
                       id phys_pt = nil);
    // Attention of each row over its selection (needs encode_select, then a barrier): q and gate float32 [M, Hq, Dh]
    // (the attention's Q prep), K and V the flat half caches [token, Hkv, Dh]. splits == 1: gated half output into
    // out [M, Hq Dh]; else split partials into out [M, Hq, splits, Dh] and part_lse for attn_combine.
    void encode_attn(id<MTLComputeCommandEncoder> enc, id q, id k_cache, id v_cache, id gate, id out, id part_lse, uint32_t M,
                     uint32_t pos, uint32_t splits);

    // The last selection (shared storage): sel uint32 [max_rows, sel_stride()] (row m: cnt[m] block ids, the picked blocks
    // ascending, then the own partial block), cnt uint32 [max_rows].
    id sel() const;
    id cnt() const;
    id q_buf() const;
    id scores_buf();
    id cand_s_buf() const;
    id cand_i_buf() const;
    uint32_t topk_tg() const;
    uint32_t ring_mask() const;
    uint32_t sel_stride() const;
    static constexpr size_t kScoreBytes = size_t(32) << 20;
    static constexpr uint32_t kMaxParts = 64u;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m
