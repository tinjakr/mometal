// Parameter structs shared by the C++ host and the Metal shaders. Both sides include this
// file, and the static_asserts below pin each struct's size on the host.
#pragma once

#ifdef __METAL_VERSION__
    #define MOMETAL_U32  uint
    #define MOMETAL_I32  int
    #define MOMETAL_U16  ushort
    #define MOMETAL_I16  short
    #define MOMETAL_F32  float
#else
    #include <cstdint>
    #include <type_traits>
    #define MOMETAL_U32  uint32_t
    #define MOMETAL_I32  int32_t
    #define MOMETAL_U16  uint16_t
    #define MOMETAL_I16  int16_t
    #define MOMETAL_F32  float
    namespace mi {
#endif

struct QmmParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;
    MOMETAL_U32 K;
    MOMETAL_U32 add_residual;
};

struct QmmSkParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;
    MOMETAL_U32 K;
    MOMETAL_U32 add_residual;
    MOMETAL_U32 sk;
};

struct QmmSkNormParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;
    MOMETAL_U32 K;
    MOMETAL_U32 add_residual;
    MOMETAL_U32 sk;
    MOMETAL_F32 eps;
};

struct EmbedParams {
    MOMETAL_U32 M;
    MOMETAL_U32 D;
    MOMETAL_U32 V; // Token ids >= V read row 0. V == 0 or V >= 0x10000000 means a limit of 0x10000000.
};

struct NormParams {
    MOMETAL_U32 M;
    MOMETAL_U32 D;
    MOMETAL_F32 eps;
};

struct ArgmaxOut {
    MOMETAL_U32 idx;
    MOMETAL_F32 val;
};

struct LogitCand {
    MOMETAL_F32 val;
    MOMETAL_U32 id;
};

struct VerifyCompactParams {
    MOMETAL_U32 V;
    MOMETAL_U32 n_parts;
    MOMETAL_U32 max_cands;
    MOMETAL_F32 margin;
    MOMETAL_F32 repeat_penalty;
};

struct UnifiedAttnParams {
    MOMETAL_U32 Q_batch;
    MOMETAL_U32 kv_len;
    MOMETAL_U32 q_start_pos;
    MOMETAL_U32 num_splits;
    MOMETAL_F32 scale_log2;
    MOMETAL_U32 window_size;
    MOMETAL_U32 sink_tokens;
    MOMETAL_U32 ring_capacity;
    MOMETAL_U32 mask_mode;
    MOMETAL_U32 mask_base_pos;
    MOMETAL_U32 min_q_pos;
    MOMETAL_U32 max_q_pos;
    MOMETAL_U32 use_page_table;
    MOMETAL_U32 num_active_pages;
    MOMETAL_U32 page_table_stride;
    MOMETAL_U32 num_q_heads;
    MOMETAL_U32 num_kv_heads;
    MOMETAL_U32 head_dim;
    MOMETAL_U32 flags;
    MOMETAL_U32 pad0;
};

struct FullAttnParams {
    MOMETAL_U32 M;
    MOMETAL_U32 Hq;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 D;
    MOMETAL_U32 rotary_dim;
    MOMETAL_U32 pos;
    MOMETAL_U32 kv_len;
    MOMETAL_F32 rope_theta;
    MOMETAL_F32 eps;
    MOMETAL_F32 scale;
    MOMETAL_U32 num_splits;
    MOMETAL_I32 rope_offset;
    MOMETAL_U32 win_sink;
    MOMETAL_U32 win_recent;
};

struct KvCopyPageParams {
    MOMETAL_U32 src_entry;
    MOMETAL_U32 dst_entry;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 D;
    MOMETAL_U32 num_tokens;
    MOMETAL_U32 kv_bits;
    MOMETAL_U32 pad0;
    MOMETAL_U32 pad1;
};

struct KvPagedTransferParams {
    MOMETAL_U32 start_tok;
    MOMETAL_U32 num_tokens;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 D;
    MOMETAL_U32 kv_bits;
    MOMETAL_U32 dir;
    MOMETAL_U32 flat_offset;
    MOMETAL_U32 pad0;
};

struct PenaltyCompactParams {
    MOMETAL_U32 V;
    MOMETAL_U32 n_parts;
    MOMETAL_U32 max_cands;
    MOMETAL_F32 margin;
    MOMETAL_F32 repeat_penalty;
    MOMETAL_F32 presence_penalty;
    MOMETAL_F32 inv_temp;
    MOMETAL_U32 seen_words;
};

struct TfcQsaParams {
    MOMETAL_U32 M;
    MOMETAL_U32 pos;
    MOMETAL_U32 row0;
    MOMETAL_U32 n_blocks;
    MOMETAL_U32 stride;
    MOMETAL_U32 ring_mask;
    MOMETAL_U32 topk;
    MOMETAL_U32 sel_stride;
    MOMETAL_U32 num_splits;
    MOMETAL_U32 proj_stride;
    MOMETAL_U32 k_off;
    MOMETAL_U32 do_q;
    MOMETAL_U32 rotary_dim;
    MOMETAL_F32 rope_theta;
    MOMETAL_F32 eps;
    MOMETAL_F32 score_div;
    MOMETAL_F32 scale_log2;
    MOMETAL_U32 slice;
    MOMETAL_U32 cand_stride;
    MOMETAL_I32 rope_offset;
    MOMETAL_I32 partial_pos3d[3];
    MOMETAL_U32 has_partial_pos3d;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(QmmParams)             == 16,  "QmmParams ABI mismatch");
static_assert(sizeof(QmmSkParams)           == 20,  "QmmSkParams ABI mismatch");
static_assert(sizeof(QmmSkNormParams)       == 24,  "QmmSkNormParams ABI mismatch");
static_assert(sizeof(EmbedParams)           == 12,  "EmbedParams ABI mismatch");
static_assert(sizeof(NormParams)            == 12,  "NormParams ABI mismatch");
static_assert(sizeof(ArgmaxOut)             == 8,   "ArgmaxOut ABI mismatch");
static_assert(sizeof(LogitCand)             == 8,   "LogitCand ABI mismatch");
static_assert(sizeof(VerifyCompactParams)   == 20,  "VerifyCompactParams ABI mismatch");
static_assert(sizeof(UnifiedAttnParams)     == 80,  "UnifiedAttnParams ABI mismatch");
static_assert(sizeof(FullAttnParams)        == 56,  "FullAttnParams ABI mismatch");
static_assert(sizeof(KvCopyPageParams)      == 32,  "KvCopyPageParams ABI mismatch");
static_assert(sizeof(KvPagedTransferParams) == 32,  "KvPagedTransferParams ABI mismatch");
static_assert(sizeof(PenaltyCompactParams)  == 32,  "PenaltyCompactParams ABI mismatch");
static_assert(sizeof(TfcQsaParams)          == 96,  "TfcQsaParams ABI mismatch");

static_assert(std::is_trivially_copyable_v<QmmParams>);
static_assert(std::is_trivially_copyable_v<UnifiedAttnParams>);
static_assert(std::is_trivially_copyable_v<FullAttnParams>);

} // namespace mi
#endif

#undef MOMETAL_U32
#undef MOMETAL_I32
#undef MOMETAL_U16
#undef MOMETAL_I16
#undef MOMETAL_F32
