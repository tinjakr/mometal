// QSA indexer and sparse attention (see qwen4_qsa.hpp). Uses offline embedded shaders/tfc/tfc_qsa.metal.
//
// Per chunk of M tokens at pos, after the caller's index_qk_proj projection:
//   prep    one dispatch: q RMSNorm + RoPE (sparse chunks only), raw keys into the ring, keys of the completed blocks
//   select  scores [rows, blocks] then the top-k per row, in passes of as many rows as the score buffer holds (32 MB);
//           at most 8 rows over many blocks take the top-k in two stages (per slice of the row, then over the candidates)
//   attn    one dispatch over (M, Hkv, splits)
// Scratch: the projection (max_rows x 640 float), the indexer queries, the selection (max_rows x 520 uint32), the scores,
// the two-stage top-k candidates (8 rows x 64 slices x topk, score and block).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_qsa.hpp"

#include "mometal_fc.h"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace q4m {

namespace {

struct QsaParams {
    uint32_t M, pos, row0, n_blocks, stride, ring_mask, topk, sel_stride, num_splits, proj_stride, k_off, do_q, rotary_dim;
    float rope_theta, eps, score_div, scale_log2;
    uint32_t slice, cand_stride;
    int32_t rope_offset;
    int32_t partial_pos3d[3];
    uint32_t has_partial_pos3d;
};
static_assert(sizeof(QsaParams) == 96, "QsaParams layout");

// Raw-key rows per layer: a power of two of at least 1024 and of more than max_rows + compress - 1, so the rows a prep
// dispatch reads (the partial block before pos) and writes (pos..pos+M-1) never meet.
uint32_t ring_rows(const QsaDims& d) {
    uint32_t r = 1024u;
    while (r < d.max_rows + d.compress) r *= 2u;
    return r;
}
constexpr size_t kScoreBytes = size_t(32) << 20;       // score scratch; prefill passes cover as many rows as fit
constexpr uint32_t kMaxParts = 64;                     // slices of a two-stage top-k

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline void barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

id<MTLComputePipelineState> qsa_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
    uint32_t imm_mask = 0u) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_qsa", lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

void validate_qsa_dims(const QsaDims& d) {
    if (d.ID != 128u) throw std::runtime_error("qwen4 QSA: QSA templates need indexer_head_dim 128 (32 lanes x 4 values)");
    if (d.IH == 0u || 8u % d.IH != 0u) throw std::runtime_error("qwen4 QSA: QSA scoring needs indexer_n_heads dividing 8");
    if (d.compress == 0u || 16u % d.compress != 0u) throw std::runtime_error("qwen4 QSA: QSA attention needs compress_ratio dividing 16");
    if (d.Dh != 256u) throw std::runtime_error("qwen4 QSA: QSA attention needs head_dim 256");
    if (d.Hkv == 0u || d.Hq % d.Hkv != 0u || d.Hq / d.Hkv > 8u)
        throw std::runtime_error("qwen4 QSA: QSA attention needs Hq a multiple of Hkv, at most 8 per KV head");
    if (d.kv_bits != 16u && d.kv_bits != 8u && d.kv_bits != 4u)
        throw std::runtime_error("qwen4 QSA: QSA attention needs kv_bits in {16, 8, 4}");
    if (d.paged && d.compress != 4u)
        throw std::runtime_error("qwen4 QSA: QSA paged slabs need compress_ratio 4 (8 blocks per 32-token page)");
    if (!d.paged && d.kv_bits != 16u)
        throw std::runtime_error("qwen4 QSA: QSA flat attention supports 16-bit KV only");
}

// Rows lo..lo+n of a quantized (or unquantized) weight as a weight of its own.
Q4W q4_rows(const Q4W& w, uint32_t lo, uint32_t n) {
    Q4W r = w;
    const size_t wrow = w.qspec.row_bytes(w.in);
    r.w.offset += size_t(lo) * wrow;
    if (r.w.host_ptr != nullptr) r.w.host_ptr += size_t(lo) * wrow;
    r.w.nbytes = size_t(n) * wrow;
    r.w.shape[0] = n;
    if (w.qspec.is_unquantized()) {
        r.s = r.w;
        r.b = r.w;
    } else {
        const size_t srow = w.qspec.scale_row_bytes(w.in);
        for (mi::TensorView* t : {&r.s, &r.b}) {
            t->offset += size_t(lo) * srow;
            if (t->host_ptr != nullptr) t->host_ptr += size_t(lo) * srow;
            t->nbytes = size_t(n) * srow;
            t->shape[0] = n;
        }
    }
    r.out = n;
    if (w.is_q4_g64() && w.tile.valid() && (lo & 31u) == 0u && (n & 31u) == 0u) {
        const size_t slab_bytes = static_cast<size_t>(w.in / 64u) * 4u * 288u;
        r.tile.offset += static_cast<size_t>(lo / 32u) * slab_bytes;
        if (r.tile.host_ptr != nullptr) r.tile.host_ptr += static_cast<size_t>(lo / 32u) * slab_bytes;
        r.tile.nbytes = static_cast<size_t>(n / 32u) * slab_bytes;
    } else {
        r.tile = {};
    }
    return r;
}

}  // namespace

QsaWeights load_qsa(const mi::SafetensorsStore& st, const std::string& prefix, const QsaDims& d,
                    const mi::QuantConfigMap* qcfg) {
    QsaWeights w;
    w.proj = load_q4w(st, prefix + ".index_qk_proj", qcfg, d.D);
    w.q_ln = st.get(prefix + ".q_layernorm.weight");
    w.k_ln = st.get(prefix + ".k_layernorm.weight");
    if (w.proj.experts != 0 || w.proj.out != (d.IH + 1u) * d.ID || w.proj.in != d.D)
        throw std::runtime_error(prefix + ".index_qk_proj: expected [(indexer_n_heads + 1) * indexer_head_dim, hidden_size]");
    if (w.q_ln.dtype != mi::DType::BF16 || w.k_ln.dtype != mi::DType::BF16 || w.q_ln.numel() != d.ID || w.k_ln.numel() != d.ID)
        throw std::runtime_error(prefix + ": q_layernorm and k_layernorm must be bf16 [indexer_head_dim]");
    w.proj_k = q4_rows(w.proj, d.IH * d.ID, d.ID);
    return w;
}

struct Qsa::Impl {
    QsaDims d;
    id<MTLDevice> dev = nil;
    id<MTLComputePipelineState> prep = nil, prep_mrope = nil, score2 = nil, score8 = nil, topk = nil, attn = nil, attn32 = nil, topk_part = nil, topk_merge = nil;
    id<MTLBuffer> proj = nil, q = nil, sel = nil, cnt = nil, scores = nil, cand_s = nil, cand_i = nil;
    uint32_t sel_stride = 0;
    uint32_t topk_tg = 1024u;

    id<MTLBuffer> buffer(size_t bytes, bool zero = true) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        if (b == nil) throw std::runtime_error("qwen4 QSA: buffer allocation of " + std::to_string(bytes) + " bytes failed");
        if (zero) std::memset([b contents], 0, [b length]);
        return b;
    }
    QsaParams params(uint32_t M, uint32_t pos) const {
        QsaParams p{};
        p.M = M;
        p.pos = pos;
        p.ring_mask = ring_rows(d) - 1u;
        p.topk = d.topk;
        p.sel_stride = sel_stride;
        p.num_splits = 1u;
        p.proj_stride = (d.IH + 1u) * d.ID;
        p.k_off = d.IH * d.ID;
        p.do_q = 1u;
        p.rotary_dim = d.rotary_dim;
        p.rope_theta = d.rope_theta;
        p.eps = d.eps;
        p.score_div = std::sqrt(float(d.ID));
        p.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
        return p;
    }
};

Qsa::Qsa() : impl_(std::make_unique<Impl>()) {}
Qsa::~Qsa() = default;
const QsaDims& Qsa::dims() const { return impl_->d; }
id Qsa::proj() const { return impl_->proj; }
id Qsa::sel() const { return impl_->sel; }
id Qsa::cnt() const { return impl_->cnt; }
id Qsa::q_buf() const { return impl_->q; }
uint32_t Qsa::ring_mask() const { return ring_rows(impl_->d) - 1u; }
uint32_t Qsa::sel_stride() const { return impl_->sel_stride; }

void Qsa::init(id<MTLDevice> dev, const QsaDims& d) {
    Impl& I = *impl_;
    I.dev = dev;
    I.d = d;
    if (d.rotary_dim % 64u != 0u || d.rotary_dim > d.ID) throw std::runtime_error("qwen4 QSA: rotary_dim must be a multiple of 64, at most 128");
    if (d.topk == 0u) throw std::runtime_error("qwen4 QSA: indexer_budget must be at least indexer_compress_ratio");
    validate_qsa_dims(d);
    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_qsa_m30.metallib");
        if (lib == nil) throw std::runtime_error("qwen4 QSA: embedded tfc_qsa_m30.metallib unavailable");
        const std::string mode_tag = std::string(d.paged ? "paged_" : "flat_") + (d.bkeys_f16 ? "f16" : "f32");
        const uint32_t nq2 = (2u * d.IH) / 8u;
        const uint32_t nq8 = (8u * d.IH) / 8u;
        I.prep = qsa_tfc_pipeline(
            dev, lib, d.paged ? "tfc_qsa_prep_paged" : "tfc_qsa_prep_flat",
            {{mi::fc::FC_DIM_N, d.IH}, {mi::fc::FC_DIM_K, d.compress}},
            {{mi::fc::FC_BKEYS_F16, d.bkeys_f16}, {mi::fc::FC_M_ROPE, false}},
            d.paged ? 0x86u : 0x6u);
        I.prep_mrope = qsa_tfc_pipeline(
            dev, lib, d.paged ? "tfc_qsa_prep_paged" : "tfc_qsa_prep_flat",
            {{mi::fc::FC_DIM_N, d.IH}, {mi::fc::FC_DIM_K, d.compress}},
            {{mi::fc::FC_BKEYS_F16, d.bkeys_f16}, {mi::fc::FC_M_ROPE, true}},
            d.paged ? 0x86u : 0x6u);
        if (nq2 > 0u && (2u * d.IH) % 8u == 0u) {
            I.score2 = qsa_tfc_pipeline(
                dev, lib, "tfc_qsa_score_" + mode_tag + "_tq2_nq" + std::to_string(nq2),
                {{mi::fc::FC_DIM_N, d.IH}, {mi::fc::FC_DIM_K, d.compress}}, {}, d.paged ? 0x10u : 0u);
        }
        I.score8 = qsa_tfc_pipeline(
            dev, lib, "tfc_qsa_score_" + mode_tag + "_tq8_nq" + std::to_string(nq8),
            {{mi::fc::FC_DIM_N, d.IH}, {mi::fc::FC_DIM_K, d.compress}}, {}, d.paged ? 0x10u : 0u);
        const bool force_tg512 = (std::getenv("MOMETAL_QWEN4_TG512") != nullptr);
        I.topk_tg = 1024u;
        I.topk = qsa_tfc_pipeline(dev, lib, "tfc_qsa_topk_whole", {{mi::fc::FC_DIM_K, d.compress}});
        I.topk_part = qsa_tfc_pipeline(dev, lib, "tfc_qsa_topk_part", {{mi::fc::FC_DIM_K, d.compress}});
        I.topk_merge = qsa_tfc_pipeline(dev, lib, "tfc_qsa_topk_merge", {{mi::fc::FC_DIM_K, d.compress}});
        if (force_tg512 ||
            [I.topk maxTotalThreadsPerThreadgroup] < 1024u ||
            [I.topk_part maxTotalThreadsPerThreadgroup] < 1024u ||
            [I.topk_merge maxTotalThreadsPerThreadgroup] < 1024u) {
            I.topk_tg = 512u;
            I.topk = qsa_tfc_pipeline(dev, lib, "tfc_qsa_topk_whole_tg512", {{mi::fc::FC_DIM_K, d.compress}});
            I.topk_part = qsa_tfc_pipeline(dev, lib, "tfc_qsa_topk_part_tg512", {{mi::fc::FC_DIM_K, d.compress}});
            I.topk_merge = qsa_tfc_pipeline(dev, lib, "tfc_qsa_topk_merge_tg512", {{mi::fc::FC_DIM_K, d.compress}});
        }
        const std::vector<std::pair<uint32_t, uint32_t>> attn_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, d.Hq}, {mi::fc::FC_NUM_KV_HEADS, d.Hkv},
            {mi::fc::FC_KV_BITS, d.kv_bits}, {mi::fc::FC_DIM_K, d.compress}};
        const std::vector<std::pair<uint32_t, bool>> attn_b = {{mi::fc::FC_KV_PAGED, d.paged}};
        I.attn   = qsa_tfc_pipeline(dev, lib, "tfc_qsa_attn_bk16", attn_u32, attn_b, 0u);
        I.attn32 = qsa_tfc_pipeline(dev, lib, "tfc_qsa_attn_bk32", attn_u32, attn_b, 0u);
    }
    for (id<MTLComputePipelineState> ps : {I.topk, I.topk_part, I.topk_merge})
        if ([ps maxTotalThreadsPerThreadgroup] < I.topk_tg)
            throw std::runtime_error("qwen4 QSA: the top-k kernels need " + std::to_string(I.topk_tg) + " threads");
    if (d.topk2_slice != 0u && d.topk2_slice <= d.topk) throw std::runtime_error("qwen4 QSA: topk2_slice must exceed topk");
    I.sel_stride = (d.topk + 1u + 7u) & ~7u;
    const size_t R = d.max_rows;
    I.proj = I.buffer(R * (d.IH + 1u) * d.ID * 4u);
    I.q = I.buffer((R + 8u) * d.IH * d.ID * (d.bkeys_f16 ? 2u : 4u));
    I.sel = I.buffer(R * I.sel_stride * 4u);
    I.cnt = I.buffer(R * 4u);
    I.cand_s = I.buffer(size_t(8) * kMaxParts * d.topk * 4u);
    I.cand_i = I.buffer(size_t(8) * kMaxParts * d.topk * 4u);
}

size_t Qsa::state_bytes(const QsaDims& d, uint32_t tokens) {
    const size_t elem = d.bkeys_f16 ? 2u : 4u;
    return size_t(ring_rows(d)) * d.ID * 4u + (size_t(tokens / d.compress) + 64u) * d.ID * elem;
}

QsaState Qsa::new_state(uint32_t tokens) {
    Impl& I = *impl_;
    QsaState s;
    s.ring = I.buffer(size_t(ring_rows(I.d)) * I.d.ID * 4u);
    if (!I.d.paged) {
        s.blocks = tokens / I.d.compress + 64u;   // the score tiles read up to 32 blocks past the last one
        s.bkeys = I.buffer(size_t(s.blocks) * I.d.ID * (I.d.bkeys_f16 ? 2u : 4u));
    }
    return s;
}

void Qsa::grow(QsaState& s, uint32_t tokens, uint32_t valid_tokens, id blit) {
    Impl& I = *impl_;
    if (I.d.paged) return;
    const uint32_t blocks = tokens / I.d.compress + 64u;
    if (blocks <= s.blocks) return;
    const size_t elem = I.d.bkeys_f16 ? 2u : 4u;
    id<MTLBuffer> nb = I.buffer(size_t(blocks) * I.d.ID * elem, false);
    const size_t keep = std::min<size_t>(valid_tokens / I.d.compress, s.blocks) * I.d.ID * elem;
    if (keep > 0)
        [(id<MTLBlitCommandEncoder>)blit copyFromBuffer:(id<MTLBuffer>)s.bkeys sourceOffset:0 toBuffer:nb destinationOffset:0 size:keep];
    s.bkeys = nb;
    s.blocks = blocks;
}

bool Qsa::sparse(uint32_t pos, uint32_t M) const {
    return (uint64_t(pos) + M) / impl_->d.compress > impl_->d.topk;
}

void Qsa::encode_prep(id<MTLComputeCommandEncoder> enc, const QsaWeights& w, const QsaState& s, uint32_t M, uint32_t pos,
                      bool with_q, id phys_pt, const RopeArgs& rope) {
    const Impl& I = *impl_;
    if (M == 0 || M > I.d.max_rows) throw std::runtime_error("qwen4 QSA: row count outside 1..max_rows");
    if (!I.d.paged && (uint64_t(pos) + M) / I.d.compress > s.blocks)
        throw std::runtime_error("qwen4 QSA: the block-key buffer is too small");
    QsaParams p = I.params(M, pos);
    p.rope_offset = rope.rope_offset;
    p.partial_pos3d[0] = rope.partial_pos3d[0];
    p.partial_pos3d[1] = rope.partial_pos3d[1];
    p.partial_pos3d[2] = rope.partial_pos3d[2];
    p.has_partial_pos3d = rope.has_partial_pos3d ? 1u : 0u;
    if (!with_q) {
        p.do_q = 0u;
        p.proj_stride = I.d.ID;
        p.k_off = 0u;
    }
    const bool use_mrope = (rope.pos3d != nil && I.prep_mrope != nil);
    [enc setComputePipelineState:(use_mrope ? I.prep_mrope : I.prep)];
    bind_buffers(enc, {I.proj, w.q_ln, w.k_ln, I.q, s.ring, s.bkeys});
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    if (I.d.paged) [enc setBuffer:(id<MTLBuffer>)phys_pt offset:0 atIndex:7];
    if (use_mrope) [enc setBuffer:(id<MTLBuffer>)rope.pos3d offset:rope.pos3d_off atIndex:(I.d.paged ? 8 : 7)];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.IH + 1u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qsa::encode_select(id<MTLComputeCommandEncoder> enc, const QsaState& s, uint32_t M, uint32_t pos, int steps, id phys_pt) {
    Impl& I = *impl_;
    const uint32_t nb = (pos + M) / I.d.compress;          // complete blocks of the last row
    const uint32_t stride = (nb + 31u) & ~31u;
    if (I.scores == nil) I.scores = I.buffer(kScoreBytes);
    uint32_t rows = static_cast<uint32_t>(std::min<size_t>(M, kScoreBytes / (size_t(stride) * 4u)));
    if (rows < M) rows &= ~7u;
    if (rows == 0) throw std::runtime_error("qwen4 QSA: score buffer too small for one row group");
    if (steps != 3 && rows < M)
        throw std::invalid_argument("qwen4 QSA: split score/topk steps require all M rows to fit in score buffer");
    const bool small = (M <= 8u && I.score2 != nil);
    const uint32_t TQ = small ? 2u : 8u;
    // Few rows over many blocks: one threadgroup per row would run the whole top-k on one core; split each row into
    // slices of about sqrt(blocks x topk) blocks (the two stages then read about as many values each).
    uint32_t slice = 0, parts = 0;
    if (small && nb >= I.d.topk2_min_blocks && nb > I.d.topk) {
        slice = I.d.topk2_slice;
        if (slice == 0u) {
            slice = 2u * I.d.topk;
            while (uint64_t(slice) * slice < uint64_t(nb) * I.d.topk) slice *= 2u;
        }
        slice = std::max(slice, ceil_div(nb, kMaxParts));
        parts = ceil_div(nb, slice);
    }
    for (uint32_t row0 = 0; row0 < M; row0 += rows) {
        const uint32_t mp = std::min(rows, M - row0);
        QsaParams p = I.params(mp, pos);
        p.row0 = row0;
        p.n_blocks = nb;
        p.stride = stride;
        p.slice = slice;
        p.cand_stride = parts * I.d.topk;
        if (row0 > 0) barrier(enc);
        if (steps & 1) {
            [enc setComputePipelineState:(small ? I.score2 : I.score8)];
            bind_buffers(enc, {I.q, s.bkeys, I.scores});
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            if (I.d.paged) [enc setBuffer:(id<MTLBuffer>)phys_pt offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div((pos + row0 + mp) / I.d.compress, 32u), ceil_div(mp, TQ), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (steps == 3) barrier(enc);
        if ((steps & 2) && parts > 0u) {
            [enc setComputePipelineState:I.topk_part];
            bind_buffers(enc, {I.scores, I.cand_s, I.cand_i});
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(parts, mp, 1) threadsPerThreadgroup:MTLSizeMake(I.topk_tg, 1, 1)];
            barrier(enc);
            [enc setComputePipelineState:I.topk_merge];
            bind_buffers(enc, {I.cand_s, I.cand_i, I.sel, I.cnt});
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(mp, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.topk_tg, 1, 1)];
        } else if (steps & 2) {
            [enc setComputePipelineState:I.topk];
            bind_buffers(enc, {I.scores, I.sel, I.cnt});
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(mp, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.topk_tg, 1, 1)];
        }
    }
}

void Qsa::encode_attn(id<MTLComputeCommandEncoder> enc, id q, id k_cache, id v_cache, id gate, id out, id part_lse, uint32_t M,
                      uint32_t pos, uint32_t splits) {
    const Impl& I = *impl_;
    QsaParams p = I.params(M, pos);
    p.num_splits = std::max(1u, splits);
    [enc setComputePipelineState:(M > 8u && p.num_splits == 1u ? I.attn32 : I.attn)];
    bind_buffers(enc, {q, k_cache, v_cache, I.sel, I.cnt, gate, out, part_lse});
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(M, I.d.Hkv, p.num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

}  // namespace q4m
