// Internal Qwen4Model::Impl layout and shared helpers across qwen4_{branches,load,forward,spec,state}.mm.
#pragma once

#include "../../core/options.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4.hpp"
#include "exec/step_runner.hpp"

#include "attn_exec.hpp"
#include "compute_pass.hpp"
#include "dflash.hpp"
#include "gdn_exec.hpp"
#include "json.hpp"
#include "linear_exec.hpp"
#include "linear_roles.hpp"
#include "logit_compact.hpp"
#include "metal_arena.hpp"
#include "metal_bind.hpp"
#include "mometal_fc.h"
#include "prefix_cache.hpp"
#include "spec_engine.hpp"
#include "spec_runner.hpp"
#include "state_bank.hpp"
#include "state_io.hpp"
#include "qwen4_ane.hpp"
#include "radix_kv.hpp"
#include "sampler.hpp"
#include "suffix_cache.hpp"
#include "tile_cache.hpp"
#include "dyn_prec_moe.hpp"
#include "fast_lmhead_cache.hpp"
#include "qtip_moe_cache.hpp"
#include "vision.hpp"
#include "wide_dag.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace q4m {

static inline double cb_gpu_ms(id<MTLCommandBuffer> cb) noexcept {
    const double s = cb.GPUStartTime, e = cb.GPUEndTime;
    return (e > s && s > 0.0) ? (e - s) * 1000.0 : 0.0;
}

static inline double cb_span_ms(id<MTLCommandBuffer> first, id<MTLCommandBuffer> last) noexcept {
    const double s = first.GPUStartTime, e = last.GPUEndTime;
    return (e > s && s > 0.0) ? (e - s) * 1000.0 : 0.0;
}

// Parameter structs, with the layouts the generated kernels declare (prelude(), gdn_rest_helpers(), attn_structs()).
struct QmmParams { uint32_t M, N, K, add_residual; };
struct QmmSkParams { uint32_t M, N, K, add_residual, sk; };
struct Q4GdnCoreRtHost { float eps_qk, eps_norm; uint32_t Dk, Dv, M, flush_keep, flags, _pad; };
struct ProjEditParams { uint32_t M, D, R, HC, slot_off, also_h; float scale; uint32_t _pad; };

// ABI-checked host structs matching shaders/qwen4_batch.metal.
static constexpr uint32_t kQ4bMaxBatch = 16u;
static constexpr uint32_t kQ4bMaxRows  = 32u;
struct Q4bSlotPtrsHost {
    uint64_t slot[kQ4bMaxBatch] = {};
};
static_assert(sizeof(Q4bSlotPtrsHost) == 128, "Q4bSlotPtrsHost ABI");

struct Q4bGdnParamsHost {
    uint32_t B, Dk, Dv, conv_off_bytes, ssm_off_bytes;
    float eps_qk, eps_norm;
    uint32_t S;
};
static_assert(sizeof(Q4bGdnParamsHost) == 32, "Q4bGdnParamsHost ABI");

struct Q4bGdnCommitParamsHost {
    uint32_t B, S, Dk, Dv, conv_off_bytes, ssm_off_bytes;
    uint32_t keep[kQ4bMaxBatch];
};
static_assert(sizeof(Q4bGdnCommitParamsHost) == 88, "Q4bGdnCommitParamsHost ABI");

struct Q4bPleParamsHost {
    uint32_t B, dil, ple_off_bytes, S;
    uint32_t head[kQ4bMaxBatch];
    uint32_t valid[kQ4bMaxBatch];
    uint32_t keep[kQ4bMaxBatch];
};
static_assert(sizeof(Q4bPleParamsHost) == 208, "Q4bPleParamsHost ABI");

struct Q4bAttnPrepParamsHost {
    uint32_t B, pt_stride, rotary_dim, proj_stride, k_off, do_q, qsa_tail_off_bytes, S;
    float rope_theta, eps;
    uint32_t seq_pos[kQ4bMaxRows];
    int32_t seq_rope_pos[kQ4bMaxRows];
    int32_t partial_pos3d[kQ4bMaxBatch][3];
    uint32_t has_partial_pos3d[kQ4bMaxBatch];
};
static_assert(sizeof(Q4bAttnPrepParamsHost) == 552, "Q4bAttnPrepParamsHost ABI");

struct Q4bQsaTailCommitParamsHost {
    uint32_t B, S, qsa_tail_off_bytes, pad;
    uint32_t old_pos[kQ4bMaxBatch];
    uint32_t keep[kQ4bMaxBatch];
};
static_assert(sizeof(Q4bQsaTailCommitParamsHost) == 144, "Q4bQsaTailCommitParamsHost ABI");

struct Q4bAttnDecParamsHost {
    uint32_t B, pt_stride, num_splits, S;
    float scale_log2;
    uint32_t seq_kv_len[kQ4bMaxRows];
};
static_assert(sizeof(Q4bAttnDecParamsHost) == 148, "Q4bAttnDecParamsHost ABI");

struct Q4bQsaParamsHost {
    uint32_t B, pt_stride, score_stride, topk, sel_stride, num_splits, slice, cand_stride;
    float score_div, scale_log2;
    uint32_t S;
    uint32_t seq_pos[kQ4bMaxRows];
};
static_assert(sizeof(Q4bQsaParamsHost) == 172, "Q4bQsaParamsHost ABI");

using mi::blocks::FullAttnParams;
using mi::blocks::UnifiedAttnParams;
using mi::blocks::UATTN_FLAG_HAS_GATE;
using mi::blocks::UATTN_FLAG_OUT_F16;
using mi::blocks::UATTN_FLAG_Q_HALF_H8;

constexpr uint32_t kMaxSplitSlots = 32768;   // (token, query head, KV split) partials of the attention passes
constexpr uint32_t kG1R = 1, kG1NSG = 4;      // decode GEMV: output rows per simdgroup, simdgroups per threadgroup
constexpr uint32_t kQ4dGdnSg = 32, kQ4dGdnSgFallback = 16;   // GDN decode core simdgroups per threadgroup
constexpr uint32_t kWyMinRows = 64;          // GDN calls with at least this many rows use the chunkwise (WY) recurrence

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline void barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

inline mi::blocks::Q4MatRef as_q4_ref(const Q4W& w) noexcept {
    mi::blocks::Q4MatRef ref{w.w, w.s, w.b, w.out, w.in, w.tile, w.tile_kind, w.tile_exp_base0, 0u};
    ref.quant = w.quant;
    ref.group_size = 64u;
    ref.scale_dtype = mi::blocks::MatRef::scale_dtype_from(w.s.dtype);
    return ref;
}

inline bool aligned16(const Q4W& w) {
    return as_q4_ref(w).aligned16();
}

inline id make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name, uint32_t imm_mask = 0u, bool tg_mult32 = true) {
    return mi::MetalContext::pipeline_cached(
        dev, "tfc_qwen4", lib, name, mi::PipelineHints::immutable_buffers(imm_mask, tg_mult32));
}

inline id make_tfc_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
                     const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
                     const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
                     uint32_t imm_mask = 0u, bool tg_mult32 = true) {
    return mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_qwen4", lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, tg_mult32));
}

inline uint32_t choose_splits(uint32_t kv_len, uint32_t Q_batch, uint32_t Hq, uint32_t Hkv, uint32_t D,
                              uint32_t gpu_cores, double bw_gbs, uint32_t max_split_slots, uint32_t BQ,
                              uint32_t kv_bits = 16u, uint32_t BK = 16u) {
    return mi::blocks::choose_split_kv(
        kv_len, Q_batch, Hq, Hkv, D, mi::blocks::kv_bits_to_quant_mode(kv_bits),
        gpu_cores, bw_gbs, max_split_slots, BQ, BK);
}

} // namespace q4m

namespace mi {

struct Qwen4Model::Impl {
    explicit Impl(MetalContext& c) : ctx(c) {
        mem_shedder_id = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
            const uint8_t v = static_cast<uint8_t>(lvl);
            uint8_t prev = pending_pressure_shed.load(std::memory_order_relaxed);
            while (v > prev && !pending_pressure_shed.compare_exchange_weak(prev, v, std::memory_order_release)) {}
            return 0u;
        });
    }
    ~Impl() {
        flush_hessian_save();
        ane_bg_cancel.store(true, std::memory_order_release);
        {
            std::thread th_join;
            {
                std::lock_guard<std::mutex> lk(ane_mtx);
                if (ane_bg_thread.joinable()) th_join = std::move(ane_bg_thread);
                ane_bg_active = false;
            }
            if (th_join.joinable()) th_join.join();
        }
        if (mem_shedder_id != 0) {
            MemoryGovernor::instance().unregister_shedder(mem_shedder_id);
            mem_shedder_id = 0;
        }
        wait_pending_save();
        for (auto& s : ram_snapshots) {
            if (s.save_cb != nil) {
                [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                s.save_cb = nil;
            }
            mi::state_bank::discard_and_release_buffer(s.state_buf);
            kv_pool.release_pages(s.page_slots);
        }
        ram_snapshots.clear();
        kv_pool.release_pages(active_kv_pages);
        for (int i = 0; i < kTotalSeqSlots; ++i) {
            kv_pool.release_pages(slots[i].kv_pages);
            slots[i].state_buf = nil;
            slots[i].df_k_cache.clear();
            slots[i].df_v_cache.clear();
        }
        for (size_t i = 0; i < free_state_pool.size(); ++i) {
            mi::state_bank::discard_and_release_buffer(free_state_pool[i]);
        }
        free_state_pool.clear();
        ane_backup_buf = nil;
        for (auto& p : free_df_ring_pool) {
            for (id b : p.first) mi::state_bank::discard_and_release_buffer(b);
            for (id b : p.second) mi::state_bank::discard_and_release_buffer(b);
        }
        free_df_ring_pool.clear();
        if (ctx.supports_residency_set()) {
            std::vector<id> all_dead;
            all_dead.reserve(res_allocs.size() + ane_res_allocs.size() + resident_slab_bufs.size() + slot_state_res_allocs.size());
            all_dead.insert(all_dead.end(), res_allocs.begin(), res_allocs.end());
            all_dead.insert(all_dead.end(), ane_res_allocs.begin(), ane_res_allocs.end());
            all_dead.insert(all_dead.end(), resident_slab_bufs.begin(), resident_slab_bufs.end());
            all_dead.insert(all_dead.end(), slot_state_res_allocs.begin(), slot_state_res_allocs.end());
            if (!all_dead.empty()) ctx.remove_resident_allocations(all_dead, /*commit_now=*/true);
        }
        ane_res_allocs.clear();
        slot_state_res_allocs.clear();
    }
    MetalContext& ctx;
    std::vector<id> res_allocs;           // non-slab buffers registered in ctx.residency_set()
    std::vector<id> ane_res_allocs;       // ANE buffers registered in ctx.residency_set() (protected by ane_mtx)
    std::vector<id> resident_slab_bufs;   // paged KV/bkeys slab buffers registered in ctx.residency_set()
    std::vector<id> slot_state_res_allocs;// lazy per-slot packed state buffers registered in ctx.residency_set()
    ModelInfo info;
    q4m::Dims dims;
    q4m::BranchDims bd;
    int ctx_limit = 2048;
    size_t gdn_state_bytes = 0;
    struct Layer {
        bool attn = false;
        int state = -1;   // index into gdn or kv
        int ple = -1;     // index into ples
        q4m::HcWeights attn_hc, mlp_hc;
        q4m::MoeWeights moe;
        q4m::GdnWeights gdn;
        q4m::AttnWeights at;
    };
    std::vector<Layer> layers;
    struct ExecStep {
        size_t layer_idx = 0;
        int state = -1;
        int pass = 0;
        bool save_anchor = false;
        bool workspace_entry = false;
        bool cross_mixer = false;
        bool save_s0 = false;
        bool save_sprev = false;
        bool apply_loop_cd = false;
        bool is_final_pass = true;
    };
    std::vector<ExecStep> exec_steps;
    q4m::LoopAdapter loop;
    id h_anchor = nil, h_sprev = nil, h_s0 = nil;
    id h_anchor1 = nil, h_sprev1 = nil, h_s01 = nil;
    id h_anchor2 = nil, h_sprev2 = nil, h_s02 = nil;
    q4m::HcWeights final_hc;
    q4m::Q4W lm_head;
    SafetensorsStore store;
    SafetensorsStore store_moe_prefill;
    TileQ4Cache tile_cache;
    DynPrecMoeCache dyn_moe_cache;
    DynPrecMode dyn_prec_mode = DynPrecMode::Off;
    FastLmHeadCache fast_lmhead_cache;
    FastLmHeadEncoder fast_lmhead_enc;
    FastLmHeadMode fast_lmhead_mode = FastLmHeadMode::Off;
    uint32_t fast_lmhead_k = 0u;
    static constexpr uint32_t kQtipMaxRows = 512u;
    uint32_t qtip_max_rows = 0u;
    QtipMoeCache qtip_cache;
    QtipMoeEncoder qtip_enc;
    QtipMoeMode qtip_mode = QtipMoeMode::Off;
    bool has_fast_lmhead() const noexcept {
        return fast_lmhead_mode != FastLmHeadMode::Off &&
               fast_lmhead_cache.ready() && fast_lmhead_enc.ready();
    }
    bool can_use_fast_lmhead(uint32_t M) const noexcept {
        return has_fast_lmhead() && M >= 1u && M <= fast_lmhead_enc.max_M();
    }
    NativeLmHeadView make_native_lm_head() const noexcept {
        NativeLmHeadView nh{};
        nh.W = lm_head.w;
        nh.S = lm_head.s;
        nh.B = lm_head.b;
        nh.tile = lm_head.tile;
        nh.V = lm_head.out;
        nh.D = lm_head.in;
        nh.tile_is_272 = lm_head.is_tile272();
        nh.tile_exp_base = lm_head.tile_exp_base0;
        nh.prefer_tile = false;
        return nh;
    }
    void encode_fast_lmhead_argmax(id<MTLComputeCommandEncoder> enc,
                                   id x_buf, size_t x_off, uint32_t M,
                                   id out_argmax_buf, size_t out_argmax_off = 0u) const {
        if (lm_head.is_q4()) {
            fast_lmhead_enc.encode_argmax(enc, fast_lmhead_cache.view(), make_native_lm_head(),
                                          x_buf, x_off, M, out_argmax_buf, out_argmax_off, nil, 0u,
                                          fast_lmhead_k, /*x_is_f32=*/false);
        } else {
            fast_lmhead_enc.encode_argmax_custom_s2(
                enc, fast_lmhead_cache.view(), x_buf, x_off, M,
                [this](id cb_enc, id xf16, size_t xoff, id cids, id cvals, uint32_t cb_M, uint32_t K_sh) {
                    br.encode_s2_gather((id<MTLComputeCommandEncoder>)cb_enc, lm_head, xf16, xoff, cb_M,
                                        cids, cvals, K_sh);
                },
                out_argmax_buf, out_argmax_off, nil, 0u, fast_lmhead_k, /*x_is_f32=*/false);
        }
    }
    bool has_qtip_layer(size_t li) const noexcept {
        return qtip_mode != QtipMoeMode::Off && qtip_cache.ready() && qtip_enc.ready() &&
               qtip_cache.has_qtip_layer(li);
    }
    void encode_qtip_moe(id<MTLComputeCommandEncoder> enc, size_t li, id x_buf, id y_buf,
                         id h_buf, id inj_buf, uint32_t M, bool inject_hc);
    void encode_qtip_moe_routed(id<MTLComputeCommandEncoder> enc, size_t li, id x_buf, id y_buf, uint32_t M);
    CpuMmapQ4Weight embed;
    q4m::HyperConn hc;
    q4m::Moe moe;
    std::vector<std::unique_ptr<q4m::Ple>> ples;
    int32_t ple_eos_token_id = 248044;
    q4m::Branches br;
    std::vector<q4m::GdnState> gdn;
    std::vector<q4m::KvCache> kv;
    id e = nil, h = nil, x = nil, y = nil, inject = nil, h_last = nil, logits = nil, argmax = nil;
    int pos = 0;

    // Vision tower (lazy-loaded on first image) and 3D M-RoPE multimodal state.
    std::unique_ptr<QwenVisionTower> vision;
    int image_token_id = 248056;
    int rope_delta = 0;
    std::vector<uint64_t> active_image_hashes;
    uint64_t active_img_sig = 0;
    static constexpr uint32_t kPos3dRing = 16u;
    int32_t pos3d_ring[kPos3dRing][3] = {};
    id buf_mrope_pos = nil;

    void record_text_pos3d(int start_pos, int n_tokens, int cur_delta) noexcept {
        if (n_tokens <= 0) return;
        const int keep = std::min(n_tokens, static_cast<int>(kPos3dRing));
        const int t0 = start_pos + n_tokens - keep;
        for (int t = t0; t < start_pos + n_tokens; ++t) {
            const int32_t rp = static_cast<int32_t>(t + cur_delta);
            const uint32_t slot = static_cast<uint32_t>(t) & (kPos3dRing - 1u);
            pos3d_ring[slot][0] = rp;
            pos3d_ring[slot][1] = rp;
            pos3d_ring[slot][2] = rp;
        }
    }
    void record_mrope_pos3d(int start_pos, int n_tokens, const int* pos3d) noexcept {
        if (n_tokens <= 0 || pos3d == nullptr) return;
        const int keep = std::min(n_tokens, static_cast<int>(kPos3dRing));
        const int i0 = n_tokens - keep;
        for (int i = i0; i < n_tokens; ++i) {
            const uint32_t slot = static_cast<uint32_t>(start_pos + i) & (kPos3dRing - 1u);
            pos3d_ring[slot][0] = pos3d[static_cast<size_t>(i) * 3u + 0u];
            pos3d_ring[slot][1] = pos3d[static_cast<size_t>(i) * 3u + 1u];
            pos3d_ring[slot][2] = pos3d[static_cast<size_t>(i) * 3u + 2u];
        }
    }
    q4m::RopeArgs make_rope_args(uint32_t chunk_pos, int32_t cur_delta, id pos3d_buf = nil, size_t pos3d_off = 0,
                                 const int* batch_pos3d = nullptr, uint32_t batch_pos0 = 0u,
                                 bool text_batch_linear = false) const noexcept {
        q4m::RopeArgs r{};
        r.rope_offset = cur_delta;
        r.pos3d = pos3d_buf;
        r.pos3d_off = pos3d_off;
        const uint32_t cr = bd.qsa ? bd.qsa_dims.compress : 0u;
        if (cr > 1u && (chunk_pos % cr) != 0u) {
            const uint32_t first = chunk_pos - (chunk_pos % cr);
            if (batch_pos3d != nullptr && first >= batch_pos0) {
                const size_t idx = static_cast<size_t>(first - batch_pos0) * 3u;
                r.partial_pos3d[0] = batch_pos3d[idx + 0u];
                r.partial_pos3d[1] = batch_pos3d[idx + 1u];
                r.partial_pos3d[2] = batch_pos3d[idx + 2u];
            } else if (text_batch_linear && first >= batch_pos0) {
                const int32_t lin = static_cast<int32_t>(first) + cur_delta;
                r.partial_pos3d[0] = lin;
                r.partial_pos3d[1] = lin;
                r.partial_pos3d[2] = lin;
            } else {
                const uint32_t slot = first & (kPos3dRing - 1u);
                r.partial_pos3d[0] = pos3d_ring[slot][0];
                r.partial_pos3d[1] = pos3d_ring[slot][1];
                r.partial_pos3d[2] = pos3d_ring[slot][2];
            }
            const int32_t expected = static_cast<int32_t>(first) + cur_delta;
            r.has_partial_pos3d = (pos3d_buf != nil) ||
                                  (r.partial_pos3d[0] != expected ||
                                   r.partial_pos3d[1] != expected ||
                                   r.partial_pos3d[2] != expected);
        }
        return r;
    }

    // Paged COW RadixKvPool (main attention layers).
    RadixKvPool kv_pool;
    std::vector<uint32_t> active_kv_pages, synced_kv_pt;
    id buf_kv_pt = nil;

    // Multi-sequence continuous batching & COW shared-prefix tree decoding.
    // Slot 0 is Model::kDefaultSeq; slots 1..max_batch_seqs are dynamically allocated by BatchScheduler.
    // Invariant:
    //  - When active_dirty == true, live buffers (gdn[], ples[], kv[].idx.ring, active_kv_pages, pos,
    //    rope_delta, pos3d_ring, active_image_hashes, active_img_sig, token_history) own slots[active_seq]'s
    //    authoritative state and slots[active_seq].kv_pages is empty (zero duplicate refcnts).
    //  - When active_dirty == false (after sync_active_slot_out / during forward_batch_decode), every live slot
    //    owns its own packed GPU-private state_buf + kv_pages + metadata.
    static constexpr int kMaxBatchCap = static_cast<int>(q4m::kQ4bMaxBatch);
    static constexpr int kMaxSpecBatch = 4;
    static constexpr int kTotalSeqSlots = kMaxBatchCap + 1;
    int max_batch_seqs = 8;

    struct SlotLayout {
        size_t cs_bytes = 0;            // per GDN layer conv_state bytes
        size_t ss_bytes = 0;            // per GDN layer ssm_state bytes
        size_t gdn_layer_bytes = 0;     // cs_bytes + ss_bytes
        size_t gdn_total_bytes = 0;     // n_gdn * gdn_layer_bytes
        std::vector<size_t> ple_offs;   // byte offset of each PLE layer's conv_state
        std::vector<size_t> ple_bytes;  // byte size of each PLE layer's conv_state
        size_t ple_total_bytes = 0;
        size_t qsa_tail_base = 0;       // byte offset of per-attn-layer 4-row raw key tails
        size_t qsa_tail_layer_bytes = 0;// CR * ID * sizeof(float)
        size_t total_bytes = 0;

        size_t gdn_conv_off(size_t j) const noexcept { return j * gdn_layer_bytes; }
        size_t gdn_ssm_off(size_t j) const noexcept { return j * gdn_layer_bytes + cs_bytes; }
        size_t qsa_tail_off(size_t a) const noexcept { return qsa_tail_base + a * qsa_tail_layer_bytes; }
    } slot_layout;

    struct SeqSlot {
        bool in_use = false;
        int pos = 0;
        int rope_delta = 0;
        uint64_t img_sig = 0;
        std::vector<uint64_t> image_hashes;
        int32_t pos3d_ring[kPos3dRing][3] = {};
        std::vector<uint32_t> kv_pages;
        std::vector<int> token_history;
        std::vector<std::vector<int64_t>> ple_hist;
        std::vector<uint8_t> ple_valid;
        std::vector<uint32_t> ple_head;
        id state_buf = nil;
        std::vector<id> df_k_cache;
        std::vector<id> df_v_cache;
        int df_kv_len = 0;
        int df_ring_valid_from = 0;
        uint64_t df_n_seen = 0;
        uint64_t df_n_high = 0;
    };
    SeqSlot slots[kTotalSeqSlots];
    Model::SeqId active_seq = Model::kDefaultSeq;
    bool active_dirty = true;
    Model::SeqId spec_owner_seq = Model::kDefaultSeq;
    std::vector<id> free_state_pool;
    id ane_backup_buf = nil; // lazy pooled private buffer for ANE fault-recovery state backup (eliminates per-call allocs)
    std::vector<std::pair<std::vector<id>, std::vector<id>>> free_df_ring_pool;
    id buf_batch_pt = nil;
    size_t batch_pt_cap_elems = 0;
    id buf_batch_argmax = nil;
    id buf_batch_logits = nil;
    id buf_qsa_tail_stage = nil;        // tiny shared staging buffer (n_attn * CR * ID * 4 <= 20 KiB)

    struct BatchPso {
        id gdn_prework = nil;
        id gdn_rec = nil;
        uint32_t gdn_rec_tg = 1024u;
        id gdn_prework_verify = nil;
        id gdn_rec_verify = nil;
        id gdn_conv_commit = nil;
        id gdn_commit = nil;
        id ple_conv = nil;
        id ple_verify = nil;
        id ple_commit = nil;
        id attn_prep = nil;
        id qsa_tail_commit = nil;
        id attn_dec = nil;
        id qsa_score = nil;
        id qsa_topk_whole = nil;
        id qsa_topk_part = nil;
        id qsa_topk_merge = nil;
        uint32_t qsa_topk_tg = 1024u;
        id qsa_attn16 = nil;
        id qsa_attn32 = nil;
        bool ready = false;
    } batch_pso;

    // Lazy batched speculative verification buffers & deferred commit state (allocated only on first B >= 2 spec call).
    struct BatchSpecState {
        bool ready = false;
        static constexpr uint32_t kSplitSlotsPerSeq = 2048u;
        // Per-layer verify tapes (M <= 32 rows):
        std::vector<id> gdn_qkv, gdn_k, gdn_v, gdn_g, gdn_beta;
        std::vector<id> ple_nc;
        std::vector<id> qsa_k;
        // Batched DFlash 2 scratch buffers (N_seq <= 4, B_blk <= 8 -> total_M <= 32):
        id df_h = nil, df_x = nil, df_x2 = nil, df_dyn = nil, df_o = nil;
        id df_q = nil, df_k = nil, df_v = nil, df_q_h = nil, df_kn = nil, df_vn = nil;
        id df_attn_out = nil, df_split_o = nil, df_split_lse = nil, df_mlp_mid = nil;
        id df_topk_out = nil, df_sel_h = nil, df_draft_ids = nil, df_draft_dists = nil;
        // Per-lane penalty seen-bitsets for GPU draft selection (Defect #47).
        id seen_bitsets = nil;
        uint32_t seen_words = 0u;
        spec::SeenBitsetMirror seen_mirrors[kMaxSpecBatch];
        // Optional shared logits buffer [32, V] lazily allocated on first sampled/mixed batched spec call.
        id buf_vlogits_shared = nil;

        struct PendingCommit {
            bool active = false;
            uint32_t B = 0u;
            uint32_t S = 0u;
            Model::SeqId seqs[kMaxSpecBatch] = {};
            uint32_t keep[kMaxSpecBatch] = {};
            uint32_t old_pos[kMaxSpecBatch] = {};
            int32_t  rope_delta[kMaxSpecBatch] = {};
            std::vector<std::vector<uint32_t>> ple_head;  // [n_ple][B]
            std::vector<std::vector<uint32_t>> ple_valid; // [n_ple][B]
        } pending;
    } bspec;

    // 6-slot RAM COW snapshot ring.
    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        uint64_t img_sig = 0;
        int position = 0;
        int rope_delta = 0;
        int32_t pos3d_ring[kPos3dRing][3] = {};
        std::vector<uint32_t> page_slots;
        id state_buf = nil;          // GPU private: GDN conv+ssm, PLE conv_state, optional DFlash ring
        id save_cb = nil;            // async blit CB
        std::vector<float> qsa_ring_tails;   // min(pos, CR) rows per attn layer
        std::vector<std::vector<int64_t>> ple_hist;
        std::vector<uint8_t> ple_valid;
        bool df_on = false;
        int df_kv_len = 0, df_ring_valid_from = 0;
        uint64_t df_n_seen = 0, df_n_high = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool valid = false;
    };
    std::vector<RamSnapshot> ram_snapshots;
    uint64_t ram_snap_seq = 0;
    uint64_t mem_shedder_id = 0;
    std::atomic<uint8_t> pending_pressure_shed{0};

    void service_snapshot_pressure_and_volatility() {
        for (auto& s : ram_snapshots) {
            if (!s.valid || s.state_buf == nil) continue;
            if (s.save_cb != nil) {
                id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
                if (scb.status < MTLCommandBufferStatusCompleted) continue;
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    mi::state_bank::discard_and_release_buffer(s.state_buf);
                    kv_pool.release_pages(s.page_slots);
                    s.valid = false;
                    continue;
                }
            }
            if (s.pin_priority < 2) {
                mi::state_bank::mark_buffer_volatile(s.state_buf);
            }
        }
        const uint8_t lvl = pending_pressure_shed.exchange(0u, std::memory_order_acq_rel);
        if (lvl >= static_cast<uint8_t>(MemoryPressureLevel::CRITICAL)) {
            for (auto& s : ram_snapshots) {
                if (!s.valid || s.pin_priority >= 2) continue;
                if (s.save_cb != nil) {
                    [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                    s.save_cb = nil;
                }
                mi::state_bank::discard_and_release_buffer(s.state_buf);
                kv_pool.release_pages(s.page_slots);
                s.valid = false;
            }
        }
    }

    // Async MICACHE3 disk writer state.
    std::thread save_thread;
    std::atomic<bool> save_in_flight{false};
    std::atomic<uint64_t> save_tmp_seq{0};
    void wait_pending_save() {
        if (save_thread.joinable()) save_thread.join();
        save_in_flight.store(false, std::memory_order_release);
    }

    // Keep-warm ANE throttle and prefill cancellation.
    std::chrono::steady_clock::time_point last_ane_warm{};
    bool has_ane_warm = false;
    std::function<bool()> prefill_cancel_fn;
    bool prefill_cancelled = false;
    bool skip_logits_next = false;

    // Suffix cache (prompt-lookup & repo-indexed speculative drafting).
    SuffixCache suffix;
    bool pld_enabled = true;
    std::vector<int> token_history;
    int32_t suffix_cursor = -1;
    bool suffix_from_sess = true;
    int suffix_streak = 0;
    int suffix_stale_steps = 0;
    uint64_t suffix_compact_epoch = 0;
    void push_history(const int* toks, size_t n, bool reset_cursor) {
        if (toks == nullptr || n == 0) return;
        token_history.insert(token_history.end(), toks, toks + n);
        suffix.push_session_tokens(toks, n);
        if (reset_cursor) {
            suffix_cursor = -1;
            suffix_from_sess = true;
            suffix_streak = 0;
            suffix_stale_steps = 0;
            df.suffix_stream.reset();
        }
        if (suffix.compact_epoch() != suffix_compact_epoch) {
            suffix_compact_epoch = suffix.compact_epoch();
            if (suffix_from_sess) suffix_cursor = -1;
        }
    }

    // ANE prefill (Qwen4AneConfig): the packs, and the activations of the second and third chunks in flight (the first
    // uses e, h, x, y, inject above). Background init runs off the critical startup path (NORTH_STAR 4.8 ANE-START).
    mutable std::mutex ane_poll_mtx;      // serializes poll_ane_ready() join + attach (acquired before ane_mtx)
    mutable std::mutex ane_mtx;           // leaf lock protecting ane, ane_bg_active, ane_bg_thread, ane_min, ane_res_allocs
    std::unique_ptr<q4m::AneProj> ane;
    std::atomic<bool> ane_enabled{true};
    std::atomic<bool> ane_unaligned{false};
    int ane_min = 0;
    bool ane_bg_active = false;
    std::atomic<bool> ane_bg_done{false};
    std::atomic<bool> ane_bg_settled{false};
    std::atomic<bool> ane_bg_cancel{false};
    std::thread ane_bg_thread;
    std::unique_ptr<q4m::AneProj> ane_bg_staged;
    std::string ane_bg_dir, ane_bg_fmt, ane_bg_err;
    id e1 = nil, h1 = nil, x1 = nil, y1 = nil, inject1 = nil;
    id e2 = nil, h2 = nil, x2 = nil, y2 = nil, inject2 = nil;
    void attach_ane_proj(std::unique_ptr<q4m::AneProj> proj, const std::string& dir,
                         const std::string& fmt, int min_tokens);
    void poll_ane_ready();

    // Debug dump (MOMETAL_QWEN4_DUMP, see forward()). Buffers are allocated on first use.
    struct Dump {
        std::string dir;          // empty: off
        int seq = 0;              // forward calls dumped since the last reset()
        uint32_t keep = 64;       // logits rows written: the last `keep` positions of the call
        std::vector<int> slot;    // per layer: its index among the dumped layers, or -1 (MOMETAL_QWEN4_DUMP_LAYERS)
        int n_slots = 0;
        uint32_t call_n = 0;      // tokens of the current forward call
        uint32_t call_done = 0;   // of which earlier chunks covered this many
        id logits = nil, argmax = nil, act = nil;
        size_t act_bytes = 0;
        uint32_t logit_rows = 0;  // rows of `logits`: the kept rows of a chunk, then one row for the others
        // First row of the current chunk (of M rows) whose logits are written: the last `keep` positions of the call.
        uint32_t first_kept(uint32_t M) const {
            const uint32_t keep_from = call_n > keep ? call_n - keep : 0u;
            return keep_from > call_done ? std::min(M, keep_from - call_done) : 0u;
        }
        // Activations dumped per layer: h after the layer, the branch input and output, the MoE input and output.
        static constexpr int kKinds = 5;
        static constexpr const char* kSuffix[kKinds] = {".f32", "_br_in.f16", "_br_out.f32", "_moe_in.f16", "_moe_out.f32"};
        size_t row_bytes(int kind, const q4m::Dims& d) const {
            const size_t D = d.D;
            return kind == 0 ? size_t(d.HC) * D * 4u : (kind == 1 || kind == 3) ? D * 2u : D * 4u;
        }
        size_t offset(int s, int kind, uint32_t M, const q4m::Dims& d) const {   // [slot][kind][M rows]
            size_t off = 0;
            for (int k = 0; k < kKinds; ++k) off += row_bytes(k, d) * M;
            off *= size_t(s);
            for (int k = 0; k < kind; ++k) off += row_bytes(k, d) * M;
            return off;
        }
    } dump;

    // Optional MoE Hessian calibration accumulator (MOMETAL_QTIP_HESSIAN_SAVE, 0 overhead when off).
    struct HessCalib {
        std::string out_path;
        bool active = false;
        uint32_t max_m = 0u;
        id gu_stage = nil;                // shared half [n_layers, max_m, D]
        id dn_stage = nil;                // shared half [n_layers, max_m * K, I]
        std::vector<double> h_gu;         // [n_layers, D * D] FP64 upper triangle
        std::vector<double> h_dn;         // [n_layers, I * I] FP64 upper triangle
        std::vector<double> x_tmp;        // [max_m * D] FP64 scratch
        std::vector<double> m_tmp;        // [max_m * K * I] FP64 scratch
        uint64_t total_tokens = 0u;
        uint64_t total_dn_rows = 0u;
    } hess;
    void init_hessian_calib(uint32_t M);
    void accumulate_hessian(uint32_t M);
    void flush_hessian_save();

    // Stage profile (MOMETAL_QWEN4_PROFILE, see run_chunk()) & MoE E_uniq(M) telemetry (MOMETAL_PROFILE=1).
    enum { kProfCommit = 0, kProfTile, kProfPle, kProfLoop, kProfMix, kProfGdn, kProfAttn, kProfInject, kProfMoe, kProfHead, kProfMtp, kProfCount };
    bool prof_on = false;
    bool prof_verify = false;
    double prof_ms[kProfCount] = {};
    id prof_moe_idx = nil;   // lazy shared [exec_steps.size() * 16 * K] uint32_t buffer for E_uniq(M) telemetry
    struct MoeProfStats {
        uint64_t calls[17] = {};
        uint64_t layer_obs[17] = {};
        uint64_t euniq_sum[17] = {};
        uint32_t euniq_min[17] = {};
        uint32_t euniq_max[17] = {};
    } moe_prof;

    // Tree verify descriptor passed into run_chunk() for M <= 8 Adaptive BTV Tree rounds.
    struct TreeVerifyInput {
        q4m::TreeParams tp{};
        q4m::GdnTreeWyParams wyp{};
        uint32_t dag_masks[8 * 8] = {};
        uint32_t min_q_pos = 0u;
        uint32_t max_kv_pos = 0u;
        int32_t parents[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
    };

    // Speculative verification state (DFlash 2 + PLD verify tape, logits and argmax rows).
    struct Verify {
        int max_spec = 0;         // set_max_spec_tokens
        bool tree_enabled = true; // Qwen4Model::set_dflash_tree_enabled() kill-switch
        // A verify call waiting for its commit (recorded at the start of the next command buffer): keep of vM rows.
        bool commit = false;
        bool is_tree = false;
        uint32_t keep = 0, vM = 0;
        uint32_t win_path[16] = {};
        std::vector<q4m::GdnVerify> gv;   // per recurrent layer
        // Double-banked QSA raw-key staging buffers [2][n_attn] and CPU-compacted winning-path staging [n_attn].
        std::vector<id> qsa_k[2];
        std::vector<id> qsa_k_win;
        uint32_t qsa_cur = 0u;
        bool qsa_commit = false;
        uint32_t qsa_commit_pos = 0u;
        uint32_t qsa_commit_len = 0u;
        int32_t qsa_commit_rope_delta = 0;
        static constexpr uint32_t kMaxVerifyCands = 4096u;
        id vlogits = nil, vargmax = nil;  // verify: logits float [kVerifyRows, V] (GPU-private), argmax uint [kVerifyRows] (shared)
    } verify;

    // DFlash 2 block-diffusion speculative drafter.
    struct Df {
        static constexpr uint32_t kMaxSplitSlots = 8192u;
        static constexpr uint32_t kCtxChunk = 256u;
        bool on = false;
        std::unique_ptr<DFlashEngine> engine;
        uint32_t sel_top_k = 16u, fc_sk = 2u, down_sk = 2u, cap_rows = 0u;
        int kv_len = 0, ring_valid_from = 0, pending_commit = 0, pending_pos = 0, prefill_keep_from = 0;
        std::vector<id> k_cache, v_cache;
        id buf_capture = nil, buf_h = nil, buf_x = nil, buf_x2 = nil, buf_dyn = nil, buf_o = nil;
        id buf_q = nil, buf_k = nil, buf_v = nil, buf_q_h = nil, buf_kn = nil, buf_vn = nil, buf_attn_out = nil;
        id buf_split_o = nil, buf_split_lse = nil, buf_mlp_mid = nil, buf_sk_part = nil;
        id buf_topk_part = nil, buf_topk_out = nil, buf_sel_h = nil, buf_draft_ids = nil, buf_draft_dists = nil, buf_dummy = nil;
        mi::spec::SuffixStreamState suffix_stream;
        uint32_t small_vocab = 0u, small_rows = 0u, normal_vocab = 0u;
        uint64_t n_seen = 0, n_high = 0;
        id buf_row_map = nil;
        bool bs = false;
        int bs_mode = 1;   // 0 = q4, 1 = auto (exact Q4 for small_vocab, BitScreen for full vocab), 2 = always BitScreen
        uint32_t bs_vocab = 0u, bs_extra = 0u, bs_small = 0u, bs_extra_small = 0u;
        mi::spec::BitScreenHead bs_head;
        void note(const int* t, size_t n) {
            const uint32_t lim = (bs && bs_mode == 2) ? bs_vocab : normal_vocab;
            const uint32_t thr = (bs && bs_mode == 2) ? bs_small : small_vocab;
            if (thr == 0u) return;
            for (size_t i = 0; i < n; ++i)
                if (t[i] >= 0 && static_cast<uint32_t>(t[i]) < lim) {
                    ++n_seen;
                    n_high += static_cast<uint32_t>(t[i]) >= thr;
                }
        }
        bool use_small() const { return small_vocab != 0u && small_rows != 0u && buf_row_map != nil && n_high * 64u <= n_seen; }
        bool use_bs_small() const { return bs && bs_small != 0u && bs_head.has_small_table() && n_high * 64u <= n_seen; }
        DFlashPipelines pso;
        blocks::LinearExec lin_exec;

        mi::spec::DynHorizon dyn;
        float last_confs[8] = {};
        bool last_have_confs = false;
        // Adaptive M <= 8 BTV Tree calibration state (100% deterministic, zero wall-clock feedback).
        float ema_acc = 0.50f;
        float ema_d0_hit = 0.65f;
        float ema_d0_pred = 0.70f;
        OnlineTempCalibrator temp_cal;
        std::vector<int32_t> cal_p_ids;
        std::vector<double> cal_p_probs;
        std::vector<float> mask_embed;   // cached dequantized embedding of c.mask_token_id [H]
    } df;

    // Runtime exact-FP32 rank-R output projection (e.g. OpenUncensored edit.safetensors).
    struct ProjEdit {
        bool on = false;
        uint32_t rank = 0;
        uint32_t n_slots = 0;
        uint32_t n_br_layers = 0, n_mlp_layers = 0;
        uint64_t fingerprint = 0;
        float min_s = 0.0f, max_s = 0.0f;
        id buf_b = nil, pso = nil;
        std::vector<int32_t> br_slot, mlp_slot;
        std::vector<float> br_s, mlp_s;
        bool has_branch(size_t li) const { return on && li < br_slot.size() && br_slot[li] >= 0 && br_s[li] != 0.0f; }
        bool has_moe(size_t li) const { return on && li < mlp_slot.size() && mlp_slot[li] >= 0 && mlp_s[li] != 0.0f; }
    } edit;
    void load_edit(id<MTLDevice> dev, const q4m::EditOptions& opt, int n_layers);
    void encode_edit(id<MTLComputeCommandEncoder> enc, int32_t slot, float scale, id y_buf, id h_buf, id inj_buf, uint32_t M) const;

    mi::spec::LogitCompactor compactor;
    void load_dflash(const std::string& model_dir, const std::string& dflash_dir, bool dflash_explicit = false);
    void init_dflash_runtime(id<MTLDevice> dev, int n_gdn, int vocab);
    void init_verify_compact();
    const float* read_private_vlogits_row(uint32_t row) const {
        if (verify.vlogits == nil || logits == nil) return nullptr;
        const size_t row_bytes = size_t(info.vocab_size) * sizeof(float);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)verify.vlogits sourceOffset:size_t(row) * row_bytes
                        toBuffer:(id<MTLBuffer>)logits destinationOffset:0 size:row_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return nullptr;
        }
        return static_cast<const float*>([(id<MTLBuffer>)logits contents]);
    }
    const float* read_private_vlogits_tmp(uint32_t n_rows, __strong id& tmp_out) const {
        if (verify.vlogits == nil || n_rows == 0u) return nullptr;
        const size_t bytes = size_t(n_rows) * size_t(info.vocab_size) * sizeof(float);
        tmp_out = ctx.alloc_shared(bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)verify.vlogits sourceOffset:0 toBuffer:(id<MTLBuffer>)tmp_out destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) { tmp_out = nil; return nullptr; }
        }
        return static_cast<const float*>([(id<MTLBuffer>)tmp_out contents]);
    }
    void encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off, uint32_t dst_row_off,
                           uint32_t n_rows, uint32_t slot_idx) const;
    void encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off, uint32_t n_rows,
                                  uint32_t pos_start, int32_t rope_offset_override = INT32_MIN) const;
    void encode_df_context_commit_mrope(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off, uint32_t n_rows,
                                        uint32_t pos_start, const int* pos3d_cap, int end_rope_delta) const;
    void flush_df_pending_commit();
    void encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler,
                              bool run_cand_select = true);

    // verify: a speculative verify call (see run_chunk). before_commit: called after the first command buffer is
    // recorded and before its commit (the CPU-side inputs it reads may still be changed then).
    void run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms, bool verify = false,
                   const std::function<void()>& before_commit = nullptr, bool write_vlogits = true,
                   const Sampler* compact_sampler = nullptr,
                   const float* const* vis_ptrs = nullptr, const int* pos3d_host = nullptr,
                   id pos3d_buf = nil, size_t pos3d_off = 0, int end_rope_delta = INT32_MIN,
                   const TreeVerifyInput* tree_in = nullptr);
    // Unified submission layer (NORTH_STAR 4.3, M3 Slice 0).
    mi::exec::StepRunner step_runner;
    double enc_ms = 0.0;   // CPU time of the last run_chunk up to its last commit
    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs);
    void sync_page_table_gpu(size_t dirty_from = 0);
    bool evict_lru_ram_snapshot_for_kv();
    void prepare_kv_write(int start_pos, int n_tokens);
    void prepare_kv_write_pages(std::vector<uint32_t>& pages, int start_pos, int n_tokens,
                                bool sync_single_pt, std::vector<RadixKvPool::CowCopyOp>* defer_ops = nullptr);
    void execute_cow_ops(const std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    void use_kv_slab_resources(id enc_id, const q4m::KvCache& c, uint32_t num_slabs, bool write) const;
    void flush_pending_commit();
    void update_kv_cache_bytes();
    void copy_ring_tails_out(uint32_t n_pos, std::vector<float>& out) const;
    void copy_ring_tails_in(uint32_t n_pos, const float* src);
    void rebuild_suffix_from_history();
    // Multi-sequence slot helpers
    void init_batch_runtime(id<MTLDevice> dev, uint64_t phys_ram);
    bool valid_seq_id(Model::SeqId seq) const noexcept {
        return seq >= 0 && seq < kTotalSeqSlots && slots[seq].in_use;
    }
    bool has_other_live_seqs(Model::SeqId seq) const noexcept {
        for (int i = 0; i < kTotalSeqSlots; ++i) {
            if (i == seq || !slots[i].in_use) continue;
            const int p = (i == active_seq && active_dirty) ? pos : slots[i].pos;
            if (p > 0) return true;
        }
        return false;
    }
    id acquire_slot_state_buf();
    void release_slot_state_buf(id buf);
    void zero_slot_state_buf(id buf);
    void acquire_df_ring(std::vector<id>& k_out, std::vector<id>& v_out);
    void release_df_ring(std::vector<id>& k_in, std::vector<id>& v_in);
    void ensure_batch_spec_buffers(bool need_shared_logits = false);
    void encode_batch_spec_commit(id<MTLComputeCommandEncoder> enc);
    void flush_batch_spec_commits();
    void ensure_batch_pt_capacity(size_t elems);
    void sync_active_slot_out();
    void bind_active_seq(Model::SeqId seq);
    void reset_slot_metadata(SeqSlot& s) const;
    void invalidate_ram_snapshot(RamSnapshot& s);
    RamSnapshot* prepare_ram_snapshot_slot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes,
                                           int snap_pos, int snap_rope_delta, size_t slot_bytes,
                                           int pin_priority, bool& already_cached);
    bool save_live_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes,
                                int pin_priority, bool include_df);
    void encode_ple_unrotate_blit(id<MTLBlitCommandEncoder> blit, id src_buf, size_t src_base,
                                  id dst_buf, size_t dst_base, size_t p, uint32_t head_val) const;
    void reset_df_state(int kv_pos);
    int restore_best_ram_snapshot_impl(const std::vector<int>& target_tokens, std::vector<int>& out_tokens,
                                       const std::vector<uint64_t>& target_image_hashes,
                                       std::vector<uint64_t>* out_image_hashes, bool allow_exact,
                                       bool exact_only = false);
    struct MultimodalRun {
        const std::vector<EncodedImage>* images = nullptr;
        const int* all_pos3d = nullptr;
        const float* const* all_vis_ptrs = nullptr;
        const std::vector<int>* img_end_off = nullptr;
        int final_rope = 0;
    };
    const float* forward_active(const int* tokens, int n_tokens, bool compute_logits,
                                int* out_argmax, StepStats* stats, const MultimodalRun* mm = nullptr);
    // Two (N=2) or three (N=3, 2-phase interleaved) chunks with input / output / shared-expert projections on ANE.
    void run_ane_chunks(const int* tokens, const uint32_t* Mc_in, int n_chunks, bool last, double* gpu_ms,
                        const float* const* vis_ptrs = nullptr, const int* pos3d_host = nullptr,
                        id pos3d_buf = nil, size_t pos3d_off = 0, int end_rope_delta = INT32_MIN);
    void dump_files(const int* tokens, uint32_t M);
    void dump_alloc(uint32_t rows);
    void encode_commit(id<MTLComputeCommandEncoder> enc);
    void reset_state();
    void fail_reset();
};


inline int64_t cfg_int(const Json& tc, const char* key, int64_t def) { return tc.contains(key) ? tc[key].as_int(def) : def; }
inline uint32_t ceil_div_u(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// Runs f when the scope is left by an exception (not on a normal exit).
class OnUnwind {
public:
    explicit OnUnwind(std::function<void()> f) : f_(std::move(f)), n_(std::uncaught_exceptions()) {}
    ~OnUnwind() {
        if (std::uncaught_exceptions() > n_) f_();
    }
    OnUnwind(const OnUnwind&) = delete;
    OnUnwind& operator=(const OnUnwind&) = delete;

private:
    std::function<void()> f_;
    int n_;
};

// MOMETAL_QWEN4_TEST_THROW=<layer> (tests only): run_chunk and run_pair throw while encoding that layer, with an encoder
// open and earlier command buffers committed. -1 when unset.
inline int test_throw_layer() {
    auto v = options::get_int(options::OptionId::Qwen4TestThrow);
    return v.has_value() ? *v : -1;
}

} // namespace mi
