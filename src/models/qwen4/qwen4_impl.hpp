// Internal Qwen4Model::Impl layout and shared helpers across qwen4_{branches,load,forward,spec,state}.mm.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4.hpp"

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
#include "vision.hpp"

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
struct DFlashNormParams { uint32_t M, D; float eps; };
struct DFlashSkNormParams { uint32_t M, D, sk; float eps; };
struct DFlashConvParams { uint32_t M, D, group_size, stage; };
struct DFlashConvNormParams { uint32_t M, D, group_size, stage, norm_row_start; float eps; };
struct DFlashSkConvNormParams { uint32_t M, D, group_size, stage, norm_row_start, sk; float eps; };
struct DFlashKvWriteParams { uint32_t M, Hkv, D, pos_start, window; float rope_theta, eps; int32_t rope_offset; };
struct DFlashQkvPrepParams { uint32_t M, Hq, Hkv, D, pos_start; float rope_theta, eps; int32_t rope_offset; };
struct DFlashCaptureParams { uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off; };
struct DFlashHiddenProjParams { uint32_t M, R, D; };
struct DFlashBsTopkParams { uint32_t M, K; };
struct Q4GdnCoreRtHost { float eps_qk, eps_norm; uint32_t Dk, Dv, M, flush_keep, flags, _pad; };
struct ProjEditParams { uint32_t M, D, R, HC, slot_off, also_h; float scale; uint32_t _pad; };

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
    return mi::blocks::Q4MatRef{w.w, w.s, w.b, w.out, w.in, w.tile, w.scheme_code()};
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
        if (mem_shedder_id != 0) {
            MemoryGovernor::instance().unregister_shedder(mem_shedder_id);
            mem_shedder_id = 0;
        }
        if (mtp.chain_cb != nil) {
            id<MTLCommandBuffer> mcb = (id<MTLCommandBuffer>)mtp.chain_cb;
            if (mcb.status >= MTLCommandBufferStatusCommitted && mcb.status < MTLCommandBufferStatusCompleted) {
                [mcb waitUntilCompleted];
            }
            mtp.chain_cb = nil;
        }
        wait_pending_save();
        for (auto& s : ram_snapshots) {
            if (s.save_cb != nil) {
                [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                s.save_cb = nil;
            }
            mi::state_bank::discard_and_release_buffer(s.state_buf);
            kv_pool.release_pages(s.page_slots);
            mtp_pool.release_pages(s.mtp_page_slots);
        }
        ram_snapshots.clear();
        kv_pool.release_pages(active_kv_pages);
        mtp_pool.release_pages(mtp_kv_pages);
        if (ctx.supports_residency_set()) {
            std::vector<id> all_dead;
            all_dead.reserve(res_allocs.size() + resident_slab_bufs.size());
            all_dead.insert(all_dead.end(), res_allocs.begin(), res_allocs.end());
            all_dead.insert(all_dead.end(), resident_slab_bufs.begin(), resident_slab_bufs.end());
            if (!all_dead.empty()) ctx.remove_resident_allocations(all_dead, /*commit_now=*/true);
        }
    }
    MetalContext& ctx;
    std::vector<id> res_allocs;           // non-slab buffers registered in ctx.residency_set()
    std::vector<id> resident_slab_bufs;   // paged KV/bkeys slab buffers registered in ctx.residency_set()
    ModelInfo info;
    QuantConfigMap qcfg;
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
    bool loop_ple_in_core = false;
    bool loop_on() const { return loop.active(); }
    q4m::HcWeights final_hc;
    q4m::Q4W lm_head;
    SafetensorsStore store;
    TileQ4Cache tile_cache;
    CpuMmapQ4Weight embed;
    q4m::HyperConn hc;
    q4m::Moe moe;
    std::vector<std::unique_ptr<q4m::Ple>> ples;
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
                                 const int* batch_pos3d = nullptr, uint32_t batch_pos0 = 0u) const noexcept {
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

    // Paged COW RadixKvPool (main attention layers + independent 1-layer pool for MTP).
    RadixKvPool kv_pool, mtp_pool;
    std::vector<uint32_t> active_kv_pages, synced_kv_pt;
    std::vector<uint32_t> mtp_kv_pages, synced_mtp_pt;
    id buf_kv_pt = nil, buf_mtp_pt = nil;
    bool mtp_has_qsa = false;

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
        std::vector<uint32_t> mtp_page_slots;
        id state_buf = nil;          // GPU private: GDN conv+ssm, PLE conv_state, MTP hlast+hpend
        id save_cb = nil;            // async blit CB
        std::vector<float> qsa_ring_tails;   // min(pos, CR) rows per attn layer (+ MTP)
        std::vector<std::vector<int64_t>> ple_hist;
        std::vector<uint8_t> ple_valid;
        bool mtp_on = false;
        int mtp_pend = 0, mtp_guess = -1, mtp_d1 = -1;
        float mtp_c1 = 1.0f;
        uint64_t mtp_n_seen = 0, mtp_n_high = 0;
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
                    mtp_pool.release_pages(s.mtp_page_slots);
                    s.valid = false;
                    continue;
                }
            }
        }
        const uint8_t shed_lvl = pending_pressure_shed.exchange(0u, std::memory_order_acq_rel);
        const uint8_t cur_lvl = static_cast<uint8_t>(MemoryGovernor::instance().pressure());
        const MemoryPressureLevel eff_pressure = static_cast<MemoryPressureLevel>(std::max(shed_lvl, cur_lvl));
        if (eff_pressure >= MemoryPressureLevel::CRITICAL) {
            for (auto& s : ram_snapshots) {
                if (!s.valid || s.pin_priority >= 2) continue;
                if (s.save_cb != nil) {
                    [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                    s.save_cb = nil;
                }
                mi::state_bank::discard_and_release_buffer(s.state_buf);
                kv_pool.release_pages(s.page_slots);
                mtp_pool.release_pages(s.mtp_page_slots);
                s.valid = false;
            }
        }
        const size_t hot_keep = mi::state_bank::hot_nonvolatile_snapshot_budget(
            ctx.recommended_max_working_set_size(), eff_pressure, ram_snapshots.size());
        const auto to_demote = mi::state_bank::select_volatile_demotion_indices(
            ram_snapshots, hot_keep,
            [](const RamSnapshot& s) { return s.valid && s.state_buf != nil && s.save_cb == nil; });
        for (size_t idx : to_demote) {
            mi::state_bank::mark_buffer_volatile(ram_snapshots[idx].state_buf);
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
    // uses e, h, x, y, inject above).
    std::unique_ptr<q4m::AneProj> ane;
    int ane_min = 640;
    id e1 = nil, h1 = nil, x1 = nil, y1 = nil, inject1 = nil;
    id e2 = nil, h2 = nil, x2 = nil, y2 = nil, inject2 = nil;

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

    // Stage profile (MOMETAL_QWEN4_PROFILE, see run_chunk()).
    enum { kProfCommit = 0, kProfTile, kProfPle, kProfLoop, kProfMix, kProfGdn, kProfAttn, kProfInject, kProfMoe, kProfHead, kProfMtp, kProfCount };
    bool prof_on = false;
    bool prof_verify = false;
    double prof_ms[kProfCount] = {};

    // Multi-token prediction (speculative decoding). The MTP head (SGLang Qwen4ExpForCausalLMMTP) runs one attention
    // decoder layer with its own KV cache on rows (main-model streams h after the last layer at position p, token p + 1)
    // at RoPE position p: x = fc_embedding(RMSNorm(embed(token))), h0[s] = x + fc_hidden(RMSNorm_{HC D}(h)[s]), then the
    // layer, its own final mixer and the target's lm_head (argmax: the draft for token p + 2). Further drafts chain one
    // row on the head's own output streams (the row before its final mixer) and the previous draft.
    //
    // Every main-model call that ends in an argmax (the last prefill chunk, a one-token step, a verify) also runs the
    // MTP layer on its rows in the same command buffer, the row whose next token is that argmax taking it from the GPU
    // (a verify: every row, with its own argmax), then the head on the row of the last emitted token: the first draft
    // of the next round is ready when the call returns. If the next input token is not that argmax (a sampled token,
    // a new user turn), that row runs again with the real token (pend == 1 or guess mismatch).
    struct Mtp {
        bool on = false;
        int depth = 1;            // draft tokens per round (at most)
        int max_spec = 0;         // set_max_spec_tokens
        // Drafting stops at the first draft whose cumulative probability (the product of draft_conf() over the drafts
        // so far) is below tau; below it on the first draft, the round is a one-token step. A verify row costs about a
        // fifth of a one-token step here (verify rows pick different experts), so unlikely drafts do not pay.
        // MOMETAL_QWEN4_MTP_TAU overrides (0: always draft `depth` tokens).
        float tau = 0.4f;
        // Depth 2: the second draft is made only when the first one's probability is at least tau2, and then always
        // verified. Its MTP step then runs on the GPU while the CPU records the verify call, whose last token (the
        // draft's embedding, its PLE n-gram rows, its dtok entry) is filled in once the step is done, just before the
        // commit. MOMETAL_QWEN4_MTP_TAU2 overrides (0 with tau 0).
        float tau2 = 0.7f;
        id chain_cb = nil;        // a draft step committed without waiting (run_mtp_step, wait = false)
        SafetensorsStore store, estore;   // the MTP tensors; model.embed_tokens (GPU embedding gather)
        q4m::Q4W fc_e, fc_h, emb;
        TensorView w_e, w_h;      // pre_fc_norm_embedding [D], pre_fc_norm_hidden [HC D] (bf16, 1 + w)
        q4m::HcWeights attn_hc, mlp_hc, final_hc;
        q4m::AttnWeights at;
        q4m::MoeWeights moe;
        q4m::KvCache kv;
        id rms_e = nil, rms_h = nil, fuse = nil, p_embed = nil, p_pick = nil;
        // e float [2 R, D] (shared; embeddings, CPU- or GPU-filled), ne half [R, D], fe float [R, D], nh half [R, HC D],
        // fh float [R HC, D], h float [R, HC, D] (the layer's streams), hin float [R, HC, D] (input hidden rows),
        // hlast float [HC, D] (the streams the next draft chains on), hpend float [HC, D] (main-model streams of position
        // pos - 1), logits float [V], argmax uint (shared: the draft), dtok uint [kVerifyRows] (shared: a verify's
        // drafts), nacc uint (shared: the accepted count of the last verify, as the GPU found it).
        id e = nil, ne = nil, fe = nil, nh = nil, fh = nil, h = nil, hin = nil, hlast = nil, hpend = nil, logits = nil,
           argmax = nil, dtok = nil, nacc = nil;
        // The MTP row of position pos - 1 (streams in hpend): 0 none (pos 0), 1 not run yet (its next token is the next
        // input token), 2 run with next token `guess`, which gave the draft `d1` and the chain streams in hlast.
        int pend = 0, guess = -1, d1 = -1;
        float c1 = 1.0f;          // draft_conf() of d1
        // A verify call waiting for its commit (recorded at the start of the next command buffer): keep of vM rows.
        bool commit = false;
        uint32_t keep = 0, vM = 0;
        std::vector<q4m::GdnVerify> gv;   // per recurrent layer
        static constexpr uint32_t kMaxVerifyCands = 4096u;
        id vlogits = nil, vargmax = nil;  // verify: logits float [kVerifyRows, V] (GPU-private), argmax uint [kVerifyRows] (shared)
        // Draft head on one row of x: BitScreen (kgen_head: sign bits of the first bs_vocab lm_head rows, a popcount
        // screen against 3 bitplanes of x, up to 256 candidates rescored with the Q4 weights, the argmax of those), or
        // the full Q4 LM head (MOMETAL_QWEN4_MTP_HEAD=q4). The draft is a proposal only: the verify decides.
        // A second table over the first bs_small rows (98304 by default; MOMETAL_QWEN4_MTP_BS_VOCAB=n, n rounded down to
        // 2048, n >= the vocabulary turns it off) screens 40% of the bytes. It serves while at most 1/64 of the token ids
        // the model has been given since reset() (those below bs_vocab: the special tokens past it never count) are at
        // or past bs_small, else the full table: code and English text stay in the small one, other scripts switch to the
        // full one. A draft is a proposal only, so the choice changes speed, never the output.
        bool bs = false;
        uint32_t bs_vocab = 0, bs_extra = 0;   // screened rows (a multiple of 2048); extra candidate ids (EOS)
        uint32_t bs_small = 0, bs_extra_small = 0;   // rows of the small table (0: none); its extra ids
        uint64_t n_seen = 0, n_high = 0;   // context token ids below bs_vocab since reset(), and of those at or past bs_small
        void note(const int* t, size_t n) {
            for (size_t i = 0; i < n; ++i)
                if (t[i] >= 0 && static_cast<uint32_t>(t[i]) < bs_vocab) {
                    ++n_seen;
                    n_high += static_cast<uint32_t>(t[i]) >= bs_small;
                }
        }
        bool use_small() const { return bs_small != 0 && n_high * 64u <= n_seen; }
        mi::spec::BitScreenHead bs_head;
    } mtp;

    // DFlash 2 block-diffusion speculative drafter (replaces MTP when loaded).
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
        id pso_sw8 = nil;
        id pso_sw8_t576 = nil;
        id pso_dn_t288_p = nil;
        id pso_fc_t288_p1 = nil;
        id pso_fc_t288_p = nil;
        __strong id pso_fc[mi::LIN_COUNT] = {};
        __strong id pso_dn[mi::LIN_COUNT] = {};
        __strong id pso_kv[mi::LIN_COUNT] = {};

        mi::spec::DynHorizon dyn;
        float last_confs[8] = {};
        bool last_have_confs = false;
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
    void load_dflash(const std::string& model_dir, const std::string& dflash_dir);
    void init_dflash_runtime(id<MTLDevice> dev, int n_gdn, int vocab);
    void init_verify_compact();
    const float* read_private_vlogits_row(uint32_t row) const {
        if (mtp.vlogits == nil || logits == nil) return nullptr;
        const size_t row_bytes = size_t(info.vocab_size) * sizeof(float);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)mtp.vlogits sourceOffset:size_t(row) * row_bytes
                        toBuffer:(id<MTLBuffer>)logits destinationOffset:0 size:row_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return nullptr;
        }
        return static_cast<const float*>([(id<MTLBuffer>)logits contents]);
    }
    const float* read_private_vlogits_tmp(uint32_t n_rows, __strong id& tmp_out) const {
        if (mtp.vlogits == nil || n_rows == 0u) return nullptr;
        const size_t bytes = size_t(n_rows) * size_t(info.vocab_size) * sizeof(float);
        tmp_out = ctx.alloc_shared(bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)mtp.vlogits sourceOffset:0 toBuffer:(id<MTLBuffer>)tmp_out destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) { tmp_out = nil; return nullptr; }
        }
        return static_cast<const float*>([(id<MTLBuffer>)tmp_out contents]);
    }
    void encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off, uint32_t dst_row_off,
                           uint32_t n_rows, uint32_t slot_idx) const;
    void encode_df_linear(id<MTLComputeCommandEncoder> enc, const DFlashQ4Weight& w, const __strong id* pso_set,
                          id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M) const;
    void encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off, uint32_t n_rows,
                                  uint32_t pos_start, int32_t rope_offset_override = INT32_MIN) const;
    void encode_df_context_commit_mrope(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off, uint32_t n_rows,
                                        uint32_t pos_start, const int* pos3d_cap, int end_rope_delta) const;
    void flush_df_pending_commit();
    void encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler);

    // verify: a speculative verify call (see run_chunk). before_commit: called after the first command buffer is
    // recorded and before its commit (the CPU-side inputs it reads may still be changed then).
    void run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms, bool verify = false,
                   const std::function<void()>& before_commit = nullptr, bool write_vlogits = true,
                   const Sampler* compact_sampler = nullptr,
                   const float* const* vis_ptrs = nullptr, const int* pos3d_host = nullptr,
                   id pos3d_buf = nil, size_t pos3d_off = 0, int end_rope_delta = INT32_MIN);
    double enc_ms = 0.0;   // CPU time of the last run_chunk up to its last commit (MOMETAL_QWEN4_MTP_TRACE)
    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages, bool is_mtp);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs, bool is_mtp);
    void sync_page_table_gpu(bool is_mtp, size_t dirty_from = 0);
    bool evict_lru_ram_snapshot_for_kv(bool is_mtp);
    void prepare_kv_write(int start_pos, int n_tokens, bool is_mtp);
    void use_kv_slab_resources(id enc_id, const q4m::KvCache& c, uint32_t num_slabs, bool write) const;
    void flush_pending_commit();
    void update_kv_cache_bytes();
    void copy_ring_tails_out(uint32_t n_pos, std::vector<float>& out) const;
    void copy_ring_tails_in(uint32_t n_pos, const float* src);
    void rebuild_suffix_from_history();
    // Two chunks of MA and MB tokens with input and shared-expert projections on the ANE (see run_pair's comment).
    void run_pair(const int* tokens, uint32_t MA, uint32_t MB, bool last, double* gpu_ms,
                  const float* const* vis_ptrs = nullptr, const int* pos3d_host = nullptr,
                  id pos3d_buf = nil, size_t pos3d_off = 0, int end_rope_delta = INT32_MIN);
    // Three chunks of M0, M1, M2 tokens with input, output, and shared-expert projections on the ANE (2-phase interleaved).
    void run_triple(const int* tokens, uint32_t M0, uint32_t M1, uint32_t M2, bool last, double* gpu_ms,
                    const float* const* vis_ptrs = nullptr, const int* pos3d_host = nullptr,
                    id pos3d_buf = nil, size_t pos3d_off = 0, int end_rope_delta = INT32_MIN);
    void dump_files(const int* tokens, uint32_t M);
    void dump_alloc(uint32_t rows);
    void load_mtp(const std::string& model_dir, const std::string& mtp_dir, int depth);
    void encode_commit(id<MTLComputeCommandEncoder> enc);
    void encode_mtp_layer(id<MTLComputeCommandEncoder> enc, uint32_t rows, uint32_t pos0, size_t e_row0,
                          const q4m::RopeArgs& rope);
    void encode_embed_gpu(id<MTLComputeCommandEncoder> enc, id ids, uint32_t rows, size_t e_row0);
    void encode_draft_head(id<MTLComputeCommandEncoder> enc);   // final mixer on hlast, then the head -> mtp.argmax[0]
    // hm: the main-model streams of the call's rows (h, or the second chunk's h1 with the ANE).
    void encode_mtp_sync(id<MTLComputeCommandEncoder> enc, const int* tokens, uint32_t M, uint32_t pos_before, bool last, bool verify,
                         id hm, const float* const* vis_ptrs = nullptr, id pos3d_buf = nil, size_t pos3d_off = 0,
                         const int* batch_pos3d = nullptr, uint32_t batch_pos0 = 0u);
    void mtp_after(bool last, bool verify);   // after a call's last command buffer: the next round's first draft
    double run_mtp_step(uint32_t pos0, int token, bool from_pend, bool wait = true);
    double wait_mtp_step();   // waits for chain_cb; returns its GPU ms
    void reset_state();       // reset() past the wait for a draft step
    void fail_reset();        // after a call failed part-way: reset(), ignoring a failed draft step
    double run_mtp_rows(uint32_t h_row0, uint32_t rows, const int* next_tokens);
    // The last draft's probability under the softmax over its rescored BitScreen candidates (1 with the Q4 head).
    float draft_conf() const {
        if (!mtp.bs || !mtp.bs_head.ready()) return 1.0f;
        const float* l = mtp.bs_head.y_host();
        const uint32_t n = std::min<uint32_t>(256u, *mtp.bs_head.counts_host());
        float mx = -INFINITY;
        for (uint32_t i = 0; i < n; ++i) mx = std::max(mx, l[i]);
        if (!(mx > -INFINITY)) return 0.0f;
        double sum = 0.0;
        for (uint32_t i = 0; i < n; ++i) sum += std::exp(double(l[i]) - double(mx));
        return static_cast<float>(1.0 / sum);
    }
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
    const char* e = std::getenv("MOMETAL_QWEN4_TEST_THROW");
    return (e != nullptr && *e != 0) ? std::atoi(e) : -1;
}

} // namespace mi
