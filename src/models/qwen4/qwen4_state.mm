#include "qwen4_impl.hpp"
#include "byte_budget.hpp"

namespace mi {

void Qwen4Model::reset() {
    reset_seq(kDefaultSeq);
}

void Qwen4Model::Impl::reset_state() {
    flush_batch_spec_commits();
    // Wait for any async RAM-snapshot blits reading gdn/ple/df buffers before zeroing them on the CPU.
    for (auto& s : ram_snapshots) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
    }
    for (const q4m::GdnState& s : gdn) q4m::Branches::zero(s);
    for (auto& p : ples) p->reset();
    kv_pool.release_pages(active_kv_pages);
    synced_kv_pt.clear();
    if (kv_pool.total_token_capacity() > 8192u) trim_empty_kv_slabs(1u);
    verify.commit = false;
    verify.is_tree = false;
    verify.qsa_commit = false;
    df.ema_acc = 0.50f;
    df.ema_d0_hit = 0.65f;
    df.ema_d0_pred = 0.70f;
    df.temp_cal.reset();
    pos = 0;
    rope_delta = 0;
    active_image_hashes.clear();
    active_img_sig = 0;
    std::memset(pos3d_ring, 0, sizeof(pos3d_ring));
    suffix.clear_session();
    token_history.clear();
    suffix_cursor = -1;
    suffix_from_sess = true;
    suffix_streak = 0;
    suffix_stale_steps = 0;
    if (df.on) {
        if (df.k_cache.empty()) acquire_df_ring(df.k_cache, df.v_cache);
        reset_df_state(0);
    }
    compactor.reset_seen();
    dump.seq = 0;
    update_kv_cache_bytes();
}

// A call that throws after it started changing the state leaves it part-way: the GPU work it committed is done (run_chunk
// and run_pair wait for it as they unwind), so the active sequence starts over from an empty state.
void Qwen4Model::Impl::fail_reset() {
    bspec.pending.active = false;
    reset_state();
}

bool Qwen4Model::rewind_to(int target_pos) {
    return rewind_seq(kDefaultSeq, target_pos);
}

bool Qwen4Model::rewind_seq(SeqId seq, int target_pos) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq)) return false;
    I.bind_active_seq(seq);
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (target_pos < 0 || target_pos > I.pos) return false;
    if (target_pos == I.pos) return true;
    if (target_pos == 0) {
        reset_seq(seq);
        return true;
    }
    if (static_cast<int>(I.token_history.size()) < target_pos) return false;
    std::vector<int> prefix(I.token_history.begin(), I.token_history.begin() + target_pos);
    std::vector<uint64_t> prefix_imgs;
    if (!I.active_image_hashes.empty() && has_vision()) {
        const int img_tok = I.image_token_id;
        if (target_pos > 0 && target_pos < static_cast<int>(I.token_history.size()) &&
            I.token_history[static_cast<size_t>(target_pos - 1)] == img_tok &&
            I.token_history[static_cast<size_t>(target_pos)] == img_tok) {
            return false; // rewind target lands inside an image_pad span
        }
        size_t img_count = 0;
        for (int k = 0; k < target_pos; ++k) {
            if (prefix[static_cast<size_t>(k)] == img_tok &&
                (k == 0 || prefix[static_cast<size_t>(k - 1)] != img_tok)) {
                ++img_count;
            }
        }
        if (img_count > I.active_image_hashes.size()) return false;
        prefix_imgs.assign(I.active_image_hashes.begin(),
                           I.active_image_hashes.begin() + static_cast<ptrdiff_t>(img_count));
    }
    std::vector<int> restored;
    const int got = I.restore_best_ram_snapshot_impl(prefix, restored, prefix_imgs, nullptr,
                                                     /*allow_exact=*/true, /*exact_only=*/true);
    return got == target_pos;
}

// ------------------------------------------------------------------------------------------------ paged KV pool & snapshots
bool Qwen4Model::Impl::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u) return false;
    const size_t elem_div = (bd.kv_bits == 16u) ? 1ull : ((bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t slab_kv_sz = (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * bd.Hkv * bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (bd.kv_bits < 16u)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * bd.Hkv * (bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t slab_bk_sz = bd.qsa
        ? (static_cast<size_t>(num_pages) * (RadixKvPool::PAGE_TOK / bd.qsa_dims.compress) * bd.qsa_dims.ID * (bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;

    const size_t slab_total_bytes = kv.size() * (2ull * slab_kv_sz + 2ull * slab_sb_sz + slab_bk_sz);
    (void)MemoryGovernor::instance().ensure_headroom(slab_total_bytes);

    size_t cur = 0;
    try {
        for (; cur < kv.size(); ++cur) {
            q4m::KvCache& c = kv[cur];
            c.k_slabs[slab_idx] = ctx.alloc_private(slab_kv_sz);
            c.v_slabs[slab_idx] = ctx.alloc_private(slab_kv_sz);
            c.slab_table.k_slab[slab_idx] = [(id<MTLBuffer>)c.k_slabs[slab_idx] gpuAddress];
            c.slab_table.v_slab[slab_idx] = [(id<MTLBuffer>)c.v_slabs[slab_idx] gpuAddress];
            if (slab_sb_sz > 0) {
                c.ks_slabs[slab_idx] = ctx.alloc_private(slab_sb_sz);
                c.vs_slabs[slab_idx] = ctx.alloc_private(slab_sb_sz);
                c.slab_table.ks_slab[slab_idx] = [(id<MTLBuffer>)c.ks_slabs[slab_idx] gpuAddress];
                c.slab_table.vs_slab[slab_idx] = [(id<MTLBuffer>)c.vs_slabs[slab_idx] gpuAddress];
            } else {
                c.ks_slabs[slab_idx] = nil;
                c.vs_slabs[slab_idx] = nil;
                c.slab_table.ks_slab[slab_idx] = 0ull;
                c.slab_table.vs_slab[slab_idx] = 0ull;
            }
            if (slab_bk_sz > 0) {
                c.bk_slabs[slab_idx] = ctx.alloc_private(slab_bk_sz);
                c.slab_table.bk_slab[slab_idx] = [(id<MTLBuffer>)c.bk_slabs[slab_idx] gpuAddress];
            } else {
                c.bk_slabs[slab_idx] = nil;
                c.slab_table.bk_slab[slab_idx] = 0ull;
            }
            std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
        }
        if (ctx.supports_residency_set()) {
            std::vector<id> slab_allocs;
            slab_allocs.reserve(kv.size() * 5u);
            for (const q4m::KvCache& c : kv) {
                if (c.k_slabs[slab_idx] != nil) slab_allocs.push_back(c.k_slabs[slab_idx]);
                if (c.v_slabs[slab_idx] != nil) slab_allocs.push_back(c.v_slabs[slab_idx]);
                if (c.ks_slabs[slab_idx] != nil) slab_allocs.push_back(c.ks_slabs[slab_idx]);
                if (c.vs_slabs[slab_idx] != nil) slab_allocs.push_back(c.vs_slabs[slab_idx]);
                if (c.bk_slabs[slab_idx] != nil) slab_allocs.push_back(c.bk_slabs[slab_idx]);
            }
            if (!slab_allocs.empty()) {
                ctx.add_resident_allocations(slab_allocs, /*commit_now=*/true);
                resident_slab_bufs.insert(resident_slab_bufs.end(), slab_allocs.begin(), slab_allocs.end());
            }
        }
        return true;
    } catch (...) {
        const size_t limit = std::min(cur + 1u, kv.size());
        for (size_t j = 0; j < limit; ++j) {
            q4m::KvCache& c = kv[j];
            c.k_slabs[slab_idx] = nil;
            c.v_slabs[slab_idx] = nil;
            c.ks_slabs[slab_idx] = nil;
            c.vs_slabs[slab_idx] = nil;
            c.bk_slabs[slab_idx] = nil;
            c.slab_table.k_slab[slab_idx] = 0ull;
            c.slab_table.v_slab[slab_idx] = 0ull;
            c.slab_table.ks_slab[slab_idx] = 0ull;
            c.slab_table.vs_slab[slab_idx] = 0ull;
            c.slab_table.bk_slab[slab_idx] = 0ull;
            if (c.buf_slab_table != nil)
                std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
        }
        return false;
    }
}

void Qwen4Model::Impl::trim_empty_kv_slabs(uint32_t min_keep_slabs) {
    const uint32_t old_slabs = kv_pool.num_slabs();
    const uint32_t new_slabs = kv_pool.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;

    std::vector<id> dead_allocs;
    for (q4m::KvCache& c : kv) {
        for (uint32_t s = new_slabs; s < old_slabs; ++s) {
            for (id b : {c.k_slabs[s], c.v_slabs[s], c.ks_slabs[s], c.vs_slabs[s], c.bk_slabs[s]})
                if (b != nil) dead_allocs.push_back(b);
            c.k_slabs[s] = c.v_slabs[s] = c.ks_slabs[s] = c.vs_slabs[s] = c.bk_slabs[s] = nil;
            c.slab_table.k_slab[s] = c.slab_table.v_slab[s] = c.slab_table.ks_slab[s] = c.slab_table.vs_slab[s] = c.slab_table.bk_slab[s] = 0ull;
        }
        std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
    }
    if (ctx.supports_residency_set() && !dead_allocs.empty()) {
        ctx.remove_resident_allocations(dead_allocs, /*commit_now=*/true);
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead_allocs.size());
        for (id b : dead_allocs) dead_ptrs.insert((__bridge const void*)b);
        resident_slab_bufs.erase(
            std::remove_if(resident_slab_bufs.begin(), resident_slab_bufs.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            resident_slab_bufs.end());
    }
    update_kv_cache_bytes();
}

void Qwen4Model::Impl::sync_page_table_gpu(size_t dirty_from) {
    if (buf_kv_pt == nil) return;
    const size_t n = active_kv_pages.size();
    if (n == 0u) {
        synced_kv_pt.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_kv_pt contents]);
    if (synced_kv_pt.size() > n) synced_kv_pt.resize(n);
    const size_t start = std::min(dirty_from, synced_kv_pt.size());
    const size_t old_sz = synced_kv_pt.size();
    if (old_sz < n) synced_kv_pt.resize(n, RadixKvPool::INVALID_PAGE);
    for (size_t p = start; p < n; ++p) {
        const uint32_t pid = kv_pool.packed_id(active_kv_pages[p]);
        if (p >= old_sz || synced_kv_pt[p] != pid) {
            pt[p] = pid;
            synced_kv_pt[p] = pid;
        }
    }
}

void Qwen4Model::Impl::use_kv_slab_resources(id enc_id, const q4m::KvCache& c, uint32_t num_slabs, bool write) const {
    if (ctx.supports_residency_set()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const MTLResourceUsage u = write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
    __unsafe_unretained id<MTLResource> res[RadixKvPool::MAX_SLABS * 5u];
    NSUInteger n = 0;
    for (uint32_t s = 0; s < num_slabs; ++s) {
        if (c.k_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.k_slabs[s];
        if (c.v_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.v_slabs[s];
        if (c.ks_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.ks_slabs[s];
        if (c.vs_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.vs_slabs[s];
        if (c.bk_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.bk_slabs[s];
    }
    if (n > 0) [enc useResources:res count:n usage:u];
}

bool Qwen4Model::Impl::evict_lru_ram_snapshot_for_kv() {
    auto has_exclusive_page = [&](const RamSnapshot& s) -> bool {
        for (uint32_t slot : s.page_slots)
            if (slot < kv_pool.total_pages() && kv_pool.page(slot).refcnt == 1u) return true;
        return false;
    };
    const size_t victim = mi::state_bank::select_kv_eviction_victim(
        ram_snapshots,
        [](const RamSnapshot& s) { return s.valid; },
        has_exclusive_page);
    if (victim == ram_snapshots.size()) return false;
    if (ram_snapshots[victim].save_cb != nil) {
        [(id<MTLCommandBuffer>)ram_snapshots[victim].save_cb waitUntilCompleted];
        ram_snapshots[victim].save_cb = nil;
    }
    mi::state_bank::discard_and_release_buffer(ram_snapshots[victim].state_buf);
    kv_pool.release_pages(ram_snapshots[victim].page_slots);
    ram_snapshots[victim].valid = false;
    return true;
}

void Qwen4Model::Impl::execute_cow_ops(const std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty()) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (const auto& op : cow_ops) {
            if (op.valid_tokens == 0u) continue;
            for (const q4m::KvCache& c : kv) {
                use_kv_slab_resources(enc, c, kv_pool.num_slabs(), true);
                br.encode_kv_copy_page(enc, c, op.src_packed_id, op.dst_packed_id, op.valid_tokens, bd.qsa);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 COW page copy");
    }
}

void Qwen4Model::Impl::prepare_kv_write_pages(std::vector<uint32_t>& pages, int start_pos, int n_tokens,
                                              bool sync_single_pt, std::vector<RadixKvPool::CowCopyOp>* defer_ops) {
    if (n_tokens <= 0 || kv.empty()) return;
    if (start_pos < 0 || start_pos + n_tokens > ctx_limit)
        throw std::runtime_error("qwen4: sequence length exceeds max_seq_len (" + std::to_string(ctx_limit) + ")");
    const int needed = start_pos + n_tokens;
    const uint32_t first_p = static_cast<uint32_t>(start_pos) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t last_p = static_cast<uint32_t>(needed - 1) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t range_pages = (last_p >= first_p) ? (last_p - first_p + 1u) : 0u;
    const uint32_t cap_limit = static_cast<uint32_t>(ctx_limit);
    while (kv_pool.total_token_capacity() >= cap_limit && kv_pool.free_pages() < range_pages) {
        if (!evict_lru_ram_snapshot_for_kv()) break;
    }

    std::vector<RadixKvPool::CowCopyOp> local_ops;
    std::vector<RadixKvPool::CowCopyOp>& cow_ops = (defer_ops != nullptr) ? *defer_ops : local_ops;
    // Defect #16 (NORTH_STAR.md 4.6, S3): enforce a hard byte budget on the KV pool; delete allow_over_cap.
    const uint64_t ram = MemoryGovernor::effective_total_ram_bytes();
    const uint64_t ws = ctx.recommended_max_working_set_size();
    const uint64_t budget_bytes = ByteBudgetTerms::compute(ram, ws, info.mapped_weight_bytes, 0ull, 0ull, 0ull).effective_budget_bytes;
    const uint64_t elem_div = (bd.kv_bits == 16u) ? 1ull : ((bd.kv_bits == 8u) ? 2ull : 4ull);
    const uint64_t bpt = std::max<uint64_t>(
        1ull,
        (2ull * static_cast<uint64_t>(kv.size()) * static_cast<uint64_t>(bd.Hkv) *
         static_cast<uint64_t>(bd.Dh) * sizeof(uint16_t)) / elem_div);
    auto try_ensure = [&]() -> bool {
        cow_ops.clear();
        auto slab_cb = [this, budget_bytes, bpt](uint32_t s_idx, uint32_t n_pages) -> bool {
            const uint64_t next_toks =
                static_cast<uint64_t>(kv_pool.total_token_capacity()) +
                static_cast<uint64_t>(n_pages) * RadixKvPool::PAGE_TOK;
            if (budget_bytes > 0 && next_toks * bpt > budget_bytes) return false;
            return alloc_kv_slab(s_idx, n_pages);
        };
        auto trim_cb = [this](uint32_t min_keep) {
            trim_empty_kv_slabs(min_keep);
        };
        return kv_pool.ensure_writable_range(pages, start_pos, n_tokens, cow_ops, slab_cb, trim_cb);
    };

    bool ok = try_ensure();
    while (!ok && evict_lru_ram_snapshot_for_kv()) ok = try_ensure();
    if (!ok) throw std::runtime_error("qwen4: paged COW Radix KV pool byte budget exhausted (needed=" + std::to_string(needed) + ")");

    if (sync_single_pt) sync_page_table_gpu(static_cast<size_t>(first_p));
    update_kv_cache_bytes();

    if (defer_ops == nullptr && !cow_ops.empty()) {
        struct CowGuard {
            Impl* self;
            std::vector<uint32_t>* pages;
            std::vector<RadixKvPool::CowCopyOp>& ops;
            bool sync_pt;
            bool committed = false;
            ~CowGuard() {
                if (!committed && !ops.empty()) {
                    self->kv_pool.rollback_cow_ops(*pages, ops);
                    if (sync_pt) self->sync_page_table_gpu();
                }
            }
        } guard{this, &pages, cow_ops, sync_single_pt, false};
        execute_cow_ops(cow_ops);
        kv_pool.finish_cow_ops(cow_ops);
        guard.committed = true;
    }
}

void Qwen4Model::Impl::prepare_kv_write(int start_pos, int n_tokens) {
    prepare_kv_write_pages(active_kv_pages, start_pos, n_tokens, /*sync_single_pt=*/true);
}

void Qwen4Model::Impl::flush_pending_commit() {
    if (!verify.commit && !verify.qsa_commit) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_commit(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 verify commit flush");
    }
}

void Qwen4Model::Impl::update_kv_cache_bytes() {
    const uint32_t main_cap = kv_pool.total_token_capacity();
    size_t df_kv = 0;
    if (df.on && df.engine) {
        const DFlashConfig& c = df.engine->config();
        df_kv = 2ull * static_cast<size_t>(c.num_layers) * static_cast<size_t>(c.num_kv_heads) *
                static_cast<size_t>(c.sliding_window) * static_cast<size_t>(c.head_dim) * sizeof(uint16_t);
    }
    info.kv_cache_bytes = kv.size() * q4m::Branches::kv_bytes(bd, main_cap) + df_kv + gdn_state_bytes;
}

void Qwen4Model::Impl::copy_ring_tails_out(uint32_t n_pos, std::vector<float>& out) const {
    out.clear();
    if (!bd.qsa || n_pos == 0u) return;
    const uint32_t cr = bd.qsa_dims.compress, id_dim = bd.qsa_dims.ID, mask = br.qsa().ring_mask();
    const uint32_t tail_n = std::min(n_pos, cr);
    const uint32_t t0 = n_pos - tail_n;
    out.resize(kv.size() * tail_n * id_dim);
    float* dst = out.data();
    for (const q4m::KvCache& c : kv) {
        const float* ring = static_cast<const float*>([(id<MTLBuffer>)c.idx.ring contents]);
        for (uint32_t r = 0; r < tail_n; ++r) {
            const uint32_t row = (t0 + r) & mask;
            std::memcpy(dst, ring + size_t(row) * id_dim, size_t(id_dim) * sizeof(float));
            dst += id_dim;
        }
    }
}

void Qwen4Model::Impl::copy_ring_tails_in(uint32_t n_pos, const float* src) {
    if (!bd.qsa || n_pos == 0u || src == nullptr) return;
    const uint32_t cr = bd.qsa_dims.compress, id_dim = bd.qsa_dims.ID, mask = br.qsa().ring_mask();
    const uint32_t tail_n = std::min(n_pos, cr);
    const uint32_t t0 = n_pos - tail_n;
    for (q4m::KvCache& c : kv) {
        float* ring = static_cast<float*>([(id<MTLBuffer>)c.idx.ring contents]);
        for (uint32_t r = 0; r < tail_n; ++r) {
            const uint32_t row = (t0 + r) & mask;
            std::memcpy(ring + size_t(row) * id_dim, src, size_t(id_dim) * sizeof(float));
            src += id_dim;
        }
    }
}

void Qwen4Model::Impl::rebuild_suffix_from_history() {
    suffix.clear_session();
    if (!token_history.empty()) suffix.push_session_tokens(token_history.data(), token_history.size());
    suffix_cursor = -1;
    suffix_from_sess = true;
    suffix_streak = 0;
    suffix_stale_steps = 0;
    suffix_compact_epoch = suffix.compact_epoch();
    df.suffix_stream.reset();
    df.dyn.reset_cal();
    df.ema_acc = 0.50f;
    df.ema_d0_hit = 0.65f;
    df.ema_d0_pred = 0.70f;
    df.temp_cal.reset();
}



// ------------------------------------------------------------------------------------------------ RAM snapshots, MICACHE3 & keep_warm
namespace {

struct Q4DiskStateMeta {
    uint32_t version;
    uint32_t kv_bits;
    uint32_t bkeys_f16;
    uint32_t n_gdn;
    uint32_t n_attn;
    uint32_t n_ple;
    uint32_t ple_hist_len;
    uint32_t ring_tail_rows;
    uint32_t mtp_on;
    uint32_t mtp_pend;
    int32_t mtp_guess;
    int32_t mtp_d1;
    float mtp_c1;
    uint32_t mtp_pos;
    uint64_t mtp_n_seen;
    uint64_t mtp_n_high;
};
static_assert(sizeof(Q4DiskStateMeta) == 72, "Q4DiskStateMeta size");

struct Q4DiskPos3dTail {
    int32_t partial_pos3d[3];
    uint32_t has_partial_pos3d;
};
static_assert(sizeof(Q4DiskPos3dTail) == 16, "Q4DiskPos3dTail size");

}  // namespace

bool Qwen4Model::has_pending_save() const { return impl_->save_in_flight.load(std::memory_order_acquire); }
void Qwen4Model::wait_pending_save() { impl_->wait_pending_save(); }
void Qwen4Model::set_prefill_cancel_check(std::function<bool()> fn) { impl_->prefill_cancel_fn = std::move(fn); }
bool Qwen4Model::was_prefill_cancelled() const { return impl_->prefill_cancelled; }

void Qwen4Model::Impl::reset_df_state(int kv_pos) {
    df.kv_len = kv_pos;
    df.ring_valid_from = kv_pos;
    df.pending_commit = 0;
    df.pending_pos = 0;
    df.n_seen = df.n_high = 0;
    df.suffix_stream.reset();
    df.dyn.reset_cal();
    df.ema_acc = 0.50f;
    df.ema_d0_hit = 0.65f;
    df.ema_d0_pred = 0.70f;
    df.temp_cal.reset();
}

void Qwen4Model::Impl::invalidate_ram_snapshot(RamSnapshot& s) {
    mi::state_bank::discard_and_release_buffer(s.state_buf);
    kv_pool.release_pages(s.page_slots);
    s.valid = false;
}

void Qwen4Model::Impl::encode_ple_unrotate_blit(id<MTLBlitCommandEncoder> blit, id src_buf, size_t src_base,
                                                id dst_buf, size_t dst_base, size_t p, uint32_t head_val) const {
    const uint32_t ns = ples[p]->ns_rows();
    const uint32_t hd = (ns > 0u) ? (head_val % ns) : 0u;
    const size_t pb = slot_layout.ple_bytes[p];
    if (hd == 0u || ns == 0u) {
        [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:src_base
                    toBuffer:(id<MTLBuffer>)dst_buf destinationOffset:dst_base size:pb];
    } else {
        const size_t row_b = pb / ns;
        const size_t tail_b = size_t(ns - hd) * row_b;
        const size_t head_b = size_t(hd) * row_b;
        [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:src_base + head_b
                    toBuffer:(id<MTLBuffer>)dst_buf destinationOffset:dst_base size:tail_b];
        [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:src_base
                    toBuffer:(id<MTLBuffer>)dst_buf destinationOffset:dst_base + tail_b size:head_b];
    }
}

Qwen4Model::Impl::RamSnapshot* Qwen4Model::Impl::prepare_ram_snapshot_slot(
    const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes,
    int snap_pos, int snap_rope_delta, size_t slot_bytes, int pin_priority, bool& already_cached) {
    already_cached = false;
    service_snapshot_pressure_and_volatility();
    const size_t max_slots_by_budget = mi::state_bank::max_snapshot_slots(
        ctx.recommended_max_working_set_size(), slot_bytes, MAX_RAM_SNAPSHOTS);
    if (max_slots_by_budget == 0u) return nullptr;

    for (auto& s : ram_snapshots) {
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_ram_snapshot(s); })) continue;
        if (s.position == snap_pos && s.rope_delta == snap_rope_delta &&
            s.tokens == tokens && s.image_hashes == image_hashes) {
            if (slot_bytes > 0u &&
                (s.state_buf == nil ||
                 (s.save_cb == nil &&
                  [(id<MTLBuffer>)s.state_buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty))) {
                invalidate_ram_snapshot(s);
                continue;
            }
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            if (s.pin_priority >= 2 && s.state_buf != nil && s.save_cb == nil &&
                !mi::state_bank::pin_buffer_nonvolatile(s.state_buf)) {
                invalidate_ram_snapshot(s);
                continue;
            }
            s.last_used_seq = ++ram_snap_seq;
            already_cached = true;
            return nullptr;
        }
    }

    const size_t target_idx = mi::state_bank::select_capture_slot(
        ram_snapshots, max_slots_by_budget, [](const RamSnapshot& s) { return s.valid; });
    RamSnapshot& slot = ram_snapshots[target_idx];
    if (slot.save_cb != nil) {
        [(id<MTLCommandBuffer>)slot.save_cb waitUntilCompleted];
        slot.save_cb = nil;
    }
    if (slot_bytes > 0) {
        if (slot.state_buf != nil &&
            ([(id<MTLBuffer>)slot.state_buf length] < slot_bytes ||
             !mi::state_bank::pin_buffer_nonvolatile(slot.state_buf))) {
            mi::state_bank::discard_and_release_buffer(slot.state_buf);
        }
        if (slot.state_buf == nil) slot.state_buf = ctx.alloc_private(slot_bytes);
    }
    return &slot;
}

bool Qwen4Model::Impl::save_live_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes,
                                              int pin_priority, bool include_df) {
    flush_pending_commit();
    flush_df_pending_commit();
    if (pos <= 0 || static_cast<int>(tokens.size()) != pos) return false;

    const size_t cs_bytes = size_t(bd.conv_kernel - 1u) * bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(bd.Hv) * bd.Dv * bd.Dk * sizeof(float);
    const size_t df_ring_bytes = (include_df && !df.k_cache.empty() && df.k_cache.size() == df.v_cache.size())
                                     ? [(id<MTLBuffer>)df.k_cache[0] length] : 0ull;
    const bool saved_df = (include_df && df_ring_bytes > 0u);
    size_t slot_bytes = gdn.size() * (cs_bytes + ss_bytes) + (saved_df ? (2ull * df.k_cache.size() * df_ring_bytes) : 0ull);
    for (const auto& p : ples) slot_bytes += p->conv_state_bytes();

    bool already_cached = false;
    RamSnapshot* slot_ptr = prepare_ram_snapshot_slot(
        tokens, image_hashes, pos, rope_delta, slot_bytes, pin_priority, already_cached);
    if (!slot_ptr) return already_cached;
    RamSnapshot& slot = *slot_ptr;

    if (slot_bytes > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (const q4m::GdnState& g : gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)g.conv sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)g.ssm sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            }
            for (const auto& p : ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)p->conv_state_buf() sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:pb];
                off += pb;
            }
            if (saved_df) {
                for (size_t l = 0; l < df.k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)df.k_cache[l] sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)df.v_cache[l] sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            }
            [blit endEncoding];
            slot.save_cb = cb;
            [cb commit];
        }
    }

    kv_pool.release_pages(slot.page_slots);
    slot.page_slots = active_kv_pages;
    kv_pool.retain_pages(slot.page_slots);
    copy_ring_tails_out(static_cast<uint32_t>(pos), slot.qsa_ring_tails);
    slot.ple_hist.resize(ples.size());
    slot.ple_valid.resize(ples.size());
    for (size_t j = 0; j < ples.size(); ++j) {
        bool v = false;
        ples[j]->get_host_state(slot.ple_hist[j], v);
        slot.ple_valid[j] = v ? 1u : 0u;
    }
    slot.tokens = tokens;
    slot.image_hashes = image_hashes;
    slot.img_sig = active_img_sig;
    slot.position = pos;
    slot.rope_delta = rope_delta;
    std::memcpy(slot.pos3d_ring, pos3d_ring, sizeof(pos3d_ring));
    slot.df_on = saved_df;
    slot.df_kv_len = saved_df ? df.kv_len : 0;
    slot.df_ring_valid_from = saved_df ? df.ring_valid_from : 0;
    slot.df_n_seen = saved_df ? df.n_seen : 0;
    slot.df_n_high = saved_df ? df.n_high : 0;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq;
    slot.valid = true;
    return true;
}

bool Qwen4Model::save_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes, int pin_priority) {
    Impl& I = *impl_;
    I.bind_active_seq(kDefaultSeq);
    return I.save_live_ram_snapshot(tokens, image_hashes, pin_priority, I.df.on);
}

int Qwen4Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens, std::vector<int>& out_tokens,
                                          const std::vector<uint64_t>& target_image_hashes,
                                          std::vector<uint64_t>* out_image_hashes) {
    Impl& I = *impl_;
    I.bind_active_seq(kDefaultSeq);
    return I.restore_best_ram_snapshot_impl(target_tokens, out_tokens, target_image_hashes, out_image_hashes,
                                            /*allow_exact=*/false, /*exact_only=*/false);
}

int Qwen4Model::Impl::restore_best_ram_snapshot_impl(const std::vector<int>& target_tokens, std::vector<int>& out_tokens,
                                                     const std::vector<uint64_t>& target_image_hashes,
                                                     std::vector<uint64_t>* out_image_hashes, bool allow_exact,
                                                     bool exact_only) {
    Impl& I = *this;
    if (out_image_hashes) out_image_hashes->clear();
    if (target_tokens.empty() || (!allow_exact && !exact_only && target_tokens.size() <= 1u) || I.ram_snapshots.empty()) return 0;
    I.service_snapshot_pressure_and_volatility();

    std::vector<size_t> cands;
    cands.reserve(I.ram_snapshots.size());
    for (size_t i = 0; i < I.ram_snapshots.size(); ++i) {
        auto& s = I.ram_snapshots[i];
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { I.invalidate_ram_snapshot(s); })) continue;
        if (s.position <= 0) continue;
        if (exact_only) {
            if (s.position != static_cast<int>(target_tokens.size())) continue;
        } else if (allow_exact) {
            if (s.position > static_cast<int>(target_tokens.size())) continue;
        } else {
            if (s.position >= static_cast<int>(target_tokens.size())) continue;
        }
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (!I.kv.empty() && s.page_slots.size() < need_pages) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if (s.position == static_cast<int>(target_tokens.size())) {
            if (s.image_hashes.size() != target_image_hashes.size()) continue;
        } else if ((!target_image_hashes.empty() || !s.image_hashes.empty()) &&
            !mi::state_bank::prefix_image_spans_match(target_tokens, s.position, I.image_token_id, s.image_hashes.size())) {
            continue;
        }
        cands.push_back(i);
    }
    if (cands.empty()) return 0;
    mi::state_bank::sort_restore_candidates(I.ram_snapshots, cands);

    int best_idx = -1;
    for (size_t idx : cands) {
        auto& cand = I.ram_snapshots[idx];
        if (!mi::state_bank::wait_and_pin_candidate(cand.save_cb, cand.state_buf, [&]() { I.invalidate_ram_snapshot(cand); })) {
            continue;
        }
        best_idx = static_cast<int>(idx);
        break;
    }
    if (best_idx < 0) return 0;

    Impl::RamSnapshot& best = I.ram_snapshots[static_cast<size_t>(best_idx)];
    I.verify.commit = false;
    I.verify.is_tree = false;
    I.verify.qsa_commit = false;

    const bool solo_spec = !I.has_other_live_seqs(I.active_seq);
    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    size_t main_bytes = I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) main_bytes += p->conv_state_bytes();
    const size_t n_df_l = (I.df.on && !I.df.k_cache.empty() && I.df.k_cache.size() == I.df.v_cache.size())
                              ? I.df.k_cache.size() : 0u;
    const size_t df_ring_bytes = (solo_spec && best.df_on && n_df_l > 0u)
                                     ? [(id<MTLBuffer>)I.df.k_cache[0] length] : 0ull;
    bool restored_df = false;
    if (best.state_buf != nil) {
        const size_t snap_len = [(id<MTLBuffer>)best.state_buf length];
        restored_df = (df_ring_bytes > 0u && snap_len >= main_bytes + 2ull * n_df_l * df_ring_bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)g.conv destinationOffset:0 size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)g.ssm destinationOffset:0 size:ss_bytes];
                off += ss_bytes;
            }
            for (auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)p->conv_state_buf() destinationOffset:0 size:pb];
                off += pb;
            }
            if (restored_df && snap_len >= off + 2ull * n_df_l * df_ring_bytes) {
                for (size_t l = 0; l < n_df_l; ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.df.k_cache[l] destinationOffset:0 size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.df.v_cache[l] destinationOffset:0 size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            } else {
                restored_df = false;
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                if (best.pin_priority < 2) mi::state_bank::mark_buffer_volatile(best.state_buf);
                I.reset_state();
                return 0;
            }
        }
        if (best.pin_priority < 2) mi::state_bank::mark_buffer_volatile(best.state_buf);
    }

    for (size_t j = 0; j < I.ples.size(); ++j)
        I.ples[j]->set_host_state(best.ple_hist[j], best.ple_valid[j] != 0u);
    I.copy_ring_tails_in(static_cast<uint32_t>(best.position), best.qsa_ring_tails.empty() ? nullptr : best.qsa_ring_tails.data());

    std::vector<uint32_t> new_main = best.page_slots;
    I.kv_pool.retain_pages(new_main);
    I.kv_pool.release_pages(I.active_kv_pages);
    I.active_kv_pages = std::move(new_main);
    I.sync_page_table_gpu();
    if (!solo_spec && I.active_seq == I.spec_owner_seq) {
        I.spec_owner_seq = Model::kInvalidSeq;
    }

    I.pos = best.position;
    I.rope_delta = best.rope_delta;
    I.active_image_hashes = best.image_hashes;
    I.active_img_sig = best.img_sig;
    std::memcpy(I.pos3d_ring, best.pos3d_ring, sizeof(I.pos3d_ring));
    if (out_image_hashes) *out_image_hashes = best.image_hashes;
    if (I.df.on) {
        I.df.pending_commit = 0;
        I.df.pending_pos = 0;
        I.df.suffix_stream.reset();
        if (solo_spec) I.spec_owner_seq = I.active_seq;
        if (restored_df) {
            I.df.kv_len = best.df_kv_len;
            I.df.ring_valid_from = best.df_ring_valid_from;
            I.df.n_seen = best.df_n_seen;
            I.df.n_high = best.df_n_high;
        } else {
            I.df.kv_len = best.position;
            I.df.ring_valid_from = best.position;
            I.df.n_seen = I.df.n_high = 0;
            I.df.note(best.tokens.data(), best.tokens.size());
        }
    }
    I.token_history = best.tokens;
    I.rebuild_suffix_from_history();
    best.last_used_seq = ++I.ram_snap_seq;
    out_tokens = best.tokens;
    return best.position;
}

void Qwen4Model::clear_ram_snapshots() {
    Impl& I = *impl_;
    for (auto& s : I.ram_snapshots) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
        mi::state_bank::discard_and_release_buffer(s.state_buf);
        I.kv_pool.release_pages(s.page_slots);
    }
    I.ram_snapshots.clear();
    if (I.kv_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u);
}

uint64_t Qwen4Model::kv_bytes_per_token() const noexcept {
    const Impl& I = *impl_;
    const uint64_t elem_div = (I.bd.kv_bits == 16u) ? 1ull : ((I.bd.kv_bits == 8u) ? 2ull : 4ull);
    return (2ull * static_cast<uint64_t>(I.kv.size()) * static_cast<uint64_t>(I.bd.Hkv) *
            static_cast<uint64_t>(I.bd.Dh) * sizeof(uint16_t)) / elem_div;
}

uint64_t Qwen4Model::state_slot_bytes() const noexcept {
    return static_cast<uint64_t>(impl_->slot_layout.total_bytes);
}

uint64_t Qwen4Model::state_byte_budget() const noexcept {
    const Impl& I = *impl_;
    const uint64_t ram = MemoryGovernor::effective_total_ram_bytes();
    const uint64_t ws = I.ctx.recommended_max_working_set_size();
    return ByteBudgetTerms::compute(ram, ws, I.info.mapped_weight_bytes, 0ull, 0ull, 0ull).effective_budget_bytes;
}

size_t Qwen4Model::service_memory_pressure(MemoryPressureLevel lvl) {
    Impl& I = *impl_;
    const uint64_t before = I.info.kv_cache_bytes;
    const uint8_t v = static_cast<uint8_t>(lvl);
    uint8_t prev = I.pending_pressure_shed.load(std::memory_order_relaxed);
    while (v > prev && !I.pending_pressure_shed.compare_exchange_weak(prev, v, std::memory_order_release)) {}
    I.service_snapshot_pressure_and_volatility();
    I.trim_empty_kv_slabs(1u);
    I.update_kv_cache_bytes();
    const uint64_t after = I.info.kv_cache_bytes;
    return (before > after) ? static_cast<size_t>(before - after) : 0u;
}

void Qwen4Model::keep_warm() {
    Impl& I = *impl_;
    // Always submit a tiny 1-float Metal compute ping so Apple Silicon GPU clocks stay warm during active
    // sessions (MTLResidencySet wires pages but does not prevent GPU P-state sleep).
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!I.ctx.supports_residency_set()) {
            std::vector<__unsafe_unretained id<MTLResource>> res;
            res.reserve(I.res_allocs.size() + I.resident_slab_bufs.size());
            for (id b : I.res_allocs) if (b != nil) res.push_back((id<MTLBuffer>)b);
            for (id b : I.resident_slab_bufs) if (b != nil) res.push_back((id<MTLBuffer>)b);
            if (!res.empty()) [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
        }
        I.br.encode_copy_f32(enc, I.e, 0, I.y, 0, 1u);
        [enc endEncoding];
        [cb commit];
    }
    const auto now = std::chrono::steady_clock::now();
    q4m::AneProj* ane_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(I.ane_mtx);
        ane_ptr = I.ane.get();
    }
    if (ane_ptr && ane_ptr->is_usable() &&
        (!I.has_ane_warm || std::chrono::duration<double>(now - I.last_ane_warm).count() >= 10.0)) {
        ane_ptr->ping();
        I.last_ane_warm = now;
        I.has_ane_warm = true;
    }
}

bool Qwen4Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes) {
    Impl& I = *impl_;
    I.bind_active_seq(kDefaultSeq);
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (I.pos <= 0 || static_cast<int>(tokens.size()) != I.pos) return false;
    I.wait_pending_save();

    const uint32_t u_pos = static_cast<uint32_t>(I.pos);
    const uint32_t cr = I.bd.qsa_dims.compress, id_dim = I.bd.qsa_dims.ID;
    const uint32_t ring_tail_rows = I.bd.qsa ? std::min(u_pos, cr) : 0u;
    const q4m::RopeArgs tail_rope = I.make_rope_args(u_pos, static_cast<int32_t>(I.rope_delta));
    const bool use_v2 = !image_hashes.empty() || I.rope_delta != 0 || tail_rope.has_partial_pos3d;
    const Q4DiskPos3dTail pos3d_tail{
        {tail_rope.partial_pos3d[0], tail_rope.partial_pos3d[1], tail_rope.partial_pos3d[2]},
        tail_rope.has_partial_pos3d ? 1u : 0u
    };
    std::vector<std::vector<int64_t>> ple_hists(I.ples.size());
    std::vector<uint8_t> ple_valids(I.ples.size());
    uint32_t ple_hist_len = 0u;
    for (size_t j = 0; j < I.ples.size(); ++j) {
        bool v = false;
        I.ples[j]->get_host_state(ple_hists[j], v);
        ple_valids[j] = v ? 1u : 0u;
        ple_hist_len = static_cast<uint32_t>(ple_hists[j].size());
    }

    auto align16 = [](size_t v) -> size_t { return (v + 15ull) & ~15ull; };
    const size_t base_meta_sz = align16(sizeof(Q4DiskStateMeta));
    const size_t meta_sz = base_meta_sz + (use_v2 ? sizeof(Q4DiskPos3dTail) : 0ull);
    const size_t ple_meta_entry = align16(8ull + size_t(ple_hist_len) * sizeof(int64_t));
    const size_t ple_meta_sz = I.ples.size() * ple_meta_entry;
    std::vector<float> ring_tails;
    I.copy_ring_tails_out(u_pos, ring_tails);
    const size_t ring_sz = align16(ring_tails.size() * sizeof(float));

    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t elem_div = (I.bd.kv_bits == 16u) ? 1ull : ((I.bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(u_pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(u_pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t bk_active = I.bd.qsa ? (static_cast<size_t>(u_pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;

    size_t total_state = meta_sz + ple_meta_sz + ring_sz + I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) total_state += align16(p->conv_state_bytes());
    total_state += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);

    const size_t staging_cap = state_io::micache_staging_threshold_bytes(I.ctx.recommended_max_working_set_size());
    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash = compute_model_hash(I.info);
    hdr.pos = u_pos;
    hdr.reserved = MICACHE_FLAG_ALIGNED16;
    hdr.state_bytes = total_state;
    MultimodalCacheMeta meta{static_cast<int32_t>(I.rope_delta), static_cast<uint32_t>(image_hashes.size())};
    MicacheV3Ext v3_ext{};
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

    const size_t prefix_bytes = meta_sz + ple_meta_sz + ring_sz;
    auto pack_host_prefix = [&](uint8_t* dst) {
        std::memset(dst, 0, prefix_bytes);
        Q4DiskStateMeta dm{};
        dm.version = use_v2 ? 2u : 1u;
        dm.kv_bits = I.bd.kv_bits;
        dm.bkeys_f16 = I.bd.bkeys_f16 ? 1u : 0u;
        dm.n_gdn = static_cast<uint32_t>(I.gdn.size());
        dm.n_attn = static_cast<uint32_t>(I.kv.size());
        dm.n_ple = static_cast<uint32_t>(I.ples.size());
        dm.ple_hist_len = ple_hist_len;
        dm.ring_tail_rows = ring_tail_rows;
        std::memcpy(dst, &dm, sizeof(dm));
        if (use_v2) std::memcpy(dst + base_meta_sz, &pos3d_tail, sizeof(pos3d_tail));
        size_t hoff = meta_sz;
        for (size_t j = 0; j < I.ples.size(); ++j) {
            uint32_t v32 = ple_valids[j];
            std::memcpy(dst + hoff, &v32, 4);
            if (!ple_hists[j].empty()) {
                std::memcpy(dst + hoff + 8, ple_hists[j].data(), ple_hists[j].size() * sizeof(int64_t));
            }
            hoff += ple_meta_entry;
        }
        if (!ring_tails.empty()) {
            std::memcpy(dst + hoff, ring_tails.data(), ring_tails.size() * sizeof(float));
        }
    };

    if (total_state > staging_cap) {
        // Bounded <=64 MiB (16 MiB <=24 GiB) F_NOCACHE streaming MICACHE3 save — 100% wire-compatible,
        // cuts 1M Qwen4 checkpoint staging RAM from 12.7 GiB to <=64 MiB.
        const uint64_t tmp_seq = I.save_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);
        state_io::MicacheStreamWriter writer;
        if (!writer.open(path, tmp_seq)) return false;

        std::vector<uint8_t> host_prefix(prefix_bytes);
        pack_host_prefix(host_prefix.data());

        uint64_t v3_ext_off = 0, state_base_off = 0;
        bool ok = writer.write_v3_prefix(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off) &&
                  writer.pwrite_all(host_prefix.data(), host_prefix.size(), state_base_off);
        if (!ok) return false;

        const size_t per_tok_kv = (static_cast<size_t>(I.bd.Hkv) * I.bd.Dh * sizeof(uint16_t)) / elem_div;
        const size_t per_tok_sb = (I.bd.kv_bits < 16u)
            ? (static_cast<size_t>(I.bd.Hkv) * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
            : 0ull;
        const size_t bk_row_bytes = I.bd.qsa ? (static_cast<size_t>(id_dim) * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;
        const size_t per_tok_all = 2u * per_tok_kv + 2u * per_tok_sb + (bk_row_bytes / std::max<uint32_t>(cr, 1u) + 1u);
        size_t max_ple_conv = 0;
        for (const auto& p : I.ples) max_ple_conv = std::max(max_ple_conv, align16(p->conv_state_bytes()));
        const size_t stage_sz = std::min<size_t>(
            std::max<size_t>({staging_cap, cs_bytes + ss_bytes, max_ple_conv, per_tok_all * 32u + 64u}),
            total_state);

        @autoreleasepool {
            id<MTLBuffer> stage = I.ctx.alloc_shared_uninit(stage_sz);
            const uint8_t* sp = static_cast<const uint8_t*>([stage contents]);

            auto stream_kv_cache = [&](const q4m::KvCache& c, const RadixKvPool& pool, id pt_buf,
                                       uint32_t n_toks, size_t layer_kv_act, size_t layer_sb_act,
                                       bool has_bkeys, uint64_t layer_base_off) -> bool {
                const uint64_t k_base = layer_base_off;
                const uint64_t v_base = k_base + layer_kv_act;
                const uint64_t ks_base = v_base + layer_kv_act;
                const uint64_t vs_base = ks_base + layer_sb_act;
                const uint64_t bk_base = vs_base + layer_sb_act;
                const uint32_t max_slice = std::max<uint32_t>(
                    32u, static_cast<uint32_t>((stage_sz / std::max<size_t>(per_tok_all, 1u)) & ~31ull));
                uint32_t t0 = 0;
                while (t0 < n_toks) {
                    const uint32_t nt = std::min<uint32_t>(max_slice, n_toks - t0);
                    const size_t k_sl = static_cast<size_t>(nt) * per_tok_kv;
                    const size_t sb_sl = static_cast<size_t>(nt) * per_tok_sb;
                    const size_t bk_sl = has_bkeys ? (static_cast<size_t>(nt / cr) * bk_row_bytes) : 0ull;
                    const size_t sk_off = 0;
                    const size_t sv_off = k_sl;
                    const size_t sks_off = 2u * k_sl;
                    const size_t svs_off = 2u * k_sl + sb_sl;
                    const size_t sbk_off = 2u * k_sl + 2u * sb_sl;

                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    I.use_kv_slab_resources(enc, c, pool.num_slabs(), false);
                    I.br.encode_kv_paged_transfer(enc, c, pt_buf, stage, sk_off, sv_off, sks_off, svs_off, sbk_off,
                                                  t0, nt, /*load=*/false, has_bkeys);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

                    if (!writer.pwrite_all(sp + sk_off, k_sl, k_base + static_cast<size_t>(t0) * per_tok_kv) ||
                        !writer.pwrite_all(sp + sv_off, k_sl, v_base + static_cast<size_t>(t0) * per_tok_kv) ||
                        (sb_sl > 0 && !writer.pwrite_all(sp + sks_off, sb_sl, ks_base + static_cast<size_t>(t0) * per_tok_sb)) ||
                        (sb_sl > 0 && !writer.pwrite_all(sp + svs_off, sb_sl, vs_base + static_cast<size_t>(t0) * per_tok_sb)) ||
                        (bk_sl > 0 && !writer.pwrite_all(sp + sbk_off, bk_sl, bk_base + static_cast<size_t>(t0 / cr) * bk_row_bytes))) {
                        return false;
                    }
                    t0 += nt;
                }
                return true;
            };

            state_io::BlitStreamBatcher batcher(I.ctx, stage, sp, stage_sz, writer);
            size_t off = host_prefix.size();
            for (const q4m::GdnState& g : I.gdn) {
                if (!batcher.enqueue(g.conv, cs_bytes, cs_bytes, state_base_off + off)) { ok = false; break; }
                off += cs_bytes;
                if (!batcher.enqueue(g.ssm, ss_bytes, ss_bytes, state_base_off + off)) { ok = false; break; }
                off += ss_bytes;
            }
            for (const auto& p : I.ples) {
                if (!ok) break;
                const size_t pb = p->conv_state_bytes();
                const size_t pb_al = align16(pb);
                ok = batcher.enqueue(p->conv_state_buf(), pb, pb_al, state_base_off + off);
                off += pb_al;
            }
            if (ok) ok = batcher.flush();
            for (const q4m::KvCache& c : I.kv) {
                if (!ok) break;
                ok = stream_kv_cache(c, I.kv_pool, I.buf_kv_pt, u_pos, kv_active, sb_active, I.bd.qsa, state_base_off + off);
                off += 2ull * kv_active + 2ull * sb_active + bk_active;
            }
        }
        if (!ok) return false;
        return writer.finalize_and_rename(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off, total_state);
    }

    @autoreleasepool {
        id<MTLBuffer> stage = I.ctx.alloc_shared_uninit(total_state);
        pack_host_prefix(static_cast<uint8_t*>([stage contents]));
        const size_t gpu_start = prefix_bytes;

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        // Step 1: blit GDN states and PLE conv states.
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t boff = gpu_start;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)g.conv sourceOffset:0 toBuffer:stage destinationOffset:boff size:cs_bytes];
                boff += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)g.ssm sourceOffset:0 toBuffer:stage destinationOffset:boff size:ss_bytes];
                boff += ss_bytes;
            }
            for (const auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)p->conv_state_buf() sourceOffset:0 toBuffer:stage destinationOffset:boff size:pb];
                boff += align16(pb);
            }
            [blit endEncoding];
        }
        // Step 2: pack paged KV + QSA block keys into the contiguous MICACHE3 layout.
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            size_t koff = gpu_start + I.gdn.size() * (cs_bytes + ss_bytes);
            for (const auto& p : I.ples) koff += align16(p->conv_state_bytes());
            for (const q4m::KvCache& c : I.kv) {
                I.use_kv_slab_resources(enc, c, I.kv_pool.num_slabs(), false);
                I.br.encode_kv_paged_transfer(enc, c, I.buf_kv_pt, stage, koff, koff + kv_active, koff + 2ull * kv_active,
                                              koff + 2ull * kv_active + sb_active, koff + 2ull * kv_active + 2ull * sb_active,
                                              0u, u_pos, /*load=*/false, I.bd.qsa);
                koff += 2ull * kv_active + 2ull * sb_active + bk_active;
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

        std::shared_ptr<void> stage_owner((void*)CFBridgingRetain(stage), [](void* p) {
            if (p) CFRelease(p);
        });
        const void* stage_ptr = [stage contents];
        std::vector<int> toks_copy = tokens;
        std::vector<uint64_t> imgs_copy = image_hashes;
        std::string path_copy = path;
        const uint64_t tmp_seq = I.save_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);

        try {
            I.save_in_flight.store(true, std::memory_order_release);
            I.save_thread = std::thread([&I, stage_owner = std::move(stage_owner), stage_ptr, hdr, meta, v3_ext, tmp_seq,
                                         toks_copy = std::move(toks_copy), imgs_copy = std::move(imgs_copy),
                                         path_copy = std::move(path_copy), total_state]() mutable {
                struct SaveFlagGuard {
                    std::atomic<bool>& flag;
                    ~SaveFlagGuard() { flag.store(false, std::memory_order_release); }
                } flag_guard{I.save_in_flight};

                (void)state_io::write_micache_v3_atomic(
                    path_copy, tmp_seq, hdr, toks_copy, meta, imgs_copy, v3_ext, stage_ptr, total_state, /*log_errors=*/false);
            });
            return true;
        } catch (...) {
            I.save_in_flight.store(false, std::memory_order_release);
            return false;
        }
    }
}

bool Qwen4Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                      std::vector<uint64_t>& out_image_hashes) {
    Impl& I = *impl_;
    I.bind_active_seq(kDefaultSeq);
    out_image_hashes.clear();
    I.wait_pending_save();

    state_io::MicacheMmapReader reader;
    state_io::ParsedMicacheFile pf;
    if (!reader.open_and_parse(path, compute_model_hash(I.info), static_cast<uint32_t>(I.ctx_limit),
                               /*require_v3=*/true, /*allow_images=*/true, /*log_errors=*/false, pf)) {
        return false;
    }
    const uint8_t* base = reader.data();
    void* mapped = reader.raw_mapped();
    const size_t map_len = reader.map_len();
    const PrefixCacheHeader& hdr = pf.hdr;
    const size_t tok_bytes = pf.tok_bytes;
    const size_t data_off = pf.data_off;

    auto align16 = [](size_t v) -> size_t { return (v + 15ull) & ~15ull; };
    const size_t base_meta_sz = align16(sizeof(Q4DiskStateMeta));
    if (hdr.state_bytes < base_meta_sz) return false;
    Q4DiskStateMeta dm{};
    std::memcpy(&dm, base + data_off, sizeof(dm));
    const uint32_t cr = I.bd.qsa_dims.compress, id_dim = I.bd.qsa_dims.ID;
    const uint32_t want_tail = I.bd.qsa ? std::min(hdr.pos, cr) : 0u;
    uint32_t want_ple_hist_len = 0u;
    if (!I.ples.empty()) {
        std::vector<int64_t> tmp_h;
        bool tmp_v = false;
        I.ples[0]->get_host_state(tmp_h, tmp_v);
        want_ple_hist_len = static_cast<uint32_t>(tmp_h.size());
    }
    if ((dm.version != 1u && dm.version != 2u) || dm.kv_bits != I.bd.kv_bits || dm.bkeys_f16 != (I.bd.bkeys_f16 ? 1u : 0u) ||
        dm.n_gdn != I.gdn.size() || dm.n_attn != I.kv.size() || dm.n_ple != I.ples.size() ||
        dm.ple_hist_len != want_ple_hist_len ||
        dm.ring_tail_rows != want_tail || dm.mtp_on != 0u)
        return false;
    const size_t meta_sz = base_meta_sz + (dm.version == 2u ? sizeof(Q4DiskPos3dTail) : 0ull);
    if (hdr.state_bytes < meta_sz) return false;
    Q4DiskPos3dTail pos3d_tail{{0, 0, 0}, 0u};
    if (dm.version == 2u) std::memcpy(&pos3d_tail, base + data_off + base_meta_sz, sizeof(pos3d_tail));

    const size_t ple_meta_entry = align16(8ull + size_t(dm.ple_hist_len) * sizeof(int64_t));
    const size_t ple_meta_sz = I.ples.size() * ple_meta_entry;
    const size_t ring_floats = I.kv.size() * want_tail * id_dim;
    const size_t ring_sz = align16(ring_floats * sizeof(float));
    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t elem_div = (I.bd.kv_bits == 16u) ? 1ull : ((I.bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(hdr.pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(hdr.pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t bk_active = I.bd.qsa ? (static_cast<size_t>(hdr.pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;
    size_t expected = meta_sz + ple_meta_sz + ring_sz + I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) expected += align16(p->conv_state_bytes());
    expected += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
    if (expected != hdr.state_bytes) return false;

    I.verify.commit = false;
    I.verify.is_tree = false;
    I.verify.qsa_commit = false;
    OnUnwind on_fail([&]() {
        try { I.reset_state(); } catch (...) {}
    });
    I.kv_pool.release_pages(I.active_kv_pages);
    I.prepare_kv_write(0, static_cast<int>(hdr.pos));

    bool load_err = false;
    @autoreleasepool {
        id<MTLBuffer> stage = (data_off % 16u == 0u)
            ? [(id<MTLDevice>)I.ctx.device() newBufferWithBytesNoCopy:mapped length:map_len
                                                              options:MTLResourceStorageModeShared deallocator:nil]
            : nil;
        size_t base_off = data_off;
        if (!stage) {
            stage = I.ctx.alloc_shared_uninit(hdr.state_bytes);
            std::memcpy([stage contents], base + data_off, hdr.state_bytes);
            base_off = 0;
        }
        const size_t gpu_start = base_off + meta_sz + ple_meta_sz + ring_sz;
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t boff = gpu_start;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)g.conv destinationOffset:0 size:cs_bytes];
                boff += cs_bytes;
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)g.ssm destinationOffset:0 size:ss_bytes];
                boff += ss_bytes;
            }
            for (auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)p->conv_state_buf() destinationOffset:0 size:pb];
                boff += align16(pb);
            }
            [blit endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            size_t koff = gpu_start + I.gdn.size() * (cs_bytes + ss_bytes);
            for (const auto& p : I.ples) koff += align16(p->conv_state_bytes());
            for (const q4m::KvCache& c : I.kv) {
                I.use_kv_slab_resources(enc, c, I.kv_pool.num_slabs(), true);
                I.br.encode_kv_paged_transfer(enc, c, I.buf_kv_pt, stage, koff, koff + kv_active, koff + 2ull * kv_active,
                                              koff + 2ull * kv_active + sb_active, koff + 2ull * kv_active + 2ull * sb_active,
                                              0u, hdr.pos, /*load=*/true, I.bd.qsa);
                koff += 2ull * kv_active + 2ull * sb_active + bk_active;
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) load_err = true;
    }
    if (load_err) {
        reset();
        return false;
    }

    size_t hoff = data_off + meta_sz;
    for (size_t j = 0; j < I.ples.size(); ++j) {
        uint32_t v32 = 0;
        std::memcpy(&v32, base + hoff, 4);
        std::vector<int64_t> hist(dm.ple_hist_len);
        if (dm.ple_hist_len > 0) std::memcpy(hist.data(), base + hoff + 8, size_t(dm.ple_hist_len) * sizeof(int64_t));
        I.ples[j]->set_host_state(hist, v32 != 0u);
        hoff += ple_meta_entry;
    }
    if (ring_floats > 0) {
        std::vector<float> rtmp(ring_floats);
        std::memcpy(rtmp.data(), base + hoff, ring_floats * sizeof(float));
        I.copy_ring_tails_in(hdr.pos, rtmp.data());
    }

    out_tokens.resize(hdr.pos);
    std::memcpy(out_tokens.data(), base + sizeof(PrefixCacheHeader), tok_bytes);
    out_image_hashes.resize(pf.img_count);
    if (pf.img_count > 0u) {
        std::memcpy(out_image_hashes.data(), base + pf.img_off, pf.img_count * sizeof(uint64_t));
    }
    I.active_image_hashes = out_image_hashes;
    I.active_img_sig = out_image_hashes.empty() ? 0ull
        : (RadixKvPool::hash_image_hashes(out_image_hashes) ? RadixKvPool::hash_image_hashes(out_image_hashes) : 1ull);
    I.rope_delta = pf.meta.rope_delta;
    std::memset(I.pos3d_ring, 0, sizeof(I.pos3d_ring));
    I.record_text_pos3d(0, static_cast<int>(hdr.pos), I.rope_delta);
    if (dm.version == 2u && pos3d_tail.has_partial_pos3d != 0u && cr > 1u && (hdr.pos % cr) != 0u) {
        const uint32_t first = hdr.pos - (hdr.pos % cr);
        const uint32_t slot = first & (Impl::kPos3dRing - 1u);
        I.pos3d_ring[slot][0] = pos3d_tail.partial_pos3d[0];
        I.pos3d_ring[slot][1] = pos3d_tail.partial_pos3d[1];
        I.pos3d_ring[slot][2] = pos3d_tail.partial_pos3d[2];
    }
    I.kv_pool.commit_tokens(I.active_kv_pages, 0, out_tokens.data(), static_cast<int>(hdr.pos), I.rope_delta, I.active_img_sig);
    I.sync_page_table_gpu();
    I.pos = static_cast<int>(hdr.pos);
    if (I.df.on) {
        I.df.kv_len = I.pos;
        I.df.ring_valid_from = I.pos;
        I.df.pending_commit = 0;
        I.df.n_seen = I.df.n_high = 0;
        I.df.note(out_tokens.data(), out_tokens.size());
    }
    I.token_history = out_tokens;
    I.rebuild_suffix_from_history();
    return true;
}

// ================================================================================================
// Multi-sequence continuous batching & COW shared-prefix slot management
// ================================================================================================

void Qwen4Model::Impl::reset_slot_metadata(SeqSlot& s) const {
    s.pos = 0;
    s.rope_delta = 0;
    s.img_sig = 0;
    s.image_hashes.clear();
    std::memset(s.pos3d_ring, 0, sizeof(s.pos3d_ring));
    s.token_history.clear();
    s.ple_hist.resize(ples.size());
    s.ple_valid.assign(ples.size(), 0u);
    s.ple_head.assign(ples.size(), 0u);
    const int64_t eos = static_cast<int64_t>(ple_eos_token_id >= 0 ? ple_eos_token_id : 248044);
    for (size_t p = 0; p < ples.size(); ++p) {
        const size_t hlen = (ples[p]->ngram_size() > 1u) ? (ples[p]->ngram_size() - 1u) : 0u;
        s.ple_hist[p].assign(hlen, eos);
    }
    s.df_kv_len = 0;
    s.df_ring_valid_from = 0;
    s.df_n_seen = 0;
    s.df_n_high = 0;
}

void Qwen4Model::Impl::acquire_df_ring(std::vector<id>& k_out, std::vector<id>& v_out) {
    if (!df.on || !df.engine) return;
    const DFlashConfig& c = df.engine->config();
    const size_t nl = static_cast<size_t>(c.num_layers);
    const size_t ring_sz = static_cast<size_t>(c.num_kv_heads) * static_cast<size_t>(c.sliding_window) *
                           static_cast<size_t>(c.head_dim) * sizeof(uint16_t);
    while (!free_df_ring_pool.empty()) {
        auto pair = std::move(free_df_ring_pool.back());
        free_df_ring_pool.pop_back();
        bool ok = (pair.first.size() == nl && pair.second.size() == nl);
        for (size_t l = 0; ok && l < nl; ++l) {
            if (pair.first[l] == nil || pair.second[l] == nil ||
                [(id<MTLBuffer>)pair.first[l] length] < ring_sz ||
                [(id<MTLBuffer>)pair.second[l] length] < ring_sz ||
                !mi::state_bank::pin_buffer_nonvolatile(pair.first[l]) ||
                !mi::state_bank::pin_buffer_nonvolatile(pair.second[l])) {
                ok = false;
            }
        }
        if (ok) {
            std::vector<id> restored;
            restored.reserve(pair.first.size() + pair.second.size());
            for (id b : pair.first) if (b != nil) restored.push_back(b);
            for (id b : pair.second) if (b != nil) restored.push_back(b);
            if (ctx.supports_residency_set() && !restored.empty()) {
                ctx.add_resident_allocations(restored, /*commit_now=*/true, /*required=*/true);
                slot_state_res_allocs.insert(slot_state_res_allocs.end(), restored.begin(), restored.end());
            }
            k_out = std::move(pair.first);
            v_out = std::move(pair.second);
            return;
        }
        std::vector<id> dead;
        for (id b : pair.first) if (b != nil) dead.push_back(b);
        for (id b : pair.second) if (b != nil) dead.push_back(b);
        if (ctx.supports_residency_set() && !dead.empty()) {
            ctx.remove_resident_allocations(dead, /*commit_now=*/true);
            for (id b : dead) {
                const void* bp = (__bridge const void*)b;
                slot_state_res_allocs.erase(
                    std::remove_if(slot_state_res_allocs.begin(), slot_state_res_allocs.end(),
                                   [bp](id x) { return (__bridge const void*)x == bp; }),
                    slot_state_res_allocs.end());
            }
        }
        for (id b : dead) mi::state_bank::discard_and_release_buffer(b);
    }
    (void)MemoryGovernor::instance().ensure_headroom(2ull * nl * ring_sz);
    k_out.resize(nl, nil);
    v_out.resize(nl, nil);
    std::vector<id> allocs;
    allocs.reserve(2u * nl);
    for (size_t l = 0; l < nl; ++l) {
        k_out[l] = ctx.alloc_private(ring_sz);
        v_out[l] = ctx.alloc_private(ring_sz);
        allocs.push_back(k_out[l]);
        allocs.push_back(v_out[l]);
    }
    if (ctx.supports_residency_set() && !allocs.empty()) {
        ctx.add_resident_allocations(allocs, /*commit_now=*/true, /*required=*/true);
        slot_state_res_allocs.insert(slot_state_res_allocs.end(), allocs.begin(), allocs.end());
    }
}

void Qwen4Model::Impl::release_df_ring(std::vector<id>& k_in, std::vector<id>& v_in) {
    if (k_in.empty() && v_in.empty()) return;
    // Defect 15 (M1, Invariant S2): drain any in-flight command buffers and remove from
    // MTLResidencySet BEFORE marking buffers volatile or releasing them.
    {
        id<MTLCommandBuffer> drain = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        [drain commit];
        [drain waitUntilCompleted];
    }
    std::vector<id> bufs;
    bufs.reserve(k_in.size() + v_in.size());
    for (id b : k_in) if (b != nil) bufs.push_back(b);
    for (id b : v_in) if (b != nil) bufs.push_back(b);
    if (ctx.supports_residency_set() && !bufs.empty()) {
        ctx.remove_resident_allocations(bufs, /*commit_now=*/true);
        for (id b : bufs) {
            const void* bp = (__bridge const void*)b;
            slot_state_res_allocs.erase(
                std::remove_if(slot_state_res_allocs.begin(), slot_state_res_allocs.end(),
                               [bp](id x) { return (__bridge const void*)x == bp; }),
                slot_state_res_allocs.end());
        }
    }
    if (static_cast<int>(free_df_ring_pool.size()) < kMaxSpecBatch + 1) {
        for (id b : k_in) mi::state_bank::mark_buffer_volatile(b);
        for (id b : v_in) mi::state_bank::mark_buffer_volatile(b);
        free_df_ring_pool.emplace_back(std::move(k_in), std::move(v_in));
        k_in.clear();
        v_in.clear();
        return;
    }
    for (id b : bufs) mi::state_bank::discard_and_release_buffer(b);
    k_in.clear();
    v_in.clear();
}

id Qwen4Model::Impl::acquire_slot_state_buf() {
    while (!free_state_pool.empty()) {
        id b = free_state_pool.back();
        free_state_pool.pop_back();
        if (b != nil && [(id<MTLBuffer>)b length] >= slot_layout.total_bytes &&
            mi::state_bank::pin_buffer_nonvolatile(b)) {
            if (ctx.supports_residency_set()) {
                ctx.add_resident_allocations({b}, /*commit_now=*/true, /*required=*/true);
                slot_state_res_allocs.push_back(b);
            }
            return b;
        }
        if (b != nil) {
            mi::state_bank::discard_and_release_buffer(b);
        }
    }
    (void)MemoryGovernor::instance().ensure_headroom(slot_layout.total_bytes);
    id b = ctx.alloc_private(slot_layout.total_bytes);
    if (b == nil) throw std::runtime_error("qwen4: failed to allocate per-sequence state buffer");
    if (ctx.supports_residency_set()) {
        ctx.add_resident_allocations({b}, /*commit_now=*/true, /*required=*/true);
        slot_state_res_allocs.push_back(b);
    }
    return b;
}

void Qwen4Model::Impl::release_slot_state_buf(id buf) {
    if (buf == nil) return;
    // Defect 15 (M1, Invariant S2): drain any in-flight command buffers and remove from
    // MTLResidencySet BEFORE marking volatile or releasing.
    {
        id<MTLCommandBuffer> drain = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        [drain commit];
        [drain waitUntilCompleted];
    }
    if (ctx.supports_residency_set()) {
        ctx.remove_resident_allocations({buf}, /*commit_now=*/true);
        const void* bp = (__bridge const void*)buf;
        slot_state_res_allocs.erase(
            std::remove_if(slot_state_res_allocs.begin(), slot_state_res_allocs.end(),
                           [bp](id x) { return (__bridge const void*)x == bp; }),
            slot_state_res_allocs.end());
    }
    if (static_cast<int>(free_state_pool.size()) < max_batch_seqs) {
        mi::state_bank::mark_buffer_volatile(buf);
        free_state_pool.push_back(buf);
        return;
    }
    mi::state_bank::discard_and_release_buffer(buf);
}

void Qwen4Model::Impl::zero_slot_state_buf(id buf) {
    if (buf == nil) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:(id<MTLBuffer>)buf range:NSMakeRange(0, slot_layout.total_bytes) value:0];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 zero_slot_state_buf");
    }
}

void Qwen4Model::Impl::ensure_batch_pt_capacity(size_t elems) {
    if (elems <= batch_pt_cap_elems && buf_batch_pt != nil) return;
    size_t next = std::max(elems, batch_pt_cap_elems * 2u);
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id nb = [dev newBufferWithLength:next * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (nb == nil) throw std::runtime_error("qwen4: failed to grow batch page table buffer");
    std::memset([(id<MTLBuffer>)nb contents], 0, [(id<MTLBuffer>)nb length]);
    if (ctx.supports_residency_set()) {
        if (buf_batch_pt != nil) {
            ctx.remove_resident_allocations({buf_batch_pt}, /*commit_now=*/false);
            const void* oldp = (__bridge const void*)buf_batch_pt;
            res_allocs.erase(
                std::remove_if(res_allocs.begin(), res_allocs.end(),
                               [oldp](id x) { return (__bridge const void*)x == oldp; }),
                res_allocs.end());
        }
        ctx.add_resident_allocations({nb}, /*commit_now=*/true, /*required=*/true);
        res_allocs.push_back(nb);
    }
    buf_batch_pt = nb;
    batch_pt_cap_elems = next;
}

void Qwen4Model::Impl::sync_active_slot_out() {
    if (!active_dirty || !valid_seq_id(active_seq)) {
        active_dirty = false;
        return;
    }
    flush_pending_commit();
    flush_df_pending_commit();

    SeqSlot& s = slots[active_seq];
    s.pos = pos;
    s.rope_delta = rope_delta;
    s.img_sig = active_img_sig;
    s.image_hashes = active_image_hashes;
    std::memcpy(s.pos3d_ring, pos3d_ring, sizeof(pos3d_ring));
    s.token_history = token_history;
    kv_pool.release_pages(s.kv_pages);
    s.kv_pages = std::move(active_kv_pages);
    active_kv_pages.clear();
    synced_kv_pt.clear();

    s.ple_hist.resize(ples.size());
    s.ple_valid.resize(ples.size());
    s.ple_head.assign(ples.size(), 0u);
    for (size_t p = 0; p < ples.size(); ++p) {
        bool v = false;
        ples[p]->get_host_state(s.ple_hist[p], v);
        s.ple_valid[p] = v ? 1u : 0u;
    }

    if (df.on) {
        release_df_ring(s.df_k_cache, s.df_v_cache);
        s.df_k_cache = std::move(df.k_cache);
        s.df_v_cache = std::move(df.v_cache);
        df.k_cache.clear();
        df.v_cache.clear();
        s.df_kv_len = df.kv_len;
        s.df_ring_valid_from = df.ring_valid_from;
        s.df_n_seen = df.n_seen;
        s.df_n_high = df.n_high;
    }

    if (s.pos > 0) {
        if (s.state_buf == nil) s.state_buf = acquire_slot_state_buf();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t j = 0; j < gdn.size(); ++j) {
                [blit copyFromBuffer:(id<MTLBuffer>)gdn[j].conv sourceOffset:0
                            toBuffer:(id<MTLBuffer>)s.state_buf destinationOffset:slot_layout.gdn_conv_off(j)
                                size:slot_layout.cs_bytes];
                [blit copyFromBuffer:(id<MTLBuffer>)gdn[j].ssm sourceOffset:0
                            toBuffer:(id<MTLBuffer>)s.state_buf destinationOffset:slot_layout.gdn_ssm_off(j)
                                size:slot_layout.ss_bytes];
            }
            for (size_t p = 0; p < ples.size(); ++p) {
                [blit copyFromBuffer:(id<MTLBuffer>)ples[p]->conv_state_buf() sourceOffset:0
                            toBuffer:(id<MTLBuffer>)s.state_buf destinationOffset:slot_layout.ple_offs[p]
                                size:slot_layout.ple_bytes[p]];
            }
            if (bd.qsa && !kv.empty() && slot_layout.qsa_tail_layer_bytes > 0u) {
                const uint32_t cr = bd.qsa_dims.compress;
                const uint32_t id_dim = bd.qsa_dims.ID;
                const uint32_t mask = br.qsa().ring_mask();
                const uint32_t tail_n = std::min<uint32_t>(static_cast<uint32_t>(s.pos), cr);
                const uint32_t t0 = static_cast<uint32_t>(s.pos) - tail_n;
                const size_t row_bytes = size_t(id_dim) * sizeof(float);
                for (size_t a = 0; a < kv.size(); ++a) {
                    const size_t base_dst = slot_layout.qsa_tail_off(a);
                    for (uint32_t r = 0; r < tail_n; ++r) {
                        const uint32_t tok = t0 + r;
                        const size_t src_off = size_t(tok & mask) * row_bytes;
                        const size_t dst_off = base_dst + size_t(tok % cr) * row_bytes;
                        [blit copyFromBuffer:(id<MTLBuffer>)kv[a].idx.ring sourceOffset:src_off
                                    toBuffer:(id<MTLBuffer>)s.state_buf destinationOffset:dst_off
                                        size:row_bytes];
                    }
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "qwen4 sync_active_slot_out");
        }
    }
    active_dirty = false;
}

void Qwen4Model::Impl::bind_active_seq(Model::SeqId seq) {
    if (!valid_seq_id(seq))
        throw std::invalid_argument("qwen4: invalid sequence id " + std::to_string(seq));
    flush_batch_spec_commits();
    if (active_seq == seq && active_dirty) return;
    if (active_dirty) sync_active_slot_out();

    // Wait for any in-flight RAM snapshot blits before mutating live gdn/ple buffers.
    for (auto& snap : ram_snapshots) {
        if (snap.save_cb != nil) {
            [(id<MTLCommandBuffer>)snap.save_cb waitUntilCompleted];
            snap.save_cb = nil;
        }
    }

    SeqSlot& s = slots[seq];
    active_seq = seq;
    pos = s.pos;
    rope_delta = s.rope_delta;
    active_img_sig = s.img_sig;
    active_image_hashes = s.image_hashes;
    std::memcpy(pos3d_ring, s.pos3d_ring, sizeof(pos3d_ring));
    token_history = s.token_history;

    kv_pool.release_pages(active_kv_pages);
    active_kv_pages = std::move(s.kv_pages);
    s.kv_pages.clear();
    synced_kv_pt.clear();
    sync_page_table_gpu();

    if (s.pos == 0 || s.state_buf == nil) {
        for (const q4m::GdnState& g : gdn) q4m::Branches::zero(g);
        for (auto& p : ples) p->reset();
    } else {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t j = 0; j < gdn.size(); ++j) {
                [blit copyFromBuffer:(id<MTLBuffer>)s.state_buf sourceOffset:slot_layout.gdn_conv_off(j)
                            toBuffer:(id<MTLBuffer>)gdn[j].conv destinationOffset:0
                                size:slot_layout.cs_bytes];
                [blit copyFromBuffer:(id<MTLBuffer>)s.state_buf sourceOffset:slot_layout.gdn_ssm_off(j)
                            toBuffer:(id<MTLBuffer>)gdn[j].ssm destinationOffset:0
                                size:slot_layout.ss_bytes];
            }
            for (size_t p = 0; p < ples.size(); ++p) {
                encode_ple_unrotate_blit(blit, s.state_buf, slot_layout.ple_offs[p],
                                         ples[p]->conv_state_buf(), 0, p,
                                         (p < s.ple_head.size()) ? s.ple_head[p] : 0u);
            }
            if (bd.qsa && !kv.empty() && slot_layout.qsa_tail_layer_bytes > 0u) {
                const uint32_t cr = bd.qsa_dims.compress;
                const uint32_t id_dim = bd.qsa_dims.ID;
                const uint32_t mask = br.qsa().ring_mask();
                const uint32_t tail_n = std::min<uint32_t>(static_cast<uint32_t>(s.pos), cr);
                const uint32_t t0 = static_cast<uint32_t>(s.pos) - tail_n;
                const size_t row_bytes = size_t(id_dim) * sizeof(float);
                for (size_t a = 0; a < kv.size(); ++a) {
                    const size_t base_src = slot_layout.qsa_tail_off(a);
                    for (uint32_t r = 0; r < tail_n; ++r) {
                        const uint32_t tok = t0 + r;
                        const size_t src_off = base_src + size_t(tok % cr) * row_bytes;
                        const size_t dst_off = size_t(tok & mask) * row_bytes;
                        [blit copyFromBuffer:(id<MTLBuffer>)s.state_buf sourceOffset:src_off
                                    toBuffer:(id<MTLBuffer>)kv[a].idx.ring destinationOffset:dst_off
                                        size:row_bytes];
                    }
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "qwen4 bind_active_seq");
        }
        for (size_t p = 0; p < ples.size(); ++p) {
            if (p < s.ple_hist.size() && p < s.ple_valid.size()) {
                ples[p]->set_host_state(s.ple_hist[p], s.ple_valid[p] != 0u);
            } else {
                ples[p]->reset();
            }
        }
    }
    rebuild_suffix_from_history();
    if (df.on) {
        if (!s.df_k_cache.empty()) {
            release_df_ring(df.k_cache, df.v_cache);
            df.k_cache = std::move(s.df_k_cache);
            df.v_cache = std::move(s.df_v_cache);
            s.df_k_cache.clear();
            s.df_v_cache.clear();
        } else if (df.k_cache.empty()) {
            acquire_df_ring(df.k_cache, df.v_cache);
        }
        if (s.pos == 0) {
            reset_df_state(0);
        } else {
            df.kv_len = s.df_kv_len;
            df.ring_valid_from = s.df_ring_valid_from;
            df.pending_commit = 0;
            df.pending_pos = 0;
            df.n_seen = s.df_n_seen;
            df.n_high = s.df_n_high;
            df.suffix_stream.reset();
        }
        spec_owner_seq = seq;
    }
    active_dirty = true;
}

bool Qwen4Model::supports_batched_decode() const { return impl_->batch_pso.ready; }
int Qwen4Model::max_batch_seqs() const { return impl_->max_batch_seqs; }

Model::SeqId Qwen4Model::alloc_seq() {
    Impl& I = *impl_;
    for (int i = 1; i <= I.max_batch_seqs; ++i) {
        if (!I.slots[i].in_use) {
            I.slots[i].in_use = true;
            I.reset_slot_metadata(I.slots[i]);
            I.kv_pool.release_pages(I.slots[i].kv_pages);
            return i;
        }
    }
    return kInvalidSeq;
}

Model::SeqId Qwen4Model::fork_seq(SeqId src_seq) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(src_seq)) return kInvalidSeq;
    I.flush_batch_spec_commits();
    const SeqId dst_seq = alloc_seq();
    if (dst_seq == kInvalidSeq) return kInvalidSeq;

    if (src_seq == I.active_seq && I.active_dirty) {
        I.sync_active_slot_out();
    }
    Impl::SeqSlot& src = I.slots[src_seq];
    Impl::SeqSlot& dst = I.slots[dst_seq];
    dst.pos = src.pos;
    dst.rope_delta = src.rope_delta;
    dst.img_sig = src.img_sig;
    dst.image_hashes = src.image_hashes;
    std::memcpy(dst.pos3d_ring, src.pos3d_ring, sizeof(dst.pos3d_ring));
    dst.token_history = src.token_history;
    dst.ple_hist = src.ple_hist;
    dst.ple_valid = src.ple_valid;
    dst.ple_head = src.ple_head;
    dst.kv_pages = src.kv_pages;
    I.kv_pool.retain_pages(dst.kv_pages);
    dst.df_kv_len = src.df_kv_len;
    dst.df_ring_valid_from = src.df_ring_valid_from;
    dst.df_n_seen = src.df_n_seen;
    dst.df_n_high = src.df_n_high;

    const bool copy_df = I.df.on && src.pos > 0 && !src.df_k_cache.empty() && src.df_k_cache.size() == src.df_v_cache.size();
    if (copy_df && dst.df_k_cache.empty()) I.acquire_df_ring(dst.df_k_cache, dst.df_v_cache);

    if ((src.pos > 0 && src.state_buf != nil) || copy_df) {
        if (src.pos > 0 && src.state_buf != nil && dst.state_buf == nil) dst.state_buf = I.acquire_slot_state_buf();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (src.pos > 0 && src.state_buf != nil) {
                [blit copyFromBuffer:(id<MTLBuffer>)src.state_buf sourceOffset:0
                            toBuffer:(id<MTLBuffer>)dst.state_buf destinationOffset:0
                                size:I.slot_layout.total_bytes];
            }
            if (copy_df) {
                const size_t rbytes = [(id<MTLBuffer>)src.df_k_cache[0] length];
                for (size_t l = 0; l < src.df_k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)src.df_k_cache[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)dst.df_k_cache[l] destinationOffset:0 size:rbytes];
                    [blit copyFromBuffer:(id<MTLBuffer>)src.df_v_cache[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)dst.df_v_cache[l] destinationOffset:0 size:rbytes];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "qwen4 fork_seq state blit");
        }
    }
    return dst_seq;
}

void Qwen4Model::free_seq(SeqId seq) {
    Impl& I = *impl_;
    if (seq == kDefaultSeq) {
        reset_seq(kDefaultSeq);
        return;
    }
    if (!I.valid_seq_id(seq)) return;
    I.flush_batch_spec_commits();
    if (seq == I.active_seq) {
        I.verify.commit = false;
        I.verify.is_tree = false;
        I.verify.qsa_commit = false;
        I.df.pending_commit = 0;
        if (I.active_dirty) {
            I.kv_pool.release_pages(I.active_kv_pages);
            I.synced_kv_pt.clear();
            I.pos = 0;
            I.token_history.clear();
            if (I.df.on) I.release_df_ring(I.df.k_cache, I.df.v_cache);
            I.active_dirty = false;
        }
        I.active_seq = kDefaultSeq;
    }
    if (seq == I.spec_owner_seq) {
        I.spec_owner_seq = kInvalidSeq;
    }
    Impl::SeqSlot& s = I.slots[seq];
    I.kv_pool.release_pages(s.kv_pages);
    I.release_slot_state_buf(s.state_buf);
    s.state_buf = nil;
    if (I.df.on) I.release_df_ring(s.df_k_cache, s.df_v_cache);
    I.reset_slot_metadata(s);
    s.in_use = false;
    if (I.kv_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u);
    I.update_kv_cache_bytes();
}

void Qwen4Model::reset_seq(SeqId seq) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq)) return;
    I.flush_batch_spec_commits();
    if (seq == I.active_seq && I.active_dirty) {
        I.reset_state();
        I.reset_slot_metadata(I.slots[seq]);
        return;
    }
    if (seq == I.spec_owner_seq) {
        I.spec_owner_seq = kInvalidSeq;
    }
    Impl::SeqSlot& s = I.slots[seq];
    I.kv_pool.release_pages(s.kv_pages);
    I.reset_slot_metadata(s);
    if (I.kv_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u);
    I.update_kv_cache_bytes();
}

int Qwen4Model::seq_position(SeqId seq) const {
    const Impl& I = *impl_;
    if (!I.valid_seq_id(seq)) return -1;
    if (seq == I.active_seq && I.active_dirty) return I.pos;
    return I.slots[seq].pos;
}

int Qwen4Model::attach_cached_prefix(SeqId seq, const std::vector<int>& tokens, bool allow_exact) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq) || seq_position(seq) != 0) return 0;
    if (tokens.empty() || (!allow_exact && tokens.size() <= 1u)) return 0;
    I.flush_batch_spec_commits();
    const int max_match = allow_exact ? static_cast<int>(tokens.size())
                                      : static_cast<int>(tokens.size()) - 1;

    // 1. Check live active/parked slots for an exact-position match.
    int best_live_slot = -1;
    int best_live_pos = 0;
    for (int i = 0; i < Impl::kTotalSeqSlots; ++i) {
        if (i == seq || !I.slots[i].in_use) continue;
        const bool is_live = (i == I.active_seq && I.active_dirty);
        const int cpos = is_live ? I.pos : I.slots[i].pos;
        if (cpos <= best_live_pos || cpos > max_match) continue;
        const auto& cimgs = is_live ? I.active_image_hashes : I.slots[i].image_hashes;
        const uint64_t csig = is_live ? I.active_img_sig : I.slots[i].img_sig;
        const auto& chist = is_live ? I.token_history : I.slots[i].token_history;
        if (!cimgs.empty() || csig != 0ull || chist.size() != static_cast<size_t>(cpos)) continue;
        if (!std::equal(chist.begin(), chist.end(), tokens.begin())) continue;
        best_live_pos = cpos;
        best_live_slot = i;
    }

    // 2. Check RAM COW snapshots for a potentially longer match.
    I.service_snapshot_pressure_and_volatility();
    std::vector<size_t> snap_cands;
    for (size_t i = 0; i < I.ram_snapshots.size(); ++i) {
        auto& s = I.ram_snapshots[i];
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { I.invalidate_ram_snapshot(s); })) continue;
        if (s.position <= best_live_pos || s.position > max_match) continue;
        if (!s.image_hashes.empty() || s.img_sig != 0ull || s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (!I.kv.empty() && s.page_slots.size() < need_pages) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), tokens.begin())) continue;
        snap_cands.push_back(i);
    }
    int best_snap_idx = -1;
    if (!snap_cands.empty()) {
        mi::state_bank::sort_restore_candidates(I.ram_snapshots, snap_cands);
        for (size_t idx : snap_cands) {
            auto& cand = I.ram_snapshots[idx];
            if (mi::state_bank::wait_and_pin_candidate(cand.save_cb, cand.state_buf, [&]() { I.invalidate_ram_snapshot(cand); })) {
                best_snap_idx = static_cast<int>(idx);
                break;
            }
        }
    }

    if (best_snap_idx < 0 && best_live_slot < 0) return 0;

    // Ensure seq is parked cleanly before populating slots[seq].
    if (seq == I.active_seq && I.active_dirty) {
        I.kv_pool.release_pages(I.active_kv_pages);
        I.synced_kv_pt.clear();
        if (I.df.on) I.release_df_ring(I.df.k_cache, I.df.v_cache);
        I.active_dirty = false;
    }
    if (seq == I.spec_owner_seq) {
        I.spec_owner_seq = kInvalidSeq;
    }

    Impl::SeqSlot& dst = I.slots[seq];
    if (best_snap_idx >= 0) {
        Impl::RamSnapshot& snap = I.ram_snapshots[static_cast<size_t>(best_snap_idx)];
        if (dst.state_buf == nil) dst.state_buf = I.acquire_slot_state_buf();
        const size_t copy_main = I.slot_layout.gdn_total_bytes + I.slot_layout.ple_total_bytes;
        const size_t n_df_l = (I.df.on && I.df.engine) ? static_cast<size_t>(I.df.engine->config().num_layers) : 0u;
        const size_t df_ring_bytes = (I.df.on && I.df.engine)
            ? (static_cast<size_t>(I.df.engine->config().num_kv_heads) *
               static_cast<size_t>(I.df.engine->config().sliding_window) *
               static_cast<size_t>(I.df.engine->config().head_dim) * sizeof(uint16_t))
            : 0ull;
        const bool copy_df = (I.df.on && snap.df_on && n_df_l > 0u && df_ring_bytes > 0u &&
                              snap.state_buf != nil &&
                              [(id<MTLBuffer>)snap.state_buf length] >= copy_main + 2ull * n_df_l * df_ring_bytes);
        if (copy_df && dst.df_k_cache.empty()) I.acquire_df_ring(dst.df_k_cache, dst.df_v_cache);
        const bool copy_qsa_tail = (I.bd.qsa && !I.kv.empty() && !snap.qsa_ring_tails.empty() &&
                                    I.buf_qsa_tail_stage != nil && I.slot_layout.qsa_tail_layer_bytes > 0u);
        if (copy_qsa_tail) {
            const uint32_t cr = I.bd.qsa_dims.compress;
            const uint32_t id_dim = I.bd.qsa_dims.ID;
            const uint32_t tail_n = std::min<uint32_t>(static_cast<uint32_t>(snap.position), cr);
            const uint32_t t0 = static_cast<uint32_t>(snap.position) - tail_n;
            float* stage_f = static_cast<float*>([(id<MTLBuffer>)I.buf_qsa_tail_stage contents]);
            std::memset(stage_f, 0, I.kv.size() * I.slot_layout.qsa_tail_layer_bytes);
            const float* src_f = snap.qsa_ring_tails.data();
            for (size_t a = 0; a < I.kv.size(); ++a) {
                float* dst_a = stage_f + a * size_t(cr) * id_dim;
                for (uint32_t r = 0; r < tail_n; ++r) {
                    const uint32_t tok = t0 + r;
                    std::memcpy(dst_a + size_t(tok % cr) * id_dim, src_f, size_t(id_dim) * sizeof(float));
                    src_f += id_dim;
                }
            }
        }
        bool blit_ok = true;
        if (snap.state_buf != nil && (copy_main > 0u || copy_qsa_tail || copy_df)) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (copy_main > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)snap.state_buf sourceOffset:0
                                toBuffer:(id<MTLBuffer>)dst.state_buf destinationOffset:0
                                    size:copy_main];
                }
                if (copy_qsa_tail) {
                    [blit copyFromBuffer:(id<MTLBuffer>)I.buf_qsa_tail_stage sourceOffset:0
                                toBuffer:(id<MTLBuffer>)dst.state_buf destinationOffset:I.slot_layout.qsa_tail_base
                                    size:I.kv.size() * I.slot_layout.qsa_tail_layer_bytes];
                }
                if (copy_df) {
                    size_t off = copy_main;
                    for (size_t l = 0; l < n_df_l; ++l) {
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.state_buf sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)dst.df_k_cache[l] destinationOffset:0 size:df_ring_bytes];
                        off += df_ring_bytes;
                        [blit copyFromBuffer:(id<MTLBuffer>)snap.state_buf sourceOffset:off
                                    toBuffer:(id<MTLBuffer>)dst.df_v_cache[l] destinationOffset:0 size:df_ring_bytes];
                        off += df_ring_bytes;
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                blit_ok = (cb.error == nil && cb.status == MTLCommandBufferStatusCompleted);
            }
        }
        if (snap.pin_priority < 2) mi::state_bank::mark_buffer_volatile(snap.state_buf);
        if (!blit_ok) return 0;

        I.kv_pool.release_pages(dst.kv_pages);
        dst.kv_pages = snap.page_slots;
        I.kv_pool.retain_pages(dst.kv_pages);
        dst.pos = snap.position;
        dst.rope_delta = snap.rope_delta;
        dst.img_sig = snap.img_sig;
        dst.image_hashes = snap.image_hashes;
        std::memcpy(dst.pos3d_ring, snap.pos3d_ring, sizeof(dst.pos3d_ring));
        dst.token_history = snap.tokens;
        dst.ple_hist = snap.ple_hist;
        dst.ple_valid = snap.ple_valid;
        dst.ple_head.assign(I.ples.size(), 0u);
        if (copy_df) {
            dst.df_kv_len = snap.df_kv_len;
            dst.df_ring_valid_from = snap.df_ring_valid_from;
            dst.df_n_seen = snap.df_n_seen;
            dst.df_n_high = snap.df_n_high;
        } else {
            dst.df_kv_len = dst.pos;
            dst.df_ring_valid_from = dst.pos;
            dst.df_n_seen = 0;
            dst.df_n_high = 0;
        }
        snap.last_used_seq = ++I.ram_snap_seq;
        return dst.pos;
    }

    // Attach from best_live_slot.
    if (best_live_slot == I.active_seq && I.active_dirty) {
        I.sync_active_slot_out();
    }
    const Impl::SeqSlot& src = I.slots[best_live_slot];
    if (src.pos <= 0 || src.state_buf == nil) return 0;
    if (dst.state_buf == nil) dst.state_buf = I.acquire_slot_state_buf();
    const bool copy_live_df = I.df.on && !src.df_k_cache.empty() && src.df_k_cache.size() == src.df_v_cache.size();
    if (copy_live_df && dst.df_k_cache.empty()) I.acquire_df_ring(dst.df_k_cache, dst.df_v_cache);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(id<MTLBuffer>)src.state_buf sourceOffset:0
                    toBuffer:(id<MTLBuffer>)dst.state_buf destinationOffset:0
                        size:I.slot_layout.total_bytes];
        if (copy_live_df) {
            const size_t rbytes = [(id<MTLBuffer>)src.df_k_cache[0] length];
            for (size_t l = 0; l < src.df_k_cache.size(); ++l) {
                [blit copyFromBuffer:(id<MTLBuffer>)src.df_k_cache[l] sourceOffset:0
                            toBuffer:(id<MTLBuffer>)dst.df_k_cache[l] destinationOffset:0 size:rbytes];
                [blit copyFromBuffer:(id<MTLBuffer>)src.df_v_cache[l] sourceOffset:0
                            toBuffer:(id<MTLBuffer>)dst.df_v_cache[l] destinationOffset:0 size:rbytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return 0;
    }
    I.kv_pool.release_pages(dst.kv_pages);
    dst.kv_pages = src.kv_pages;
    I.kv_pool.retain_pages(dst.kv_pages);
    dst.pos = src.pos;
    dst.rope_delta = src.rope_delta;
    dst.img_sig = src.img_sig;
    dst.image_hashes = src.image_hashes;
    std::memcpy(dst.pos3d_ring, src.pos3d_ring, sizeof(dst.pos3d_ring));
    dst.token_history = src.token_history;
    dst.ple_hist = src.ple_hist;
    dst.ple_valid = src.ple_valid;
    dst.ple_head = src.ple_head;
    if (copy_live_df) {
        dst.df_kv_len = src.df_kv_len;
        dst.df_ring_valid_from = src.df_ring_valid_from;
        dst.df_n_seen = src.df_n_seen;
        dst.df_n_high = src.df_n_high;
    } else {
        dst.df_kv_len = dst.pos;
        dst.df_ring_valid_from = dst.pos;
        dst.df_n_seen = 0;
        dst.df_n_high = 0;
    }
    return dst.pos;
}

bool Qwen4Model::save_seq_ram_snapshot(SeqId seq, const std::vector<int>& tokens, int pin_priority) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq)) return false;
    I.flush_batch_spec_commits();
    static const std::vector<uint64_t> kEmptyImgs;
    if (seq == I.active_seq && I.active_dirty) {
        if (!I.active_image_hashes.empty() || I.active_img_sig != 0ull) return false;
        return I.save_live_ram_snapshot(tokens, kEmptyImgs, pin_priority, I.df.on);
    }

    // Parked slot: save directly from slots[seq].state_buf (plus warm DFlash 2 ring if present).
    const Impl::SeqSlot& src = I.slots[seq];
    if (!src.image_hashes.empty() || src.img_sig != 0ull) return false;
    if (src.pos <= 0 || static_cast<int>(tokens.size()) != src.pos || src.state_buf == nil) return false;
    const bool include_df = I.df.on && !src.df_k_cache.empty() && src.df_k_cache.size() == src.df_v_cache.size() &&
                            src.df_kv_len == src.pos;
    const size_t df_ring_bytes = include_df ? [(id<MTLBuffer>)src.df_k_cache[0] length] : 0ull;
    const size_t main_bytes = I.slot_layout.gdn_total_bytes + I.slot_layout.ple_total_bytes;
    const size_t slot_bytes = main_bytes + (include_df ? (2ull * src.df_k_cache.size() * df_ring_bytes) : 0ull);
    bool already_cached = false;
    Impl::RamSnapshot* snap_ptr = I.prepare_ram_snapshot_slot(
        tokens, kEmptyImgs, src.pos, src.rope_delta, slot_bytes, pin_priority, already_cached);
    if (!snap_ptr) return already_cached;
    Impl::RamSnapshot& snap = *snap_ptr;

    if (slot_bytes > 0u) {
        const bool copy_qsa = (I.bd.qsa && !I.kv.empty() && I.buf_qsa_tail_stage != nil &&
                               I.slot_layout.qsa_tail_layer_bytes > 0u);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (I.slot_layout.gdn_total_bytes > 0u) {
                [blit copyFromBuffer:(id<MTLBuffer>)src.state_buf sourceOffset:0
                            toBuffer:(id<MTLBuffer>)snap.state_buf destinationOffset:0
                                size:I.slot_layout.gdn_total_bytes];
            }
            for (size_t p = 0; p < I.ples.size(); ++p) {
                const size_t base = I.slot_layout.ple_offs[p];
                I.encode_ple_unrotate_blit(blit, src.state_buf, base, snap.state_buf, base, p,
                                           (p < src.ple_head.size()) ? src.ple_head[p] : 0u);
            }
            if (include_df) {
                size_t off = main_bytes;
                for (size_t l = 0; l < src.df_k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)src.df_k_cache[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)snap.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)src.df_v_cache[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)snap.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            }
            if (copy_qsa) {
                [blit copyFromBuffer:(id<MTLBuffer>)src.state_buf sourceOffset:I.slot_layout.qsa_tail_base
                            toBuffer:(id<MTLBuffer>)I.buf_qsa_tail_stage destinationOffset:0
                                size:I.kv.size() * I.slot_layout.qsa_tail_layer_bytes];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
        }
        snap.qsa_ring_tails.clear();
        if (copy_qsa) {
            const uint32_t cr = I.bd.qsa_dims.compress;
            const uint32_t id_dim = I.bd.qsa_dims.ID;
            const uint32_t tail_n = std::min<uint32_t>(static_cast<uint32_t>(src.pos), cr);
            const uint32_t t0 = static_cast<uint32_t>(src.pos) - tail_n;
            snap.qsa_ring_tails.resize(I.kv.size() * tail_n * id_dim);
            const float* stage_f = static_cast<const float*>([(id<MTLBuffer>)I.buf_qsa_tail_stage contents]);
            float* dst_f = snap.qsa_ring_tails.data();
            for (size_t a = 0; a < I.kv.size(); ++a) {
                const float* src_a = stage_f + a * size_t(cr) * id_dim;
                for (uint32_t r = 0; r < tail_n; ++r) {
                    const uint32_t tok = t0 + r;
                    std::memcpy(dst_f, src_a + size_t(tok % cr) * id_dim, size_t(id_dim) * sizeof(float));
                    dst_f += id_dim;
                }
            }
        }
    }
    I.kv_pool.release_pages(snap.page_slots);
    snap.page_slots = src.kv_pages;
    I.kv_pool.retain_pages(snap.page_slots);
    snap.ple_hist = src.ple_hist;
    snap.ple_valid = src.ple_valid;
    snap.tokens = tokens;
    snap.image_hashes.clear();
    snap.img_sig = src.img_sig;
    snap.position = src.pos;
    snap.rope_delta = src.rope_delta;
    std::memcpy(snap.pos3d_ring, src.pos3d_ring, sizeof(snap.pos3d_ring));
    snap.df_on = include_df;
    snap.df_kv_len = include_df ? src.df_kv_len : 0;
    snap.df_ring_valid_from = include_df ? src.df_ring_valid_from : 0;
    snap.df_n_seen = include_df ? src.df_n_seen : 0;
    snap.df_n_high = include_df ? src.df_n_high : 0;
    snap.pin_priority = pin_priority;
    snap.last_used_seq = ++I.ram_snap_seq;
    snap.valid = true;
    return true;
}

}  // namespace mi
