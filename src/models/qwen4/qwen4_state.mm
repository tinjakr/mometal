#include "qwen4_impl.hpp"

namespace mi {

void Qwen4Model::reset() {
    Impl& I = *impl_;
    I.wait_mtp_step();   // a draft step still on the GPU (none outside mtp_round)
    I.reset_state();
}

void Qwen4Model::Impl::reset_state() {
    // Wait for any async RAM-snapshot blits reading gdn/ple/mtp/df buffers before zeroing them on the CPU.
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
    if (kv_pool.total_token_capacity() > 8192u) trim_empty_kv_slabs(1u, /*is_mtp=*/false);
    if (mtp.on) {
        mtp_pool.release_pages(mtp_kv_pages);
        synced_mtp_pt.clear();
        if (mtp_pool.total_token_capacity() > 8192u) trim_empty_kv_slabs(1u, /*is_mtp=*/true);
    }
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
    mtp.pend = 0;
    mtp.commit = false;
    mtp.n_seen = mtp.n_high = 0;
    df.kv_len = 0;
    df.ring_valid_from = 0;
    df.pending_commit = 0;
    df.pending_pos = 0;
    df.n_seen = df.n_high = 0;
    df.suffix_stream.reset();
    df.dyn.reset_cal();
    compactor.reset_seen();
    dump.seq = 0;
    update_kv_cache_bytes();
}

// A call that throws after it started changing the state leaves it part-way: the GPU work it committed is done (run_chunk
// and run_pair wait for it as they unwind), so the model starts over from an empty sequence.
void Qwen4Model::Impl::fail_reset() {
    try {
        wait_mtp_step();
    } catch (...) {
    }
    reset_state();
}



bool Qwen4Model::rewind_to(int target_pos) {
    Impl& I = *impl_;
    I.wait_mtp_step();
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (target_pos < 0 || target_pos > I.pos) return false;
    if (target_pos == I.pos) return true;
    if (target_pos == 0) {
        reset();
        return true;
    }
    if (static_cast<int>(I.token_history.size()) <= target_pos) return false;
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
    // Verify an exact, non-purged RAM snapshot exists at `target_pos` before calling
    // restore_best_ram_snapshot (which matches snapshots strictly shorter than target_tokens
    // and would otherwise mutate state back to an earlier snapshot on miss).
    auto invalidate_slot = [&I](Impl::RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.state_buf);
        I.kv_pool.release_pages(s.page_slots);
        I.mtp_pool.release_pages(s.mtp_page_slots);
        s.valid = false;
    };
    bool has_exact = false;
    for (auto& s : I.ram_snapshots) {
        if (!s.valid || s.position != target_pos) continue;
        if (s.tokens != prefix || s.image_hashes != prefix_imgs) continue;
        if (!mi::state_bank::wait_and_pin_candidate(s.save_cb, s.state_buf, [&]() { invalidate_slot(s); })) {
            continue;
        }
        has_exact = true;
        break;
    }
    if (!has_exact) return false;
    std::vector<int> target_with_next(I.token_history.begin(), I.token_history.begin() + target_pos + 1);
    std::vector<int> restored;
    const int got = restore_best_ram_snapshot(target_with_next, restored, prefix_imgs);
    return got == target_pos;
}

// ------------------------------------------------------------------------------------------------ paged KV pool & snapshots
bool Qwen4Model::Impl::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages, bool is_mtp) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u) return false;
    const size_t elem_div = (bd.kv_bits == 16u) ? 1ull : ((bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t slab_kv_sz = (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * bd.Hkv * bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (bd.kv_bits < 16u)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * bd.Hkv * (bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const bool need_bk = bd.qsa && (!is_mtp || mtp_has_qsa);
    const size_t slab_bk_sz = need_bk
        ? (static_cast<size_t>(num_pages) * (RadixKvPool::PAGE_TOK / bd.qsa_dims.compress) * bd.qsa_dims.ID * (bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;

    std::vector<q4m::KvCache*> targets;
    if (is_mtp) {
        targets.push_back(&mtp.kv);
    } else {
        targets.reserve(kv.size());
        for (q4m::KvCache& c : kv) targets.push_back(&c);
    }
    const size_t slab_total_bytes = targets.size() * (2ull * slab_kv_sz + 2ull * slab_sb_sz + slab_bk_sz);
    (void)MemoryGovernor::instance().ensure_headroom(slab_total_bytes);

    size_t cur = 0;
    try {
        for (; cur < targets.size(); ++cur) {
            q4m::KvCache& c = *targets[cur];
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
            slab_allocs.reserve(targets.size() * 5u);
            for (const q4m::KvCache* cp : targets) {
                if (cp->k_slabs[slab_idx] != nil) slab_allocs.push_back(cp->k_slabs[slab_idx]);
                if (cp->v_slabs[slab_idx] != nil) slab_allocs.push_back(cp->v_slabs[slab_idx]);
                if (cp->ks_slabs[slab_idx] != nil) slab_allocs.push_back(cp->ks_slabs[slab_idx]);
                if (cp->vs_slabs[slab_idx] != nil) slab_allocs.push_back(cp->vs_slabs[slab_idx]);
                if (cp->bk_slabs[slab_idx] != nil) slab_allocs.push_back(cp->bk_slabs[slab_idx]);
            }
            if (!slab_allocs.empty()) {
                ctx.add_resident_allocations(slab_allocs, /*commit_now=*/true);
                resident_slab_bufs.insert(resident_slab_bufs.end(), slab_allocs.begin(), slab_allocs.end());
            }
        }
        return true;
    } catch (...) {
        const size_t limit = std::min(cur + 1u, targets.size());
        for (size_t j = 0; j < limit; ++j) {
            q4m::KvCache& c = *targets[j];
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

void Qwen4Model::Impl::trim_empty_kv_slabs(uint32_t min_keep_slabs, bool is_mtp) {
    RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    const uint32_t old_slabs = pool.num_slabs();
    const uint32_t new_slabs = pool.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;

    std::vector<q4m::KvCache*> targets;
    if (is_mtp) targets.push_back(&mtp.kv);
    else for (q4m::KvCache& c : kv) targets.push_back(&c);

    std::vector<id> dead_allocs;
    for (q4m::KvCache* cp : targets) {
        q4m::KvCache& c = *cp;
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

void Qwen4Model::Impl::sync_page_table_gpu(bool is_mtp, size_t dirty_from) {
    id pt_buf = is_mtp ? buf_mtp_pt : buf_kv_pt;
    if (pt_buf == nil) return;
    const RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    const std::vector<uint32_t>& pages = is_mtp ? mtp_kv_pages : active_kv_pages;
    std::vector<uint32_t>& synced = is_mtp ? synced_mtp_pt : synced_kv_pt;
    const size_t n = pages.size();
    if (n == 0u) {
        synced.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)pt_buf contents]);
    if (synced.size() > n) synced.resize(n);
    const size_t start = std::min(dirty_from, synced.size());
    const size_t old_sz = synced.size();
    if (old_sz < n) synced.resize(n, RadixKvPool::INVALID_PAGE);
    for (size_t p = start; p < n; ++p) {
        const uint32_t pid = pool.packed_id(pages[p]);
        if (p >= old_sz || synced[p] != pid) {
            pt[p] = pid;
            synced[p] = pid;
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

bool Qwen4Model::Impl::evict_lru_ram_snapshot_for_kv(bool is_mtp) {
    const RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    auto has_exclusive_page = [&](const RamSnapshot& s) -> bool {
        const auto& slots = is_mtp ? s.mtp_page_slots : s.page_slots;
        for (uint32_t slot : slots)
            if (slot < pool.total_pages() && pool.page(slot).refcnt == 1u) return true;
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
    mtp_pool.release_pages(ram_snapshots[victim].mtp_page_slots);
    ram_snapshots[victim].valid = false;
    return true;
}

void Qwen4Model::Impl::prepare_kv_write(int start_pos, int n_tokens, bool is_mtp) {
    if (n_tokens <= 0) return;
    if (!is_mtp && kv.empty()) return;
    if (is_mtp && !mtp.on) return;
    if (start_pos < 0 || start_pos + n_tokens > ctx_limit)
        throw std::runtime_error("qwen4: sequence length exceeds max_seq_len (" + std::to_string(ctx_limit) + ")");
    RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    std::vector<uint32_t>& pages = is_mtp ? mtp_kv_pages : active_kv_pages;
    const int needed = start_pos + n_tokens;
    const uint32_t first_p = static_cast<uint32_t>(start_pos) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t last_p = static_cast<uint32_t>(needed - 1) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t range_pages = (last_p >= first_p) ? (last_p - first_p + 1u) : 0u;
    const uint32_t cap_limit = static_cast<uint32_t>(ctx_limit);
    while (pool.total_token_capacity() >= cap_limit && pool.free_pages() < range_pages) {
        if (!evict_lru_ram_snapshot_for_kv(is_mtp)) break;
    }

    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    auto try_ensure = [&](bool allow_over_cap) -> bool {
        cow_ops.clear();
        auto slab_cb = [this, is_mtp, allow_over_cap, cap_limit, &pool](uint32_t s_idx, uint32_t n_pages) -> bool {
            if (!allow_over_cap && pool.total_token_capacity() >= cap_limit &&
                pool.total_token_capacity() + n_pages * RadixKvPool::PAGE_TOK > cap_limit)
                return false;
            return alloc_kv_slab(s_idx, n_pages, is_mtp);
        };
        auto trim_cb = [this, is_mtp](uint32_t min_keep) {
            trim_empty_kv_slabs(min_keep, is_mtp);
        };
        return pool.ensure_writable_range(pages, start_pos, n_tokens, cow_ops, slab_cb, trim_cb);
    };

    bool ok = try_ensure(/*allow_over_cap=*/false);
    while (!ok && evict_lru_ram_snapshot_for_kv(is_mtp)) ok = try_ensure(/*allow_over_cap=*/false);
    if (!ok) ok = try_ensure(/*allow_over_cap=*/true);
    if (!ok) throw std::runtime_error("qwen4: paged COW Radix KV pool exhausted (needed=" + std::to_string(needed) + ")");

    sync_page_table_gpu(is_mtp, static_cast<size_t>(first_p));
    update_kv_cache_bytes();

    if (!cow_ops.empty()) {
        struct CowGuard {
            Impl* self;
            RadixKvPool* pool;
            std::vector<uint32_t>* pages;
            std::vector<RadixKvPool::CowCopyOp>& ops;
            bool is_mtp;
            bool committed = false;
            ~CowGuard() {
                if (!committed && !ops.empty()) {
                    pool->rollback_cow_ops(*pages, ops);
                    self->sync_page_table_gpu(is_mtp);
                }
            }
        } guard{this, &pool, &pages, cow_ops, is_mtp, false};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            const bool copy_bk = bd.qsa && (!is_mtp || mtp_has_qsa);
            for (const auto& op : cow_ops) {
                if (op.valid_tokens == 0u) continue;
                if (is_mtp) {
                    use_kv_slab_resources(enc, mtp.kv, pool.num_slabs(), true);
                    br.encode_kv_copy_page(enc, mtp.kv, op.src_packed_id, op.dst_packed_id, op.valid_tokens, copy_bk);
                } else {
                    for (const q4m::KvCache& c : kv) {
                        use_kv_slab_resources(enc, c, pool.num_slabs(), true);
                        br.encode_kv_copy_page(enc, c, op.src_packed_id, op.dst_packed_id, op.valid_tokens, copy_bk);
                    }
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "qwen4 COW page copy");
        }
        pool.finish_cow_ops(cow_ops);
        guard.committed = true;
    }
}

void Qwen4Model::Impl::flush_pending_commit() {
    wait_mtp_step();
    if (!mtp.commit) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_commit(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 MTP commit flush");
    }
}

void Qwen4Model::Impl::update_kv_cache_bytes() {
    const uint32_t main_cap = kv_pool.total_token_capacity();
    const uint32_t mtp_cap = mtp.on ? mtp_pool.total_token_capacity() : 0u;
    size_t df_kv = 0;
    if (df.on && df.engine) {
        const DFlashConfig& c = df.engine->config();
        df_kv = 2ull * static_cast<size_t>(c.num_layers) * static_cast<size_t>(c.num_kv_heads) *
                static_cast<size_t>(c.sliding_window) * static_cast<size_t>(c.head_dim) * sizeof(uint16_t);
    }
    info.kv_cache_bytes = kv.size() * q4m::Branches::kv_bytes(bd, main_cap) +
                          (mtp.on ? q4m::Branches::kv_bytes(bd, mtp_cap) : 0u) + df_kv + gdn_state_bytes;
}

void Qwen4Model::Impl::copy_ring_tails_out(uint32_t n_pos, std::vector<float>& out) const {
    out.clear();
    if (!bd.qsa || n_pos == 0u) return;
    const uint32_t cr = bd.qsa_dims.compress, id_dim = bd.qsa_dims.ID, mask = br.qsa().ring_mask();
    const uint32_t tail_n = std::min(n_pos, cr);
    const uint32_t t0 = n_pos - tail_n;
    const size_t n_layers_qsa = kv.size() + (mtp.on && mtp_has_qsa ? 1u : 0u);
    out.resize(n_layers_qsa * tail_n * id_dim);
    float* dst = out.data();
    auto grab = [&](const q4m::KvCache& c) {
        const float* ring = static_cast<const float*>([(id<MTLBuffer>)c.idx.ring contents]);
        for (uint32_t r = 0; r < tail_n; ++r) {
            const uint32_t row = (t0 + r) & mask;
            std::memcpy(dst, ring + size_t(row) * id_dim, size_t(id_dim) * sizeof(float));
            dst += id_dim;
        }
    };
    for (const q4m::KvCache& c : kv) grab(c);
    if (mtp.on && mtp_has_qsa) grab(mtp.kv);
}

void Qwen4Model::Impl::copy_ring_tails_in(uint32_t n_pos, const float* src) {
    if (!bd.qsa || n_pos == 0u || src == nullptr) return;
    const uint32_t cr = bd.qsa_dims.compress, id_dim = bd.qsa_dims.ID, mask = br.qsa().ring_mask();
    const uint32_t tail_n = std::min(n_pos, cr);
    const uint32_t t0 = n_pos - tail_n;
    auto put = [&](q4m::KvCache& c) {
        float* ring = static_cast<float*>([(id<MTLBuffer>)c.idx.ring contents]);
        for (uint32_t r = 0; r < tail_n; ++r) {
            const uint32_t row = (t0 + r) & mask;
            std::memcpy(ring + size_t(row) * id_dim, src, size_t(id_dim) * sizeof(float));
            src += id_dim;
        }
    };
    for (q4m::KvCache& c : kv) put(c);
    if (mtp.on && mtp_has_qsa) put(mtp.kv);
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

bool Qwen4Model::save_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes, int pin_priority) {
    Impl& I = *impl_;
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (I.pos <= 0 || static_cast<int>(tokens.size()) != I.pos) return false;

    // Service pending memory pressure & mark completed snapshots volatile BEFORE allocating/selecting slots.
    I.service_snapshot_pressure_and_volatility();
    auto invalidate_slot = [&I](Impl::RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.state_buf);
        I.kv_pool.release_pages(s.page_slots);
        I.mtp_pool.release_pages(s.mtp_page_slots);
        s.valid = false;
    };

    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t df_ring_bytes = (I.df.on && !I.df.k_cache.empty()) ? [(id<MTLBuffer>)I.df.k_cache[0] length] : 0ull;
    size_t slot_bytes = I.gdn.size() * (cs_bytes + ss_bytes) + 2ull * mtp_h_bytes +
                        2ull * I.df.k_cache.size() * df_ring_bytes;
    for (const auto& p : I.ples) slot_bytes += p->conv_state_bytes();

    const size_t max_slots_by_budget = mi::state_bank::max_snapshot_slots(
        I.ctx.recommended_max_working_set_size(), slot_bytes, Impl::MAX_RAM_SNAPSHOTS);
    if (max_slots_by_budget == 0u) return false;

    for (auto& s : I.ram_snapshots) {
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position == I.pos && s.rope_delta == I.rope_delta &&
            s.tokens == tokens && s.image_hashes == image_hashes) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++I.ram_snap_seq;
            return true;
        }
    }

    const size_t target_idx = mi::state_bank::select_capture_slot(
        I.ram_snapshots, max_slots_by_budget, [](const Impl::RamSnapshot& s) { return s.valid; });

    Impl::RamSnapshot& slot = I.ram_snapshots[target_idx];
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
        if (slot.state_buf == nil)
            slot.state_buf = I.ctx.alloc_private(slot_bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)g.conv sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)g.ssm sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            }
            for (const auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)p->conv_state_buf() sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:pb];
                off += pb;
            }
            if (I.mtp.on && mtp_h_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hlast sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:mtp_h_bytes];
                off += mtp_h_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hpend sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:mtp_h_bytes];
                off += mtp_h_bytes;
            }
            if (I.df.on && df_ring_bytes > 0) {
                for (size_t l = 0; l < I.df.k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)I.df.k_cache[l] sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)I.df.v_cache[l] sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            }
            [blit endEncoding];
            slot.save_cb = cb;
            [cb commit];
        }
    }

    I.kv_pool.release_pages(slot.page_slots);
    slot.page_slots = I.active_kv_pages;
    I.kv_pool.retain_pages(slot.page_slots);
    I.mtp_pool.release_pages(slot.mtp_page_slots);
    if (I.mtp.on) {
        slot.mtp_page_slots = I.mtp_kv_pages;
        I.mtp_pool.retain_pages(slot.mtp_page_slots);
    }
    I.copy_ring_tails_out(static_cast<uint32_t>(I.pos), slot.qsa_ring_tails);
    slot.ple_hist.resize(I.ples.size());
    slot.ple_valid.resize(I.ples.size());
    for (size_t j = 0; j < I.ples.size(); ++j) {
        bool v = false;
        I.ples[j]->get_host_state(slot.ple_hist[j], v);
        slot.ple_valid[j] = v ? 1u : 0u;
    }
    slot.tokens = tokens;
    slot.image_hashes = image_hashes;
    slot.img_sig = I.active_img_sig;
    slot.position = I.pos;
    slot.rope_delta = I.rope_delta;
    std::memcpy(slot.pos3d_ring, I.pos3d_ring, sizeof(I.pos3d_ring));
    slot.mtp_on = I.mtp.on;
    slot.mtp_pend = I.mtp.pend;
    slot.mtp_guess = I.mtp.guess;
    slot.mtp_d1 = I.mtp.d1;
    slot.mtp_c1 = I.mtp.c1;
    slot.mtp_n_seen = I.mtp.n_seen;
    slot.mtp_n_high = I.mtp.n_high;
    slot.df_on = I.df.on;
    slot.df_kv_len = I.df.kv_len;
    slot.df_ring_valid_from = I.df.ring_valid_from;
    slot.df_n_seen = I.df.n_seen;
    slot.df_n_high = I.df.n_high;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++I.ram_snap_seq;
    slot.valid = true;
    return true;
}

int Qwen4Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens, std::vector<int>& out_tokens,
                                          const std::vector<uint64_t>& target_image_hashes,
                                          std::vector<uint64_t>* out_image_hashes) {
    Impl& I = *impl_;
    if (out_image_hashes) out_image_hashes->clear();
    if (target_tokens.size() <= 1u || I.ram_snapshots.empty()) return 0;
    I.service_snapshot_pressure_and_volatility();

    auto invalidate_slot = [&I](Impl::RamSnapshot& s) {
        mi::state_bank::discard_and_release_buffer(s.state_buf);
        I.kv_pool.release_pages(s.page_slots);
        I.mtp_pool.release_pages(s.mtp_page_slots);
        s.valid = false;
    };

    std::vector<size_t> cands;
    cands.reserve(I.ram_snapshots.size());
    for (size_t i = 0; i < I.ram_snapshots.size(); ++i) {
        auto& s = I.ram_snapshots[i];
        if (!s.valid) continue;
        if (!mi::state_bank::poll_capture_cb(s.save_cb, [&]() { invalidate_slot(s); })) continue;
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (!I.kv.empty() && s.page_slots.size() < need_pages) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if ((!target_image_hashes.empty() || !s.image_hashes.empty()) &&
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
        if (!mi::state_bank::wait_and_pin_candidate(cand.save_cb, cand.state_buf, [&]() { invalidate_slot(cand); })) {
            continue;
        }
        best_idx = static_cast<int>(idx);
        break;
    }
    if (best_idx < 0) return 0;

    Impl::RamSnapshot& best = I.ram_snapshots[static_cast<size_t>(best_idx)];
    I.wait_mtp_step();
    I.mtp.commit = false;

    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t df_ring_bytes = (I.df.on && best.df_on && !I.df.k_cache.empty()) ? [(id<MTLBuffer>)I.df.k_cache[0] length] : 0ull;
    if (best.state_buf != nil) {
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
            if (I.mtp.on && best.mtp_on && mtp_h_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.mtp.hlast destinationOffset:0 size:mtp_h_bytes];
                off += mtp_h_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.mtp.hpend destinationOffset:0 size:mtp_h_bytes];
                off += mtp_h_bytes;
            }
            if (df_ring_bytes > 0) {
                for (size_t l = 0; l < I.df.k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.df.k_cache[l] destinationOffset:0 size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.df.v_cache[l] destinationOffset:0 size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                mi::state_bank::mark_buffer_volatile(best.state_buf);
                reset();
                return 0;
            }
        }
    }

    for (size_t j = 0; j < I.ples.size(); ++j)
        I.ples[j]->set_host_state(best.ple_hist[j], best.ple_valid[j] != 0u);
    I.copy_ring_tails_in(static_cast<uint32_t>(best.position), best.qsa_ring_tails.empty() ? nullptr : best.qsa_ring_tails.data());

    std::vector<uint32_t> new_main = best.page_slots;
    I.kv_pool.retain_pages(new_main);
    I.kv_pool.release_pages(I.active_kv_pages);
    I.active_kv_pages = std::move(new_main);
    I.sync_page_table_gpu(false);
    if (I.mtp.on) {
        std::vector<uint32_t> new_mtp = best.mtp_page_slots;
        I.mtp_pool.retain_pages(new_mtp);
        I.mtp_pool.release_pages(I.mtp_kv_pages);
        I.mtp_kv_pages = std::move(new_mtp);
        I.sync_page_table_gpu(true);
        I.mtp.pend = best.mtp_pend;
        I.mtp.guess = best.mtp_guess;
        I.mtp.d1 = best.mtp_d1;
        I.mtp.c1 = best.mtp_c1;
        I.mtp.n_seen = best.mtp_n_seen;
        I.mtp.n_high = best.mtp_n_high;
    }

    I.pos = best.position;
    I.rope_delta = best.rope_delta;
    I.active_image_hashes = best.image_hashes;
    I.active_img_sig = best.img_sig;
    std::memcpy(I.pos3d_ring, best.pos3d_ring, sizeof(I.pos3d_ring));
    if (out_image_hashes) *out_image_hashes = best.image_hashes;
    if (I.df.on) {
        I.df.pending_commit = 0;
        if (best.df_on) {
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
    const int restored_pos = best.position;
    I.service_snapshot_pressure_and_volatility();
    return restored_pos;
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
        I.mtp_pool.release_pages(s.mtp_page_slots);
    }
    I.ram_snapshots.clear();
    if (I.kv_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u, /*is_mtp=*/false);
    if (I.mtp.on && I.mtp_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u, /*is_mtp=*/true);
}

void Qwen4Model::keep_warm() {
    Impl& I = *impl_;
    if (!I.ctx.supports_residency_set()) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            std::vector<__unsafe_unretained id<MTLResource>> res;
            res.reserve(I.res_allocs.size() + I.resident_slab_bufs.size());
            for (id b : I.res_allocs) if (b != nil) res.push_back((id<MTLBuffer>)b);
            for (id b : I.resident_slab_bufs) if (b != nil) res.push_back((id<MTLBuffer>)b);
            if (!res.empty()) [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
            I.br.encode_copy_f32(enc, I.e, 0, I.y, 0, 1u);
            [enc endEncoding];
            [cb commit];
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (I.ane && (!I.has_ane_warm || std::chrono::duration<double>(now - I.last_ane_warm).count() >= 10.0)) {
        I.ane->ping();
        I.last_ane_warm = now;
        I.has_ane_warm = true;
    }
}

bool Qwen4Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes) {
    Impl& I = *impl_;
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (I.pos <= 0 || static_cast<int>(tokens.size()) != I.pos) return false;
    I.wait_pending_save();

    const uint32_t u_pos = static_cast<uint32_t>(I.pos);
    const uint32_t mtp_pos = I.mtp.on ? ((I.mtp.pend == 2) ? u_pos : (u_pos > 0 ? u_pos - 1u : 0u)) : 0u;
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

    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t mtp_kv_active = I.mtp.on ? ((static_cast<size_t>(mtp_pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div) : 0ull;
    const size_t mtp_sb_active = (I.mtp.on && I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(mtp_pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t mtp_bk_active = (I.mtp.on && I.bd.qsa && I.mtp_has_qsa)
        ? (static_cast<size_t>(mtp_pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;

    size_t total_state = meta_sz + ple_meta_sz + ring_sz + I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) total_state += align16(p->conv_state_bytes());
    total_state += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
    if (I.mtp.on) total_state += 2ull * mtp_h_bytes + 2ull * mtp_kv_active + 2ull * mtp_sb_active + mtp_bk_active;

    const size_t staging_cap = state_io::micache_staging_threshold_bytes(I.ctx.recommended_max_working_set_size());

    if (total_state > staging_cap) {
        // Bounded <=64 MiB (16 MiB <=24 GiB) F_NOCACHE streaming MICACHE3 save — 100% wire-compatible,
        // cuts 1M Qwen4 checkpoint staging RAM from 12.7 GiB to <=64 MiB.
        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(I.info);
        hdr.pos = u_pos;
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (I.mtp.on ? (0x80000000u | (mtp_pos & 0x0FFFFFFFu)) : 0u);
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{static_cast<int32_t>(I.rope_delta), static_cast<uint32_t>(image_hashes.size())};
        MicacheV3Ext v3_ext{};
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

        const uint64_t tmp_seq = I.save_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);
        state_io::MicacheStreamWriter writer;
        if (!writer.open(path, tmp_seq)) return false;

        std::vector<uint8_t> host_prefix(meta_sz + ple_meta_sz + ring_sz, 0u);
        Q4DiskStateMeta dm{};
        dm.version = use_v2 ? 2u : 1u;
        dm.kv_bits = I.bd.kv_bits;
        dm.bkeys_f16 = I.bd.bkeys_f16 ? 1u : 0u;
        dm.n_gdn = static_cast<uint32_t>(I.gdn.size());
        dm.n_attn = static_cast<uint32_t>(I.kv.size());
        dm.n_ple = static_cast<uint32_t>(I.ples.size());
        dm.ple_hist_len = ple_hist_len;
        dm.ring_tail_rows = ring_tail_rows;
        dm.mtp_on = I.mtp.on ? 1u : 0u;
        dm.mtp_pend = static_cast<uint32_t>(I.mtp.pend);
        dm.mtp_guess = I.mtp.guess;
        dm.mtp_d1 = I.mtp.d1;
        dm.mtp_c1 = I.mtp.c1;
        dm.mtp_pos = mtp_pos;
        dm.mtp_n_seen = I.mtp.n_seen;
        dm.mtp_n_high = I.mtp.n_high;
        std::memcpy(host_prefix.data(), &dm, sizeof(dm));
        if (use_v2) std::memcpy(host_prefix.data() + base_meta_sz, &pos3d_tail, sizeof(pos3d_tail));
        size_t hoff = meta_sz;
        for (size_t j = 0; j < I.ples.size(); ++j) {
            uint32_t v32 = ple_valids[j];
            std::memcpy(host_prefix.data() + hoff, &v32, 4);
            if (!ple_hists[j].empty()) {
                std::memcpy(host_prefix.data() + hoff + 8, ple_hists[j].data(), ple_hists[j].size() * sizeof(int64_t));
            }
            hoff += ple_meta_entry;
        }
        if (!ring_tails.empty()) {
            std::memcpy(host_prefix.data() + hoff, ring_tails.data(), ring_tails.size() * sizeof(float));
        }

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
            std::max<size_t>({staging_cap, cs_bytes + ss_bytes, max_ple_conv, mtp_h_bytes, per_tok_all * 32u + 64u}),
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
            if (ok && I.mtp.on) {
                ok = batcher.enqueue(I.mtp.hlast, mtp_h_bytes, mtp_h_bytes, state_base_off + off);
                off += mtp_h_bytes;
                if (ok) ok = batcher.enqueue(I.mtp.hpend, mtp_h_bytes, mtp_h_bytes, state_base_off + off);
                off += mtp_h_bytes;
                if (ok) ok = batcher.flush();
                if (ok && mtp_pos > 0u) {
                    ok = stream_kv_cache(I.mtp.kv, I.mtp_pool, I.buf_mtp_pt, mtp_pos, mtp_kv_active, mtp_sb_active,
                                         I.bd.qsa && I.mtp_has_qsa, state_base_off + off);
                }
            }
        }
        if (!ok) return false;
        return writer.finalize_and_rename(hdr, tokens, meta, image_hashes, v3_ext, v3_ext_off, state_base_off, total_state);
    }

    @autoreleasepool {
        id<MTLBuffer> stage = I.ctx.alloc_shared_uninit(total_state);
        uint8_t* sp = static_cast<uint8_t*>([stage contents]);
        std::memset(sp, 0, meta_sz + ple_meta_sz + ring_sz);
        Q4DiskStateMeta dm{};
        dm.version = use_v2 ? 2u : 1u;
        dm.kv_bits = I.bd.kv_bits;
        dm.bkeys_f16 = I.bd.bkeys_f16 ? 1u : 0u;
        dm.n_gdn = static_cast<uint32_t>(I.gdn.size());
        dm.n_attn = static_cast<uint32_t>(I.kv.size());
        dm.n_ple = static_cast<uint32_t>(I.ples.size());
        dm.ple_hist_len = ple_hist_len;
        dm.ring_tail_rows = ring_tail_rows;
        dm.mtp_on = I.mtp.on ? 1u : 0u;
        dm.mtp_pend = static_cast<uint32_t>(I.mtp.pend);
        dm.mtp_guess = I.mtp.guess;
        dm.mtp_d1 = I.mtp.d1;
        dm.mtp_c1 = I.mtp.c1;
        dm.mtp_pos = mtp_pos;
        dm.mtp_n_seen = I.mtp.n_seen;
        dm.mtp_n_high = I.mtp.n_high;
        std::memcpy(sp, &dm, sizeof(dm));
        if (use_v2) std::memcpy(sp + base_meta_sz, &pos3d_tail, sizeof(pos3d_tail));
        size_t off = meta_sz;
        for (size_t j = 0; j < I.ples.size(); ++j) {
            uint32_t v32 = ple_valids[j];
            std::memcpy(sp + off, &v32, 4);
            if (!ple_hists[j].empty()) std::memcpy(sp + off + 8, ple_hists[j].data(), ple_hists[j].size() * sizeof(int64_t));
            off += ple_meta_entry;
        }
        if (!ring_tails.empty()) std::memcpy(sp + off, ring_tails.data(), ring_tails.size() * sizeof(float));
        off += ring_sz;
        const size_t gpu_start = off;

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        // Step 1: blit GDN states, PLE conv states, and MTP hlast/hpend.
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
            boff += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
            if (I.mtp.on) {
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hlast sourceOffset:0 toBuffer:stage destinationOffset:boff size:mtp_h_bytes];
                boff += mtp_h_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hpend sourceOffset:0 toBuffer:stage destinationOffset:boff size:mtp_h_bytes];
                boff += mtp_h_bytes;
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
            if (I.mtp.on && mtp_pos > 0u) {
                koff += 2ull * mtp_h_bytes;
                I.use_kv_slab_resources(enc, I.mtp.kv, I.mtp_pool.num_slabs(), false);
                I.br.encode_kv_paged_transfer(enc, I.mtp.kv, I.buf_mtp_pt, stage, koff, koff + mtp_kv_active,
                                              koff + 2ull * mtp_kv_active, koff + 2ull * mtp_kv_active + mtp_sb_active,
                                              koff + 2ull * mtp_kv_active + 2ull * mtp_sb_active,
                                              0u, mtp_pos, /*load=*/false, I.bd.qsa && I.mtp_has_qsa);
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(I.info);
        hdr.pos = u_pos;
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (I.mtp.on ? (0x80000000u | (mtp_pos & 0x0FFFFFFFu)) : 0u);
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{static_cast<int32_t>(I.rope_delta), static_cast<uint32_t>(image_hashes.size())};
        MicacheV3Ext v3_ext{};
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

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
        dm.ring_tail_rows != want_tail || (dm.mtp_on != 0u) != I.mtp.on || dm.mtp_pos > hdr.pos)
        return false;
    const size_t meta_sz = base_meta_sz + (dm.version == 2u ? sizeof(Q4DiskPos3dTail) : 0ull);
    if (hdr.state_bytes < meta_sz) return false;
    Q4DiskPos3dTail pos3d_tail{{0, 0, 0}, 0u};
    if (dm.version == 2u) std::memcpy(&pos3d_tail, base + data_off + base_meta_sz, sizeof(pos3d_tail));

    const size_t ple_meta_entry = align16(8ull + size_t(dm.ple_hist_len) * sizeof(int64_t));
    const size_t ple_meta_sz = I.ples.size() * ple_meta_entry;
    const size_t n_qsa_layers = I.kv.size() + (I.mtp.on && I.mtp_has_qsa ? 1u : 0u);
    const size_t ring_floats = n_qsa_layers * want_tail * id_dim;
    const size_t ring_sz = align16(ring_floats * sizeof(float));
    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t elem_div = (I.bd.kv_bits == 16u) ? 1ull : ((I.bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(hdr.pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(hdr.pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t bk_active = I.bd.qsa ? (static_cast<size_t>(hdr.pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;
    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t mtp_kv_active = I.mtp.on ? ((static_cast<size_t>(dm.mtp_pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div) : 0ull;
    const size_t mtp_sb_active = (I.mtp.on && I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(dm.mtp_pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t mtp_bk_active = (I.mtp.on && I.bd.qsa && I.mtp_has_qsa)
        ? (static_cast<size_t>(dm.mtp_pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;
    size_t expected = meta_sz + ple_meta_sz + ring_sz + I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) expected += align16(p->conv_state_bytes());
    expected += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
    if (I.mtp.on) expected += 2ull * mtp_h_bytes + 2ull * mtp_kv_active + 2ull * mtp_sb_active + mtp_bk_active;
    if (expected != hdr.state_bytes) return false;

    I.wait_mtp_step();
    I.mtp.commit = false;
    I.kv_pool.release_pages(I.active_kv_pages);
    I.prepare_kv_write(0, static_cast<int>(hdr.pos), /*is_mtp=*/false);
    if (I.mtp.on) {
        I.mtp_pool.release_pages(I.mtp_kv_pages);
        if (dm.mtp_pos > 0u) I.prepare_kv_write(0, static_cast<int>(dm.mtp_pos), /*is_mtp=*/true);
    }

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
            boff += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
            if (I.mtp.on) {
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)I.mtp.hlast destinationOffset:0 size:mtp_h_bytes];
                boff += mtp_h_bytes;
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)I.mtp.hpend destinationOffset:0 size:mtp_h_bytes];
                boff += mtp_h_bytes;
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
            if (I.mtp.on && dm.mtp_pos > 0u) {
                koff += 2ull * mtp_h_bytes;
                I.use_kv_slab_resources(enc, I.mtp.kv, I.mtp_pool.num_slabs(), true);
                I.br.encode_kv_paged_transfer(enc, I.mtp.kv, I.buf_mtp_pt, stage, koff, koff + mtp_kv_active,
                                              koff + 2ull * mtp_kv_active, koff + 2ull * mtp_kv_active + mtp_sb_active,
                                              koff + 2ull * mtp_kv_active + 2ull * mtp_sb_active,
                                              0u, dm.mtp_pos, /*load=*/true, I.bd.qsa && I.mtp_has_qsa);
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
    I.sync_page_table_gpu(false);
    if (I.mtp.on) {
        if (dm.mtp_pos > 0u)
            I.mtp_pool.commit_tokens(I.mtp_kv_pages, 0, out_tokens.data(), static_cast<int>(dm.mtp_pos), I.rope_delta, I.active_img_sig);
        I.sync_page_table_gpu(true);
        I.mtp.pend = static_cast<int>(dm.mtp_pend);
        I.mtp.guess = dm.mtp_guess;
        I.mtp.d1 = dm.mtp_d1;
        I.mtp.c1 = dm.mtp_c1;
        I.mtp.n_seen = dm.mtp_n_seen;
        I.mtp.n_high = dm.mtp_n_high;
    }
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

}  // namespace mi
