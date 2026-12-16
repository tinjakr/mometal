#include "qwen4_impl.hpp"
#include "byte_budget.hpp"
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#include <cstdio>

namespace mi {

namespace {

inline void scatter_vision_embeds(id e_buf, const float* const* vis_ptrs, uint32_t M, uint32_t D) noexcept {
    if (vis_ptrs == nullptr) return;
    float* ef = static_cast<float*>([(id<MTLBuffer>)e_buf contents]);
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(float);
    for (uint32_t r = 0; r < M; ++r) {
        if (vis_ptrs[r] != nullptr) std::memcpy(ef + static_cast<size_t>(r) * D, vis_ptrs[r], row_bytes);
    }
}

inline uint64_t hash_single_image_q4(const EncodedImage& img) noexcept {
    if (img.content_hash != 0ull) return img.content_hash;
    uint64_t h = RadixKvPool::splitmix64(
        (static_cast<uint64_t>(img.grid_h) << 32) ^ static_cast<uint64_t>(img.grid_w) ^ 0x9E3779B97F4A7C15ull);
    if (!img.embeddings_empty()) {
        uint32_t b0 = 0, b1 = 0;
        std::memcpy(&b0, img.embeddings_data(), sizeof(b0));
        std::memcpy(&b1, img.embeddings_data() + (img.embeddings_size() - 1u), sizeof(b1));
        h = RadixKvPool::splitmix64(h ^ (static_cast<uint64_t>(b0) << 32) ^ static_cast<uint64_t>(b1));
    }
    return h ? h : 1ull;
}

}  // namespace

// One forward call of M rows at position pos. verify (speculative verify, M <= kVerifyRows): the recurrent layers keep
// their state for the commit (Verify::gv), the PLE marks its state, and the final mixer and LM head run on every row into
// verify.vlogits / verify.vargmax.
void Qwen4Model::Impl::run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms, bool verify,
                                 const std::function<void()>& before_commit, bool write_vlogits,
                                 const Sampler* compact_sampler,
                                 const float* const* vis_ptrs, const int* pos3d_host,
                                 id pos3d_buf, size_t pos3d_off, int end_rope_delta,
                                 const TreeVerifyInput* tree_in) {
    const auto tc0 = std::chrono::steady_clock::now();
    const uint32_t D = dims.D, HC = dims.HC;
    if (tree_in != nullptr && (!verify || M > q4m::Branches::kDecodeRows)) {
        throw std::logic_error("qwen4: tree_in requires verify=true and M <= kDecodeRows");
    }
    const bool dumping = !dump.dir.empty() && !verify;
    const size_t V = static_cast<size_t>(info.vocab_size), row_bytes = size_t(HC) * D * 4u;
    if (dumping) dump_alloc(M);
    if (!verify && !hess.active) {
        if (auto hsave = options::get_string(options::OptionId::QtipHessianSave); hsave.has_value() && !hsave->empty()) {
            hess.out_path = *hsave;
            hess.active = true;
        }
    }
    const bool collect_hess = hess.active && !verify && !layers.empty();
    if (collect_hess) init_hessian_calib(M);
    static const bool prof_moe_euniq = options::get_bool(options::OptionId::Profile, false);
    const bool collect_euniq = prof_moe_euniq && M <= 16u && !exec_steps.empty() &&
                               dims.K > 0u && dims.E <= 1024u && moe.idx_buf() != nil;
    if (collect_euniq && prof_moe_idx == nil) {
        const size_t bytes = exec_steps.size() * 16u * size_t(dims.K) * sizeof(uint32_t);
        prof_moe_idx = ctx.alloc_shared(bytes);
        if (ctx.supports_residency_set()) {
            ctx.add_resident_allocations({prof_moe_idx}, /*commit_now=*/true, /*required=*/true);
            res_allocs.push_back(prof_moe_idx);
        }
    }
    embed.gather_f32(tokens, static_cast<int>(M), static_cast<float*>([(id<MTLBuffer>)e contents]));
    scatter_vision_embeds(e, vis_ptrs, M, D);
    const q4m::RopeArgs chunk_rope = make_rope_args(static_cast<uint32_t>(pos), static_cast<int32_t>(rope_delta),
                                                    pos3d_buf, pos3d_off, pos3d_host, static_cast<uint32_t>(pos));
    if (!verify) df.note(tokens, M);   // a verify's kept rows count after its acceptance
    // Decode and speculative verify (M <= kDecodeRows): the MoE (and for one row the branch too) adds its output into h
    // itself (the inject is the epilogue of its last dispatch). Outside the debug dump and the profile, the work goes out
    // in several command buffers, committed as soon as each is encoded so the GPU starts while the CPU encodes the rest;
    // the n-gram gather of a PLE layer runs after the layers before it are committed; and the CPU polls for the end
    // instead of sleeping (the wake-up after waitUntilCompleted cost ~0.5 ms per token). The model's buffers outlive every
    // command buffer, so they need no retain.
    // A verify call marks and prepares every PLE layer up front (before_commit may rewrite its last token's n-gram rows).
    // A prefill chunk (M > kDecodeRows) also goes out in several command buffers (one every 2 layers), with the n-gram
    // rows of the PLE layers prepared just before the first of them, and each MoE output added into h by the next
    // layer's mix (encode_inject_mix).
    const bool small = M <= q4m::Branches::kDecodeRows;
    // Active runtime subspace edits already force unfused branch/MoE injection; keep M > kDecodeRows
    // edit chunks on the non-fused (also_h=0) prefill path so both edit modes remain covered (s=0 stays bit-exact).
    const bool edit_active = edit.on && (edit.min_s != 0.0f || edit.max_s != 0.0f);
    const bool fast_m16 = small || ((M <= q4m::Branches::kFastBatchRows) && !edit_active);
    const bool fast_med = !fast_m16 && !verify && (M <= 96u) && !edit_active;
    if (verify && M > q4m::Branches::kVerifyRows) throw std::logic_error("qwen4: a verify call takes at most kVerifyRows rows");
    const bool profiling = prof_on && (!verify || prof_verify);
    const bool dsplit = small && !dumping && !profiling, psplit = !fast_m16;
    const bool fast_verify = (dsplit || ((fast_m16 || fast_med) && !dumping && !profiling) || (verify && !dumping && !profiling));
    const bool prefill_split = psplit && !verify && !fast_med;
    if (tree_in != nullptr) {
        if (!dsplit) {
            for (auto& p : ples) p->prepare_tree(tokens, tree_in->parents, M);
        }
    } else if (verify) {
        for (auto& p : ples) p->mark();
        if (before_commit || !dsplit) {
            for (auto& p : ples) p->prepare(tokens, M);
        }
    } else if (!dsplit && !prefill_split) {
        for (auto& p : ples) p->prepare(tokens, M);
    }
    const bool late_ple = dsplit && !(verify && before_commit);   // run PLE gather after layer 0 is committed to the GPU
    bool ple_ready = !prefill_split || ples.empty() || verify;

    const bool serial_dec = ((fast_m16 || fast_med) && !profiling);
    mi::exec::CutPolicy cut_pol{};
    cut_pol.unretained = fast_verify;
    cut_pol.serial = serial_dec;
    cut_pol.wait_mode = (dsplit || verify) ? mi::exec::WaitMode::StatusSpin : mi::exec::WaitMode::Blocking;
    id<MTLComputeCommandEncoder> enc = step_runner.begin(ctx, cut_pol, before_commit);
    auto flush = [&]() {
        enc = step_runner.commit_point();
    };
    // MOMETAL_QWEN4_PROFILE (debug): each stage in its own command buffer; cut(k) adds the GPU time since the last cut to
    // prof_ms[k] (printed by forward()).
    auto cut = [&](int k) {
        if (!profiling) return;
        enc = step_runner.profile_cut("qwen4 forward (profile)", &prof_ms[k], gpu_ms);
    };
    OnUnwind unwind([&]() { step_runner.unwind_active(); });
    const int throw_at = test_throw_layer();
    // Copies activation `kind` of layer li (M rows, as 32-bit words) into the dump buffer, then a barrier.
    auto dump_act = [&](size_t li, int kind, id src) {
        const int s = dumping ? dump.slot[li] : -1;
        if (s < 0) return;
        br.encode_copy_f32(enc, src, 0, dump.act, dump.offset(s, kind, M, dims),
                           static_cast<uint32_t>(dump.row_bytes(kind, dims) * M / 4u));
        q4m::barrier(enc);
    };
    uint32_t gdn_flush_keep = 0u;
    const uint32_t* gdn_flush_path = nullptr;
    bool ple_flush = false;
    const uint32_t next_qsa_bank = this->verify.qsa_cur ^ 1u;
    if (this->verify.commit) {
        if (tree_in != nullptr && this->verify.is_tree) {
            // Fuse previous Tree-WY GDN commit directly into this round's Tree-WY prework + verify_norm
            // (zero extra SSM read/write pass), and run each PLE layer's keep right before encode_tree.
            gdn_flush_keep = this->verify.keep;
            gdn_flush_path = this->verify.win_path;
            ple_flush = true;
            this->verify.commit = false;
            this->verify.is_tree = false;
        } else if (tree_in == nullptr && !this->verify.is_tree && small) {
            // Fuse the previous verify's GDN tape replay directly into each recurrent layer's q4d_gdn_core dispatch
            // (zero extra ssm read/write pass), and run each PLE layer's keep right before its encode.
            gdn_flush_keep = this->verify.keep;
            ple_flush = (this->verify.keep < this->verify.vM);
            this->verify.commit = false;
        } else {
            encode_commit(enc);
            q4m::barrier(enc);
            cut(kProfCommit);
        }
    }
    if (this->verify.qsa_commit) {
        encode_commit(enc);
        q4m::barrier(enc);
        cut(kProfCommit);
    }
    // Commit deferred DFlash context rows before layer capture can overwrite df.buf_capture (e.g. on PLD rounds
    // that bypassed encode_df_draft_step).
    if (df.on && df.pending_commit > 0) {
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        df.kv_len = df.pending_pos + df.pending_commit;
        df.pending_commit = 0;
        cut(kProfCommit);
    }
    // DFlash 2 hidden-state capture window for this chunk: all M rows during verify, or the overlap with the
    // sliding window [df.prefill_keep_from, pos + M) during prefill / 1-token forward.
    uint32_t df_cap_src0 = 0u, df_cap_n = 0u, df_cap_pos = static_cast<uint32_t>(pos);
    if (df.on) {
        if (verify) {
            df_cap_src0 = 0u;
            df_cap_n = M;
            df_cap_pos = static_cast<uint32_t>(pos);
        } else {
            const int keep0 = std::max(pos, df.prefill_keep_from);
            if (keep0 < pos + static_cast<int>(M)) {
                df_cap_src0 = static_cast<uint32_t>(keep0 - pos);
                df_cap_n = static_cast<uint32_t>(pos + static_cast<int>(M) - keep0);
                df_cap_pos = static_cast<uint32_t>(keep0);
            }
        }
    }
    hc.encode_tile(enc, e, h, M);
    q4m::barrier(enc);
    cut(kProfTile);
    bool inject_pending = false;   // the last MoE output (y) is not yet in h
    auto flush_inject = [&]() {
        if (!inject_pending) return;
        hc.encode_inject(enc, h, y, inject, M);
        q4m::barrier(enc);
        inject_pending = false;
    };
    const uint32_t h_elems = M * HC * D;
    for (size_t si = 0; si < exec_steps.size(); ++si) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        if (prefill_split && !profiling && (si == 1u || (si > 1u && si % 2u == 0u))) flush();
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) flush_inject();
        if (st.save_anchor) {
            br.encode_copy_f32(enc, h, 0, h_anchor, 0, h_elems);
            q4m::barrier(enc);
        }
        if (st.workspace_entry) loop.encode_workspace_entry(enc, st.pass, h_anchor, h_sprev, h, M, /*precompute_mixers=*/true, 0u);
        if (st.cross_mixer) loop.encode_mixer(enc, st.pass, static_cast<int>(li), h, h_sprev, M, /*z_precomputed=*/true, 0u);
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) cut(kProfLoop);
        if (L.ple >= 0 && !ple_ready) {
            for (auto& p : ples) p->prepare(tokens, M);
            ple_ready = true;
        }
        if (L.ple >= 0) {   // h += ple(h)
            if (late_ple) {
                flush();
                if (tree_in != nullptr) ples[static_cast<size_t>(L.ple)]->prepare_tree(tokens, tree_in->parents, M);
                else                    ples[static_cast<size_t>(L.ple)]->prepare(tokens, M);
            }
            flush_inject();
            if (ple_flush || ples[static_cast<size_t>(L.ple)]->has_pending_keep())
                ples[static_cast<size_t>(L.ple)]->encode_keep(enc);
            if (tree_in != nullptr) ples[static_cast<size_t>(L.ple)]->encode_tree(enc, h, tree_in->parents, M);
            else                    ples[static_cast<size_t>(L.ple)]->encode(enc, h, M);
            q4m::barrier(enc);
            cut(kProfPle);
        }
        if (inject_pending) hc.encode_inject_mix(enc, L.attn_hc, h, y, x, inject, M);
        else                hc.encode_mix(enc, L.attn_hc, h, x, inject, M, fast_m16);
        inject_pending = false;
        q4m::barrier(enc);
        cut(kProfMix);
        if (st.is_final_pass) dump_act(li, 1, x);
        if (df.on && df_cap_n > 0u && li > 0u) {
            const bool cap_prev = (loop.active() && static_cast<int>(li) == loop.config().core_start)
                                      ? (st.pass == 0)
                                      : st.is_final_pass;
            if (cap_prev) {
                const int df_slot = df.engine->target_capture_slot(static_cast<int>(li) - 1);
                if (df_slot >= 0) encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_slot));
            }
        }
        if (static_cast<int>(li) == throw_at) throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
        const bool br_edit = edit.has_branch(li);
        const auto& br_out_w = L.attn ? L.at.o : L.gdn.out;
        const bool br_out_fused = br_out_w.is_q4() || br_out_w.quant == mi::QuantKind::MLX_Q8_G64;
        const bool br_inj = fast_m16 && !br_edit && br_out_fused;
        if (L.attn) {
            const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
            if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
            if (tree_in != nullptr) {
                id qsa_dst = (bd.qsa && !this->verify.qsa_k[next_qsa_bank].empty())
                                 ? this->verify.qsa_k[next_qsa_bank][static_cast<size_t>(st.state)]
                                 : nil;
                br.encode_attn_tree(enc, L.at, kc, x, y, M, static_cast<uint32_t>(pos),
                                    tree_in->tp, tree_in->dag_masks, tree_in->min_q_pos, tree_in->max_kv_pos,
                                    br_inj ? h : nil, br_inj ? inject : nil, buf_kv_pt, chunk_rope, qsa_dst);
            } else {
                br.encode_attn(enc, L.at, kc, x, y, M, static_cast<uint32_t>(pos), br_inj ? h : nil,
                               br_inj ? inject : nil, buf_kv_pt, chunk_rope);
            }
        } else {
            q4m::GdnVerify* gv_ptr = (verify || gdn_flush_keep > 0u) ? &this->verify.gv[static_cast<size_t>(st.state)] : nullptr;
            if (tree_in != nullptr) {
                br.encode_gdn_tree_verify(enc, L.gdn, gdn[static_cast<size_t>(st.state)], x, y, M,
                                          this->verify.gv[static_cast<size_t>(st.state)],
                                          tree_in->tp, tree_in->wyp, br_inj ? h : nil, br_inj ? inject : nil,
                                          gdn_flush_keep, gdn_flush_path);
            } else {
                br.encode_gdn(enc, L.gdn, gdn[static_cast<size_t>(st.state)], x, y, M, br_inj ? h : nil, br_inj ? inject : nil,
                              verify ? gv_ptr : nullptr, gdn_flush_keep, gdn_flush_keep ? gv_ptr : nullptr);
            }
        }
        q4m::barrier(enc);
        if (br_edit) {
            encode_edit(enc, edit.br_slot[li], edit.br_s[li], y, nil, nil, M);
            q4m::barrier(enc);
        }
        cut(L.attn ? kProfAttn : kProfGdn);
        if (st.is_final_pass) dump_act(li, 2, y);
        if (!br_inj) {   // M >= 4 (or runtime branch edit): inject y and run mlp_hc mix
            hc.encode_inject_mix(enc, L.mlp_hc, h, y, x, inject, M);
        } else {
            hc.encode_mix(enc, L.mlp_hc, h, x, inject, M, fast_m16);
        }
        q4m::barrier(enc);
        cut(kProfMix);
        if (st.is_final_pass) dump_act(li, 3, x);
        if (collect_hess && st.is_final_pass && hess.gu_stage != nil) {
            br.encode_copy_f32(enc, x, 0, hess.gu_stage, li * size_t(hess.max_m) * D * 2u, M * D / 2u);
            q4m::barrier(enc);
        }
        const bool need_h_now = st.save_s0 || st.save_sprev || st.apply_loop_cd;
        const bool mlp_edit = edit.has_moe(li);
        if (has_qtip_layer(li)) {
            const bool do_inj = (fast_m16 || (fast_med && M <= 64u)) && (M <= qtip_max_rows);
            encode_qtip_moe(enc, li, x, y, do_inj ? h : nil, do_inj ? inject : nil, M, do_inj);
            q4m::barrier(enc);
            if (collect_euniq && M <= qtip_max_rows) {
                br.encode_copy_f32(enc, moe.idx_buf(), 0, prof_moe_idx, si * size_t(M) * dims.K * 4u, M * dims.K);
                q4m::barrier(enc);
            }
            if (mlp_edit) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], y, do_inj ? h : nil, do_inj ? inject : nil, M);
                q4m::barrier(enc);
            }
            cut(kProfMoe);
            if (st.is_final_pass) dump_act(li, 4, y);
            if (!do_inj) {
                if (psplit && !need_h_now && (!dumping || dump.slot[li] < 0)) {
                    inject_pending = true;
                } else {
                    hc.encode_inject(enc, h, y, inject, M);
                    q4m::barrier(enc);
                    cut(kProfInject);
                }
            }
        } else if ((fast_m16 || (fast_med && M <= 64u)) && moe.encode_inject(enc, L.moe, x, y, h, inject, M)) {   // the MoE adds its output into h
            q4m::barrier(enc);
            if (collect_hess && st.is_final_pass && hess.dn_stage != nil && moe.mid_buf() != nil) {
                br.encode_copy_f32(enc, moe.mid_buf(), 0, hess.dn_stage,
                                   li * size_t(hess.max_m) * dims.K * dims.I * 2u, M * dims.K * dims.I / 2u);
                q4m::barrier(enc);
            }
            if (collect_euniq) {
                br.encode_copy_f32(enc, moe.idx_buf(), 0, prof_moe_idx, si * size_t(M) * dims.K * 4u, M * dims.K);
                q4m::barrier(enc);
            }
            if (mlp_edit) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], y, h, inject, M);
                q4m::barrier(enc);
            }
            cut(kProfMoe);
            if (st.is_final_pass) dump_act(li, 4, y);
        } else {
            moe.encode(enc, L.moe, x, y, M);
            q4m::barrier(enc);
            if (collect_hess && st.is_final_pass && hess.dn_stage != nil && moe.mid_buf() != nil) {
                br.encode_copy_f32(enc, moe.mid_buf(), 0, hess.dn_stage,
                                   li * size_t(hess.max_m) * dims.K * dims.I * 2u, M * dims.K * dims.I / 2u);
                q4m::barrier(enc);
            }
            if (collect_euniq) {
                br.encode_copy_f32(enc, moe.idx_buf(), 0, prof_moe_idx, si * size_t(M) * dims.K * 4u, M * dims.K);
                q4m::barrier(enc);
            }
            if (mlp_edit) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], y, nil, nil, M);
                q4m::barrier(enc);
            }
            cut(kProfMoe);
            if (st.is_final_pass) dump_act(li, 4, y);
            if (psplit && !need_h_now && (!dumping || dump.slot[li] < 0)) {   // prefill: left to the next layer's mix
                inject_pending = true;
            } else {
                hc.encode_inject(enc, h, y, inject, M);
                q4m::barrier(enc);
                cut(kProfInject);
            }
        }
        if (st.save_s0) {
            br.encode_copy_f32(enc, h, 0, h_s0, 0, h_elems);
            q4m::barrier(enc);
        }
        if (st.save_sprev) {
            br.encode_copy_f32(enc, h, 0, h_sprev, 0, h_elems);
            q4m::barrier(enc);
        }
        if (st.apply_loop_cd) {
            const q4m::LoopConfig& lc = loop.config();
            id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? h_sprev : h_s0;
            loop.encode_loop_cd(enc, h, ref_buf, h, M);
        }
        if (st.save_s0 || st.save_sprev || st.apply_loop_cd) cut(kProfLoop);
        if (st.is_final_pass) dump_act(li, 0, h);
        const size_t next_si = si + 1u;
        if (fast_verify && ((dsplit && verify && before_commit && next_si == 2u) || (next_si < exec_steps.size() && next_si % 20u == 0u))) flush();
    }
    if (tree_in != nullptr && bd.qsa && !this->verify.qsa_k[0].empty()) {
        this->verify.qsa_cur = next_qsa_bank;
    }
    flush_inject();
    if (dumping) {   // logits and argmax of every row, each through the same path as the last row below
        const uint32_t r0 = dump.first_kept(M);
        for (uint32_t r = 0; r < M; ++r) {
            const size_t lrow = r >= r0 ? r - r0 : dump.logit_rows - 1u;   // kept rows in order; the others share the last row
            br.encode_copy_f32(enc, h, size_t(r) * row_bytes, h_last, 0, HC * D);
            q4m::barrier(enc);
            hc.encode_final(enc, final_hc, h_last, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, dump.logits, dump.argmax, lrow * V * 4u, size_t(r) * 4u);
            q4m::barrier(enc);
        }
    }
    if (verify) {   // every row: the final mixer and the LM head
        hc.encode_final(enc, final_hc, h, x, M);
        q4m::barrier(enc);
        if (df.on && df_cap_n > 0u) {
            const int df_slot = df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1);
            if (df_slot >= 0) encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_slot));
        }
        const bool do_compact = write_vlogits && compact_sampler != nullptr && !compact_sampler->is_greedy() &&
                                compact_sampler->compact_margin() > 0.0f && compactor.ready();
        if (!write_vlogits && can_use_fast_lmhead(M)) {
            encode_fast_lmhead_argmax(enc, x, 0u, M, this->verify.vargmax, 0u);
        } else {
            br.encode_head_argmax_rows(enc, lm_head, x, this->verify.vlogits, this->verify.vargmax, M, write_vlogits);
        }
        if (do_compact) {
            q4m::barrier(enc);
            compactor.encode_from_argmax(enc, this->verify.vlogits, this->verify.vargmax, M, compact_sampler);
        }
    } else {
        const int df_last_slot = (df.on && df_cap_n > 0u)
                                     ? df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1)
                                     : -1;
        if (df_last_slot >= 0) {
            hc.encode_final(enc, final_hc, h, x, M);
            q4m::barrier(enc);
            encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_last_slot));
            if (last) {
                if (skip_logits_next && can_use_fast_lmhead(1u)) {
                    encode_fast_lmhead_argmax(enc, x, size_t(M - 1u) * D * 2u, 1u, argmax, 0u);
                } else {
                    br.encode_head_argmax(enc, lm_head, x, size_t(M - 1u) * D * 2u, logits, argmax, 0, 0, skip_logits_next);
                }
            }
        } else if (last) {   // the final mixer on the last row, then the LM head (no final norm)
            id hl = h;
            if (M > 1u) {
                br.encode_copy_f32(enc, h, size_t(M - 1u) * HC * D * 4u, h_last, 0, HC * D);
                q4m::barrier(enc);
                hl = h_last;
            }
            hc.encode_final(enc, final_hc, hl, x, 1u);
            q4m::barrier(enc);
            if (skip_logits_next && can_use_fast_lmhead(1u)) {
                encode_fast_lmhead_argmax(enc, x, 0u, 1u, argmax, 0u);
            } else {
                br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax, 0, 0, skip_logits_next);
            }
        }
    }
    if (df.on && !verify && df_cap_n > 0u) {
        if (profiling) {
            cut(kProfHead);
        } else if (serial_dec) {
            enc = step_runner.reopen_encoder(MTLDispatchTypeConcurrent);
        } else {
            q4m::barrier(enc);
        }
        if (pos3d_host != nullptr) {
            const int eff_end_delta = (end_rope_delta != INT32_MIN) ? end_rope_delta : rope_delta;
            encode_df_context_commit_mrope(enc, 0u, df_cap_n, df_cap_pos,
                                           pos3d_host + static_cast<size_t>(df_cap_src0) * 3u, eff_end_delta);
        } else {
            encode_df_context_commit(enc, 0u, df_cap_n, df_cap_pos);
        }
        df.kv_len = static_cast<int>(df_cap_pos + df_cap_n);
    }
    const uint64_t step_ticket = step_runner.submit();
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    const auto st_timing = step_runner.wait(step_ticket, "qwen4 forward", /*span_gpu_time=*/fast_verify);
    if (gpu_ms != nullptr) *gpu_ms += st_timing.gpu_ms;
    if (profiling) prof_ms[(df.on && !verify && df_cap_n > 0u) ? kProfMtp : kProfHead] += st_timing.gpu_ms;
    if (collect_euniq && prof_moe_idx != nil) {
        const uint32_t* all_idx = static_cast<const uint32_t*>([(id<MTLBuffer>)prof_moe_idx contents]);
        const uint32_t slots = M * dims.K;
        const size_t n_st = exec_steps.size();
        uint64_t call_sum = 0u;
        uint32_t call_min = UINT32_MAX, call_max = 0u;
        for (size_t si = 0; si < n_st; ++si) {
            uint64_t bits[16] = {};
            const uint32_t* row = all_idx + si * size_t(slots);
            for (uint32_t k = 0; k < slots; ++k) {
                const uint32_t e = row[k];
                if (e < 1024u) bits[e >> 6u] |= (1ull << (e & 63u));
            }
            uint32_t eu = 0u;
            for (int w = 0; w < 16; ++w) eu += static_cast<uint32_t>(__builtin_popcountll(bits[w]));
            call_sum += eu;
            call_min = std::min(call_min, eu);
            call_max = std::max(call_max, eu);
        }
        moe_prof.calls[M] += 1u;
        moe_prof.layer_obs[M] += n_st;
        moe_prof.euniq_sum[M] += call_sum;
        moe_prof.euniq_min[M] = (moe_prof.calls[M] == 1u) ? call_min : std::min(moe_prof.euniq_min[M], call_min);
        moe_prof.euniq_max[M] = std::max(moe_prof.euniq_max[M], call_max);
        const double avg = double(call_sum) / double(n_st);
        const double cum = double(moe_prof.euniq_sum[M]) / double(moe_prof.layer_obs[M]);
        std::fprintf(stderr,
                     "[qwen4 moe] pos=%d M=%u%s E_uniq avg=%.1f min=%u max=%u (slots=%u, uniq_ratio=%.2f) | cum_avg=%.1f (n=%llu)\n",
                     pos, M, tree_in != nullptr ? " [tree]" : (verify ? " [lin]" : ""),
                     avg, call_min, call_max, slots, avg / double(std::max(slots, 1u)),
                     cum, static_cast<unsigned long long>(moe_prof.calls[M]));
    }
    if (collect_hess) accumulate_hessian(M);
    if (dumping) dump_files(tokens, M);
}

void Qwen4Model::Impl::init_hessian_calib(uint32_t M) {
    const size_t n_layers = layers.size();
    const uint32_t D = dims.D, I = dims.I, K = dims.K;
    const uint32_t need_m = std::max(M, dims.max_rows);
    if (hess.gu_stage == nil || need_m > hess.max_m) {
        hess.max_m = need_m;
        const size_t gu_bytes = n_layers * size_t(need_m) * D * 2u;
        const size_t dn_bytes = n_layers * size_t(need_m) * K * I * 2u;
        hess.gu_stage = ctx.alloc_shared(gu_bytes);
        hess.dn_stage = ctx.alloc_shared(dn_bytes);
        if (ctx.supports_residency_set()) {
            ctx.add_resident_allocations({hess.gu_stage, hess.dn_stage}, /*commit_now=*/true, /*required=*/true);
            res_allocs.push_back(hess.gu_stage);
            res_allocs.push_back(hess.dn_stage);
        }
        hess.x_tmp.resize(size_t(need_m) * D);
        hess.m_tmp.resize(size_t(need_m) * K * I);
    }
    if (hess.h_gu.empty()) {
        hess.h_gu.assign(n_layers * size_t(D) * D, 0.0);
        hess.h_dn.assign(n_layers * size_t(I) * I, 0.0);
    }
}

void Qwen4Model::Impl::accumulate_hessian(uint32_t M) {
    if (!hess.active || hess.gu_stage == nil || M == 0u) return;
    const size_t n_layers = layers.size();
    const int D = static_cast<int>(dims.D);
    const int I = static_cast<int>(dims.I);
    const int K = static_cast<int>(dims.K);
    const int Mi = static_cast<int>(M);
    const int MK = Mi * K;
    const __fp16* gu_base = static_cast<const __fp16*>([(id<MTLBuffer>)hess.gu_stage contents]);
    const __fp16* dn_base = static_cast<const __fp16*>([(id<MTLBuffer>)hess.dn_stage contents]);
    for (size_t li = 0u; li < n_layers; ++li) {
        const __fp16* xp = gu_base + li * size_t(hess.max_m) * size_t(D);
        const size_t nx = size_t(M) * size_t(D);
        for (size_t i = 0u; i < nx; ++i) hess.x_tmp[i] = static_cast<double>(xp[i]);
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
                    D, Mi, 1.0, hess.x_tmp.data(), D, 1.0,
                    hess.h_gu.data() + li * size_t(D) * size_t(D), D);

        const __fp16* mp = dn_base + li * size_t(hess.max_m) * size_t(K) * size_t(I);
        const size_t nm = size_t(M) * size_t(K) * size_t(I);
        for (size_t i = 0u; i < nm; ++i) hess.m_tmp[i] = static_cast<double>(mp[i]);
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
                    I, MK, 1.0, hess.m_tmp.data(), I, 1.0,
                    hess.h_dn.data() + li * size_t(I) * size_t(I), I);
    }
    hess.total_tokens += static_cast<uint64_t>(M);
    hess.total_dn_rows += static_cast<uint64_t>(M) * static_cast<uint64_t>(K);
}

void Qwen4Model::Impl::flush_hessian_save() {
    if (!hess.active || hess.out_path.empty() || hess.total_tokens == 0u || hess.h_gu.empty()) return;
    const uint32_t n_layers = static_cast<uint32_t>(layers.size());
    const uint32_t D = dims.D, I = dims.I, K = dims.K;
    struct alignas(8) HessHdr {
        char magic[16];
        uint32_t version;
        uint32_t num_layers;
        uint32_t D;
        uint32_t I;
        uint32_t K;
        uint32_t flags;
        uint64_t total_tokens;
        uint64_t total_dn_rows;
        uint64_t pad0;
    };
    static_assert(sizeof(HessHdr) == 64, "HessHdr must be 64B");
    HessHdr hdr{};
    std::memcpy(hdr.magic, "MOMETAL_QTIP_H1\0", 16);
    hdr.version       = 1u;
    hdr.num_layers    = n_layers;
    hdr.D             = D;
    hdr.I             = I;
    hdr.K             = K;
    hdr.flags         = 1u; // bit 0: has H_dn
    hdr.total_tokens  = hess.total_tokens;
    hdr.total_dn_rows = hess.total_dn_rows;

    const std::string tmp_path = hess.out_path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[qwen4 hess] Failed to open %s for writing\n", tmp_path.c_str());
        return;
    }
    std::fwrite(&hdr, 1, sizeof(hdr), f);
    const double inv_gu = 1.0 / static_cast<double>(hess.total_tokens);
    const double inv_dn = 1.0 / static_cast<double>(hess.total_dn_rows);
    std::vector<float> buf(std::max(size_t(D) * D, size_t(I) * I));
    for (uint32_t li = 0u; li < n_layers; ++li) {
        const double* src = hess.h_gu.data() + size_t(li) * D * D;
        for (uint32_t r = 0u; r < D; ++r) {
            for (uint32_t c = r; c < D; ++c) {
                const float v = static_cast<float>(src[size_t(r) * D + c] * inv_gu);
                buf[size_t(r) * D + c] = v;
                buf[size_t(c) * D + r] = v;
            }
        }
        std::fwrite(buf.data(), sizeof(float), size_t(D) * D, f);
    }
    for (uint32_t li = 0u; li < n_layers; ++li) {
        const double* src = hess.h_dn.data() + size_t(li) * I * I;
        for (uint32_t r = 0u; r < I; ++r) {
            for (uint32_t c = r; c < I; ++c) {
                const float v = static_cast<float>(src[size_t(r) * I + c] * inv_dn);
                buf[size_t(r) * I + c] = v;
                buf[size_t(c) * I + r] = v;
            }
        }
        std::fwrite(buf.data(), sizeof(float), size_t(I) * I, f);
    }
    std::fclose(f);
    std::rename(tmp_path.c_str(), hess.out_path.c_str());
    std::fprintf(stderr, "[qwen4 hess] Saved %uL H_gu(%ux%u) + H_dn(%ux%u) over %llu tokens -> %s\n",
                 n_layers, D, D, I, I, static_cast<unsigned long long>(hess.total_tokens), hess.out_path.c_str());
    hess.active = false;
}



// Debug dump buffers for M rows: argmax (sized for two chunks when the ANE is loaded), the kept logits rows and the layer
// activations.
void Qwen4Model::Impl::dump_alloc(uint32_t M) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    auto shared = [&](size_t bytes) {
        id b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b == nil) throw std::runtime_error("qwen4: debug dump buffer allocation of " + std::to_string(bytes) + " bytes failed");
        return b;
    };
    // argmax: every row of the call's chunk (up to three chunks with the ANE); logits: the kept rows, then one row for the others.
    uint32_t ane_chunk_mult = 1u;
    {
        std::lock_guard<std::mutex> lk(ane_mtx);
        if (ane) ane_chunk_mult = ane->has_out() ? 3u : 2u;
    }
    const size_t arg_rows = std::max<size_t>(M, size_t(dims.max_rows) * ane_chunk_mult);
    const size_t V = static_cast<size_t>(info.vocab_size);
    if (dump.argmax == nil) dump.argmax = shared(arg_rows * 4u);
    const uint32_t rows = static_cast<uint32_t>(std::min<size_t>(dump.keep, arg_rows)) + 1u;
    if (rows > dump.logit_rows) {
        dump.logits = nil;
        dump.logits = shared(size_t(rows) * V * 4u);
        dump.logit_rows = rows;
    }
    const size_t need = dump.offset(dump.n_slots, 0, M, dims);
    if (need > dump.act_bytes) {
        dump.act = nil;
        dump.act = shared(std::max<size_t>(need, 16));
        dump.act_bytes = need;
    }
}

// Two (n_chunks=2) or three (n_chunks=3, 2-phase interleaved) chunks in flight, each in its own slot of the ANE
// planes and activations. N=2 runs input projections + shared_expert MLP on ANE; N=3 additionally runs output
// projections on ANE across Phase A / Phase B to keep branch_core and PLE strictly in causal order (0 -> 1 -> 2).
void Qwen4Model::Impl::run_ane_chunks(const int* tokens, const uint32_t* Mc_in, int n_chunks, bool last, double* gpu_ms,
                                      const float* const* vis_ptrs, const int* pos3d_host,
                                      id pos3d_buf, size_t pos3d_off, int end_rope_delta) {
    q4m::AneProj& A = *ane;
    const uint32_t D = dims.D, HC = dims.HC, V = static_cast<uint32_t>(info.vocab_size);
    const bool dumping = !dump.dir.empty();
    const uint32_t R = static_cast<uint32_t>(A.rows());
    uint32_t Mc[3] = {0u, 0u, 0u}, pc[3] = {0u, 0u, 0u}, base_o[3] = {0u, 0u, 0u};
    const int* tk[3] = {nullptr, nullptr, nullptr};
    const float* const* vp[3] = {nullptr, nullptr, nullptr};
    q4m::RopeArgs rc[3];
    int nsub[3] = {0, 0, 0};
    uint32_t total_M = 0u;
    for (int c = 0; c < n_chunks; ++c) {
        Mc[c] = Mc_in[c];
        base_o[c] = total_M;
        pc[c] = static_cast<uint32_t>(pos) + total_M;
        tk[c] = tokens + total_M;
        vp[c] = vis_ptrs ? (vis_ptrs + total_M) : nullptr;
        rc[c] = make_rope_args(pc[c], static_cast<int32_t>(rope_delta), pos3d_buf,
                               pos3d_buf != nil ? (pos3d_off + static_cast<size_t>(total_M) * 3u * sizeof(int)) : 0u,
                               pos3d_host, static_cast<uint32_t>(pos),
                               /*text_batch_linear=*/(pos3d_buf == nil && pos3d_host == nullptr));
        nsub[c] = static_cast<int>(ceil_div_u(Mc[c], R));
        total_M += Mc[c];
    }
    id hs[3] = {h, h1, h2}, xs[3] = {x, x1, x2}, ys[3] = {y, y1, y2}, injs[3] = {inject, inject1, inject2}, es[3] = {e, e1, e2};
    id h_anchors[3] = {h_anchor, h_anchor1, h_anchor2}, h_sprevs[3] = {h_sprev, h_sprev1, h_sprev2}, h_s0s[3] = {h_s0, h_s01, h_s02};
    const uint32_t VD = bd.Hv * bd.Dv, C = bd.C(), QD = bd.Hq * bd.Dh, KVD = bd.Hkv * bd.Dh;
    if (dumping) dump_alloc(total_M);
    for (int c = 0; c < n_chunks; ++c) {
        embed.gather_f32(tk[c], static_cast<int>(Mc[c]), static_cast<float*>([(id<MTLBuffer>)es[c] contents]));
        scatter_vision_embeds(es[c], vp[c], Mc[c], D);
    }
    df.note(tokens, total_M);

    uint64_t ane_wait[3] = {0, 0, 0};
    std::vector<id<MTLCommandBuffer>> cbs;
    std::vector<int> cb_kind;   // 0=pro/epi, 1=phase_a, 2=phase_b (used by N=3 profiler)
    const bool has_sh = A.has_sh();
    const uint32_t idx_dim = (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID;
    const bool has_idx = bd.qsa && A.plane_channels(q4m::AneProj::OUT_ATTN) == 2u * QD + 2u * KVD + idx_dim;
    size_t committed = 0, release = 0;
    if (n_chunks == 2) {
        for (size_t si = 0; si < exec_steps.size(); ++si)
            if (layers[exec_steps[si].layer_idx].ple >= 0) release = std::max(release, 2 * si);
    }
    auto commit = [&](id<MTLCommandBuffer> cb, int kind = 0) {
        cbs.push_back(cb);
        cb_kind.push_back(kind);
        if (n_chunks == 2 && cbs.size() <= release) return;
        for (; committed < cbs.size(); ++committed) [cbs[committed] commit];
    };
    id<MTLComputeCommandEncoder> open = nil;
    auto new_enc = [&](id<MTLCommandBuffer> cb) {
        open = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        return open;
    };
    auto end_enc = [&]() {
        [open endEncoding];
        open = nil;
    };
    OnUnwind unwind([&]() {
        if (open != nil) end_enc();
        const uint64_t wait_ms = std::max<uint64_t>(50u, A.wait_deadline_ms());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
        for (size_t i = 0; i < committed; ++i) {
            while (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError) {
                A.record_fault(/*fatal_poison=*/true);
                A.release_waits();
            }
            [cbs[i] waitUntilCompleted];
        }
        A.abandon();
    });
    const int throw_at = test_throw_layer();
    auto to_ane = [&](id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, int c, id src, uint32_t ch,
                      q4m::AneProj::Plane plane, int L, q4m::AneProj::PackKind kind) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, src, size_t(m0) * ch * 2u, ch, A.buffer(plane, c, b), 0,
                                A.stride(plane), rows, ch);
        }
        end_enc();
        const uint64_t g = A.next_gpu_value(c), a = A.next_ane_value(c);
        [cb encodeSignalEvent:(id<MTLSharedEvent>)A.gpu_event(c) value:g];
        A.submit(L, c, nsub[c], g, a, kind);
        ane_wait[c] = a;
    };
    auto from_plane = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, true, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst, size_t(m0) * n * 4u, n, n,
                                rows);
        }
    };
    auto from_plane_h = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst,
                            size_t dst_off) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst,
                                dst_off + size_t(m0) * n * 2u, n, n, rows);
        }
    };
    uint32_t df_cap_src0[3] = {0u, 0u, 0u}, df_cap_dst0[3] = {0u, 0u, 0u}, df_cap_n[3] = {0u, 0u, 0u};
    uint32_t df_total_cap = 0u, df_first_pos = 0u;
    if (df.on) {
        for (int c = 0; c < n_chunks; ++c) {
            const int c0 = static_cast<int>(pc[c]), c1 = c0 + static_cast<int>(Mc[c]);
            const int keep0 = std::max(c0, df.prefill_keep_from);
            if (keep0 < c1) {
                if (df_total_cap == 0u) df_first_pos = static_cast<uint32_t>(keep0);
                df_cap_src0[c] = static_cast<uint32_t>(keep0 - c0);
                df_cap_dst0[c] = df_total_cap;
                df_cap_n[c] = static_cast<uint32_t>(c1 - keep0);
                df_total_cap += df_cap_n[c];
            }
        }
    }
    auto mix = [&](id<MTLComputeCommandEncoder> enc, int c, size_t si, bool pending) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) {
            if (pending) {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                q4m::barrier(enc);
                pending = false;
            }
            const uint32_t h_elems = Mc[c] * HC * D;
            if (st.save_anchor) {
                br.encode_copy_f32(enc, hs[c], 0, h_anchors[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.workspace_entry)
                loop.encode_workspace_entry(enc, st.pass, h_anchors[c], h_sprevs[c], hs[c], Mc[c],
                                            /*precompute_mixers=*/true, static_cast<uint32_t>(c));
            if (st.cross_mixer)
                loop.encode_mixer(enc, st.pass, static_cast<int>(li), hs[c], h_sprevs[c], Mc[c],
                                  /*z_precomputed=*/true, static_cast<uint32_t>(c));
        }
        if (L.ple >= 0) {
            if (pending) {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                q4m::barrier(enc);
                pending = false;
            }
            ples[static_cast<size_t>(L.ple)]->prepare(tk[c], Mc[c]);
            ples[static_cast<size_t>(L.ple)]->encode(enc, hs[c], Mc[c]);
            q4m::barrier(enc);
        }
        if (pending) hc.encode_inject_mix(enc, L.attn_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);
        else         hc.encode_mix(enc, L.attn_hc, hs[c], xs[c], injs[c], Mc[c]);
        q4m::barrier(enc);
        if (df.on && df_cap_n[c] > 0u && li > 0u) {
            const bool cap_prev = (loop.active() && static_cast<int>(li) == loop.config().core_start)
                                      ? (st.pass == 0)
                                      : st.is_final_pass;
            if (cap_prev) {
                const int df_slot = df.engine->target_capture_slot(static_cast<int>(li) - 1);
                if (df_slot >= 0) encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_slot));
            }
        }
    };
    auto encode_branch_core = [&](id<MTLComputeCommandEncoder> enc, int c, const ExecStep& st) {
        const Layer& L = layers[st.layer_idx];
        if (L.attn) {
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 0, 2u * QD, br.proj_buf(true, 0));
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD, KVD, br.proj_buf(true, 1));
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + KVD, KVD, br.proj_buf(true, 2));
            const bool idx_ready = has_idx && L.at.idx.proj.out != 0;
            if (idx_ready) {
                const bool sp = br.qsa().sparse(pc[c], Mc[c]);
                if (sp) from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + 2u * KVD, idx_dim, br.qsa().proj());
                else    from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + 2u * KVD + bd.qsa_dims.IH * bd.qsa_dims.ID,
                                   bd.qsa_dims.ID, br.qsa().proj());
            }
            q4m::barrier(enc);
            const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
            if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
            br.encode_attn_core(enc, L.at, kc, xs[c], Mc[c], pc[c], false, idx_ready, buf_kv_pt, rc[c]);
        } else {
            from_plane(enc, c, q4m::AneProj::OUT_GDN, 0, C, br.proj_buf(false, 0));
            from_plane(enc, c, q4m::AneProj::OUT_GDN, C, VD, br.proj_buf(false, 1));
            q4m::barrier(enc);
            br.encode_gdn_core(enc, L.gdn, gdn[static_cast<size_t>(st.state)], xs[c], Mc[c], /*z_ready=*/true);
        }
    };
    // Shared post-branch stage: optional branch edit -> mlp_hc -> MoE (with optional ANE shared_expert) -> loop hooks -> next mix / inject.
    auto encode_post_branch = [&](__strong id<MTLCommandBuffer>& cb, __strong id<MTLComputeCommandEncoder>& enc,
                                  size_t si, int c, bool split_sh_cb, int cb_tag) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        if (edit.has_branch(li)) {
            encode_edit(enc, edit.br_slot[li], edit.br_s[li], ys[c], nil, nil, Mc[c]);
            q4m::barrier(enc);
        }
        hc.encode_inject_mix(enc, L.mlp_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);
        q4m::barrier(enc);
        if (has_qtip_layer(li) && has_sh && Mc[c] >= q4m::Moe::kRoutedMinRows) {
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(li), q4m::AneProj::PACK_SH);
            enc = new_enc(cb);
            encode_qtip_moe_routed(enc, li, xs[c], ys[c], Mc[c]);
            end_enc();
            if (split_sh_cb) {
                commit(cb, cb_tag);
                cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            }
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            enc = new_enc(cb);
            from_plane_h(enc, c, q4m::AneProj::OUT_D, 0, D, moe.shared_slot_buf(), moe.shared_slot_offset(Mc[c]));
            q4m::barrier(enc);
            qtip_enc.encode_add_shared(enc, ys[c], moe.shared_slot_buf(), moe.shared_slot_offset(Mc[c]),
                                       moe.sg_buf(), Mc[c]);
            q4m::barrier(enc);
        } else if (has_qtip_layer(li)) {
            encode_qtip_moe(enc, li, xs[c], ys[c], nil, nil, Mc[c], /*inject_hc=*/false);
            q4m::barrier(enc);
        } else if (has_sh && Mc[c] >= q4m::Moe::kRoutedMinRows) {
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(li), q4m::AneProj::PACK_SH);
            enc = new_enc(cb);
            moe.encode_routed(enc, L.moe, xs[c], Mc[c]);
            end_enc();
            if (split_sh_cb) {
                commit(cb, cb_tag);
                cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            }
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            enc = new_enc(cb);
            from_plane_h(enc, c, q4m::AneProj::OUT_D, 0, D, moe.shared_slot_buf(), moe.shared_slot_offset(Mc[c]));
            q4m::barrier(enc);
            moe.encode_reduce(enc, ys[c], Mc[c]);
            q4m::barrier(enc);
        } else {
            moe.encode(enc, L.moe, xs[c], ys[c], Mc[c]);
            q4m::barrier(enc);
        }
        if (edit.has_moe(li)) {
            encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], ys[c], nil, nil, Mc[c]);
            q4m::barrier(enc);
        }
        const bool need_h_now = st.save_s0 || st.save_sprev || st.apply_loop_cd;
        if (need_h_now) {
            hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
            q4m::barrier(enc);
            const uint32_t h_elems = Mc[c] * HC * D;
            if (st.save_s0) {
                br.encode_copy_f32(enc, hs[c], 0, h_s0s[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.save_sprev) {
                br.encode_copy_f32(enc, hs[c], 0, h_sprevs[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.apply_loop_cd) {
                const q4m::LoopConfig& lc = loop.config();
                id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? h_sprevs[c] : h_s0s[c];
                loop.encode_loop_cd(enc, hs[c], ref_buf, hs[c], Mc[c]);
            }
        }
        if (si + 1 < exec_steps.size()) {
            mix(enc, c, si + 1, /*pending=*/!need_h_now);
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[si + 1].layer_idx), q4m::AneProj::PACK_IN);
        } else {
            if (!need_h_now) hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
            end_enc();
        }
    };

    if (n_chunks == 2) {
        {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            for (int c = 0; c < 2; ++c) {
                id<MTLComputeCommandEncoder> enc = new_enc(cb);
                if (c == 0 && (verify.commit || verify.qsa_commit)) {
                    encode_commit(enc);
                    q4m::barrier(enc);
                }
                hc.encode_tile(enc, es[c], hs[c], Mc[c]);
                q4m::barrier(enc);
                mix(enc, c, 0, false);
                to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[0].layer_idx), q4m::AneProj::PACK_IN);
            }
            commit(cb);
        }
        for (size_t si = 0; si < exec_steps.size(); ++si) {
            const ExecStep& st = exec_steps[si];
            const size_t li = st.layer_idx;
            const Layer& L = layers[li];
            for (int c = 0; c < 2; ++c) {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
                id<MTLComputeCommandEncoder> enc = new_enc(cb);
                if (c == 1 && static_cast<int>(li) == throw_at)
                    throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
                encode_branch_core(enc, c, st);
                br.encode_linear(enc, L.attn ? L.at.o : L.gdn.out, br.core_out(), 0, ys[c], 0, Mc[c]);
                q4m::barrier(enc);
                encode_post_branch(cb, enc, si, c, /*split_sh_cb=*/false, 0);
                commit(cb);
            }
        }
    } else {
        auto phase_a = [&](size_t si, int c) {
            const ExecStep& st = exec_steps[si];
            const size_t li = st.layer_idx;
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            if (c == 1 && static_cast<int>(li) == throw_at)
                throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
            encode_branch_core(enc, c, st);
            q4m::barrier(enc);
            to_ane(cb, enc, c, br.core_out(), VD, q4m::AneProj::IN_OUT, static_cast<int>(li), q4m::AneProj::PACK_OUT);
            commit(cb, 1);
        };
        auto phase_b = [&](size_t si, int c) {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            from_plane(enc, c, q4m::AneProj::OUT_D, 0, D, ys[c]);
            q4m::barrier(enc);
            encode_post_branch(cb, enc, si, c, /*split_sh_cb=*/true, 2);
            commit(cb, 2);
        };
        for (int c = 0; c < 3; ++c) {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            if (c == 0 && (verify.commit || verify.qsa_commit)) {
                encode_commit(enc);
                q4m::barrier(enc);
            }
            hc.encode_tile(enc, es[c], hs[c], Mc[c]);
            q4m::barrier(enc);
            mix(enc, c, 0, false);
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[0].layer_idx), q4m::AneProj::PACK_IN);
            commit(cb);
        }
        if (!exec_steps.empty()) {
            phase_a(0, 0);
            phase_a(0, 1);
            phase_b(0, 0);
            phase_a(0, 2);
            phase_b(0, 1);
            for (size_t si = 1; si < exec_steps.size(); ++si) {
                phase_a(si, 0);
                phase_b(si - 1, 2);
                phase_a(si, 1);
                phase_b(si, 0);
                phase_a(si, 2);
                phase_b(si, 1);
            }
            phase_b(exec_steps.size() - 1, 2);
        }
    }
    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        const size_t row_bytes = size_t(HC) * D * 4u;
        if (dumping) {
            const uint32_t r0 = dump.first_kept(total_M);
            for (int c = 0; c < n_chunks; ++c) {
                for (uint32_t r = 0; r < Mc[c]; ++r) {
                    const size_t o = size_t(base_o[c]) + r, lrow = o >= r0 ? o - r0 : dump.logit_rows - 1u;
                    br.encode_copy_f32(enc, hs[c], size_t(r) * row_bytes, h_last, 0, HC * D);
                    q4m::barrier(enc);
                    hc.encode_final(enc, final_hc, h_last, x, 1u);
                    q4m::barrier(enc);
                    br.encode_head_argmax(enc, lm_head, x, 0, dump.logits, dump.argmax, lrow * V * 4u, o * 4u);
                    q4m::barrier(enc);
                }
            }
        }
        if (df.on && df_total_cap > 0u) {
            const int df_last_slot = df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1);
            if (df_last_slot >= 0) {
                for (int c = 0; c < n_chunks; ++c) {
                    if (df_cap_n[c] == 0u) continue;
                    hc.encode_final(enc, final_hc, hs[c], xs[c], Mc[c]);
                    q4m::barrier(enc);
                    encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_last_slot));
                    q4m::barrier(enc);
                }
            }
        }
        if (last) {
            const int lc = n_chunks - 1;
            br.encode_copy_f32(enc, hs[lc], size_t(Mc[lc] - 1u) * row_bytes, h_last, 0, HC * D);
            q4m::barrier(enc);
            hc.encode_final(enc, final_hc, h_last, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax);
        }
        end_enc();
        commit(cb);
    }
    // Wait with a deadline: a lost ANE completion would otherwise stall the GPU queue forever.
    id<MTLCommandBuffer> tail = cbs.back();
    const uint64_t wait_ms = std::max<uint64_t>(50u, A.wait_deadline_ms());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    while (tail.status != MTLCommandBufferStatusCompleted && tail.status != MTLCommandBufferStatusError) {
        if (std::chrono::steady_clock::now() > deadline) {
            A.record_fault(/*fatal_poison=*/true);
            A.release_waits();
            [tail waitUntilCompleted];
            throw std::runtime_error("qwen4: ANE prefill timed out after " + std::to_string(wait_ms) +
                                     " ms (poisoned; circuit breaker open)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    for (id<MTLCommandBuffer> b : cbs) {
        [b waitUntilCompleted];
        MetalContext::check_command_buffer(b, "qwen4 ANE prefill");
    }
    const double wall_ms = (cbs.back().GPUEndTime - cbs.front().GPUStartTime) * 1000.0;
    if (gpu_ms != nullptr) *gpu_ms += wall_ms;
    static const auto prof_opt = options::get_int(options::OptionId::Qwen4AneProfile);
    if (prof_opt.has_value() && *prof_opt != 0) {
        const bool verbose = (n_chunks == 3) && (*prof_opt == 2);
        const double t0_gpu = cbs.front().GPUStartTime;
        double active = 0.0, gap_sum = 0.0, a_ms = 0.0, b_ms = 0.0, a_gap = 0.0, b_gap = 0.0;
        for (size_t i = 0; i < cbs.size(); ++i) {
            const double dur = (cbs[i].GPUEndTime - cbs[i].GPUStartTime) * 1000.0;
            active += dur;
            if (cb_kind[i] == 1) a_ms += dur;
            else if (cb_kind[i] == 2) b_ms += dur;
            const double g = (i > 0) ? (cbs[i].GPUStartTime - cbs[i - 1].GPUEndTime) * 1000.0 : 0.0;
            if (g > 0.0) {
                gap_sum += g;
                if (cb_kind[i] == 1) a_gap += g;
                else if (cb_kind[i] == 2) b_gap += g;
            }
            if (verbose && i < 30) {
                std::fprintf(stderr, "  cb[%2zu] kind=%d start=%6.1f end=%6.1f dur=%5.2f gap=%+6.2f\n",
                             i, cb_kind[i], (cbs[i].GPUStartTime - t0_gpu) * 1000.0,
                             (cbs[i].GPUEndTime - t0_gpu) * 1000.0, dur, g);
            }
        }
        if (n_chunks == 3) {
            std::fprintf(stderr,
                         "[qwen4 ane profile] %u+%u+%u tok: span %.1f ms | gpu_active %.1f (A %.1f B %.1f) | gaps %.1f (A %.1f B %.1f)\n",
                         Mc[0], Mc[1], Mc[2], wall_ms, active, a_ms, b_ms, gap_sum, a_gap, b_gap);
        } else {
            std::fprintf(stderr, "[qwen4 ane profile] %u+%u tok: span %.1f ms | gpu_active %.1f ms | pos_gaps %.1f ms\n",
                         Mc[0], Mc[1], wall_ms, active, gap_sum);
        }
    }
    if (const std::string err = A.take_error(); !err.empty()) {
        A.record_fault(/*fatal_poison=*/false);
        throw std::runtime_error("qwen4: ANE prefill failed: " + err);
    }
    if (df.on && df_total_cap > 0u) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        if (pos3d_host != nullptr) {
            const int eff_end_delta = (end_rope_delta != INT32_MIN) ? end_rope_delta : rope_delta;
            encode_df_context_commit_mrope(enc, 0u, df_total_cap, df_first_pos,
                                           pos3d_host + static_cast<size_t>(df_first_pos - static_cast<uint32_t>(pos)) * 3u,
                                           eff_end_delta);
        } else {
            encode_df_context_commit(enc, 0u, df_total_cap, df_first_pos);
        }
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 DFlash prefill commit");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        df.kv_len = static_cast<int>(df_first_pos + df_total_cap);
    }
    if (dumping) dump_files(tokens, total_M);
}



void Qwen4Model::Impl::encode_qtip_moe(id<MTLComputeCommandEncoder> enc, size_t li, id x_buf, id y_buf,
                                       id h_buf, id inj_buf, uint32_t M, bool inject_hc) {
    if (M == 0u) return;
    const Layer& L = layers[li];
    const QtipMoeLayerView& lv = qtip_cache.layer(li);
    const uint32_t max_rows = (qtip_max_rows > 0u) ? qtip_max_rows : kQtipMaxRows;
    // Small M (< 64): fused router + shared gate/up + QTIP routed + fused Q4 shared down (+ HC inject).
    if (M < 64u && M <= max_rows) {
        moe.encode_router_topk_shared(enc, L.moe, x_buf, M);
        q4m::barrier(enc);
        qtip_enc.encode_gu_dn_inject(enc, lv, L.moe.sh_down.w, L.moe.sh_down.s, L.moe.sh_down.b,
                                     x_buf, moe.idx_buf(), moe.wt_buf(), moe.sg_buf(), moe.mid_buf(),
                                     y_buf, inject_hc ? h_buf : nil, inject_hc ? inj_buf : nil,
                                     M, inject_hc);
        return;
    }
    // Prefill M >= 64: run tiled MMA router + top-K + BM=64 MMA shared expert ONCE for all M rows,
    // then run zero-copy sliced QTIP routed MoE + sh_out reduce (zero staging copies, zero scalar GEMV!).
    moe.encode_router_topk_tiled(enc, L.moe, x_buf, M, /*run_shared=*/true);
    q4m::barrier(enc);
    const uint32_t D = dims.D;
    const uint32_t K = dims.K;
    const size_t sh_base = moe.shared_slot_offset(M);
    if (M <= max_rows) {
        qtip_enc.encode_gu_dn_inject(enc, lv, L.moe.sh_down.w, L.moe.sh_down.s, L.moe.sh_down.b,
                                     x_buf, moe.idx_buf(), moe.wt_buf(), moe.sg_buf(), moe.mid_buf(),
                                     y_buf, inject_hc ? h_buf : nil, inject_hc ? inj_buf : nil,
                                     M, inject_hc, moe.shared_slot_buf(), sh_base);
        return;
    }
    for (uint32_t m0 = 0u; m0 < M; m0 += max_rows) {
        const uint32_t mc = std::min(max_rows, M - m0);
        qtip_enc.encode_gu_dn_inject(enc, lv, L.moe.sh_down.w, L.moe.sh_down.s, L.moe.sh_down.b,
                                     x_buf, moe.idx_buf(), moe.wt_buf(), moe.sg_buf(), moe.mid_buf(),
                                     y_buf, nil, nil, mc, /*inject_hc=*/false,
                                     moe.shared_slot_buf(), sh_base + size_t(m0) * D * 2u,
                                     size_t(m0) * D * 2u, size_t(m0) * K * 4u, size_t(m0) * K * 4u,
                                     size_t(m0) * 4u, size_t(m0) * D * 4u);
        if (m0 + mc < M) q4m::barrier(enc);
    }
    if (inject_hc && h_buf != nil && inj_buf != nil) {
        q4m::barrier(enc);
        hc.encode_inject(enc, h_buf, y_buf, inj_buf, M);
    }
}

void Qwen4Model::Impl::encode_qtip_moe_routed(id<MTLComputeCommandEncoder> enc, size_t li, id x_buf, id y_buf,
                                              uint32_t M) {
    if (M == 0u) return;
    const Layer& L = layers[li];
    const QtipMoeLayerView& lv = qtip_cache.layer(li);
    const uint32_t max_rows = (qtip_max_rows > 0u) ? qtip_max_rows : kQtipMaxRows;
    moe.encode_router_topk_tiled(enc, L.moe, x_buf, M, /*run_shared=*/false);
    q4m::barrier(enc);
    const uint32_t D = dims.D;
    const uint32_t K = dims.K;
    for (uint32_t m0 = 0u; m0 < M; m0 += max_rows) {
        const uint32_t mc = std::min(max_rows, M - m0);
        qtip_enc.encode_moe(enc, lv, x_buf, moe.idx_buf(), moe.wt_buf(), mc, y_buf,
                            size_t(m0) * D * 2u, size_t(m0) * K * 4u, size_t(m0) * K * 4u,
                            size_t(m0) * D * 4u);
        if (m0 + mc < M) q4m::barrier(enc);
    }
}

void Qwen4Model::Impl::encode_edit(id<MTLComputeCommandEncoder> enc, int32_t slot, float scale, id y_buf, id h_buf,
                                   id inj_buf, uint32_t M) const {
    if (!edit.on || slot < 0 || scale == 0.0f || M == 0u) return;
    const bool also_h = (h_buf != nil && inj_buf != nil);
    const q4m::ProjEditParams p{
        M, dims.D, edit.rank, dims.HC,
        static_cast<uint32_t>(slot) * edit.rank * dims.D,
        also_h ? 1u : 0u,
        scale, 0u
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)edit.pso];
    bind_buffers(enc, {y_buf, edit.buf_b, also_h ? h_buf : y_buf, also_h ? inj_buf : y_buf});
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}



//   <dir>/f<seq>_L<i>.f32          float32 [n, HC, D]  h after the layer
//   <dir>/f<seq>_L<i>_br_in.f16    half [n, D]         the attention / Gated DeltaNet input
//   <dir>/f<seq>_L<i>_br_out.f32   float32 [n, D]      its output
//   <dir>/f<seq>_L<i>_moe_in.f16   half [n, D]         the MoE input
//   <dir>/f<seq>_L<i>_moe_out.f32  float32 [n, D]      its output
void Qwen4Model::Impl::dump_files(const int* tokens, uint32_t M) {
    const size_t V = static_cast<size_t>(info.vocab_size);
    const bool first = dump.call_done == 0;
    const std::string base = dump.dir + "/f" + std::to_string(dump.seq);
    auto append = [&](const std::string& path, const void* data, size_t bytes) {
        FILE* f = std::fopen(path.c_str(), first ? "wb" : "ab");
        if (f == nullptr) throw std::runtime_error("qwen4: cannot write debug dump " + path);
        const size_t wrote = bytes == 0 ? 0 : std::fwrite(data, 1, bytes, f);
        std::fclose(f);
        if (wrote != bytes) throw std::runtime_error("qwen4: short write to " + path);
    };
    append(base + "_tokens.i32", tokens, size_t(M) * 4u);
    append(base + "_argmax.i32", [(id<MTLBuffer>)dump.argmax contents], size_t(M) * 4u);
    const uint32_t r0 = dump.first_kept(M);
    append(base + "_logits.f32", [(id<MTLBuffer>)dump.logits contents], size_t(M - r0) * V * 4u);
    for (size_t i = 0; i < layers.size(); ++i) {
        const int s = dump.slot[i];
        if (s < 0) continue;
        for (int k = 0; k < Dump::kKinds; ++k)
            append(base + "_L" + std::to_string(i) + Dump::kSuffix[k],
                   static_cast<const uint8_t*>([(id<MTLBuffer>)dump.act contents]) + dump.offset(s, k, M, dims),
                   dump.row_bytes(k, dims) * M);
    }
}

const float* Qwen4Model::Impl::forward_active(const int* tokens, int n_tokens, bool compute_logits,
                                              int* out_argmax, StepStats* stats, const MultimodalRun* mm) {
    Impl& I = *this;
    if (tokens == nullptr || n_tokens <= 0)
        throw std::invalid_argument(mm ? "qwen4: forward_multimodal needs at least one token"
                                       : "qwen4: forward needs at least one token");
    if (static_cast<int64_t>(I.pos) + n_tokens > I.ctx_limit)
        throw std::runtime_error("qwen4: the context would reach " + std::to_string(I.pos + n_tokens) + " tokens; the limit is " +
                                 std::to_string(I.ctx_limit) + " (max_seq_len)");
    for (int i = 0; i < n_tokens; ++i)
        if (tokens[i] < 0 || tokens[i] >= I.info.vocab_size)
            throw std::invalid_argument("qwen4: token id " + std::to_string(tokens[i]) + " outside the vocabulary");

    const auto dump_dir_opt = options::get_string(options::OptionId::Qwen4Dump);
    I.dump.dir = dump_dir_opt.value_or("");
    if (!I.dump.dir.empty()) {
        const auto last_opt = options::get_int(options::OptionId::Qwen4DumpLast);
        I.dump.keep = last_opt.has_value() ? static_cast<uint32_t>(std::max(0, *last_opt)) : 64u;
        I.dump.slot.assign(I.layers.size(), -1);
        I.dump.n_slots = 0;
        if (auto lay = options::get_string(options::OptionId::Qwen4DumpLayers)) {
            const std::string& spec = *lay;
            std::vector<bool> sel(I.layers.size(), spec == "all");
            if (spec != "all") {
                size_t p = 0;
                while (p < spec.size()) {
                    const size_t q = std::min(spec.find(',', p), spec.size());
                    const int l = std::atoi(spec.substr(p, q - p).c_str());
                    if (l >= 0 && l < static_cast<int>(sel.size())) sel[static_cast<size_t>(l)] = true;
                    p = q + 1;
                }
            }
            for (size_t i = 0; i < sel.size(); ++i)
                if (sel[i]) I.dump.slot[i] = I.dump.n_slots++;
        }
        I.dump.call_n = static_cast<uint32_t>(n_tokens);
        I.dump.call_done = 0;
    }

    int chunk = static_cast<int>(I.dims.max_rows);
    const auto q4_chunk_opt = options::get_int(options::OptionId::Qwen4Chunk);
    if (q4_chunk_opt.has_value() && *q4_chunk_opt > 0) chunk = std::min(chunk, *q4_chunk_opt);
    double gpu_ms = 0.0;
    I.prefill_cancelled = false;
    const int old_pos = I.pos;
    if (I.df.on) {
        I.flush_df_pending_commit();
        I.df.prefill_keep_from = std::max(0, old_pos + n_tokens - I.df.engine->config().sliding_window);
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    I.prepare_kv_write(old_pos, n_tokens);
    static const auto prof_opt2 = options::get_int(options::OptionId::Qwen4Profile);
    I.prof_on = prof_opt2.has_value() && *prof_opt2 != 0;
    I.prof_verify = prof_opt2.has_value() && *prof_opt2 == 2;
    std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);

    I.poll_ane_ready();
    q4m::AneProj* ane_ptr = nullptr;
    int raw_ane_min = 0;
    {
        std::lock_guard<std::mutex> lk(I.ane_mtx);
        ane_ptr = I.ane.get();
        raw_ane_min = I.ane_min;
    }
    bool use_ane = ane_ptr != nullptr && I.ane_enabled.load(std::memory_order_relaxed) && ane_ptr->is_usable() &&
                   I.dump.n_slots == 0 && !I.prof_on && !q4_chunk_opt.has_value();

    auto ensure_mrope_buf = [&](int batch_n) {
        const size_t need = (static_cast<size_t>(batch_n) + 1u) * 3u * sizeof(int);
        if (I.buf_mrope_pos == nil || [(id<MTLBuffer>)I.buf_mrope_pos length] < need) {
            I.buf_mrope_pos = I.ctx.alloc_shared(need);
        }
        int* mr_dst = static_cast<int*>([(id<MTLBuffer>)I.buf_mrope_pos contents]);
        if (I.pos > 0) {
            const uint32_t prev_slot = static_cast<uint32_t>(I.pos - 1) & (Impl::kPos3dRing - 1u);
            mr_dst[0] = I.pos3d_ring[prev_slot][0];
            mr_dst[1] = I.pos3d_ring[prev_slot][1];
            mr_dst[2] = I.pos3d_ring[prev_slot][2];
        } else {
            mr_dst[0] = mr_dst[1] = mr_dst[2] = 0;
        }
        return mr_dst + 3;
    };

    int done = 0;
    auto align_end_outside_image = [&](int m_cand) -> int {
        if (!mm || m_cand <= 0 || done + m_cand >= n_tokens) return m_cand;
        if (mm->all_vis_ptrs[done + m_cand] == nullptr ||
            mm->all_vis_ptrs[done + m_cand - 1] == nullptr) return m_cand;
        int cut = done + m_cand - 1;
        while (cut > done && mm->all_vis_ptrs[cut - 1] != nullptr) --cut;
        return (cut > done) ? (cut - done) : m_cand;
    };
    auto dispatch_span = [&](int span, const uint32_t* ane_chunks, int n_ane_chunks) {
        const bool is_last = compute_logits && (done + span == n_tokens);
        const float* const* vp = mm ? (mm->all_vis_ptrs + done) : nullptr;
        const int* p3d = mm ? (mm->all_pos3d + static_cast<size_t>(done) * 3u) : nullptr;
        id p3d_buf = nil;
        size_t p3d_off = 0u;
        int chunk_end_delta = INT32_MIN;
        if (mm) {
            std::memcpy(ensure_mrope_buf(span), p3d, static_cast<size_t>(span) * 3u * sizeof(int));
            p3d_buf = I.buf_mrope_pos;
            p3d_off = 3u * sizeof(int);
            chunk_end_delta = (done + span < n_tokens)
                ? (mm->all_pos3d[static_cast<size_t>(done + span) * 3u + 0u] - (I.pos + span))
                : (mm->final_rope - (I.pos + span));
        }
        if (n_ane_chunks > 0) {
            // Defects #31/#32 (M1): flush any deferred verify commit and save pre-chunk recurrent/PLE/QSA state so
            // any ANE fault or timeout cleanly restores state, updates circuit breaker, and replays on GPU.
            I.flush_pending_commit();
            const int saved_pos = I.pos;
            const uint32_t faults_before = I.ane->fault_count();
            std::vector<std::vector<int64_t>> ple_hists(I.ples.size());
            std::vector<bool> ple_valids(I.ples.size(), false);
            std::vector<float> qsa_ring_tails_bak;
            id<MTLCommandBuffer> bak_cb = nil;
            const size_t bak_bytes = I.slot_layout.gdn_total_bytes + I.slot_layout.ple_total_bytes;
            for (size_t pi = 0; pi < I.ples.size(); ++pi) {
                bool v = false;
                I.ples[pi]->get_host_state(ple_hists[pi], v);
                ple_valids[pi] = v;
            }
            if (saved_pos > 0) {
                I.copy_ring_tails_out(static_cast<uint32_t>(saved_pos), qsa_ring_tails_bak);
                if (bak_bytes > 0u) {
                    if (I.ane_backup_buf == nil || [(id<MTLBuffer>)I.ane_backup_buf length] < bak_bytes) {
                        I.ane_backup_buf = I.ctx.alloc_private(bak_bytes);
                    }
                    @autoreleasepool {
                        id<MTLCommandBuffer> bcb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
                        id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
                        id<MTLBuffer> dst_bak = (id<MTLBuffer>)I.ane_backup_buf;
                        for (size_t gi = 0; gi < I.gdn.size(); ++gi) {
                            [bl copyFromBuffer:(id<MTLBuffer>)I.gdn[gi].conv sourceOffset:0
                                      toBuffer:dst_bak destinationOffset:I.slot_layout.gdn_conv_off(gi)
                                          size:I.slot_layout.cs_bytes];
                            [bl copyFromBuffer:(id<MTLBuffer>)I.gdn[gi].ssm sourceOffset:0
                                      toBuffer:dst_bak destinationOffset:I.slot_layout.gdn_ssm_off(gi)
                                          size:I.slot_layout.ss_bytes];
                        }
                        for (size_t pi = 0; pi < I.ples.size(); ++pi) {
                            id<MTLBuffer> pb = (id<MTLBuffer>)I.ples[pi]->conv_state_buf();
                            const size_t nbytes = I.slot_layout.ple_bytes[pi];
                            if (pb != nil && nbytes > 0u) {
                                [bl copyFromBuffer:pb sourceOffset:0
                                          toBuffer:dst_bak destinationOffset:I.slot_layout.ple_offs[pi]
                                              size:nbytes];
                            }
                        }
                        [bl endEncoding];
                        [bcb commit];
                        bak_cb = bcb;
                    }
                }
            }
            bool ane_ok = false;
            std::string ane_fail_msg;
            try {
                I.run_ane_chunks(tokens + done, ane_chunks, n_ane_chunks, is_last, &gpu_ms,
                                 vp, p3d, p3d_buf, p3d_off, chunk_end_delta);
                if (bak_cb != nil) {
                    [bak_cb waitUntilCompleted];
                    MetalContext::check_command_buffer(bak_cb, "qwen4 ANE pre-chunk backup");
                }
                ane_ok = true;
            } catch (const std::exception& e) {
                ane_fail_msg = e.what();
                if (I.ane->fault_count() == faults_before) {
                    I.ane->record_fault(/*fatal_poison=*/false);
                }
            }
            if (!ane_ok) {
                std::fprintf(stderr, "[qwen4] ANE chunk failed (%s); restoring state and replaying %d tokens on GPU (faults=%u, circuit_open=%d)\n",
                             ane_fail_msg.c_str(), span, I.ane->fault_count(), I.ane->circuit_open() ? 1 : 0);
                if (!I.ane->is_usable()) {
                    use_ane = false;
                }
                if (saved_pos == 0) {
                    for (const q4m::GdnState& s : I.gdn) q4m::Branches::zero(s);
                    for (auto& p : I.ples) p->reset();
                } else {
                    if (bak_cb != nil) {
                        [bak_cb waitUntilCompleted];
                        MetalContext::check_command_buffer(bak_cb, "qwen4 ANE pre-chunk backup");
                    }
                    if (bak_bytes > 0u && I.ane_backup_buf != nil) {
                        @autoreleasepool {
                            id<MTLCommandBuffer> rcb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
                            id<MTLBlitCommandEncoder> bl = [rcb blitCommandEncoder];
                            id<MTLBuffer> src_bak = (id<MTLBuffer>)I.ane_backup_buf;
                            for (size_t gi = 0; gi < I.gdn.size(); ++gi) {
                                [bl copyFromBuffer:src_bak sourceOffset:I.slot_layout.gdn_conv_off(gi)
                                          toBuffer:(id<MTLBuffer>)I.gdn[gi].conv destinationOffset:0
                                              size:I.slot_layout.cs_bytes];
                                [bl copyFromBuffer:src_bak sourceOffset:I.slot_layout.gdn_ssm_off(gi)
                                          toBuffer:(id<MTLBuffer>)I.gdn[gi].ssm destinationOffset:0
                                              size:I.slot_layout.ss_bytes];
                            }
                            for (size_t pi = 0; pi < I.ples.size(); ++pi) {
                                id<MTLBuffer> pb = (id<MTLBuffer>)I.ples[pi]->conv_state_buf();
                                const size_t nbytes = I.slot_layout.ple_bytes[pi];
                                if (pb != nil && nbytes > 0u) {
                                    [bl copyFromBuffer:src_bak sourceOffset:I.slot_layout.ple_offs[pi]
                                              toBuffer:pb destinationOffset:0 size:nbytes];
                                }
                                I.ples[pi]->set_host_state(ple_hists[pi], ple_valids[pi]);
                            }
                            [bl endEncoding];
                            [rcb commit];
                            [rcb waitUntilCompleted];
                            MetalContext::check_command_buffer(rcb, "qwen4 ANE fault restore");
                        }
                    }
                    I.copy_ring_tails_in(static_cast<uint32_t>(saved_pos),
                                         qsa_ring_tails_bak.empty() ? nullptr : qsa_ring_tails_bak.data());
                }
                // Replay the failed span on the GPU path in chunk-sized slices.
                int replayed = 0;
                while (replayed < span) {
                    const int sm = std::min(chunk, span - replayed);
                    const bool sub_last = is_last && (replayed + sm == span);
                    const float* const* svp = vp ? (vp + replayed) : nullptr;
                    const int* sp3d = p3d ? (p3d + static_cast<size_t>(replayed) * 3u) : nullptr;
                    const size_t sp3d_off = (p3d_buf != nil) ? (p3d_off + static_cast<size_t>(replayed) * 3u * sizeof(int)) : 0u;
                    const int sub_end_delta = mm
                        ? ((done + replayed + sm < n_tokens)
                               ? (mm->all_pos3d[static_cast<size_t>(done + replayed + sm) * 3u + 0u] - (saved_pos + replayed + sm))
                               : (mm->final_rope - (saved_pos + replayed + sm)))
                        : INT32_MIN;
                    I.pos = saved_pos + replayed;
                    I.run_chunk(tokens + done + replayed, static_cast<uint32_t>(sm), sub_last, &gpu_ms,
                                /*verify=*/false, nullptr, /*write_vlogits=*/true, nullptr,
                                svp, sp3d, p3d_buf, sp3d_off, sub_end_delta);
                    if (mm) {
                        I.record_mrope_pos3d(I.pos, sm, sp3d);
                        I.rope_delta = sub_end_delta;
                    } else {
                        I.record_text_pos3d(I.pos, sm, I.rope_delta);
                    }
                    replayed += sm;
                }
                I.pos = saved_pos;
            }
        } else {
            I.run_chunk(tokens + done, static_cast<uint32_t>(span), is_last, &gpu_ms,
                        /*verify=*/false, nullptr, /*write_vlogits=*/true, nullptr,
                        vp, p3d, p3d_buf, p3d_off, chunk_end_delta);
        }
        if (mm) {
            I.record_mrope_pos3d(I.pos, span, p3d);
            I.rope_delta = chunk_end_delta;
        } else {
            I.record_text_pos3d(I.pos, span, I.rope_delta);
        }
        done += span;
        I.pos += span;
        I.dump.call_done = static_cast<uint32_t>(done);
    };

    const bool ane_unaligned = I.ane_unaligned.load(std::memory_order_relaxed) ||
                               options::get_bool(options::OptionId::Qwen4AneUnaligned, false);
    const bool ane_has_out = (ane_ptr != nullptr) && ane_ptr->has_out();
    const int ane_rows = (ane_ptr != nullptr) ? std::max(1, ane_ptr->rows()) : 256;
    const int ane_slot_subs = (ane_ptr != nullptr)
                                  ? std::max(1, std::min(ane_ptr->subs(), std::max(1, chunk / ane_rows)))
                                  : 2;
    const int ane_slot_cap = std::min(chunk, ane_rows * ane_slot_subs);
    // Empirical M4 Max crossover: 3-slot ANE (L_in + L_sh + L_out) beats 40-core GPU strictly at >= 1536 tok
    // (1.05x at 1536, 1.18x at 2048, 1.36-1.44x at 3072..6144), while <= 1280 tok stays on GPU.
    const int default_ane_min = ane_has_out ? 1536 : (ane_unaligned ? 896 : 640);
    int cur_ane_min = (raw_ane_min >= 2) ? raw_ane_min : default_ane_min;
    const auto ane_min_opt = options::get_int(options::OptionId::Qwen4AneMin);
    if (ane_min_opt.has_value() && *ane_min_opt >= 2) {
        cur_ane_min = *ane_min_opt;
    }

    for (; done < n_tokens;) {
        const bool in_image_span = (mm != nullptr && done > 0 && mm->all_vis_ptrs[done] != nullptr &&
                                    mm->all_vis_ptrs[done - 1] != nullptr);
        if (done > 0 && !in_image_span && I.prefill_cancel_fn && I.prefill_cancel_fn()) {
            I.prefill_cancelled = true;
            break;
        }
        const int rem = n_tokens - done;
        if (ane_unaligned && use_ane && ane_ptr != nullptr) {
            const int max_ane_span = ane_has_out ? (3 * ane_slot_cap) : std::min(2 * ane_slot_cap, 1024);
            AneSpanPlan plan = plan_qwen4_ane_span_unaligned(
                rem, max_ane_span, cur_ane_min, ane_rows, ane_slot_subs, ane_has_out, true);
            const int span = align_end_outside_image(plan.span);
            if (span != plan.span) {
                plan = plan_qwen4_ane_span_unaligned(
                    span, span, cur_ane_min, ane_rows, ane_slot_subs, ane_has_out, true);
            }
            if (plan.n_ane_chunks > 0) {
                dispatch_span(span, plan.ane_chunks, plan.n_ane_chunks);
                continue;
            }
            const int gpu_span = align_end_outside_image(std::min(span, chunk));
            dispatch_span(gpu_span, nullptr, 0);
            continue;
        }
        // Defect #60 (NORTH_STAR.md 4.8): ANE engagement is a pure fixed-grid function of position,
        // never dependent on caller chunking or remaining length.
        const int ane_grid = ane_has_out ? std::min(3 * ane_slot_cap, 3072) : std::min(2 * ane_slot_cap, 1024);
        const int grid_chunk = use_ane ? ane_grid : chunk;
        const AneSpanPlan plan = plan_qwen4_ane_span(I.pos, rem, grid_chunk, cur_ane_min, use_ane,
                                                     ane_has_out, ane_rows);
        const int span = align_end_outside_image(plan.span);
        if (plan.n_ane_chunks > 0 && span == plan.span) {
            dispatch_span(span, plan.ane_chunks, plan.n_ane_chunks);
            continue;
        }
        const int gpu_span = align_end_outside_image(std::min(span, chunk));
        dispatch_span(gpu_span, nullptr, 0);
    }

    auto commit_mm_images = [&](size_t n_imgs) {
        if (!mm || n_imgs == 0u) return;
        for (size_t k = 0; k < n_imgs; ++k) I.active_image_hashes.push_back(hash_single_image_q4((*mm->images)[k]));
        const uint64_t h = RadixKvPool::hash_image_hashes(I.active_image_hashes);
        I.active_img_sig = h ? h : 1ull;
    };

    if (I.prefill_cancelled) {
        if (mm) {
            size_t done_imgs = 0;
            while (done_imgs < mm->img_end_off->size() && (*mm->img_end_off)[done_imgs] <= done) ++done_imgs;
            commit_mm_images(done_imgs);
        }
        if (I.df.on && I.df.kv_len < I.pos) {
            I.df.kv_len = I.pos;
            I.df.ring_valid_from = I.pos;
        }
        if (done > 0) {
            I.push_history(tokens, static_cast<size_t>(done), /*reset_cursor=*/true);
            I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, done, I.rope_delta, I.active_img_sig);
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + done);
            I.sync_page_table_gpu(static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
        } else {
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos);
            I.sync_page_table_gpu();
        }
        if (stats != nullptr) {
            stats->gpu_ms += gpu_ms;
            stats->tokens_processed += done;
        }
        return nullptr;
    }

    if (mm) {
        I.rope_delta = mm->final_rope - I.pos;
        commit_mm_images(mm->images->size());
    }
    I.push_history(tokens, static_cast<size_t>(n_tokens), /*reset_cursor=*/(n_tokens > 1));
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, n_tokens, I.rope_delta, I.active_img_sig);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n_tokens);
    I.sync_page_table_gpu(static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (I.prof_on) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "dflash"};
        std::fprintf(stderr, "[qwen4 profile] %d%s tokens, GPU ms:", n_tokens, mm ? " multimodal" : "");
        for (int k = 0; k < Impl::kProfCount; ++k) std::fprintf(stderr, " %s %.2f", names[k], I.prof_ms[k]);
        std::fprintf(stderr, " | sum %.2f\n", gpu_ms);
    }
    if (!I.dump.dir.empty()) ++I.dump.seq;
    if (out_argmax != nullptr) {
        *out_argmax = compute_logits
            ? static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)I.argmax contents]))
            : -1;
    }
    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += n_tokens;
    }
    return compute_logits ? static_cast<const float*>([(id<MTLBuffer>)I.logits contents]) : nullptr;
}

const float* Qwen4Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    impl_->bind_active_seq(kDefaultSeq);
    return impl_->forward_active(tokens, n_tokens, /*compute_logits=*/true, out_argmax, stats);
}

int Qwen4Model::forward_greedy(int token, StepStats* stats) {
    struct SkipGuard {
        bool& flag;
        explicit SkipGuard(bool& f) : flag(f) { flag = true; }
        ~SkipGuard() { flag = false; }
    } guard(impl_->skip_logits_next);
    int am = -1;
    forward(&token, 1, &am, stats);
    return am;
}

bool Qwen4Model::has_vision() const {
    return impl_->vision && impl_->vision->ready();
}

int Qwen4Model::image_token_id() const {
    return impl_->image_token_id;
}

void Qwen4Model::warmup_vision() {
    if (impl_->vision && impl_->vision->ready()) {
        impl_->vision->warmup();
    }
}

EncodedImage Qwen4Model::encode_image_url(const std::string& url) {
    if (!has_vision()) throw std::runtime_error("Model does not have vision tower weights loaded");
    return impl_->vision->encode_url(url);
}

int Qwen4Model::count_image_tokens_url(const std::string& url) const {
    if (!has_vision()) throw std::runtime_error("Model does not have vision tower weights loaded");
    return impl_->vision->count_image_tokens_url(url);
}

IngestedFrameResult Qwen4Model::ingest_raw_frame_pair(const RawFramePairSpec& spec) {
    if (!has_vision()) throw std::runtime_error("Model does not have vision tower weights loaded");
    return impl_->vision->ingest_raw_frame_pair(spec);
}

const float* Qwen4Model::forward_multimodal(const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
                                            int* out_argmax, StepStats* stats) {
    if (images.empty()) return forward(tokens, n_tokens, out_argmax, stats);
    Impl& I = *impl_;
    I.bind_active_seq(kDefaultSeq);
    if (tokens == nullptr || n_tokens <= 0) throw std::invalid_argument("qwen4: forward_multimodal needs at least one token");
    if (static_cast<int64_t>(I.pos) + n_tokens > I.ctx_limit)
        throw std::runtime_error("qwen4: the context would reach " + std::to_string(I.pos + n_tokens) + " tokens; the limit is " +
                                 std::to_string(I.ctx_limit) + " (max_seq_len)");
    for (int i = 0; i < n_tokens; ++i)
        if (tokens[i] < 0 || tokens[i] >= I.info.vocab_size)
            throw std::invalid_argument("qwen4: token id " + std::to_string(tokens[i]) + " outside the vocabulary");

    // 1. Validate every image span & build 3D M-RoPE positions + vision embedding row pointers before mutating any state.
    const uint32_t D = I.dims.D;
    std::vector<int> all_pos3d(static_cast<size_t>(n_tokens) * 3u);
    std::vector<const float*> all_vis_ptrs(static_cast<size_t>(n_tokens), nullptr);
    std::vector<int> img_end_off(images.size(), INT32_MAX);
    int cur_rope = I.pos + I.rope_delta;
    size_t img_idx = 0;
    for (int i = 0; i < n_tokens; ) {
        if (tokens[i] == I.image_token_id) {
            if (img_idx >= images.size())
                throw std::runtime_error("qwen4: multimodal prompt has more image_pad spans than provided images");
            const EncodedImage& img = images[img_idx++];
            if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0)
                throw std::runtime_error("qwen4: multimodal encoded image has invalid grid dimensions");
            const int llm_gh = img.grid_h / 2;
            const int llm_gw = img.grid_w / 2;
            const int n_img = img.num_tokens();
            if (n_img <= 0 || n_img != llm_gh * llm_gw || i + n_img > n_tokens)
                throw std::runtime_error("qwen4: multimodal image_pad token count mismatch with encoded image");
            const size_t expected_emb = static_cast<size_t>(n_img) * static_cast<size_t>(D);
            if (img.embeddings_size() != expected_emb)
                throw std::runtime_error("qwen4: multimodal encoded image embedding size mismatch with hidden_size");
            for (int k = 0; k < n_img; ++k) {
                if (tokens[i + k] != I.image_token_id)
                    throw std::runtime_error("qwen4: multimodal image_pad span interrupted by non-image token");
            }
            for (int r = 0; r < llm_gh; ++r) {
                for (int c = 0; c < llm_gw; ++c) {
                    const int k = r * llm_gw + c;
                    const int idx = i + k;
                    all_pos3d[static_cast<size_t>(idx) * 3u + 0u] = cur_rope;
                    all_pos3d[static_cast<size_t>(idx) * 3u + 1u] = cur_rope + r;
                    all_pos3d[static_cast<size_t>(idx) * 3u + 2u] = cur_rope + c;
                    all_vis_ptrs[static_cast<size_t>(idx)] = img.embeddings_data() + static_cast<size_t>(k) * D;
                }
            }
            cur_rope += std::max(llm_gh, llm_gw);
            i += n_img;
            img_end_off[img_idx - 1u] = i;
        } else {
            all_pos3d[static_cast<size_t>(i) * 3u + 0u] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3u + 1u] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3u + 2u] = cur_rope;
            cur_rope += 1;
            ++i;
        }
    }
    if (img_idx != images.size())
        throw std::runtime_error("qwen4: multimodal prompt has fewer image_pad spans than provided images");

    const Impl::MultimodalRun mm{&images, all_pos3d.data(), all_vis_ptrs.data(), &img_end_off, cur_rope};
    return I.forward_active(tokens, n_tokens, /*compute_logits=*/true, out_argmax, stats, &mm);
}

const float* Qwen4Model::prefill_seq_chunk(SeqId seq, const int* tokens, int n_tokens,
                                           bool compute_logits, int* out_argmax, StepStats* stats) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq))
        throw std::invalid_argument("qwen4: prefill_seq_chunk invalid seq id " + std::to_string(seq));
    I.bind_active_seq(seq);

    // Multi-sequence prefill: every slot now owns its own warm DFlash 2 context ring via bind_active_seq.
    if (I.df.on && I.df.kv_len > I.pos) {
        I.reset_df_state(I.pos);
    }
    return I.forward_active(tokens, n_tokens, compute_logits, out_argmax, stats);
}

const float* Qwen4Model::forward_batch_decode(const SeqId* seqs, const int* tokens, int batch_size,
                                              bool want_logits, int* out_argmax, StepStats* stats) {
    Impl& I = *impl_;
    if (!I.batch_pso.ready)
        throw std::runtime_error("qwen4: batched decode pipelines are not initialized");
    if (batch_size <= 0 || batch_size > I.max_batch_seqs || seqs == nullptr || tokens == nullptr)
        throw std::invalid_argument("qwen4: forward_batch_decode invalid batch arguments");

    // Validate all sequence ids, uniqueness, vocabulary bounds, and context limits before mutating any state.
    uint32_t seen_mask = 0u;
    for (int b = 0; b < batch_size; ++b) {
        const SeqId sid = seqs[b];
        if (!I.valid_seq_id(sid))
            throw std::invalid_argument("qwen4: forward_batch_decode inactive/invalid seq id " + std::to_string(sid));
        const uint32_t bit = 1u << static_cast<uint32_t>(sid);
        if ((seen_mask & bit) != 0u)
            throw std::invalid_argument("qwen4: forward_batch_decode duplicate seq id " + std::to_string(sid));
        seen_mask |= bit;
        if (tokens[b] < 0 || tokens[b] >= I.info.vocab_size)
            throw std::invalid_argument("qwen4: token id " + std::to_string(tokens[b]) + " outside the vocabulary");
        if (seq_position(sid) + 1 > I.ctx_limit)
            throw std::runtime_error("qwen4: forward_batch_decode sequence exceeds max_seq_len");
    }

    // Zero-overhead solo fast path when B == 1 is already bound live with no other active sequences.
    if (batch_size == 1 && seqs[0] == I.active_seq && I.active_dirty && !I.has_other_live_seqs(seqs[0]) &&
        (!I.df.on || seqs[0] == I.spec_owner_seq)) {
        struct SkipGuard {
            bool& flag;
            bool old;
            SkipGuard(bool& f, bool v) : flag(f), old(f) { flag = v; }
            ~SkipGuard() { flag = old; }
        } sg(I.skip_logits_next, !want_logits);
        const float* lg = I.forward_active(tokens, 1, /*compute_logits=*/true, out_argmax, stats);
        return want_logits ? lg : nullptr;
    }

    // Park active slot if dirty and flush any deferred batched speculative commits.
    if (I.active_dirty) I.sync_active_slot_out();
    I.flush_batch_spec_commits();
    I.spec_owner_seq = kInvalidSeq;

    const uint32_t B = static_cast<uint32_t>(batch_size);
    const uint32_t D = I.dims.D, HC = I.dims.HC;

    // Ensure every participating slot has a GPU-private packed state buffer (zeroed if pos == 0).
    for (uint32_t b = 0; b < B; ++b) {
        Impl::SeqSlot& s = I.slots[seqs[b]];
        if (s.state_buf == nil) s.state_buf = I.acquire_slot_state_buf();
        if (s.pos == 0) I.zero_slot_state_buf(s.state_buf);
    }

    // Prepare paged COW KV write slots for all B sequences atomically before executing any GPU work.
    std::vector<std::vector<RadixKvPool::CowCopyOp>> per_seq_cow(B);
    std::vector<int> old_pos(B, 0);
    bool cow_finished = false;
    auto rollback_kv = [&]() {
        for (uint32_t b = 0; b < B; ++b) {
            Impl::SeqSlot& s = I.slots[seqs[b]];
            if (!cow_finished && !per_seq_cow[b].empty()) {
                I.kv_pool.rollback_cow_ops(s.kv_pages, per_seq_cow[b]);
            }
            I.kv_pool.truncate_seq(s.kv_pages, old_pos[b]);
        }
    };
    OnUnwind kv_unwind(rollback_kv);

    for (uint32_t b = 0; b < B; ++b) {
        Impl::SeqSlot& s = I.slots[seqs[b]];
        old_pos[b] = s.pos;
        I.prepare_kv_write_pages(s.kv_pages, old_pos[b], 1, /*sync_single_pt=*/false, &per_seq_cow[b]);
    }
    std::vector<RadixKvPool::CowCopyOp> all_cow;
    for (uint32_t b = 0; b < B; ++b) {
        all_cow.insert(all_cow.end(), per_seq_cow[b].begin(), per_seq_cow[b].end());
    }
    if (!all_cow.empty()) {
        I.execute_cow_ops(all_cow);
        for (uint32_t b = 0; b < B; ++b) {
            if (!per_seq_cow[b].empty()) I.kv_pool.finish_cow_ops(per_seq_cow[b]);
        }
        cow_finished = true;
    }

    // Populate ragged batch page table and GPU slot pointer table.
    size_t max_pages = 1u;
    for (uint32_t b = 0; b < B; ++b) max_pages = std::max(max_pages, I.slots[seqs[b]].kv_pages.size());
    const uint32_t pt_stride = static_cast<uint32_t>((max_pages + 7u) & ~size_t(7u));
    I.ensure_batch_pt_capacity(static_cast<size_t>(B) * pt_stride);
    uint32_t* pt_dst = static_cast<uint32_t*>([(id<MTLBuffer>)I.buf_batch_pt contents]);
    q4m::Q4bSlotPtrsHost slot_ptrs{};
    uint32_t max_pos = 0u, max_kv_len = 0u;
    bool any_sparse = false;
    for (uint32_t b = 0; b < B; ++b) {
        const Impl::SeqSlot& s = I.slots[seqs[b]];
        slot_ptrs.slot[b] = [(id<MTLBuffer>)s.state_buf gpuAddress];
        const uint32_t sp = static_cast<uint32_t>(s.pos);
        max_pos = std::max(max_pos, sp);
        max_kv_len = std::max(max_kv_len, sp + 1u);
        if (I.bd.qsa && (uint64_t(sp) + 1u) / I.bd.qsa_dims.compress > I.bd.qsa_dims.topk) {
            any_sparse = true;
        }
        uint32_t* row = pt_dst + static_cast<size_t>(b) * pt_stride;
        for (size_t p = 0; p < s.kv_pages.size(); ++p) {
            row[p] = I.kv_pool.packed_id(s.kv_pages[p]);
        }
    }

    // Working copies of per-slot PLE metadata (committed to slots[] only after GPU completion).
    const size_t n_ple = I.ples.size();
    std::vector<std::vector<std::vector<int64_t>>> cur_ple_hist(n_ple, std::vector<std::vector<int64_t>>(B));
    std::vector<std::vector<uint8_t>> cur_ple_valid(n_ple, std::vector<uint8_t>(B, 0u));
    std::vector<std::vector<uint32_t>> cur_ple_head(n_ple, std::vector<uint32_t>(B, 0u));
    for (size_t p = 0; p < n_ple; ++p) {
        for (uint32_t b = 0; b < B; ++b) {
            const Impl::SeqSlot& s = I.slots[seqs[b]];
            if (p < s.ple_hist.size()) cur_ple_hist[p][b] = s.ple_hist[p];
            if (p < s.ple_valid.size()) cur_ple_valid[p][b] = s.ple_valid[p];
            if (p < s.ple_head.size()) cur_ple_head[p][b] = s.ple_head[p];
        }
    }

    // Lazy-allocate shared multi-row logits buffer only when caller asks for logits.
    id logits_dst = I.logits;
    if (want_logits) {
        if (I.buf_batch_logits == nil) {
            const size_t lbytes = static_cast<size_t>(I.max_batch_seqs) * static_cast<size_t>(I.info.vocab_size) * sizeof(float);
            I.buf_batch_logits = I.ctx.alloc_shared(lbytes);
            if (I.ctx.supports_residency_set()) {
                I.ctx.add_resident_allocations({I.buf_batch_logits}, /*commit_now=*/true, /*required=*/true);
                I.res_allocs.push_back(I.buf_batch_logits);
            }
        }
        logits_dst = I.buf_batch_logits;
    }

    // Gather embeddings for all B tokens into I.e [B, D].
    I.embed.gather_f32(tokens, batch_size, static_cast<float*>([(id<MTLBuffer>)I.e contents]));

    const bool fast_m16 = (B <= q4m::Branches::kFastBatchRows);
    const MTLDispatchType enc_type = fast_m16 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
    auto bind_slot_res = [&](id<MTLComputeCommandEncoder> e) {
        if (I.ctx.supports_residency_set()) return;
        __unsafe_unretained id<MTLResource> res[q4m::kQ4bMaxBatch];
        for (uint32_t b = 0; b < B; ++b) res[b] = (id<MTLBuffer>)I.slots[seqs[b]].state_buf;
        [e useResources:res count:B usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    };

    double gpu_ms = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        std::vector<id<MTLCommandBuffer>> committed;
        auto end_enc = [&]() {
            if (enc != nil) {
                [enc endEncoding];
                enc = nil;
            }
        };
        auto flush = [&]() {
            end_enc();
            [cb commit];
            committed.push_back(cb);
            cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            enc = [cb computeCommandEncoderWithDispatchType:enc_type];
            bind_slot_res(enc);
        };
        OnUnwind cb_unwind([&]() {
            end_enc();
            for (id<MTLCommandBuffer> c : committed) [c waitUntilCompleted];
        });

        cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
        enc = [cb computeCommandEncoderWithDispatchType:enc_type];
        bind_slot_res(enc);

        I.hc.encode_tile(enc, I.e, I.h, B);
        q4m::barrier(enc);

        const uint32_t h_elems = B * HC * D;
        const uint32_t gqa = I.bd.Hq / I.bd.Hkv;
        const float attn_scale_log2 = (1.0f / std::sqrt(float(I.bd.Dh))) * 1.4426950408889634f;
        const uint32_t gpu_cores = static_cast<uint32_t>(std::max(1, I.ctx.estimated_gpu_cores()));
        const double bw_gbs = I.ctx.estimated_bandwidth_gbs();

        for (size_t si = 0; si < I.exec_steps.size(); ++si) {
            const Impl::ExecStep& st = I.exec_steps[si];
            const size_t li = st.layer_idx;
            const Impl::Layer& L = I.layers[li];

            if (st.save_anchor) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_anchor, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.workspace_entry) {
                I.loop.encode_workspace_entry(enc, st.pass, I.h_anchor, I.h_sprev, I.h, B, /*precompute_mixers=*/true, 0u);
            }
            if (st.cross_mixer) {
                I.loop.encode_mixer(enc, st.pass, static_cast<int>(li), I.h, I.h_sprev, B, /*z_precomputed=*/true, 0u);
            }

            if (L.ple >= 0) {
                const size_t pi = static_cast<size_t>(L.ple);
                if (si > 0u) flush();
                std::vector<const std::vector<int64_t>*> in_ptrs(B);
                for (uint32_t b = 0; b < B; ++b) in_ptrs[b] = &cur_ple_hist[pi][b];
                std::vector<std::vector<int64_t>> next_hists;
                I.ples[pi]->prepare_batch(tokens, B, in_ptrs.data(), next_hists);
                cur_ple_hist[pi] = std::move(next_hists);
                I.ples[pi]->encode_batch_gate(enc, I.h, B);

                q4m::Q4bPleParamsHost pp{};
                pp.B = B;
                pp.dil = I.ples[pi]->ngram_size();
                pp.ple_off_bytes = static_cast<uint32_t>(I.slot_layout.ple_offs[pi]);
                pp.S = 1u;
                for (uint32_t b = 0; b < B; ++b) {
                    pp.head[b] = cur_ple_head[pi][b];
                    pp.valid[b] = cur_ple_valid[pi][b];
                }
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.ple_conv];
                bind_buffers(enc, {I.h, I.ples[pi]->key_buf(), I.ples[pi]->val_buf(), I.ples[pi]->sig_buf(), I.ples[pi]->cw_buf()});
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:5];
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((HC * D + 255u) / 256u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                q4m::barrier(enc);

                const uint32_t ns = I.ples[pi]->ns_rows();
                for (uint32_t b = 0; b < B; ++b) {
                    if (ns > 0u) cur_ple_head[pi][b] = (cur_ple_head[pi][b] + 1u) % ns;
                    cur_ple_valid[pi][b] = 1u;
                }
            }

            I.hc.encode_mix(enc, L.attn_hc, I.h, I.x, I.inject, B);
            q4m::barrier(enc);

            const bool br_edit = I.edit.has_branch(li);
            const auto& br_out_w = L.attn ? L.at.o : L.gdn.out;
            const bool br_out_fused = br_out_w.is_q4() || br_out_w.quant == mi::QuantKind::MLX_Q8_G64;
            const bool br_inj = fast_m16 && !br_edit && br_out_fused;
            const size_t st_idx = static_cast<size_t>(st.state);

            if (L.attn) {
                const q4m::KvCache& kc = I.kv[st_idx];
                if (!I.ctx.supports_residency_set()) I.use_kv_slab_resources(enc, kc, I.kv_pool.num_slabs(), true);
                const bool has_qsa = I.bd.qsa && L.at.idx.proj.out != 0u;
                const bool use_sparse = has_qsa && any_sparse;

                I.br.encode_attn_in_proj(enc, L.at, I.x, B, use_sparse);
                q4m::barrier(enc);

                q4m::Q4bAttnPrepParamsHost ap{};
                ap.B = B;
                ap.pt_stride = pt_stride;
                ap.rotary_dim = I.bd.rotary_dim;
                ap.proj_stride = has_qsa ? (use_sparse ? (I.bd.qsa_dims.IH + 1u) * I.bd.qsa_dims.ID : I.bd.qsa_dims.ID) : 0u;
                ap.k_off = has_qsa ? (use_sparse ? I.bd.qsa_dims.IH * I.bd.qsa_dims.ID : 0u) : 0u;
                ap.do_q = use_sparse ? 1u : 0u;
                ap.qsa_tail_off_bytes = static_cast<uint32_t>(I.slot_layout.qsa_tail_off(st_idx));
                ap.S = 1u;
                ap.rope_theta = I.bd.rope_theta;
                ap.eps = I.bd.eps;
                const uint32_t cr = has_qsa ? I.bd.qsa_dims.compress : 0u;
                for (uint32_t b = 0; b < B; ++b) {
                    const Impl::SeqSlot& s = I.slots[seqs[b]];
                    const uint32_t sp = static_cast<uint32_t>(s.pos);
                    ap.seq_pos[b] = sp;
                    ap.seq_rope_pos[b] = static_cast<int32_t>(s.pos + s.rope_delta);
                    if (cr > 1u && (sp % cr) == cr - 1u) {
                        const uint32_t first = sp - (cr - 1u);
                        const uint32_t rslot = first & (Impl::kPos3dRing - 1u);
                        const int32_t expected = static_cast<int32_t>(first) + s.rope_delta;
                        ap.partial_pos3d[b][0] = s.pos3d_ring[rslot][0];
                        ap.partial_pos3d[b][1] = s.pos3d_ring[rslot][1];
                        ap.partial_pos3d[b][2] = s.pos3d_ring[rslot][2];
                        ap.has_partial_pos3d[b] = (ap.partial_pos3d[b][0] != expected ||
                                                   ap.partial_pos3d[b][1] != expected ||
                                                   ap.partial_pos3d[b][2] != expected) ? 1u : 0u;
                    }
                }
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.attn_prep];
                if (has_qsa) {
                    bind_buffers(enc, {I.br.buf_qkv(), I.br.buf_q(), I.br.buf_k(), L.at.q_norm, L.at.k_norm,
                                       I.br.buf_yg(), I.br.buf_z(), kc.buf_slab_table, I.buf_batch_pt,
                                       I.br.qsa().proj(), L.at.idx.q_ln, L.at.idx.k_ln, I.br.qsa().q_buf()});
                } else {
                    id dm = I.br.buf_dummy();
                    bind_buffers(enc, {I.br.buf_qkv(), I.br.buf_q(), I.br.buf_k(), L.at.q_norm, L.at.k_norm,
                                       I.br.buf_yg(), I.br.buf_z(), kc.buf_slab_table, I.buf_batch_pt,
                                       dm, dm, dm, dm});
                }
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:13];
                [enc setBytes:&ap length:sizeof(ap) atIndex:14];
                [enc setBuffer:(id<MTLBuffer>)I.br.buf_dummy() offset:0 atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(I.bd.Hq + I.bd.Hkv + (has_qsa ? (I.bd.qsa_dims.IH + 1u) : 0u), B, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                q4m::barrier(enc);

                if (!use_sparse) {
                    uint32_t splits = q4m::choose_splits(
                        max_kv_len, B, I.bd.Hq, I.bd.Hkv, I.bd.Dh, gpu_cores, bw_gbs,
                        q4m::kMaxSplitSlots, gqa, I.bd.kv_bits, /*BK=*/8u);
                    splits = std::clamp(splits, 1u, std::max(1u, q4m::kMaxSplitSlots / (B * I.bd.Hq)));

                    q4m::Q4bAttnDecParamsHost dp{};
                    dp.B = B;
                    dp.pt_stride = pt_stride;
                    dp.num_splits = splits;
                    dp.S = 1u;
                    dp.scale_log2 = attn_scale_log2;
                    for (uint32_t b = 0; b < B; ++b) dp.seq_kv_len[b] = static_cast<uint32_t>(I.slots[seqs[b]].pos + 1);

                    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.attn_dec];
                    bind_buffers(enc, {I.br.buf_yg(), kc.buf_slab_table, I.buf_batch_pt, I.br.buf_z(),
                                       splits == 1u ? I.br.buf_gn() : I.br.buf_split_o(),
                                       splits == 1u ? I.br.buf_dummy() : I.br.buf_split_lse()});
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(I.bd.Hkv, splits, B)
                        threadsPerThreadgroup:MTLSizeMake(32u * gqa, 1, 1)];
                    if (splits > 1u) {
                        q4m::barrier(enc);
                        I.br.encode_attn_combine(enc, B, splits);
                    }
                    q4m::barrier(enc);
                } else {
                    const q4m::QsaDims& qd = I.br.qsa().dims();
                    const uint32_t max_nb = (max_pos + 1u) / qd.compress;
                    const uint32_t score_stride = (max_nb + 31u) & ~31u;
                    uint32_t slice = 0u, parts = 0u;
                    if (max_nb >= qd.topk2_min_blocks && max_nb > qd.topk) {
                        slice = qd.topk2_slice;
                        if (slice == 0u) {
                            slice = 2u * qd.topk;
                            while (uint64_t(slice) * slice < uint64_t(max_nb) * qd.topk) slice *= 2u;
                        }
                        slice = std::max(slice, q4m::ceil_div(max_nb, q4m::Qsa::kMaxParts));
                        parts = q4m::ceil_div(max_nb, slice);
                    }
                    uint32_t splits = q4m::choose_splits(
                        (qd.topk + 1u) * qd.compress, B, I.bd.Hq, I.bd.Hkv, I.bd.Dh, gpu_cores, bw_gbs,
                        q4m::kMaxSplitSlots, gqa, I.bd.kv_bits);
                    splits = std::clamp(splits, 1u, std::max(1u, q4m::kMaxSplitSlots / (B * I.bd.Hq)));

                    q4m::Q4bQsaParamsHost qp{};
                    qp.B = B;
                    qp.pt_stride = pt_stride;
                    qp.score_stride = score_stride;
                    qp.topk = qd.topk;
                    qp.sel_stride = I.br.qsa().sel_stride();
                    qp.num_splits = splits;
                    qp.slice = slice;
                    qp.cand_stride = parts * qd.topk;
                    qp.score_div = std::sqrt(float(qd.ID));
                    qp.scale_log2 = attn_scale_log2;
                    qp.S = 1u;
                    for (uint32_t b = 0; b < B; ++b) qp.seq_pos[b] = static_cast<uint32_t>(I.slots[seqs[b]].pos);

                    id scores_b = I.br.qsa().scores_buf();
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_score];
                    bind_buffers(enc, {I.br.qsa().q_buf(), kc.buf_slab_table, scores_b, I.buf_batch_pt});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(max_nb, 32u), B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    q4m::barrier(enc);

                    if (parts > 0u) {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_topk_part];
                        bind_buffers(enc, {scores_b, I.br.qsa().cand_s_buf(), I.br.qsa().cand_i_buf()});
                        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(parts, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(I.batch_pso.qsa_topk_tg, 1, 1)];
                        q4m::barrier(enc);

                        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_topk_merge];
                        bind_buffers(enc, {I.br.qsa().cand_s_buf(), I.br.qsa().cand_i_buf(), I.br.qsa().sel(), I.br.qsa().cnt()});
                        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(I.batch_pso.qsa_topk_tg, 1, 1)];
                    } else {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_topk_whole];
                        bind_buffers(enc, {scores_b, I.br.qsa().sel(), I.br.qsa().cnt()});
                        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(I.batch_pso.qsa_topk_tg, 1, 1)];
                    }
                    q4m::barrier(enc);

                    id qsa_attn_pso = (B > 8u && splits == 1u) ? I.batch_pso.qsa_attn32 : I.batch_pso.qsa_attn16;
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)qsa_attn_pso];
                    bind_buffers(enc, {I.br.buf_yg(), kc.buf_slab_table, I.buf_batch_pt,
                                       I.br.qsa().sel(), I.br.qsa().cnt(), I.br.buf_z(),
                                       splits == 1u ? I.br.buf_gn() : I.br.buf_split_o(),
                                       splits == 1u ? I.br.buf_dummy() : I.br.buf_split_lse()});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(B, I.bd.Hkv, splits)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (splits > 1u) {
                        q4m::barrier(enc);
                        I.br.encode_attn_combine(enc, B, splits);
                    }
                    q4m::barrier(enc);
                }

                I.br.encode_out(enc, L.at.o, I.br.buf_gn(), I.y, B, br_inj ? I.h : nil, br_inj ? I.inject : nil);
                q4m::barrier(enc);
            } else {
                I.br.encode_gdn_in_proj(enc, L.gdn, I.x, B);
                q4m::barrier(enc);

                q4m::Q4bGdnParamsHost gp{};
                gp.B = B;
                gp.Dk = I.bd.Dk;
                gp.Dv = I.bd.Dv;
                gp.conv_off_bytes = static_cast<uint32_t>(I.slot_layout.gdn_conv_off(st_idx));
                gp.ssm_off_bytes = static_cast<uint32_t>(I.slot_layout.gdn_ssm_off(st_idx));
                gp.eps_qk = 1e-6f / float(I.bd.Dk);
                gp.eps_norm = I.bd.eps;
                gp.S = 1u;

                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.gdn_prework];
                bind_buffers(enc, {I.br.buf_qkv(), L.gdn.conv_w, I.br.buf_a(), I.br.buf_b(), L.gdn.A_log, L.gdn.dt_bias});
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:6];
                bind_buffers(enc, {I.br.buf_q(), I.br.buf_k(), I.br.buf_qkvc(), I.br.buf_g(), I.br.buf_beta()}, 7);
                [enc setBytes:&gp length:sizeof(gp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(2u * I.bd.Hk + I.bd.Hv, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                q4m::barrier(enc);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.gdn_rec];
                bind_buffers(enc, {I.br.buf_q(), I.br.buf_k(), I.br.buf_qkvc(), I.br.buf_g(), I.br.buf_beta(),
                                   I.br.buf_z(), L.gdn.norm});
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)I.br.buf_gn() offset:0 atIndex:8];
                [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(I.bd.Hv, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(I.batch_pso.gdn_rec_tg, 1, 1)];
                q4m::barrier(enc);

                I.br.encode_out(enc, L.gdn.out, I.br.buf_gn(), I.y, B, br_inj ? I.h : nil, br_inj ? I.inject : nil);
                q4m::barrier(enc);
            }

            if (br_edit) {
                I.encode_edit(enc, I.edit.br_slot[li], I.edit.br_s[li], I.y, nil, nil, B);
                q4m::barrier(enc);
            }
            if (!br_inj) I.hc.encode_inject_mix(enc, L.mlp_hc, I.h, I.y, I.x, I.inject, B);
            else         I.hc.encode_mix(enc, L.mlp_hc, I.h, I.x, I.inject, B);
            q4m::barrier(enc);

            const bool mlp_edit = I.edit.has_moe(li);
            if (I.has_qtip_layer(li)) {
                const bool do_inj = fast_m16 && (B <= I.qtip_max_rows);
                I.encode_qtip_moe(enc, li, I.x, I.y, do_inj ? I.h : nil, do_inj ? I.inject : nil, B, do_inj);
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, do_inj ? I.h : nil, do_inj ? I.inject : nil, B);
                    q4m::barrier(enc);
                }
                if (!do_inj) {
                    I.hc.encode_inject(enc, I.h, I.y, I.inject, B);
                    q4m::barrier(enc);
                }
            } else if (fast_m16 && I.moe.encode_inject(enc, L.moe, I.x, I.y, I.h, I.inject, B)) {
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, I.h, I.inject, B);
                    q4m::barrier(enc);
                }
            } else {
                I.moe.encode(enc, L.moe, I.x, I.y, B);
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, nil, nil, B);
                    q4m::barrier(enc);
                }
                I.hc.encode_inject(enc, I.h, I.y, I.inject, B);
                q4m::barrier(enc);
            }

            if (st.save_s0) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_s0, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.save_sprev) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_sprev, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.apply_loop_cd) {
                const q4m::LoopConfig& lc = I.loop.config();
                id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? I.h_sprev : I.h_s0;
                I.loop.encode_loop_cd(enc, I.h, ref_buf, I.h, B);
            }

            const size_t next_si = si + 1u;
            if (next_si < I.exec_steps.size() && next_si % 20u == 0u) flush();
        }

        I.hc.encode_final(enc, I.final_hc, I.h, I.x, B);
        q4m::barrier(enc);
        if (!want_logits && I.can_use_fast_lmhead(B)) {
            I.encode_fast_lmhead_argmax(enc, I.x, 0u, B, I.buf_batch_argmax, 0u);
        } else {
            I.br.encode_head_argmax_rows_at(enc, I.lm_head, I.x, 0, logits_dst, 0, I.buf_batch_argmax, 0, B, want_logits);
        }
        end_enc();
        [cb commit];
        committed.push_back(cb);
        mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
        for (id<MTLCommandBuffer> c : committed) MetalContext::check_command_buffer(c, "qwen4 batch decode");
        gpu_ms = q4m::cb_span_ms(committed.front(), cb);
    }

    // Commit per-sequence host metadata after GPU completion.
    for (uint32_t b = 0; b < B; ++b) {
        Impl::SeqSlot& s = I.slots[seqs[b]];
        const int old_p = old_pos[b];
        const int32_t rp = static_cast<int32_t>(old_p + s.rope_delta);
        const uint32_t rslot = static_cast<uint32_t>(old_p) & (Impl::kPos3dRing - 1u);
        s.pos3d_ring[rslot][0] = rp;
        s.pos3d_ring[rslot][1] = rp;
        s.pos3d_ring[rslot][2] = rp;
        s.pos = old_p + 1;
        s.token_history.push_back(tokens[b]);
        // Non-speculative batched decode skips DFlash context capture; mark ring valid from new pos.
        if (I.df.on) {
            s.df_kv_len = s.pos;
            s.df_ring_valid_from = s.pos;
        }
        I.kv_pool.commit_tokens(s.kv_pages, old_p, &tokens[b], 1, s.rope_delta, s.img_sig);
        I.kv_pool.truncate_seq(s.kv_pages, old_p + 1);
        for (size_t p = 0; p < n_ple; ++p) {
            s.ple_hist[p] = std::move(cur_ple_hist[p][b]);
            s.ple_valid[p] = cur_ple_valid[p][b];
            s.ple_head[p] = cur_ple_head[p][b];
        }
    }

    if (out_argmax != nullptr) {
        const uint32_t* am = static_cast<const uint32_t*>([(id<MTLBuffer>)I.buf_batch_argmax contents]);
        for (uint32_t b = 0; b < B; ++b) out_argmax[b] = static_cast<int>(am[b]);
    }
    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += batch_size;
    }
    return want_logits ? static_cast<const float*>([(id<MTLBuffer>)I.buf_batch_logits contents]) : nullptr;
}



} // namespace mi
