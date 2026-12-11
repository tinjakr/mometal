#include "qwen4_impl.hpp"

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
// their state for the commit (Mtp::gv), the PLE marks its state, and the final mixer and LM head run on every row into
// mtp.vlogits / mtp.vargmax. With the MTP head loaded, the MTP layer then catches up on the rows whose next token this
// call made known (encode_mtp_sync), in the same command buffer.
void Qwen4Model::Impl::run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms, bool verify,
                                 const std::function<void()>& before_commit, bool write_vlogits,
                                 const Sampler* compact_sampler,
                                 const float* const* vis_ptrs, const int* pos3d_host,
                                 id pos3d_buf, size_t pos3d_off, int end_rope_delta) {
  @autoreleasepool {
    const auto tc0 = std::chrono::steady_clock::now();
    const uint32_t D = dims.D, HC = dims.HC;
    const bool dumping = !dump.dir.empty() && !verify;
    const size_t V = static_cast<size_t>(info.vocab_size), row_bytes = size_t(HC) * D * 4u;
    if (dumping) dump_alloc(M);
    embed.gather_f32(tokens, static_cast<int>(M), static_cast<float*>([(id<MTLBuffer>)e contents]));
    scatter_vision_embeds(e, vis_ptrs, M, D);
    const q4m::RopeArgs chunk_rope = make_rope_args(static_cast<uint32_t>(pos), static_cast<int32_t>(rope_delta),
                                                    pos3d_buf, pos3d_off, pos3d_host, static_cast<uint32_t>(pos));
    if (!verify) { mtp.note(tokens, M); df.note(tokens, M); }   // a verify's kept rows count after its acceptance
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
    if (verify && M > q4m::Branches::kVerifyRows) throw std::logic_error("qwen4: a verify call takes at most kVerifyRows rows");
    const bool profiling = prof_on && (!verify || prof_verify);
    const bool dsplit = small && !dumping && !profiling, psplit = !small;
    const bool fast_verify = (dsplit || (verify && !dumping && !profiling));
    const bool prefill_split = psplit && !verify;
    if (verify) {
        for (auto& p : ples) p->mark();
        if (before_commit || !dsplit) {
            for (auto& p : ples) p->prepare(tokens, M);
        }
    } else if (!dsplit && !psplit) {
        for (auto& p : ples) p->prepare(tokens, M);
    }
    const bool late_ple = dsplit && !(verify && before_commit);   // run PLE gather after layer 0 is committed to the GPU
    bool ple_ready = !psplit || ples.empty() || verify;

    const bool serial_dec = (small && !profiling);
    const MTLDispatchType enc_type = serial_dec ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
    auto new_cb = [&]() {
        return (id<MTLCommandBuffer>)(fast_verify ? ctx.new_unretained_command_buffer() : ctx.new_command_buffer());
    };
    // enc: the open encoder (nil once ended); committed: this chunk's command buffers committed so far, in order. If
    // anything below throws, the open encoder is ended and the committed command buffers are waited for (the caller
    // then resets the model: the state is part-way through the call).
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<id<MTLCommandBuffer>> committed;
    auto end_enc = [&]() {
        [enc endEncoding];
        enc = nil;
    };
    bool first_commit = true;
    auto pre_commit = [&]() {   // before the first commit: the caller's last CPU-side inputs
        if (!first_commit) return;
        first_commit = false;
        if (before_commit) before_commit();
    };
    auto flush = [&]() {   // commit what is encoded and continue in a new command buffer
        end_enc();
        pre_commit();
        [cb commit];
        committed.push_back(cb);
        cb = new_cb();
        enc = [cb computeCommandEncoderWithDispatchType:enc_type];
    };
    // MOMETAL_QWEN4_PROFILE (debug): each stage in its own command buffer; cut(k) adds the GPU time since the last cut to
    // prof_ms[k] (printed by forward()).
    auto cut = [&](int k) {
        if (!profiling) return;
        end_enc();
        pre_commit();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 forward (profile)");
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        prof_ms[k] += ms;
        if (gpu_ms != nullptr) *gpu_ms += ms;
        cb = new_cb();
        enc = [cb computeCommandEncoderWithDispatchType:enc_type];
    };
    OnUnwind unwind([&]() {
        if (enc != nil) end_enc();
        for (id<MTLCommandBuffer> c : committed) [c waitUntilCompleted];
    });
    const int throw_at = test_throw_layer();
    cb = new_cb();
    enc = [cb computeCommandEncoderWithDispatchType:enc_type];
    // Copies activation `kind` of layer li (M rows, as 32-bit words) into the dump buffer, then a barrier.
    auto dump_act = [&](size_t li, int kind, id src) {
        const int s = dumping ? dump.slot[li] : -1;
        if (s < 0) return;
        br.encode_copy_f32(enc, src, 0, dump.act, dump.offset(s, kind, M, dims),
                           static_cast<uint32_t>(dump.row_bytes(kind, dims) * M / 4u));
        q4m::barrier(enc);
    };
    uint32_t gdn_flush_keep = 0u;
    bool ple_flush = false;
    if (mtp.commit) {
        if (small) {
            // Fuse the previous verify's GDN tape replay directly into each recurrent layer's q4d_gdn_core dispatch
            // (zero extra ssm read/write pass), and run each PLE layer's keep right before its encode.
            gdn_flush_keep = mtp.keep;
            ple_flush = (mtp.keep < mtp.vM);
            mtp.commit = false;
        } else {
            encode_commit(enc);
            q4m::barrier(enc);
            cut(kProfCommit);
        }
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
                ples[static_cast<size_t>(L.ple)]->prepare(tokens, M);
            }
            flush_inject();
            if (ple_flush) ples[static_cast<size_t>(L.ple)]->encode_keep(enc);
            ples[static_cast<size_t>(L.ple)]->encode(enc, h, M);
            q4m::barrier(enc);
            cut(kProfPle);
        }
        if (inject_pending) hc.encode_inject_mix(enc, L.attn_hc, h, y, x, inject, M);
        else                hc.encode_mix(enc, L.attn_hc, h, x, inject, M);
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
        const bool br_inj = (M <= q4m::Branches::kDecodeRows) && !br_edit;
        if (L.attn) {
            const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
            if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
            br.encode_attn(enc, L.at, kc, x, y, M, static_cast<uint32_t>(pos), br_inj ? h : nil,
                           br_inj ? inject : nil, buf_kv_pt, chunk_rope);
        } else {
            q4m::GdnVerify* gv_ptr = (verify || gdn_flush_keep > 0u) ? &mtp.gv[static_cast<size_t>(st.state)] : nullptr;
            br.encode_gdn(enc, L.gdn, gdn[static_cast<size_t>(st.state)], x, y, M, br_inj ? h : nil, br_inj ? inject : nil,
                          verify ? gv_ptr : nullptr, gdn_flush_keep, gdn_flush_keep ? gv_ptr : nullptr);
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
            hc.encode_mix(enc, L.mlp_hc, h, x, inject, M);
        }
        q4m::barrier(enc);
        cut(kProfMix);
        if (st.is_final_pass) dump_act(li, 3, x);
        const bool need_h_now = st.save_s0 || st.save_sprev || st.apply_loop_cd;
        const bool mlp_edit = edit.has_moe(li);
        if (small && moe.encode_inject(enc, L.moe, x, y, h, inject, M)) {   // the MoE adds its output into h
            q4m::barrier(enc);
            if (mlp_edit) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], y, h, inject, M);
                q4m::barrier(enc);
            }
            cut(kProfMoe);
            if (st.is_final_pass) dump_act(li, 4, y);
        } else {
            moe.encode(enc, L.moe, x, y, M);
            q4m::barrier(enc);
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
        br.encode_head_argmax_rows(enc, lm_head, x, mtp.vlogits, mtp.vargmax, M, write_vlogits);
        if (do_compact) {
            q4m::barrier(enc);
            compactor.encode_from_argmax(enc, mtp.vlogits, mtp.vargmax, M, compact_sampler);
        }
    } else {
        const int df_last_slot = (df.on && df_cap_n > 0u)
                                     ? df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1)
                                     : -1;
        if (df_last_slot >= 0) {
            hc.encode_final(enc, final_hc, h, x, M);
            q4m::barrier(enc);
            encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_last_slot));
            if (last) br.encode_head_argmax(enc, lm_head, x, size_t(M - 1u) * D * 2u, logits, argmax, 0, 0, skip_logits_next);
        } else if (last) {   // the final mixer on the last row, then the LM head (no final norm)
            id hl = h;
            if (M > 1u) {
                br.encode_copy_f32(enc, h, size_t(M - 1u) * HC * D * 4u, h_last, 0, HC * D);
                q4m::barrier(enc);
                hl = h_last;
            }
            hc.encode_final(enc, final_hc, hl, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax, 0, 0, skip_logits_next);
        }
    }
    if (mtp.on) {
        if (profiling) {
            cut(kProfHead);
        } else if (serial_dec) {
            // Overlap independent MTP stages (copy+embed, rms_e+rms_h, fc_e+fc_h) in a concurrent encoder.
            end_enc();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        } else {
            q4m::barrier(enc);
        }
        encode_mtp_sync(enc, tokens, M, static_cast<uint32_t>(pos), last, verify, h,
                        vis_ptrs, pos3d_buf, pos3d_off, pos3d_host, static_cast<uint32_t>(pos));
    } else if (df.on && !verify && df_cap_n > 0u) {
        if (profiling) {
            cut(kProfHead);
        } else if (serial_dec) {
            end_enc();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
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
    end_enc();
    pre_commit();
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    [cb commit];
    committed.push_back(cb);
    if (dsplit || verify) {
        mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
    } else {
        mi::CompletionSync::wait(cb, /*low_latency_spin=*/false);
    }
    for (id<MTLCommandBuffer> c : committed) MetalContext::check_command_buffer(c, "qwen4 forward");
    if (gpu_ms != nullptr) {
        if (fast_verify) {   // decode / verify: the span from the first start to the last end
            *gpu_ms += q4m::cb_span_ms(committed.front(), cb);
        } else {        // prefill: the sum of the command buffers' GPU times
            for (id<MTLCommandBuffer> c : committed) *gpu_ms += q4m::cb_gpu_ms(c);
        }
    }
    if (profiling) prof_ms[(mtp.on || (df.on && !verify && df_cap_n > 0u)) ? kProfMtp : kProfHead] += q4m::cb_gpu_ms(cb);
    mtp_after(last, verify);
    if (dumping) dump_files(tokens, M);
  }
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
    const size_t arg_rows = std::max<size_t>(M, size_t(dims.max_rows) * (ane ? (ane->has_out() ? 3u : 2u) : 1u));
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

// Two chunks in flight, A (tokens[0, MA)) and B (tokens[MA, MA + MB)), each in its own slot of the ANE planes and its own
// activations. The ANE runs every layer's input projections (including QSA index_qk_proj on attention layers) and fused
// shared_expert MLP (overlapping GPU routed-only MoE); the GPU runs the rest, one command buffer per chunk and layer.
void Qwen4Model::Impl::run_pair(const int* tokens, uint32_t MA, uint32_t MB, bool last, double* gpu_ms,
                                const float* const* vis_ptrs, const int* pos3d_host,
                                id pos3d_buf, size_t pos3d_off, int end_rope_delta) {
  @autoreleasepool {
    q4m::AneProj& A = *ane;
    const uint32_t D = dims.D, HC = dims.HC;
    const bool dumping = !dump.dir.empty();
    const size_t V = static_cast<size_t>(info.vocab_size);
    const uint32_t Mc[2] = {MA, MB};
    const int* tk[2] = {tokens, tokens + MA};
    const float* const* vp[2] = {vis_ptrs, vis_ptrs ? (vis_ptrs + MA) : nullptr};
    const uint32_t pc[2] = {static_cast<uint32_t>(pos), static_cast<uint32_t>(pos) + MA};
    const q4m::RopeArgs rc[2] = {
        make_rope_args(pc[0], static_cast<int32_t>(rope_delta), pos3d_buf, pos3d_off,
                       pos3d_host, static_cast<uint32_t>(pos)),
        make_rope_args(pc[1], static_cast<int32_t>(rope_delta), pos3d_buf,
                       pos3d_buf != nil ? (pos3d_off + static_cast<size_t>(MA) * 3u * sizeof(int)) : 0u,
                       pos3d_host, static_cast<uint32_t>(pos))
    };
    const uint32_t R = static_cast<uint32_t>(A.rows());
    const int nsub[2] = {static_cast<int>(ceil_div_u(MA, R)), static_cast<int>(ceil_div_u(MB, R))};
    id hs[2] = {h, h1}, xs[2] = {x, x1}, ys[2] = {y, y1}, injs[2] = {inject, inject1}, es[2] = {e, e1};
    id h_anchors[2] = {h_anchor, h_anchor1}, h_sprevs[2] = {h_sprev, h_sprev1}, h_s0s[2] = {h_s0, h_s01};
    const uint32_t VD = bd.Hv * bd.Dv, C = bd.C(), QD = bd.Hq * bd.Dh, KVD = bd.Hkv * bd.Dh;
    if (dumping) dump_alloc(MA + MB);
    for (int c = 0; c < 2; ++c) {
        embed.gather_f32(tk[c], static_cast<int>(Mc[c]), static_cast<float*>([(id<MTLBuffer>)es[c] contents]));
        scatter_vision_embeds(es[c], vp[c], Mc[c], D);
    }
    mtp.note(tokens, MA + MB);
    df.note(tokens, MA + MB);

    uint64_t ane_wait[2] = {0, 0};
    std::vector<id<MTLCommandBuffer>> cbs;
    const bool has_sh = A.has_sh();
    const uint32_t idx_dim = (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID;
    const bool has_idx = bd.qsa && A.plane_channels(q4m::AneProj::OUT_ATTN) == 2u * QD + 2u * KVD + idx_dim;
    size_t committed = 0, release = 0;
    for (size_t si = 0; si < exec_steps.size(); ++si)
        if (layers[exec_steps[si].layer_idx].ple >= 0) release = std::max(release, 2 * si);
    auto commit = [&](id<MTLCommandBuffer> cb) {
        cbs.push_back(cb);
        if (cbs.size() <= release) return;
        for (; committed < cbs.size(); ++committed) [cbs[committed] commit];
    };
    // The open encoder (nil once ended). If anything below throws, it is ended, the committed command buffers are waited
    // for (they only wait on ANE work whose input an earlier committed one signals), and the ANE work queued by the
    // uncommitted ones is released and run out (AneProj::abandon), so nothing of this call is left in flight; the caller
    // then resets the model.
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
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        for (size_t i = 0; i < committed; ++i) {
            while (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError) A.release_waits();
            [cbs[i] waitUntilCompleted];
        }
        A.abandon();
    });
    const int throw_at = test_throw_layer();
    // Chunk c's half [M, ch] -> plane [ch][token] in sub-blocks of R tokens; then the ANE pack runs once GPU signals.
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
    // Channels [ch0, ch0 + n) of chunk c's output plane -> float32 rows [M, n].
    auto from_plane = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, true, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst, size_t(m0) * n * 4u, n, n,
                                rows);
        }
    };
    // Channels [ch0, ch0 + n) of chunk c's output plane -> half rows [M, n] at dst_off.
    auto from_plane_h = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst,
                            size_t dst_off) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst,
                                dst_off + size_t(m0) * n * 2u, n, n, rows);
        }
    };
    uint32_t df_cap_src0[2] = {0u, 0u}, df_cap_dst0[2] = {0u, 0u}, df_cap_n[2] = {0u, 0u};
    uint32_t df_total_cap = 0u, df_first_pos = 0u;
    if (df.on) {
        for (int c = 0; c < 2; ++c) {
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
    // ExecStep si's loop pre-hooks, PLE (if any) and attention mixer for chunk c: x = its input projections' input.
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

    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        for (int c = 0; c < 2; ++c) {
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            if (c == 0 && mtp.commit) {   // the last verify call's kept rows, before anything reads the recurrent or PLE state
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
            if (edit.has_branch(li)) {
                encode_edit(enc, edit.br_slot[li], edit.br_s[li], ys[c], nil, nil, Mc[c]);
                q4m::barrier(enc);
            }
            hc.encode_inject_mix(enc, L.mlp_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);   // h += inject y, then the mixer
            q4m::barrier(enc);
            if (has_sh && Mc[c] >= q4m::Moe::kRoutedMinRows) {
                to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(li), q4m::AneProj::PACK_SH);
                enc = new_enc(cb);
                moe.encode_routed(enc, L.moe, xs[c], Mc[c]);
                end_enc();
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
            commit(cb);
        }
    }
    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        const size_t row_bytes = size_t(HC) * D * 4u;
        if (dumping) {   // logits and argmax of every row, as run_chunk does
            const uint32_t r0 = dump.first_kept(MA + MB);
            for (int c = 0; c < 2; ++c) {
                for (uint32_t r = 0; r < Mc[c]; ++r) {
                    const size_t o = size_t(c ? MA : 0u) + r, lrow = o >= r0 ? o - r0 : dump.logit_rows - 1u;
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
                for (int c = 0; c < 2; ++c) {
                    if (df_cap_n[c] == 0u) continue;
                    hc.encode_final(enc, final_hc, hs[c], xs[c], Mc[c]);
                    q4m::barrier(enc);
                    encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_last_slot));
                    q4m::barrier(enc);
                }
            }
        }
        if (last) {
            br.encode_copy_f32(enc, h1, size_t(MB - 1u) * row_bytes, h_last, 0, HC * D);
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
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (tail.status != MTLCommandBufferStatusCompleted && tail.status != MTLCommandBufferStatusError) {
        if (std::chrono::steady_clock::now() > deadline) {
            A.release_waits();
            [tail waitUntilCompleted];
            throw std::runtime_error("qwen4: ANE prefill timed out (an ANE completion never arrived)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    for (id<MTLCommandBuffer> b : cbs) {
        [b waitUntilCompleted];
        MetalContext::check_command_buffer(b, "qwen4 ANE prefill");
    }
    // The command buffers wait on the ANE: count the span from the first start to the last end.
    const double wall_ms = (cbs.back().GPUEndTime - cbs.front().GPUStartTime) * 1000.0;
    if (gpu_ms != nullptr) *gpu_ms += wall_ms;
    static const bool prof = std::getenv("MOMETAL_QWEN4_ANE_PROFILE") != nullptr;
    if (prof) {
        double active = 0.0, gap_sum = 0.0;
        for (size_t i = 0; i < cbs.size(); ++i) {
            active += (cbs[i].GPUEndTime - cbs[i].GPUStartTime) * 1000.0;
            if (i > 0) gap_sum += std::max(0.0, (cbs[i].GPUStartTime - cbs[i - 1].GPUEndTime) * 1000.0);
        }
        std::fprintf(stderr, "[qwen4 ane profile] %u+%u tok: span %.1f ms | gpu_active %.1f ms | pos_gaps %.1f ms\n",
                     MA, MB, wall_ms, active, gap_sum);
    }
    if (const std::string err = A.take_error(); !err.empty()) throw std::runtime_error("qwen4: ANE prefill failed: " + err);
    // The MTP layer on each chunk's rows, on the GPU only, one command buffer per chunk (each reads embeddings the CPU
    // gathers while recording it).
    for (int c = 0; c < 2 && mtp.on; ++c) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        encode_mtp_sync(enc, tk[c], Mc[c], pc[c], c == 1 && last, false, hs[c],
                        vp[c], rc[c].pos3d, rc[c].pos3d_off, pos3d_host, static_cast<uint32_t>(pos));
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 MTP prefill");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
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
    mtp_after(last, false);
    if (dumping) dump_files(tokens, MA + MB);
  }
}

// Three chunks (M0, M1, M2) interleaved across two phases per layer: Phase A runs branch_core on GPU and hands core_out
// to ANE L<i>_out; Phase B receives L<i>_out, runs mlp_hc + routed MoE on GPU overlapped with ANE L<i>_sh, then runs
// next-layer attn_hc and hands x to ANE L<i+1>_in. The 3-slot schedule keeps branch_core and PLE strictly in causal order
// (0 -> 1 -> 2) while giving every L_in and L_out pack a full (Phase B + Phase A) GPU shadow.
void Qwen4Model::Impl::run_triple(const int* tokens, uint32_t M0, uint32_t M1, uint32_t M2, bool last, double* gpu_ms,
                                  const float* const* vis_ptrs, const int* pos3d_host,
                                  id pos3d_buf, size_t pos3d_off, int end_rope_delta) {
  @autoreleasepool {
    q4m::AneProj& A = *ane;
    const uint32_t R = static_cast<uint32_t>(A.rows());
    const uint32_t D = dims.D, HC = dims.HC, V = static_cast<uint32_t>(info.vocab_size);
    const bool dumping = !dump.dir.empty();
    const uint32_t Mc[3] = {M0, M1, M2};
    const uint32_t pc[3] = {static_cast<uint32_t>(pos), static_cast<uint32_t>(pos) + M0, static_cast<uint32_t>(pos) + M0 + M1};
    const int* tk[3] = {tokens, tokens + M0, tokens + M0 + M1};
    const float* const* vp[3] = {vis_ptrs, vis_ptrs ? (vis_ptrs + M0) : nullptr, vis_ptrs ? (vis_ptrs + M0 + M1) : nullptr};
    const q4m::RopeArgs rc[3] = {
        make_rope_args(pc[0], static_cast<int32_t>(rope_delta), pos3d_buf, pos3d_off,
                       pos3d_host, static_cast<uint32_t>(pos)),
        make_rope_args(pc[1], static_cast<int32_t>(rope_delta), pos3d_buf,
                       pos3d_buf != nil ? (pos3d_off + static_cast<size_t>(M0) * 3u * sizeof(int)) : 0u,
                       pos3d_host, static_cast<uint32_t>(pos)),
        make_rope_args(pc[2], static_cast<int32_t>(rope_delta), pos3d_buf,
                       pos3d_buf != nil ? (pos3d_off + static_cast<size_t>(M0 + M1) * 3u * sizeof(int)) : 0u,
                       pos3d_host, static_cast<uint32_t>(pos))
    };
    const int nsub[3] = {static_cast<int>((M0 + R - 1u) / R), static_cast<int>((M1 + R - 1u) / R), static_cast<int>((M2 + R - 1u) / R)};
    id hs[3] = {h, h1, h2}, xs[3] = {x, x1, x2}, ys[3] = {y, y1, y2}, injs[3] = {inject, inject1, inject2}, es[3] = {e, e1, e2};
    id h_anchors[3] = {h_anchor, h_anchor1, h_anchor2}, h_sprevs[3] = {h_sprev, h_sprev1, h_sprev2}, h_s0s[3] = {h_s0, h_s01, h_s02};
    const uint32_t VD = bd.Hv * bd.Dv, C = bd.C(), QD = bd.Hq * bd.Dh, KVD = bd.Hkv * bd.Dh;
    const uint32_t out_in = VD;
    if (dumping) dump_alloc(M0 + M1 + M2);
    for (int c = 0; c < 3; ++c) {
        embed.gather_f32(tk[c], static_cast<int>(Mc[c]), static_cast<float*>([(id<MTLBuffer>)es[c] contents]));
        scatter_vision_embeds(es[c], vp[c], Mc[c], D);
    }
    mtp.note(tokens, M0 + M1 + M2);
    df.note(tokens, M0 + M1 + M2);

    uint64_t ane_wait[3] = {0, 0, 0};
    std::vector<id<MTLCommandBuffer>> cbs;
    std::vector<int> cb_kind;   // 0=pro/epi, 1=phase_a, 2=phase_b
    const bool has_sh = A.has_sh();
    const uint32_t idx_dim = (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID;
    const bool has_idx = bd.qsa && A.plane_channels(q4m::AneProj::OUT_ATTN) == 2u * QD + 2u * KVD + idx_dim;
    size_t committed = 0;
    auto commit = [&](id<MTLCommandBuffer> cb, int kind = 0) {
        cbs.push_back(cb);
        cb_kind.push_back(kind);
        [cb commit];
        ++committed;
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
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        for (size_t i = 0; i < committed; ++i) {
            while (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError) A.release_waits();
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
        for (int c = 0; c < 3; ++c) {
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
        to_ane(cb, enc, c, br.core_out(), out_in, q4m::AneProj::IN_OUT, static_cast<int>(li), q4m::AneProj::PACK_OUT);
        commit(cb, 1);
    };
    auto phase_b = [&](size_t si, int c) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        from_plane(enc, c, q4m::AneProj::OUT_D, 0, D, ys[c]);
        q4m::barrier(enc);
        if (edit.has_branch(li)) {
            encode_edit(enc, edit.br_slot[li], edit.br_s[li], ys[c], nil, nil, Mc[c]);
            q4m::barrier(enc);
        }
        hc.encode_inject_mix(enc, L.mlp_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);
        q4m::barrier(enc);
        if (has_sh && Mc[c] >= q4m::Moe::kRoutedMinRows) {
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(li), q4m::AneProj::PACK_SH);
            enc = new_enc(cb);
            moe.encode_routed(enc, L.moe, xs[c], Mc[c]);
            end_enc();
            commit(cb, 2);
            cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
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
        commit(cb, 2);
    };

    for (int c = 0; c < 3; ++c) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        if (c == 0 && mtp.commit) {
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
    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        const size_t row_bytes = size_t(HC) * D * 4u;
        if (dumping) {
            const uint32_t r0 = dump.first_kept(M0 + M1 + M2);
            const uint32_t base_o[3] = {0u, M0, M0 + M1};
            for (int c = 0; c < 3; ++c) {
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
                for (int c = 0; c < 3; ++c) {
                    if (df_cap_n[c] == 0u) continue;
                    hc.encode_final(enc, final_hc, hs[c], xs[c], Mc[c]);
                    q4m::barrier(enc);
                    encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_last_slot));
                    q4m::barrier(enc);
                }
            }
        }
        if (last) {
            br.encode_copy_f32(enc, h2, size_t(M2 - 1u) * row_bytes, h_last, 0, HC * D);
            q4m::barrier(enc);
            hc.encode_final(enc, final_hc, h_last, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax);
        }
        end_enc();
        commit(cb);
    }
    id<MTLCommandBuffer> tail = cbs.back();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (tail.status != MTLCommandBufferStatusCompleted && tail.status != MTLCommandBufferStatusError) {
        if (std::chrono::steady_clock::now() > deadline) {
            A.release_waits();
            [tail waitUntilCompleted];
            throw std::runtime_error("qwen4: ANE prefill timed out (an ANE completion never arrived)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    for (id<MTLCommandBuffer> b : cbs) {
        [b waitUntilCompleted];
        MetalContext::check_command_buffer(b, "qwen4 ANE prefill");
    }
    const double wall_ms = (cbs.back().GPUEndTime - cbs.front().GPUStartTime) * 1000.0;
    if (gpu_ms != nullptr) *gpu_ms += wall_ms;
    static const char* prof_env = std::getenv("MOMETAL_QWEN4_ANE_PROFILE");
    if (prof_env != nullptr) {
        const bool verbose = std::string(prof_env) == "2";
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
        std::fprintf(stderr,
                     "[qwen4 ane profile] %u+%u+%u tok: span %.1f ms | gpu_active %.1f (A %.1f B %.1f) | gaps %.1f (A %.1f B %.1f)\n",
                     M0, M1, M2, wall_ms, active, a_ms, b_ms, gap_sum, a_gap, b_gap);
    }
    if (const std::string err = A.take_error(); !err.empty()) throw std::runtime_error("qwen4: ANE prefill failed: " + err);
    for (int c = 0; c < 3 && mtp.on; ++c) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        encode_mtp_sync(enc, tk[c], Mc[c], pc[c], c == 2 && last, false, hs[c],
                        vp[c], rc[c].pos3d, rc[c].pos3d_off, pos3d_host, static_cast<uint32_t>(pos));
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 MTP prefill");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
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
    mtp_after(last, false);
    if (dumping) dump_files(tokens, M0 + M1 + M2);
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

const float* Qwen4Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    Impl& I = *impl_;
    if (tokens == nullptr || n_tokens <= 0) throw std::invalid_argument("qwen4: forward needs at least one token");
    if (static_cast<int64_t>(I.pos) + n_tokens > I.ctx_limit)
        throw std::runtime_error("qwen4: the context would reach " + std::to_string(I.pos + n_tokens) + " tokens; the limit is " +
                                 std::to_string(I.ctx_limit) + " (max_seq_len)");
    for (int i = 0; i < n_tokens; ++i)
        if (tokens[i] < 0 || tokens[i] >= I.info.vocab_size)
            throw std::invalid_argument("qwen4: token id " + std::to_string(tokens[i]) + " outside the vocabulary");
    // Debug hook: with MOMETAL_QWEN4_DUMP=<existing directory>, every forward call also runs the final mixer and the LM head
    // on each of its positions and writes <dir>/f<k>_tokens.i32 (its input ids), <dir>/f<k>_argmax.i32 (the argmax of
    // every position) and <dir>/f<k>_logits.f32 (the logits of the last MOMETAL_QWEN4_DUMP_LAST positions, default 64),
    // k counting the calls dumped since the last reset() (0 for a prefill right after it). MOMETAL_QWEN4_DUMP_LAYERS=all
    // (or a list such as 0,3,39) adds h after each selected layer and the inputs and outputs of its branch and MoE. See
    // dump_files(). The extra work makes these calls slower; outputs and state are unchanged.
    const char* dump_dir = std::getenv("MOMETAL_QWEN4_DUMP");
    I.dump.dir = (dump_dir != nullptr) ? dump_dir : "";
    if (!I.dump.dir.empty()) {
        const char* last = std::getenv("MOMETAL_QWEN4_DUMP_LAST");
        I.dump.keep = last != nullptr ? static_cast<uint32_t>(std::max(0, std::atoi(last))) : 64u;
        // MOMETAL_QWEN4_DUMP_LAYERS: "all", or a comma-separated list of layer indices.
        I.dump.slot.assign(I.layers.size(), -1);
        I.dump.n_slots = 0;
        if (const char* lay = std::getenv("MOMETAL_QWEN4_DUMP_LAYERS"); lay != nullptr && *lay != 0) {
            const std::string spec = lay;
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
    // MOMETAL_QWEN4_CHUNK=<n> (debug): prefill in chunks of at most n tokens instead of max_rows (2048).
    int chunk = static_cast<int>(I.dims.max_rows);
    if (const char* c = std::getenv("MOMETAL_QWEN4_CHUNK"); c != nullptr && std::atoi(c) > 0) chunk = std::min(chunk, std::atoi(c));
    double gpu_ms = 0.0;
    I.prefill_cancelled = false;
    const int old_pos = I.pos;
    if (I.df.on) {
        I.flush_df_pending_commit();
        I.df.prefill_keep_from = std::max(0, old_pos + n_tokens - I.df.engine->config().sliding_window);
    }
    const bool mtp_pend_row = I.mtp.on && (I.mtp.pend == 1 || (I.mtp.pend == 2 && tokens[0] != I.mtp.guess));
    const int mtp_start = mtp_pend_row ? (old_pos - 1) : old_pos;
    OnUnwind on_fail([&]() { I.fail_reset(); });
    I.prepare_kv_write(old_pos, n_tokens, /*is_mtp=*/false);
    if (I.mtp.on) I.prepare_kv_write(mtp_start, old_pos + n_tokens - mtp_start, /*is_mtp=*/true);
    static const char* const prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    // With the ANE loaded, prefill runs two chunks at a time (run_pair) while at least ane_min tokens remain; the layer
    // activation dump and the stage profile run on the GPU only.
    const bool use_ane = I.ane != nullptr && !I.loop_ple_in_core && I.dump.n_slots == 0 && !I.prof_on &&
                         std::getenv("MOMETAL_QWEN4_CHUNK") == nullptr;
    int done = 0;
    for (; done < n_tokens;) {
        if (done > 0 && I.prefill_cancel_fn && I.prefill_cancel_fn()) {
            I.prefill_cancelled = true;
            break;
        }
        const int rem = n_tokens - done;
        if (use_ane && I.ane->has_out() && rem > 2 * chunk) {
            const int R = I.ane->rows();
            const int max_sub = std::max(1, chunk / R);
            const int max_c = std::min(chunk, max_sub * R);
            const int triple = std::min(rem, 3 * max_c);
            const int total_sub = (triple + R - 1) / R;
            const int s0 = std::min(max_sub, (total_sub + 2) / 3);
            const int s1 = std::min(max_sub, (total_sub - s0 + 1) / 2);
            const int M0 = std::min(max_c, std::min(triple - 2, s0 * R));
            const int M1 = std::min(max_c, std::min(triple - M0 - 1, s1 * R));
            const int M2 = triple - M0 - M1;
            I.run_triple(tokens + done, static_cast<uint32_t>(M0), static_cast<uint32_t>(M1), static_cast<uint32_t>(M2),
                         done + triple == n_tokens, &gpu_ms);
            I.record_text_pos3d(I.pos, triple, I.rope_delta);
            done += triple;
            I.pos += triple;
            I.dump.call_done = static_cast<uint32_t>(done);
            continue;
        }
        if (use_ane && rem >= I.ane_min) {
            const int pair = std::min(rem, 2 * chunk);
            const int MA = (pair + 1) / 2, MB = pair - MA;
            I.run_pair(tokens + done, static_cast<uint32_t>(MA), static_cast<uint32_t>(MB), done + pair == n_tokens, &gpu_ms);
            I.record_text_pos3d(I.pos, pair, I.rope_delta);
            done += pair;
            I.pos += pair;
            I.dump.call_done = static_cast<uint32_t>(done);
            continue;
        }
        const int M = std::min(rem, chunk);
        I.run_chunk(tokens + done, static_cast<uint32_t>(M), done + M == n_tokens, &gpu_ms);
        I.record_text_pos3d(I.pos, M, I.rope_delta);
        done += M;
        I.pos += M;
        I.dump.call_done = static_cast<uint32_t>(done);
    }
    if (I.prefill_cancelled) {
        if (I.df.on && I.df.kv_len < I.pos) {
            I.df.kv_len = I.pos;
            I.df.ring_valid_from = I.pos;
        }
        if (done > 0) {
            I.push_history(tokens, static_cast<size_t>(done), /*reset_cursor=*/true);
            I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, done, I.rope_delta, I.active_img_sig);
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + done);
            I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
            if (I.mtp.on) {
                const int mtp_done_end = (I.mtp.pend == 2) ? (old_pos + done) : std::max(0, old_pos + done - 1);
                if (mtp_done_end > mtp_start) {
                    I.mtp_pool.commit_tokens(I.mtp_kv_pages, mtp_start, I.token_history.data() + mtp_start,
                                             mtp_done_end - mtp_start, I.rope_delta, I.active_img_sig);
                }
                I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_done_end);
                I.sync_page_table_gpu(true, static_cast<size_t>(std::max(0, mtp_start) >> RadixKvPool::PAGE_SHIFT));
            }
        } else {
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos);
            I.sync_page_table_gpu(false);
            if (I.mtp.on) {
                const int mtp_valid = (I.mtp.pend == 2) ? old_pos : std::max(0, old_pos - 1);
                I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_valid);
                I.sync_page_table_gpu(true);
            }
        }
        if (stats != nullptr) {
            stats->gpu_ms += gpu_ms;
            stats->tokens_processed += done;
        }
        return nullptr;
    }
    I.push_history(tokens, static_cast<size_t>(n_tokens), /*reset_cursor=*/(n_tokens > 1));
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, n_tokens, I.rope_delta, I.active_img_sig);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n_tokens);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (I.mtp.on) {
        const int mtp_end = (I.mtp.pend == 2) ? (old_pos + n_tokens) : std::max(0, old_pos + n_tokens - 1);
        if (mtp_end > mtp_start) {
            I.mtp_pool.commit_tokens(I.mtp_kv_pages, mtp_start, I.token_history.data() + mtp_start,
                                     mtp_end - mtp_start, I.rope_delta, I.active_img_sig);
        }
        I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_end);
        I.sync_page_table_gpu(true, static_cast<size_t>(std::max(0, mtp_start) >> RadixKvPool::PAGE_SHIFT));
    }
    if (I.prof_on) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        std::fprintf(stderr, "[qwen4 profile] %d tokens, GPU ms:", n_tokens);
        for (int k = 0; k < Impl::kProfCount; ++k) std::fprintf(stderr, " %s %.2f", names[k], I.prof_ms[k]);
        std::fprintf(stderr, " | sum %.2f\n", gpu_ms);
    }
    if (!I.dump.dir.empty()) ++I.dump.seq;
    if (out_argmax != nullptr) *out_argmax = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)I.argmax contents]));
    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += n_tokens;
    }
    return static_cast<const float*>([(id<MTLBuffer>)I.logits contents]);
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

EncodedImage Qwen4Model::encode_image_url(const std::string& url) {
    if (!has_vision()) throw std::runtime_error("Model does not have vision tower weights loaded");
    return impl_->vision->encode_url(url);
}

int Qwen4Model::count_image_tokens_url(const std::string& url) const {
    if (!has_vision()) throw std::runtime_error("Model does not have vision tower weights loaded");
    return impl_->vision->count_image_tokens_url(url);
}

const float* Qwen4Model::forward_multimodal(const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
                                            int* out_argmax, StepStats* stats) {
    if (images.empty()) return forward(tokens, n_tokens, out_argmax, stats);
    Impl& I = *impl_;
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

    const uint64_t orig_img_sig = I.active_img_sig;
    auto compute_img_sig = [&](size_t n_imgs) -> uint64_t {
        if (n_imgs == 0u) return orig_img_sig;
        std::vector<uint64_t> all_hashes = I.active_image_hashes;
        all_hashes.reserve(all_hashes.size() + n_imgs);
        for (size_t k = 0; k < n_imgs; ++k) all_hashes.push_back(hash_single_image_q4(images[k]));
        const uint64_t h = RadixKvPool::hash_image_hashes(all_hashes);
        return h ? h : 1ull;
    };

    const char* dump_dir = std::getenv("MOMETAL_QWEN4_DUMP");
    I.dump.dir = (dump_dir != nullptr) ? dump_dir : "";
    if (!I.dump.dir.empty()) {
        const char* last = std::getenv("MOMETAL_QWEN4_DUMP_LAST");
        I.dump.keep = last != nullptr ? static_cast<uint32_t>(std::max(0, std::atoi(last))) : 64u;
        I.dump.slot.assign(I.layers.size(), -1);
        I.dump.n_slots = 0;
        if (const char* lay = std::getenv("MOMETAL_QWEN4_DUMP_LAYERS"); lay != nullptr && *lay != 0) {
            const std::string spec = lay;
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
    if (const char* c = std::getenv("MOMETAL_QWEN4_CHUNK"); c != nullptr && std::atoi(c) > 0) chunk = std::min(chunk, std::atoi(c));
    double gpu_ms = 0.0;
    I.prefill_cancelled = false;
    const int old_pos = I.pos;
    if (I.df.on) {
        I.flush_df_pending_commit();
        I.df.prefill_keep_from = std::max(0, old_pos + n_tokens - I.df.engine->config().sliding_window);
    }
    const bool mtp_pend_row = I.mtp.on && (I.mtp.pend == 1 || (I.mtp.pend == 2 && tokens[0] != I.mtp.guess));
    const int mtp_start = mtp_pend_row ? (old_pos - 1) : old_pos;
    OnUnwind on_fail([&]() { I.fail_reset(); });
    I.prepare_kv_write(old_pos, n_tokens, /*is_mtp=*/false);
    if (I.mtp.on) I.prepare_kv_write(mtp_start, old_pos + n_tokens - mtp_start, /*is_mtp=*/true);
    static const char* const prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);

    const bool use_ane = I.ane != nullptr && !I.loop_ple_in_core && I.dump.n_slots == 0 && !I.prof_on &&
                         std::getenv("MOMETAL_QWEN4_CHUNK") == nullptr;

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
        if (m_cand <= 0 || done + m_cand >= n_tokens) return m_cand;
        if (all_vis_ptrs[static_cast<size_t>(done + m_cand)] == nullptr ||
            all_vis_ptrs[static_cast<size_t>(done + m_cand - 1)] == nullptr) return m_cand;
        int cut = done + m_cand - 1;
        while (cut > done && all_vis_ptrs[static_cast<size_t>(cut - 1)] != nullptr) --cut;
        return (cut > done) ? (cut - done) : m_cand;
    };

    for (; done < n_tokens;) {
        const bool in_image_span = (done > 0 && all_vis_ptrs[static_cast<size_t>(done)] != nullptr &&
                                    all_vis_ptrs[static_cast<size_t>(done - 1)] != nullptr);
        if (done > 0 && !in_image_span && I.prefill_cancel_fn && I.prefill_cancel_fn()) {
            I.prefill_cancelled = true;
            break;
        }
        const int rem = n_tokens - done;
        if (use_ane && I.ane->has_out() && rem > 2 * chunk) {
            const int R = I.ane->rows();
            const int max_sub = std::max(1, chunk / R);
            const int max_c = std::min(chunk, max_sub * R);
            const int triple = align_end_outside_image(std::min(rem, 3 * max_c));
            if (triple > 2 * chunk) {
                const int total_sub = (triple + R - 1) / R;
                const int s0 = std::min(max_sub, (total_sub + 2) / 3);
                const int s1 = std::min(max_sub, (total_sub - s0 + 1) / 2);
                const int M0 = std::min(max_c, std::min(triple - 2, s0 * R));
                const int M1 = std::min(max_c, std::min(triple - M0 - 1, s1 * R));
                const int M2 = triple - M0 - M1;
                if (M0 > 0 && M1 > 0 && M2 > 0 && M2 <= chunk) {
                    const int* p3d = all_pos3d.data() + static_cast<size_t>(done) * 3u;
                    std::memcpy(ensure_mrope_buf(triple), p3d, static_cast<size_t>(triple) * 3u * sizeof(int));
                    const int chunk_end_delta = (done + triple < n_tokens)
                        ? (all_pos3d[static_cast<size_t>(done + triple) * 3u + 0u] - (I.pos + triple))
                        : (cur_rope - (I.pos + triple));
                    I.run_triple(tokens + done, static_cast<uint32_t>(M0), static_cast<uint32_t>(M1), static_cast<uint32_t>(M2),
                                 done + triple == n_tokens, &gpu_ms,
                                 all_vis_ptrs.data() + done, p3d, I.buf_mrope_pos, 3u * sizeof(int), chunk_end_delta);
                    I.record_mrope_pos3d(I.pos, triple, p3d);
                    done += triple;
                    I.pos += triple;
                    I.rope_delta = chunk_end_delta;
                    I.dump.call_done = static_cast<uint32_t>(done);
                    continue;
                }
            }
        }
        if (use_ane && rem >= I.ane_min) {
            const int pair = align_end_outside_image(std::min(rem, 2 * chunk));
            if (pair >= I.ane_min) {
                const int MA = (pair + 1) / 2, MB = pair - MA;
                const int* p3d = all_pos3d.data() + static_cast<size_t>(done) * 3u;
                std::memcpy(ensure_mrope_buf(pair), p3d, static_cast<size_t>(pair) * 3u * sizeof(int));
                const int chunk_end_delta = (done + pair < n_tokens)
                    ? (all_pos3d[static_cast<size_t>(done + pair) * 3u + 0u] - (I.pos + pair))
                    : (cur_rope - (I.pos + pair));
                I.run_pair(tokens + done, static_cast<uint32_t>(MA), static_cast<uint32_t>(MB), done + pair == n_tokens, &gpu_ms,
                           all_vis_ptrs.data() + done, p3d, I.buf_mrope_pos, 3u * sizeof(int), chunk_end_delta);
                I.record_mrope_pos3d(I.pos, pair, p3d);
                done += pair;
                I.pos += pair;
                I.rope_delta = chunk_end_delta;
                I.dump.call_done = static_cast<uint32_t>(done);
                continue;
            }
        }
        const int M = align_end_outside_image(std::min(rem, chunk));
        const int* p3d = all_pos3d.data() + static_cast<size_t>(done) * 3u;
        std::memcpy(ensure_mrope_buf(M), p3d, static_cast<size_t>(M) * 3u * sizeof(int));
        const int chunk_end_delta = (done + M < n_tokens)
            ? (all_pos3d[static_cast<size_t>(done + M) * 3u + 0u] - (I.pos + M))
            : (cur_rope - (I.pos + M));
        I.run_chunk(tokens + done, static_cast<uint32_t>(M), done + M == n_tokens, &gpu_ms,
                    /*verify=*/false, nullptr, /*write_vlogits=*/true, nullptr,
                    all_vis_ptrs.data() + done, p3d, I.buf_mrope_pos, 3u * sizeof(int), chunk_end_delta);
        I.record_mrope_pos3d(I.pos, M, p3d);
        done += M;
        I.pos += M;
        I.rope_delta = chunk_end_delta;
        I.dump.call_done = static_cast<uint32_t>(done);
    }

    if (I.prefill_cancelled) {
        size_t done_imgs = 0;
        while (done_imgs < img_end_off.size() && img_end_off[done_imgs] <= done) ++done_imgs;
        I.active_img_sig = compute_img_sig(done_imgs);
        for (size_t k = 0; k < done_imgs; ++k) I.active_image_hashes.push_back(hash_single_image_q4(images[k]));
        if (I.df.on && I.df.kv_len < I.pos) {
            I.df.kv_len = I.pos;
            I.df.ring_valid_from = I.pos;
        }
        if (done > 0) {
            I.push_history(tokens, static_cast<size_t>(done), /*reset_cursor=*/true);
            I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, done, I.rope_delta, I.active_img_sig);
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + done);
            I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
            if (I.mtp.on) {
                const int mtp_done_end = (I.mtp.pend == 2) ? (old_pos + done) : std::max(0, old_pos + done - 1);
                if (mtp_done_end > mtp_start) {
                    I.mtp_pool.commit_tokens(I.mtp_kv_pages, mtp_start, I.token_history.data() + mtp_start,
                                             mtp_done_end - mtp_start, I.rope_delta, I.active_img_sig);
                }
                I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_done_end);
                I.sync_page_table_gpu(true, static_cast<size_t>(std::max(0, mtp_start) >> RadixKvPool::PAGE_SHIFT));
            }
        } else {
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos);
            I.sync_page_table_gpu(false);
            if (I.mtp.on) {
                const int mtp_valid = (I.mtp.pend == 2) ? old_pos : std::max(0, old_pos - 1);
                I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_valid);
                I.sync_page_table_gpu(true);
            }
        }
        if (stats != nullptr) {
            stats->gpu_ms += gpu_ms;
            stats->tokens_processed += done;
        }
        return nullptr;
    }

    I.rope_delta = cur_rope - I.pos;
    I.active_img_sig = compute_img_sig(images.size());
    for (size_t k = 0; k < images.size(); ++k) I.active_image_hashes.push_back(hash_single_image_q4(images[k]));
    I.push_history(tokens, static_cast<size_t>(n_tokens), /*reset_cursor=*/(n_tokens > 1));
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, n_tokens, I.rope_delta, I.active_img_sig);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n_tokens);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (I.mtp.on) {
        const int mtp_end = (I.mtp.pend == 2) ? (old_pos + n_tokens) : std::max(0, old_pos + n_tokens - 1);
        if (mtp_end > mtp_start) {
            I.mtp_pool.commit_tokens(I.mtp_kv_pages, mtp_start, I.token_history.data() + mtp_start,
                                     mtp_end - mtp_start, I.rope_delta, I.active_img_sig);
        }
        I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_end);
        I.sync_page_table_gpu(true, static_cast<size_t>(std::max(0, mtp_start) >> RadixKvPool::PAGE_SHIFT));
    }
    if (I.prof_on) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        std::fprintf(stderr, "[qwen4 profile] %d multimodal tokens, GPU ms:", n_tokens);
        for (int k = 0; k < Impl::kProfCount; ++k) std::fprintf(stderr, " %s %.2f", names[k], I.prof_ms[k]);
        std::fprintf(stderr, " | sum %.2f\n", gpu_ms);
    }
    if (!I.dump.dir.empty()) ++I.dump.seq;
    if (out_argmax != nullptr) *out_argmax = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)I.argmax contents]));
    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += n_tokens;
    }
    return static_cast<const float*>([(id<MTLBuffer>)I.logits contents]);
}



} // namespace mi
