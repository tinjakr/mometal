#include "qwen4_impl.hpp"

namespace mi {

namespace {

bool qwen4_env_no_tree() {
    return options::get_bool(options::OptionId::Qwen4NoTree, false);
}

q4m::TreeParams make_q4_tree_params(const int32_t* parents, uint32_t n_nodes, uint32_t mask_base_pos) {
    q4m::TreeParams tp{};
    if (n_nodes == 0u || n_nodes > 16u) {
        throw std::runtime_error("qwen4 make_tree_params: n_nodes out of range [1..16]");
    }
    tp.is_tree = 1u;
    tp.n_nodes = n_nodes;
    tp.mask_base_pos = mask_base_pos;
    for (uint32_t t = 0u; t < n_nodes; ++t) {
        tp.parent[t] = parents[t];
        tp.gdn_load[t] = -1;
        tp.gdn_save[t] = -1;
        if (parents[t] < 0) {
            tp.depth[t] = 0u;
            tp.mask[t] = (1u << t);
        } else {
            const int32_t p = parents[t];
            if (p >= static_cast<int32_t>(t)) {
                throw std::runtime_error("qwen4 make_tree_params: non-topological parent index");
            }
            tp.depth[t] = tp.depth[p] + 1u;
            tp.mask[t] = tp.mask[p] | (1u << t);
        }
    }
    return tp;
}

void reorder_dag_spine_first(WideDag& dag) {
    const uint32_t M = dag.n_nodes;
    if (M <= 2u || M > 16u) return;

    uint8_t placed[16]{};
    uint16_t order[16]{};
    uint32_t ord_n = 0u;

    int32_t cur = 0;
    while (cur >= 0 && ord_n < M) {
        order[ord_n++] = static_cast<uint16_t>(cur);
        placed[cur] = 1u;
        int32_t next_sp = -1;
        for (uint32_t u = static_cast<uint32_t>(cur) + 1u; u < M; ++u) {
            if (dag.parent[u] == cur && dag.branch_id[u] == 0u) {
                next_sp = static_cast<int32_t>(u);
                break;
            }
        }
        cur = next_sp;
    }
    auto dfs_emit = [&](auto& self, uint32_t node) -> void {
        if (placed[node] || ord_n >= M) return;
        order[ord_n++] = static_cast<uint16_t>(node);
        placed[node] = 1u;
        for (uint32_t c = node + 1u; c < M; ++c) {
            if (!placed[c] && dag.parent[c] == static_cast<int16_t>(node)) {
                self(self, c);
            }
        }
    };
    for (uint32_t u = 0u; u < M; ++u) {
        if (!placed[u]) dfs_emit(dfs_emit, u);
    }
    if (ord_n != M) return;

    bool already_id = true;
    for (uint32_t i = 0u; i < M; ++i) {
        if (order[i] != i) { already_id = false; break; }
    }
    if (already_id) return;

    uint16_t old_to_new[16]{};
    for (uint32_t i = 0u; i < M; ++i) old_to_new[order[i]] = static_cast<uint16_t>(i);

    WideDag reordered;
    reordered.reset(dag.mask_base_pos);
    for (uint32_t i = 0u; i < M; ++i) {
        const uint16_t u = order[i];
        const int16_t np = (dag.parent[u] < 0) ? static_cast<int16_t>(-1)
                                               : static_cast<int16_t>(old_to_new[dag.parent[u]]);
        reordered.add_node(
            dag.token_id[u], np, dag.draft_dist_idx[u],
            dag.branch_id[u], dag.node_priority[u], dag.draft_node_kind[u], dag.wor_rank[u]
        );
    }
    dag = reordered;
}

void dflash_softmax_topW(const LogitCand* sorted, uint32_t n, float temp, float* out_p, int* out_id, int W) {
    for (int i = 0; i < W; ++i) { out_p[i] = 0.0f; out_id[i] = -1; }
    if (!sorted || n == 0u || W <= 0) return;
    const float inv_t = 1.0f / std::max(temp, 1e-4f);
    const float top_s = sorted[0].val;
    float w[32];
    const uint32_t m = std::min(n, 32u);
    float sum = 0.0f;
    for (uint32_t i = 0u; i < m; ++i) {
        float wi = std::exp((sorted[i].val - top_s) * inv_t);
        if (!std::isfinite(wi) || wi < 0.0f) wi = 0.0f;
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0f)) {
        out_p[0] = 1.0f;
        out_id[0] = static_cast<int>(sorted[0].id);
        return;
    }
    const float inv_s = 1.0f / sum;
    for (uint32_t i = 0u; i < m && i < static_cast<uint32_t>(W); ++i) {
        out_p[i] = w[i] * inv_s;
        out_id[i] = static_cast<int>(sorted[i].id);
    }
}

}  // namespace

void Qwen4Model::set_dflash_tree_enabled(bool enabled) noexcept {
    impl_->verify.tree_enabled = enabled;
}

bool Qwen4Model::dflash_tree_enabled() const noexcept {
    return impl_->verify.tree_enabled;
}

void Qwen4Model::Impl::encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off,
                                         uint32_t dst_row_off, uint32_t n_rows, uint32_t slot_idx) const {
    df.engine->encode_capture(enc, df.pso.capture_f16, src_f16, df.buf_capture, src_row_off, dst_row_off, n_rows, slot_idx);
}

void Qwen4Model::Impl::encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off,
                                                uint32_t n_rows, uint32_t pos_start,
                                                int32_t rope_offset_override) const {
    if (n_rows == 0u) return;
    const DFlashContextCommitBuffers b{
        df.buf_capture, df.buf_sk_part, df.buf_q, nil, df.buf_x,
        df.buf_k, df.buf_v, df.buf_k, df.buf_v, &df.k_cache, &df.v_cache,
        Df::kCtxChunk, df.fc_sk, /*prefer_batched_kv_fused=*/true
    };
    const int32_t eff_rope = (rope_offset_override == INT32_MIN) ? static_cast<int32_t>(rope_delta) : rope_offset_override;
    df.engine->encode_context_commit(enc, df.pso, df.lin_exec, b, cap_row_off, n_rows, pos_start, eff_rope);
}

void Qwen4Model::Impl::encode_df_context_commit_mrope(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off,
                                                      uint32_t n_rows, uint32_t pos_start,
                                                      const int* pos3d_cap, int end_rope_delta) const {
    if (n_rows == 0u) return;
    const DFlashContextCommitBuffers b{
        df.buf_capture, df.buf_sk_part, df.buf_q, nil, df.buf_x,
        df.buf_k, df.buf_v, df.buf_k, df.buf_v, &df.k_cache, &df.v_cache,
        Df::kCtxChunk, df.fc_sk, /*prefer_batched_kv_fused=*/true
    };
    df.engine->encode_context_commit_mrope(enc, df.pso, df.lin_exec, b, cap_row_off, n_rows, pos_start,
                                           pos3d_cap, end_rope_delta, static_cast<int32_t>(rope_delta));
}

void Qwen4Model::Impl::flush_df_pending_commit() {
    if (!df.on || df.pending_commit <= 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 DFlash context flush");
    }
    df.kv_len = df.pending_pos + df.pending_commit;
    df.pending_commit = 0;
}

void Qwen4Model::Impl::encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler,
                                            bool run_cand_select) {
    const DFlashConfig& c = df.engine->config();
    const uint32_t B = static_cast<uint32_t>(c.block_size);
    const uint32_t P = B - 1u;
    const uint32_t Hq = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);

    // 0. Commit deferred captured context rows from the previous round into DFlash's KV ring.
    if (df.pending_commit > 0) {
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        df.kv_len = df.pending_pos + df.pending_commit;
        df.pending_commit = 0;
    }

    // 1-2. DFlash decoder layers + selector hidden_proj (buf_h already populated on CPU by embed.gather_f32).
    const int valid_ctx = std::max(0, df.kv_len - df.ring_valid_from);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, c.sliding_window));
    uint32_t num_splits = q4m::choose_splits(
        eff_ctx + B, B, Hq, Hkv, Dh, static_cast<uint32_t>(std::max(1, ctx.estimated_gpu_cores())),
        ctx.estimated_bandwidth_gbs(), Df::kMaxSplitSlots, 16u, 16u, 32u);
    num_splits = std::clamp(num_splits, 1u, std::min(Df::kMaxSplitSlots / (B * Hq), std::max(1u, (eff_ctx + B + 31u) / 32u)));
    const DFlashDraftCoreBuffers db{
        df.buf_h, df.buf_x, df.buf_x2, df.buf_dyn, df.buf_q, df.buf_k, df.buf_v,
        df.buf_q_h, df.buf_kn, df.buf_vn, df.buf_attn_out, df.buf_split_o, df.buf_split_lse,
        df.buf_o, df.buf_mlp_mid, df.buf_sk_part, df.buf_sel_h, df.buf_dummy,
        &df.k_cache, &df.v_cache
    };
    df.engine->encode_draft_core(enc, df.pso, df.lin_exec, db,
                                 static_cast<uint32_t>(start_pos), static_cast<uint32_t>(df.kv_len),
                                 static_cast<uint32_t>(std::max(0, df.ring_valid_from)),
                                 static_cast<int32_t>(rope_delta), num_splits, df.down_sk);

    // 3. BitScreen (or Q4 MMA) lm_head top-K + GPU candidate selector.
    const bool small_v = df.use_small();
    const bool run_bs = df.bs && df.bs_head.ready() && (df.bs_mode == 2 || !small_v);
    if (run_bs) {
        const bool small_bs = (df.bs_mode == 2) && df.use_bs_small();
        df.bs_head.encode_topk(enc, df.buf_x,
                               lm_head.w.buffer, lm_head.w.offset,
                               lm_head.s.buffer, lm_head.s.offset,
                               lm_head.b.buffer, lm_head.b.offset,
                               P, small_bs, small_bs ? df.bs_extra_small : df.bs_extra,
                               df.sel_top_k, df.buf_topk_out);
    } else {
        DFlashGpuLmHeadArgs lha{};
        lha.x_f16_buf       = df.buf_x;
        lha.logits_buf      = verify.vlogits;
        lha.row_map_buf     = small_v ? df.buf_row_map : nil;
        lha.part_cands_buf  = df.buf_topk_part;
        lha.out_cands_buf   = df.buf_topk_out;
        lha.num_rows        = P;
        lha.v_eff           = small_v ? df.small_rows : static_cast<uint32_t>(info.vocab_size);
        lha.max_part_chunks = std::max<uint32_t>(256u, q4m::ceil_div(static_cast<uint32_t>(info.vocab_size), 2048u));
        lha.top_k           = df.sel_top_k;
        df.engine->encode_lmhead_topk_fast(enc, df.pso.lmh_q4, df.pso.topk_p1_idx,
                                           df.pso.topk_p2, lm_head.w, lm_head.s, lm_head.b, lha);
    }
    if (run_cand_select && df.engine->has_gpu_codebooks() && df.pso.cand_select != nil) {
        DFlashGpuSelectArgs sa{};
        sa.topk_cands_buf      = df.buf_topk_out;
        sa.sel_h_f16_buf       = df.buf_sel_h;
        sa.out_token_ids_buf   = df.buf_draft_ids;
        sa.out_draft_dists_buf = df.buf_draft_dists;
        sa.anchor_token        = anchor_token;
        sa.write_anchor_at_0   = true;
        sa.cand_k              = df.sel_top_k;
        if (sampler != nullptr) {
            const SamplerConfig& sc = sampler->config();
            sa.sampled          = !sampler->is_greedy();
            sa.temperature      = sc.temperature;
            sa.top_k            = sc.top_k;
            sa.top_p            = sc.top_p;
            sa.repeat_penalty   = sc.repeat_penalty;
            sa.presence_penalty = sc.presence_penalty;
            sa.seed             = sampler->next_seed();
            if (sampler->has_penalties() && compactor.ready()) {
                compactor.sync_seen(sampler);
                sa.seen_mask_buf = compactor.seen_bitset_buffer();
                sa.seen_mask_len = static_cast<uint32_t>(info.vocab_size);
            }
        }
        df.engine->encode_candidate_select(enc, df.pso.cand_select, sa, /*trailing_barrier=*/false);
    }
}



void Qwen4Model::Impl::encode_commit(id<MTLComputeCommandEncoder> enc) {
    Verify& V = verify;
    if (!V.commit && !V.qsa_commit) return;
    if (V.commit) {
        for (const ExecStep& st : exec_steps) {
            const Layer& L = layers[st.layer_idx];
            if (!L.attn) {
                if (V.is_tree) {
                    br.encode_gdn_tree_commit(enc, L.gdn, gdn[static_cast<size_t>(st.state)],
                                              V.gv[static_cast<size_t>(st.state)], V.win_path, V.keep);
                } else {
                    br.encode_gdn_commit(enc, L.gdn, gdn[static_cast<size_t>(st.state)],
                                         V.gv[static_cast<size_t>(st.state)], V.keep, V.vM);
                }
            }
        }
        for (auto& p : ples) p->encode_keep(enc);
        V.commit = false;
        V.is_tree = false;
    }
    if (V.qsa_commit && bd.qsa && !V.qsa_k[V.qsa_cur].empty()) {
        const q4m::RopeArgs qsa_rope = make_rope_args(V.qsa_commit_pos, V.qsa_commit_rope_delta);
        for (const ExecStep& st : exec_steps) {
            const Layer& L = layers[st.layer_idx];
            if (L.attn) {
                const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
                if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
                br.encode_qsa_commit_keys(enc, L.at, kc, V.qsa_k[V.qsa_cur][static_cast<size_t>(st.state)],
                                          V.qsa_commit_len, V.qsa_commit_pos, buf_kv_pt, qsa_rope);
            }
        }
        V.qsa_commit = false;
    }
}

void Qwen4Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    impl_->bind_active_seq(kDefaultSeq);
    if (impl_->df.on) { dflash_round(anchor_token, nullptr, out_tokens, stats); return; }
    out_tokens.push_back(forward_greedy(anchor_token, stats));
}

bool Qwen4Model::supports_mtp_sampled() const { return impl_->df.on; }

void Qwen4Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    impl_->bind_active_seq(kDefaultSeq);
    if (impl_->df.on) { dflash_round(anchor_token, &sampler, out_tokens, stats); return; }
    const float* lg = impl_->forward_active(&anchor_token, 1, /*compute_logits=*/true, nullptr, stats);
    out_tokens.push_back(sampler.sample(lg, impl_->info.vocab_size));
}

bool Qwen4Model::supports_seq_mtp(SeqId seq) const {
    const Impl& I = *impl_;
    return I.df.on && I.valid_seq_id(seq);
}

bool Qwen4Model::supports_seq_mtp_sampled(SeqId seq) const {
    return supports_seq_mtp(seq);
}

void Qwen4Model::forward_seq_mtp_greedy(SeqId seq, int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq))
        throw std::invalid_argument("qwen4: forward_seq_mtp_greedy invalid seq id " + std::to_string(seq));
    if (!supports_seq_mtp(seq)) {
        int am = -1;
        forward_batch_decode(&seq, &anchor_token, 1, /*want_logits=*/false, &am, stats);
        out_tokens.push_back(am);
        return;
    }
    I.bind_active_seq(seq);
    dflash_round(anchor_token, nullptr, out_tokens, stats);
}

void Qwen4Model::forward_seq_mtp_sampled(SeqId seq, int anchor_token, Sampler& sampler,
                                         std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    if (!I.valid_seq_id(seq))
        throw std::invalid_argument("qwen4: forward_seq_mtp_sampled invalid seq id " + std::to_string(seq));
    if (!supports_seq_mtp_sampled(seq)) {
        const float* lg = forward_batch_decode(&seq, &anchor_token, 1, /*want_logits=*/true, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, I.info.vocab_size));
        return;
    }
    I.bind_active_seq(seq);
    dflash_round(anchor_token, &sampler, out_tokens, stats);
}

void Qwen4Model::dflash_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    Impl::Df& D = I.df;
    const DFlashConfig& c = D.engine->config();
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {
        if (sampler == nullptr) {
            struct SkipGuard {
                bool& flag;
                bool old;
                SkipGuard(bool& f) : flag(f), old(f) { flag = true; }
                ~SkipGuard() { flag = old; }
            } sg(I.skip_logits_next);
            int am = -1;
            I.forward_active(&anchor_token, 1, /*compute_logits=*/true, &am, st);
            out_tokens.push_back(am);
        } else {
            const float* lg = I.forward_active(&anchor_token, 1, /*compute_logits=*/true, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");
    const int B = c.block_size, P = B - 1;
    int spec_cap_k = std::min(static_cast<int>(q4m::Branches::kVerifyRows) - 1, I.ctx_limit - I.pos - 1);
    if (I.verify.max_spec > 0) spec_cap_k = std::min(spec_cap_k, I.verify.max_spec - 1);
    const int df_max_k = std::min(P, spec_cap_k);
    if (df_max_k <= 0) {
        one_step(stats);
        return;
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    double ms = 0.0;
    static const bool trace = options::get_bool(options::OptionId::Qwen4MtpTrace, false);
    const auto w0 = std::chrono::steady_clock::now();

    // 1. Suffix-cache fast path: when an unambiguous prompt/session/repo continuation matches, verify it
    // directly and skip the DFlash 2 draft CB (run_chunk flushes df.pending_commit before capturing new hiddens).
    bool used_pld = false;
    bool from_suffix_stream = false;
    SuffixResult dflash_sr{};
    std::vector<int> vt;
    vt.reserve(static_cast<size_t>(spec_cap_k + 1));
    vt.push_back(anchor_token);

    if (I.pld_enabled && spec_cap_k >= 2 && I.token_history.size() >= 2u) {
        // Keep MoE verify within the fused M <= 8 decode fast path (M=16 crosses into the
        // 7-dispatch grouped-GEMV path, which is slower per token than M=8 even at 100% accept).
        const int pld_cap = 7;
        const int pld_max_k = std::min(spec_cap_k, pld_cap);
        if (D.suffix_stream.pos < D.suffix_stream.len && anchor_token == D.suffix_stream.expect_anchor &&
            (D.suffix_stream.len - D.suffix_stream.pos) >= 2) {
            const int take = std::min(pld_max_k, D.suffix_stream.len - D.suffix_stream.pos);
            for (int j = 0; j < take; ++j) {
                const int tok = D.suffix_stream.buf[D.suffix_stream.pos + j];
                if (tok < 0 || tok >= V) break;
                vt.push_back(tok);
            }
            if (vt.size() >= 3u) {
                used_pld = true;
                from_suffix_stream = true;
            } else {
                vt.resize(1);
                D.suffix_stream.reset();
            }
        } else {
            D.suffix_stream.reset();
            if (I.suffix.compact_epoch() != I.suffix_compact_epoch) {
                I.suffix_compact_epoch = I.suffix.compact_epoch();
                if (I.suffix_from_sess) I.suffix_cursor = -1;
            }
            const SuffixResult sr0 = I.suffix.lookup(
                I.token_history, anchor_token, /*mtp_d1=*/-1, SuffixBranch::MAX_CONT,
                I.suffix_cursor, I.suffix_from_sess);
            dflash_sr = sr0;
            if (sr0.n_branches >= 1) {
                const SuffixBranch& top = sr0.b[0];
                const bool cur_near = (I.suffix_cursor >= 0 && top.from_session == I.suffix_from_sess &&
                                       top.best_pos >= I.suffix_cursor - 8 && top.best_pos <= I.suffix_cursor + 96);
                const bool unambiguous = (sr0.n_branches == 1) || cur_near ||
                                         (top.match_len >= 6 && top.match_len >= sr0.b[1].match_len + 2);
                const int min_match = 8;
                const int min_cont  = 5;
                if (unambiguous && top.match_len >= min_match && top.cont_len >= min_cont) {
                    D.suffix_stream.load(top.cont, top.cont_len);
                    D.suffix_stream.expect_anchor = anchor_token;
                    I.suffix_cursor = top.best_pos - 1;
                    I.suffix_from_sess = top.from_session;
                    I.suffix_stale_steps = 0;
                    const int take = std::min(pld_max_k, D.suffix_stream.len);
                    for (int j = 0; j < take; ++j) {
                        const int tok = D.suffix_stream.buf[j];
                        if (tok < 0 || tok >= V) break;
                        vt.push_back(tok);
                    }
                    if (vt.size() >= 3u) {
                        used_pld = true;
                        from_suffix_stream = true;
                    } else {
                        vt.resize(1);
                        D.suffix_stream.reset();
                    }
                }
            }
        }
    } else {
        D.suffix_stream.reset();
    }

    bool ples_tree_ok = true;
    for (const auto& p : I.ples) {
        if (!p->supports_tree()) { ples_tree_ok = false; break; }
    }
    const bool qsa_sparse = I.bd.qsa && I.br.qsa().sparse(static_cast<uint32_t>(old_pos),
                                                          static_cast<uint32_t>(df_max_k + 1));
    const bool can_tree = I.verify.tree_enabled && !qwen4_env_no_tree() &&
                          I.br.supports_tree_verify() && ples_tree_ok &&
                          !used_pld && (B >= 2 && B <= 8) && !qsa_sparse;
    const bool use_m8_tree = can_tree && (D.ema_acc < 0.78f || df_max_k < P);

    bool ran_m8_tree = false;
    bool used_tree_planner = false;
    bool verify_with_btv_dag = false;
    bool use_sampled_q = false;
    WideDag m8_dag;
    DraftDist df_dists[8]{};
    DraftDist m8_btv_dists[16]{};
    int m8_btv_num_dists = 0;
    int draft_spine[8]{};
    float m8_raw_d0_pred = -1.0f;
    int m8_d0_mode1_id = -1;
    int m8_spine_len = 0;
    Impl::TreeVerifyInput tree_in{};
    double sel_us = 0.0;

    if (!used_pld) {
        // 1b. Gather anchor + cached MASK embeddings on CPU and run the DFlash 2 draft CB.
        float* h_dst = static_cast<float*>([(id<MTLBuffer>)D.buf_h contents]);
        I.embed.gather_f32(&anchor_token, 1, h_dst);
        const size_t H_sz = D.mask_embed.size();
        for (int j = 1; j < B; ++j)
            std::memcpy(h_dst + static_cast<size_t>(j) * H_sz, D.mask_embed.data(), H_sz * sizeof(float));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            I.encode_df_draft_step(enc, old_pos, anchor_token, sampler, /*run_cand_select=*/!use_m8_tree);
            [enc endEncoding];
            [cb commit];
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            MetalContext::check_command_buffer(cb, "qwen4 DFlash draft");
            ms += q4m::cb_gpu_ms(cb);
        }

        if (use_m8_tree) {
            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = static_cast<const LogitCand*>([(id<MTLBuffer>)D.buf_topk_out contents]);
            const uint16_t* sel_h_f16   = static_cast<const uint16_t*>([(id<MTLBuffer>)D.buf_sel_h contents]);
            const uint32_t df_K         = D.sel_top_k;
            const bool sampled_sel      = !(is_greedy || sampler->config().temperature <= 0.0f);
            const float sel_rp          = sampler ? sampler->config().repeat_penalty : 1.0f;
            const float sel_pp          = sampler ? sampler->config().presence_penalty : 0.0f;
            const bool apply_pen        = (sampler != nullptr && sampler->has_penalties() && I.compactor.ready());
            if (apply_pen) I.compactor.sync_seen(sampler);
            const uint32_t* seen_words  = apply_pen ? I.compactor.seen_bitset_words() : nullptr;
            const size_t seen_len       = apply_pen ? static_cast<size_t>(V) : 0u;

            const float rel_raw = std::clamp(D.ema_d0_hit / std::max(D.ema_d0_pred, 0.15f), 0.35f, 1.15f);
            const float rel_norm = (sampled_sel && D.ema_acc >= 0.28f)
                                       ? 1.0f
                                       : std::clamp(rel_raw, 0.45f, 1.05f);
            const float gamma_cal   = rel_norm * rel_norm;
            const float base_plan_t = sampled_sel ? std::max(sampler->config().temperature, 0.1f) : 1.00f;
            const float cal_temp    = std::clamp(base_plan_t / std::max(gamma_cal, 0.35f),
                                                 sampled_sel ? base_plan_t : 0.85f, 2.50f);

            auto build_row_dist = [&](int row_d, int parent_tok, float temp_use, DraftDist& out_q) -> bool {
                out_q = DraftDist{};
                if (row_d < 0 || row_d >= P) return false;
                LogitCand scored[32];
                const uint32_t nv = D.engine->score_bigram_row(
                    parent_tok, row_d, df_K, topk_cands, sel_h_f16, scored);
                if (nv == 0u) return false;
                if (apply_pen) {
                    for (uint32_t j = 0u; j < nv; ++j) {
                        const uint32_t cid = scored[j].id;
                        const bool is_s = (seen_words != nullptr && cid < seen_len &&
                                           ((seen_words[cid >> 5u] >> (cid & 31u)) & 1u) != 0u) ||
                                          (anchor_token >= 0 && cid == static_cast<uint32_t>(anchor_token)) ||
                                          (parent_tok >= 0 && cid == static_cast<uint32_t>(parent_tok));
                        if (is_s) {
                            float v = scored[j].val;
                            if (sel_pp != 0.0f) v -= sel_pp;
                            if (sel_rp != 1.0f) v = (v > 0.0f) ? (v / sel_rp) : (v * sel_rp);
                            scored[j].val = v;
                        }
                    }
                    std::sort(scored, scored + nv, [](const LogitCand& a, const LogitCand& b) {
                        if (a.val != b.val) return a.val > b.val;
                        return a.id < b.id;
                    });
                }
                float ps[32]{};
                int ids[32]{};
                dflash_softmax_topW(scored, nv, temp_use, ps, ids, static_cast<int>(nv));
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < nv; ++j) {
                    if (ids[j] >= 0 && ids[j] < V && std::isfinite(ps[j]) && ps[j] > 0.0f) {
                        out_q.cands[cnt++] = LogitCand{ps[j], static_cast<uint32_t>(ids[j])};
                    }
                }
                if (cnt == 0u) return false;
                out_q.count = cnt;
                out_q.q_top1 = out_q.cands[0].val;
                out_q.sampled_id = out_q.cands[0].id;
                out_q.sampled_q = out_q.cands[0].val;
                out_q.alt_count = 0u;
                for (uint32_t j = 1u; j < cnt && out_q.alt_count < 3u; ++j) {
                    out_q.alt_id[out_q.alt_count++] = out_q.cands[j].id;
                }
                return true;
            };

            if (sampled_sel) {
                const float df_temp = sampler->config().temperature / 0.85f;
                D.engine->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                         df_temp, sampler->next_seed(),
                                         draft_spine, df_dists,
                                         /*top_k=*/0, /*top_p=*/1.0f,
                                         sel_rp, sel_pp, seen_words, seen_len,
                                         static_cast<int>(df_K));
                use_sampled_q = true;
                if (df_dists[0].count > 0u) {
                    m8_raw_d0_pred = df_dists[0].cands[0].val;
                    m8_d0_mode1_id = static_cast<int>(df_dists[0].cands[0].id);
                }
            } else {
                use_sampled_q = false;
                int cur_pred = anchor_token;
                for (int d = 0; d < P; ++d) {
                    if (d == 0) {
                        DraftDist ref_q{};
                        if (build_row_dist(0, cur_pred, 1.00f, ref_q)) {
                            m8_raw_d0_pred = ref_q.q_top1;
                            m8_d0_mode1_id = static_cast<int>(ref_q.cands[0].id);
                        }
                    }
                    if (build_row_dist(d, cur_pred, cal_temp, df_dists[d])) {
                        draft_spine[d] = static_cast<int>(df_dists[d].cands[0].id);
                        cur_pred = draft_spine[d];
                    } else {
                        draft_spine[d] = 0;
                    }
                }
            }

            const float child_dist_t = sampled_sel ? std::max(sampler->config().temperature, 1e-3f) : cal_temp;
            auto bigram_dist_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
                return build_row_dist(child_depth_idx, parent_tok, child_dist_t, out_q);
            };

            const uint32_t dp_m_max = static_cast<uint32_t>(std::min(B, df_max_k + 1));
            const uint32_t dp_m_min = std::min<uint32_t>(2u, dp_m_max);
            // Calibrated real-silicon Qwen4 MoE round-cost curves (dimensionless, zero wall-clock feedback,
            // Defect #12). Reflects measured flat E_uniq (~27.5 at M=7, ~0.49 unique-expert ratio) and
            // per-stage Tree GPU verify (~9.5..13.5 ms + ~1.5 ms draft) vs fast linear verify (saving
            // ~1.3-1.5 ms/rnd of Tree-WY + tree-attn + PLE-tree overhead).
            static constexpr float kTreeCostM8[9] = {1.00f, 1.00f, 1.56f, 1.72f, 1.85f, 1.98f, 2.08f, 2.18f, 2.28f};
            static constexpr float kLinCostM8[9]  = {1.00f, 1.00f, 1.38f, 1.54f, 1.67f, 1.80f, 1.90f, 2.00f, 2.10f};
            float T_ms_m8[17]{};
            float T_lin_m8[17]{};
            T_ms_m8[0] = T_lin_m8[0] = 1.0f;
            T_ms_m8[1] = T_lin_m8[1] = 1.0f;
            for (uint32_t m = 2u; m <= dp_m_max && m <= 16u; ++m) {
                T_ms_m8[m]  = (m <= 8u) ? kTreeCostM8[m] : (kTreeCostM8[8] + 0.12f * static_cast<float>(m - 8u));
                T_lin_m8[m] = (m <= 8u) ? kLinCostM8[m]  : (kLinCostM8[8]  + 0.12f * static_cast<float>(m - 8u));
            }

            int extra_det_toks[2]{};
            int num_extra_det = 0;
            if (I.pld_enabled && dflash_sr.n_branches >= 1 && dflash_sr.b[0].match_len >= 4 &&
                dflash_sr.b[0].cont_len >= 1 && dflash_sr.b[0].cont[0] >= 0 && dflash_sr.b[0].cont[0] < V) {
                extra_det_toks[num_extra_det++] = dflash_sr.b[0].cont[0];
            }

            SubmodularTreeDP dp_m8;
            const BtvTreeResult btr = dp_m8.build_dflash_btv_tree(
                m8_dag, anchor_token, static_cast<uint32_t>(old_pos), P,
                T_ms_m8, sampled_sel, sampler,
                df_dists, m8_btv_dists, 16,
                bigram_dist_fn,
                dp_m_max, dp_m_min,
                num_extra_det > 0 ? extra_det_toks : nullptr, num_extra_det,
                I.pld_enabled ? &I.suffix : nullptr,
                I.pld_enabled ? &I.token_history : nullptr,
                I.suffix_cursor, I.suffix_from_sess,
                sampled_sel ? BtvTreeMode::AUTO : BtvTreeMode::GREEDY_PQ,
                sampled_sel ? &D.temp_cal : nullptr,
                D.ema_acc
            );
            m8_btv_num_dists = btr.num_dists;
            if (m8_dag.n_nodes < 2u && dp_m_max >= 2u) {
                const int fb = (draft_spine[0] >= 0 && draft_spine[0] < V) ? draft_spine[0] : 0;
                m8_dag.add_node(fb, 0, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
            }
            reorder_dag_spine_first(m8_dag);
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            const uint32_t M8 = m8_dag.n_nodes;
            used_tree_planner = true;
            m8_spine_len = 0;
            bool is_pure_chain = true;
            for (uint32_t i = 0u; i < M8; ++i) {
                const int tok = m8_dag.token_id[i];
                const int safe_tok = (tok >= 0 && tok < V) ? tok : 0;
                m8_dag.token_id[i] = safe_tok;
                if (i > 0u) {
                    if (m8_dag.parent[i] != static_cast<int16_t>(i - 1u)) is_pure_chain = false;
                    if (m8_dag.branch_id[i] == 0u) ++m8_spine_len;
                }
            }
            if (m8_spine_len <= 0) m8_spine_len = std::max(1, static_cast<int>(M8) - 1);

            // Zero-Overhead Linear Fast Path:
            // - A pure 1D chain (0 forks) NEVER pays the ~1.3-1.5 ms/rnd Tree-WY / tree-attn / PLE-tree tax.
            //   (For T > 0 this is 100% zero-bias: identical causal target distributions on GPU, verified via
            //   verify_wide_dag_btv on m8_dag + m8_btv_dists.)
            // - For greedy decoding (T == 0), also compare the branching tree's expected tok/cost against
            //   the optimal 1D linear chain on T_lin_m8 so Tree runs only when branches beat the tree tax.
            bool take_linear_fast_path = is_pure_chain;
            int lin_fast_toks[16]{};
            uint32_t lin_fast_m = M8;
            if (!sampled_sel && dp_m_max >= 2u) {
                const bool has_est = (D.ema_acc > 0.02f && D.ema_acc < 0.99f && std::isfinite(D.ema_acc));
                const float g_gamma = has_est
                    ? std::clamp(1.0f + 0.85f * std::max(0.0f, 0.35f - D.ema_acc), 1.0f, 1.30f)
                    : 1.0f;
                auto cal_p = [&](float p_raw, int d_idx) -> float {
                    const float pc = (g_gamma > 1.001f) ? std::pow(std::clamp(p_raw, 0.0f, 1.0f), g_gamma) : p_raw;
                    return (d_idx > 0 && has_est) ? (pc * std::pow(0.95f, static_cast<float>(d_idx))) : pc;
                };
                uint32_t spine_cnt = 0u;
                for (uint32_t i = 1u; i < M8; ++i) {
                    if (m8_dag.parent[i] == static_cast<int16_t>(i - 1u) && m8_dag.branch_id[i] == 0u) {
                        ++spine_cnt;
                    } else {
                        break;
                    }
                }
                const uint32_t max_lin_steps = std::min<uint32_t>(dp_m_max - 1u, static_cast<uint32_t>(P));
                float lin_jp[16]{};
                lin_fast_toks[0] = anchor_token;
                uint32_t built_lin = 0u;
                for (uint32_t d = 0u; d < max_lin_steps; ++d) {
                    if (d < spine_cnt) {
                        lin_fast_toks[d + 1u] = m8_dag.token_id[d + 1u];
                        lin_jp[d] = std::max(0.0f, m8_dag.node_priority[d + 1u]);
                        built_lin = d + 1u;
                    } else {
                        const int prev_tok = lin_fast_toks[d];
                        const float prev_jp = (d == 0u) ? 1.0f : lin_jp[d - 1u];
                        if (!(prev_jp > 1e-6f)) break;
                        DraftDist tmp_q{};
                        const DraftDist* qptr = nullptr;
                        if (d == 0u || prev_tok == draft_spine[d - 1u]) {
                            if (df_dists[d].count > 0u) qptr = &df_dists[d];
                        } else if (build_row_dist(static_cast<int>(d), prev_tok, cal_temp, tmp_q)) {
                            qptr = &tmp_q;
                        }
                        if (!qptr || qptr->count == 0u) break;
                        const int tid = static_cast<int>(qptr->cands[0].id);
                        lin_fast_toks[d + 1u] = (tid >= 0 && tid < V) ? tid : 0;
                        lin_jp[d] = prev_jp * cal_p(qptr->cands[0].val, static_cast<int>(d));
                        built_lin = d + 1u;
                    }
                }
                double cum_lin = 1.0;
                double best_lin_rate = -1.0;
                uint32_t best_lin_m = std::min<uint32_t>(dp_m_min, built_lin + 1u);
                for (uint32_t m = 2u; m <= built_lin + 1u; ++m) {
                    cum_lin += static_cast<double>(lin_jp[m - 2u]);
                    if (m < dp_m_min) continue;
                    const double r = cum_lin / static_cast<double>(T_lin_m8[m]);
                    if (r > best_lin_rate + 1e-12 || (std::fabs(r - best_lin_rate) <= 1e-12 && m > best_lin_m)) {
                        best_lin_rate = r;
                        best_lin_m = m;
                    }
                }
                const double tree_rate = (M8 >= 2u && T_ms_m8[M8] > 1e-9f)
                    ? (btr.dp.best_expected_emit / static_cast<double>(T_ms_m8[M8]))
                    : 0.0;
                if (is_pure_chain || best_lin_rate >= tree_rate) {
                    take_linear_fast_path = true;
                    if (built_lin >= 1u && best_lin_m >= 2u) {
                        lin_fast_m = best_lin_m;
                    }
                }
            }

            if (take_linear_fast_path) {
                if (!sampled_sel && lin_fast_m >= 2u && lin_fast_toks[0] == anchor_token) {
                    vt.resize(lin_fast_m);
                    for (uint32_t i = 0u; i < lin_fast_m; ++i) vt[i] = lin_fast_toks[i];
                } else {
                    vt.resize(M8);
                    for (uint32_t i = 0u; i < M8; ++i) vt[i] = m8_dag.token_id[i];
                }
                ran_m8_tree = false;
                verify_with_btv_dag = sampled_sel;
            } else {
                vt.resize(M8);
                for (uint32_t i = 0u; i < M8; ++i) {
                    vt[i] = m8_dag.token_id[i];
                    tree_in.parents[i] = static_cast<int32_t>(m8_dag.parent[i]);
                }
                tree_in.tp = make_q4_tree_params(tree_in.parents, M8, static_cast<uint32_t>(old_pos));
                tree_in.wyp = q4m::GdnTreeWyParams{};
                tree_in.wyp.M = M8;
                tree_in.wyp.Hk = I.bd.Hk;
                tree_in.wyp.Hv = I.bd.Hv;
                tree_in.wyp.Dk = I.bd.Dk;
                tree_in.wyp.Dv = I.bd.Dv;
                tree_in.wyp.v_stride = I.bd.C();
                tree_in.wyp.v_offset = 2u * I.bd.Hk * I.bd.Dk;
                tree_in.wyp.slot_base = 0u;
                tree_in.wyp.out_base = 0u;
                for (uint32_t i = 0u; i < M8 && i < 8u; ++i) {
                    tree_in.wyp.parent[i] = tree_in.parents[i];
                    tree_in.wyp.mask[i] = 0u;
                }
                m8_dag.fill_unified_dag_masks(tree_in.dag_masks, tree_in.min_q_pos, tree_in.max_kv_pos);
                ran_m8_tree = true;
                verify_with_btv_dag = true;
            }
            D.last_have_confs = false;
        } else {
            vt.resize(static_cast<size_t>(df_max_k + 1));
            float draft_confs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            bool have_confs = false;
            if (D.engine->has_gpu_codebooks() && D.pso.cand_select != nil) {
                const int* dids = static_cast<const int*>([(id<MTLBuffer>)D.buf_draft_ids contents]);
                for (int j = 1; j <= df_max_k; ++j) {
                    const int tok = dids[j];
                    vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
                }
                const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                for (int j = 0; j < df_max_k && j < 8; ++j) {
                    draft_confs[j] = is_greedy ? dds[j].q_top1 : (0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q);
                }
                have_confs = true;
            } else {
                std::vector<int> cpu_ids(static_cast<size_t>(P), 0);
                const auto* cands = static_cast<const LogitCand*>([(id<MTLBuffer>)D.buf_topk_out contents]);
                const auto* sel_h = static_cast<const uint16_t*>([(id<MTLBuffer>)D.buf_sel_h contents]);
                const uint32_t* seen_ptr = nullptr;
                size_t seen_len = 0;
                float rp = 1.0f, pp = 0.0f;
                if (sampler != nullptr) {
                    const SamplerConfig& sc = sampler->config();
                    rp = sc.repeat_penalty;
                    pp = sc.presence_penalty;
                    if (sampler->has_penalties() && I.compactor.ready()) {
                        I.compactor.sync_seen(sampler);
                        seen_ptr = I.compactor.seen_bitset_words();
                        seen_len = static_cast<size_t>(V);
                    }
                }
                if (is_greedy) {
                    D.engine->select_greedy(anchor_token, cands, sel_h, cpu_ids.data(), rp, pp, seen_ptr, seen_len,
                                            static_cast<int>(D.sel_top_k));
                } else {
                    const SamplerConfig& sc = sampler->config();
                    auto* dds = static_cast<DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                    D.engine->select_sampled(anchor_token, cands, sel_h, sc.temperature, sampler->next_seed(), cpu_ids.data(), dds,
                                             sc.top_k, sc.top_p, rp, pp, seen_ptr, seen_len, static_cast<int>(D.sel_top_k));
                    for (int j = 0; j < df_max_k && j < 8; ++j)
                        draft_confs[j] = 0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q;
                    have_confs = true;
                }
                for (int j = 1; j <= df_max_k; ++j) {
                    const int tok = cpu_ids[static_cast<size_t>(j - 1)];
                    vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
                }
            }
            // Bayes-optimal MoE-aware dynamic verify horizon: truncate low-survival tails where marginal MoE cost > E[tok].
            if (have_confs && D.dyn.enabled && df_max_k > 1) {
                const int opt_k = D.dyn.choose_k(df_max_k, draft_confs);
                vt.resize(static_cast<size_t>(opt_k + 1));
            }
            // Stash confidences for post-verify online Beta calibration (see step 4 below).
            std::memcpy(D.last_confs, draft_confs, sizeof(draft_confs));
            D.last_have_confs = have_confs;
        }
    } else {
        D.last_have_confs = false;
    }
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();

    // 2. Verify M = k + 1 tokens in one target forward (fuses previous GDN tape/Tree-WY flush and captures target hiddens).
    const int k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    I.prepare_kv_write(old_pos, static_cast<int>(M));
    static const auto prof_opt = options::get_int(options::OptionId::Qwen4Profile);
    I.prof_on = prof_opt.has_value() && *prof_opt != 0;
    I.prof_verify = prof_opt.has_value() && *prof_opt == 2;
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, nullptr, /*write_vlogits=*/!is_greedy,
                is_greedy ? nullptr : sampler, nullptr, nullptr, nil, 0, INT32_MIN,
                ran_m8_tree ? &tree_in : nullptr);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "dflash"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u%s, GPU ms:", M, ran_m8_tree ? " [tree]" : "");
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }

    // 3. Exact lossless acceptance (Adaptive BTV Tree greedy/sampled, linear greedy/block verify, or deterministic PLD).
    int n = 0;
    bool hit_eos_stop = false;
    uint32_t win_path[q4m::Branches::kVerifyRows]{};
    int committed_toks[q4m::Branches::kVerifyRows]{};
    bool path_noncontig = false;
    const std::vector<int>& eos = I.info.eos_token_ids;
    auto is_eos = [&](int tok) { return std::find(eos.begin(), eos.end(), tok) != eos.end(); };
    if (verify_with_btv_dag) {
        WideDagVerifyResult vr{};
        if (is_greedy) {
            const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)I.verify.vargmax contents]);
            int32_t i_preds[q4m::Branches::kVerifyRows]{};
            for (uint32_t i = 0u; i < m8_dag.n_nodes; ++i) i_preds[i] = static_cast<int32_t>(a[i]);
            vr = verify_wide_dag_greedy_argmax(m8_dag, i_preds);
        } else {
            const bool has_pen = sampler->has_penalties();
            const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
            const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
            const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
            bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
            if (!need_full) {
                for (uint32_t r = 0u; r < m8_dag.n_nodes; ++r) {
                    if (cand_cnts[r] == 0u || cand_cnts[r] > Impl::Verify::kMaxVerifyCands) { need_full = true; break; }
                }
            }
            id tmp_lg = nil;
            const float* all_logits = need_full ? I.read_private_vlogits_tmp(m8_dag.n_nodes, tmp_lg) : nullptr;
            vr = verify_wide_dag_btv(
                m8_dag, *sampler, all_logits, V, all_cands, cand_cnts, Impl::Verify::kMaxVerifyCands,
                (use_sampled_q && m8_btv_num_dists > 0) ? m8_btv_dists : nullptr,
                use_sampled_q ? m8_btv_num_dists : 0,
                /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen, &eos);
        }
        win_path[0] = 0u;
        committed_toks[0] = anchor_token;
        for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
            const int tok = vr.emitted_tokens[i];
            out_tokens.push_back(tok);
            if (i + 1u < vr.accepted_nodes.size() && !is_eos(tok)) {
                ++n;
                win_path[n] = static_cast<uint32_t>(vr.accepted_nodes[i + 1u]);
                committed_toks[n] = m8_dag.token_id[win_path[n]];
            } else {
                if (is_eos(tok)) hit_eos_stop = true;
                break;
            }
        }
        for (int j = 0; j <= n; ++j) {
            if (win_path[j] != static_cast<uint32_t>(j)) { path_noncontig = true; break; }
        }
    } else if (is_greedy) {
        const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)I.verify.vargmax contents]);
        const auto res = mi::spec::verify_greedy_linear(k, vt.data(), a, eos, out_tokens);
        n = res.accepted;
        hit_eos_stop = res.hit_eos;
        for (int j = 0; j <= n; ++j) { win_path[j] = static_cast<uint32_t>(j); committed_toks[j] = vt[static_cast<size_t>(j)]; }
    } else if (!used_pld) {
        // Linear block verification (Sun et al. 2024, Algorithm 2) with GPU-compacted target candidates.
        const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
        if (!need_full) {
            for (int j = 0; j <= k; ++j) {
                if (cand_cnts[j] == 0u || cand_cnts[j] > Impl::Verify::kMaxVerifyCands) { need_full = true; break; }
            }
        }
        id tmp_lg = nil;
        const float* lg = need_full ? I.read_private_vlogits_tmp(static_cast<uint32_t>(k + 1), tmp_lg) : nullptr;
        const float* lg_rows[q4m::Branches::kVerifyRows]{};
        const LogitCand* gc_rows[q4m::Branches::kVerifyRows]{};
        for (int j = 0; j <= k; ++j) {
            lg_rows[j] = lg ? (lg + static_cast<size_t>(j) * V) : nullptr;
            gc_rows[j] = all_cands ? (all_cands + static_cast<size_t>(j) * Impl::Verify::kMaxVerifyCands) : nullptr;
        }
        int eos_for_call = eos.empty() ? -1 : eos[0];
        for (int j = 0; j < k; ++j) {
            if (is_eos(vt[static_cast<size_t>(j + 1)])) {
                eos_for_call = vt[static_cast<size_t>(j + 1)];
                break;
            }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            k, vt.data() + 1, dds, lg ? lg_rows : nullptr, V,
            all_cands ? gc_rows : nullptr, cand_cnts,
            all_cands ? Impl::Verify::kMaxVerifyCands : 0u,
            /*observe_tokens=*/true, eos_for_call);
        n = lbr.accepted_count;
        for (int j = 0; j < n; ++j) out_tokens.push_back(vt[static_cast<size_t>(j + 1)]);
        out_tokens.push_back(lbr.bonus_token);
        hit_eos_stop = lbr.stopped_at_eos || is_eos(lbr.bonus_token);
        for (int j = 0; j <= n; ++j) { win_path[j] = static_cast<uint32_t>(j); committed_toks[j] = vt[static_cast<size_t>(j)]; }
    } else {
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        auto lazy_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Verify::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const auto res = mi::spec::verify_sampled_deterministic_linear(
            k, vt.data(), *sampler, all_cands, cand_cnts, Impl::Verify::kMaxVerifyCands, V, lazy_row_lg, eos, out_tokens);
        n = res.accepted;
        hit_eos_stop = res.hit_eos;
        for (int j = 0; j <= n; ++j) { win_path[j] = static_cast<uint32_t>(j); committed_toks[j] = vt[static_cast<size_t>(j)]; }
    }

    const int bonus_tok = out_tokens.back();
    D.suffix_stream.advance_after_round(from_suffix_stream, k, n, hit_eos_stop, bonus_tok, eos);

    if (used_pld) {
        if (n > 0) {
            if (I.suffix_cursor >= 0) {
                I.suffix_cursor += static_cast<int32_t>(n + 1);
                I.suffix_stale_steps = 0;
            }
            if (n == k) I.suffix_streak = std::min(I.suffix_streak + 1, 4);
            else if (n >= 4) I.suffix_streak = std::max(1, I.suffix_streak);
            else I.suffix_streak = 0;
            if (n >= 2) D.ema_acc = std::max(D.ema_acc, 0.30f);
        } else {
            I.suffix_cursor = -1;
            I.suffix_streak = 0;
            I.suffix_stale_steps = 0;
        }
    } else {
        I.suffix_streak = 0;
        if (I.suffix_cursor >= 0 && ++I.suffix_stale_steps >= 4) {
            I.suffix_cursor = -1;
            I.suffix_stale_steps = 0;
        }
        const int eff_denom = ran_m8_tree ? std::max(4, m8_spine_len) : std::max(1, k);
        const float acc_rate = std::min(1.0f, static_cast<float>(n) / static_cast<float>(eff_denom));
        D.ema_acc = 0.75f * D.ema_acc + 0.25f * acc_rate;
        if (used_tree_planner && m8_raw_d0_pred >= 0.0f) {
            const int emitted_d0 = (n >= 1) ? committed_toks[1] : bonus_tok;
            const float d0_hit = (m8_d0_mode1_id >= 0 && emitted_d0 == m8_d0_mode1_id) ? 1.0f : 0.0f;
            D.ema_d0_hit  = 0.80f * D.ema_d0_hit  + 0.20f * d0_hit;
            D.ema_d0_pred = 0.80f * D.ema_d0_pred + 0.20f * m8_raw_d0_pred;
        }
        if (used_tree_planner && !is_greedy && use_sampled_q) {
            const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
            const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
            const uint32_t* cand_cnts  = has_vc ? I.compactor.counts_host() : nullptr;
            auto lazy_cal_row_lg = [&](uint32_t r_idx) -> const float* {
                if (all_cands && cand_cnts && cand_cnts[r_idx] > 0u && cand_cnts[r_idx] <= Impl::Verify::kMaxVerifyCands) return nullptr;
                return I.read_private_vlogits_row(r_idx);
            };
            const int max_cal_d = std::min(n, std::min(k, P) - 1);
            for (int d = 0; d <= max_cal_d; ++d) {
                if (d > 0 && committed_toks[d] != draft_spine[d - 1]) break;
                const DraftDist& q_raw = df_dists[d];
                if (q_raw.count < 2u) continue;
                const uint32_t r_idx = win_path[d];
                const size_t pn = sampler->extract_target_distribution(
                    all_cands ? (all_cands + static_cast<size_t>(r_idx) * Impl::Verify::kMaxVerifyCands) : nullptr,
                    cand_cnts ? cand_cnts[r_idx] : 0u,
                    all_cands ? Impl::Verify::kMaxVerifyCands : 0u,
                    lazy_cal_row_lg(r_idx),
                    V, D.cal_p_ids, D.cal_p_probs);
                if (pn > 0u) {
                    D.temp_cal.update_depth(d, D.cal_p_ids.data(), D.cal_p_probs.data(), pn, q_raw);
                }
            }
        }
    }

    const auto w2 = std::chrono::steady_clock::now();
    const double draft_wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
    const double verify_wall_ms = std::chrono::duration<double, std::milli>(w2 - w1).count();
    if (!used_pld && !used_tree_planner && D.last_have_confs) {
        D.dyn.observe(k, n, D.last_confs);
    }

    const uint32_t win_len = static_cast<uint32_t>(n + 1);
    if (ran_m8_tree) {
        for (auto& p : I.ples) p->keep_path(win_path, win_len);
        if (path_noncontig) {
            // Non-contiguous branch won: compact buf_capture + paged KV + commit GDN Tree-WY + QSA + PLE + DFlash context
            // in ONE command buffer BEFORE kv_pool.commit_tokens / truncate_seq releases speculative pages past win_len.
            const bool has_qsa_stage = I.bd.qsa && !I.verify.qsa_k_win.empty();
            if (has_qsa_stage) {
                const size_t row_b = size_t(I.bd.qsa_dims.ID) * sizeof(float);
                for (size_t a = 0; a < I.kv.size(); ++a) {
                    const uint8_t* src_a = static_cast<const uint8_t*>([(id<MTLBuffer>)I.verify.qsa_k[I.verify.qsa_cur][a] contents]);
                    uint8_t* dst_a = static_cast<uint8_t*>([(id<MTLBuffer>)I.verify.qsa_k_win[a] contents]);
                    for (uint32_t j = 0u; j < win_len; ++j) {
                        std::memcpy(dst_a + size_t(j) * row_b, src_a + size_t(win_path[j]) * row_b, row_b);
                    }
                }
            }
            const q4m::RopeArgs qsa_rope = I.make_rope_args(static_cast<uint32_t>(old_pos), static_cast<int32_t>(I.rope_delta));
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
                const size_t cap_row_bytes = c.target_layer_ids.size() * size_t(I.dims.D) * sizeof(uint16_t);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (uint32_t j = 0u; j < win_len; ++j) {
                    if (win_path[j] != j) {
                        [blit copyFromBuffer:(id<MTLBuffer>)D.buf_capture
                                sourceOffset:size_t(win_path[j]) * cap_row_bytes
                                    toBuffer:(id<MTLBuffer>)D.buf_capture
                           destinationOffset:size_t(j) * cap_row_bytes
                                        size:cap_row_bytes];
                    }
                }
                [blit endEncoding];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (const Impl::ExecStep& st : I.exec_steps) {
                    const Impl::Layer& L = I.layers[st.layer_idx];
                    if (L.attn) {
                        const q4m::KvCache& kc = I.kv[static_cast<size_t>(st.state)];
                        if (!I.ctx.supports_residency_set()) I.use_kv_slab_resources(enc, kc, I.kv_pool.num_slabs(), true);
                        I.br.encode_kv_compact_path(enc, kc, I.buf_kv_pt, static_cast<uint32_t>(old_pos), win_path, win_len);
                        if (has_qsa_stage) {
                            I.br.encode_qsa_commit_keys(enc, L.at, kc, I.verify.qsa_k_win[static_cast<size_t>(st.state)],
                                                        win_len, static_cast<uint32_t>(old_pos), I.buf_kv_pt, qsa_rope);
                        }
                    } else {
                        I.br.encode_gdn_tree_commit(enc, L.gdn, I.gdn[static_cast<size_t>(st.state)],
                                                    I.verify.gv[static_cast<size_t>(st.state)], win_path, win_len);
                    }
                }
                for (auto& p : I.ples) p->encode_keep(enc);
                I.encode_df_context_commit(enc, 0u, win_len, static_cast<uint32_t>(old_pos));
                [enc endEncoding];
                [cb commit];
                mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
                MetalContext::check_command_buffer(cb, "qwen4 DFlash tree non-contig commit");
                ms += q4m::cb_gpu_ms(cb);
            }
            I.verify.commit = false;
            I.verify.is_tree = false;
            I.verify.qsa_commit = false;
            D.pending_commit = 0;
            D.kv_len = old_pos + static_cast<int>(win_len);
        } else {
            // Contiguous spine won: defer GDN Tree-WY commit (fuses into next Tree-WY round!), PLE keep, QSA commit,
            // and DFlash context commit — ZERO extra command buffers!
            I.verify.commit = true;
            I.verify.is_tree = true;
            I.verify.keep = win_len;
            I.verify.vM = M;
            for (uint32_t j = 0u; j < win_len; ++j) I.verify.win_path[j] = j;
            if (I.bd.qsa && !I.verify.qsa_k[0].empty()) {
                I.verify.qsa_commit = true;
                I.verify.qsa_commit_pos = static_cast<uint32_t>(old_pos);
                I.verify.qsa_commit_len = win_len;
                I.verify.qsa_commit_rope_delta = static_cast<int32_t>(I.rope_delta);
            }
            D.pending_commit = static_cast<int>(win_len);
            D.pending_pos = old_pos;
        }
    } else {
        for (auto& p : I.ples) p->keep(win_len);
        I.verify.commit = true;
        I.verify.is_tree = false;
        I.verify.keep = win_len;
        I.verify.vM = M;
        D.pending_commit = static_cast<int>(win_len);
        D.pending_pos = old_pos;
    }

    if (trace) {
        std::fprintf(stderr,
                     "[dflash] pos %d k %d accepted %d%s tree=%d nc=%d ema=%.2f | draft wall %.3f gpu %.3f sel %.1fus | verify wall %.3f gpu %.3f enc %.3f ms\n",
                     old_pos, k, n, used_pld ? " [pld]" : "", ran_m8_tree ? 1 : 0, path_noncontig ? 1 : 0, D.ema_acc,
                     draft_wall_ms, draft_gpu, sel_us, verify_wall_ms, ms - draft_gpu, I.enc_ms);
    }

    D.note(committed_toks, win_len);
    I.push_history(committed_toks, win_len, /*reset_cursor=*/false);
    I.record_text_pos3d(old_pos, static_cast<int>(win_len), I.rope_delta);
    I.pos += static_cast<int>(win_len);
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, committed_toks, static_cast<int>(win_len), I.rope_delta, I.active_img_sig);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + static_cast<int>(win_len));
    I.sync_page_table_gpu(static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += n + 1;
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
}

// ================================================================================================
// Multi-sequence Batched Speculative Decoding (DFlash 2 for B = 2..4)
// ================================================================================================

bool Qwen4Model::supports_batch_spec() const {
    const Impl& I = *impl_;
    return I.df.on && I.df.engine && I.batch_pso.ready &&
           I.batch_pso.gdn_prework_verify != nil && I.batch_pso.gdn_rec_verify != nil &&
           I.batch_pso.gdn_conv_commit != nil && I.batch_pso.gdn_commit != nil;
}

int Qwen4Model::max_batch_spec_seqs() const {
    if (!supports_batch_spec()) return 1;
    return std::min(Impl::kMaxSpecBatch, impl_->max_batch_seqs);
}

void Qwen4Model::Impl::ensure_batch_spec_buffers(bool need_shared_logits) {
    if (!df.on || !df.engine) return;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    std::vector<id> new_allocs;
    auto alloc = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16u)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: batched spec buffer allocation failed");
        new_allocs.push_back(b);
        return b;
    };

    if (!bspec.ready) {
        const uint32_t max_r = q4m::kQ4bMaxRows;
        const size_t n_gdn = gdn.size();
        const size_t n_ple = ples.size();
        const size_t n_kv  = kv.size();
        const size_t C_gdn = bd.C();
        const size_t key_d = size_t(bd.Hk) * bd.Dk;
        const size_t val_d = size_t(bd.Hv) * bd.Dv;
        bspec.gdn_qkv.resize(n_gdn, nil);
        bspec.gdn_k.resize(n_gdn, nil);
        bspec.gdn_v.resize(n_gdn, nil);
        bspec.gdn_g.resize(n_gdn, nil);
        bspec.gdn_beta.resize(n_gdn, nil);
        for (size_t j = 0; j < n_gdn; ++j) {
            bspec.gdn_qkv[j]  = alloc(size_t(max_r) * C_gdn * sizeof(float), false);
            bspec.gdn_k[j]    = alloc(size_t(max_r) * key_d * sizeof(float), false);
            bspec.gdn_v[j]    = alloc(size_t(max_r) * val_d * sizeof(float), false);
            bspec.gdn_g[j]    = alloc(size_t(max_r) * bd.Hv * sizeof(float), false);
            bspec.gdn_beta[j] = alloc(size_t(max_r) * bd.Hv * sizeof(float), false);
        }
        bspec.ple_nc.resize(n_ple, nil);
        for (size_t p = 0; p < n_ple; ++p) {
            bspec.ple_nc[p] = alloc(size_t(max_r) * dims.HC * dims.D * sizeof(float), false);
        }
        bspec.qsa_k.resize(n_kv, nil);
        if (bd.qsa && bd.qsa_dims.ID > 0u) {
            for (size_t a = 0; a < n_kv; ++a) {
                bspec.qsa_k[a] = alloc(size_t(max_r) * bd.qsa_dims.ID * sizeof(float), false);
            }
        }

        const DFlashConfig& c = df.engine->config();
        const uint32_t max_b   = static_cast<uint32_t>(kMaxSpecBatch);
        const uint32_t B_blk   = static_cast<uint32_t>(c.block_size);
        const uint32_t P       = B_blk - 1u;
        const uint32_t tot_M   = max_b * B_blk;
        const uint32_t tot_P   = max_b * P;
        const uint32_t H       = static_cast<uint32_t>(c.hidden_size);
        const uint32_t I_df    = static_cast<uint32_t>(c.intermediate_size);
        const uint32_t Hq      = static_cast<uint32_t>(c.num_heads);
        const uint32_t Hkv     = static_cast<uint32_t>(c.num_kv_heads);
        const uint32_t Dh      = static_cast<uint32_t>(c.head_dim);
        const uint32_t g_dyn   = 2u * static_cast<uint32_t>(c.conv_kernel_size) * (H / static_cast<uint32_t>(c.conv_group_size));
        const uint32_t kv_rows = std::max(tot_M, max_r);

        bspec.df_h           = alloc(size_t(tot_M) * H * sizeof(float), true);
        bspec.df_x           = alloc(size_t(kv_rows) * H * sizeof(uint16_t), false);
        bspec.df_x2          = alloc(size_t(tot_M) * H * sizeof(uint16_t), false);
        bspec.df_dyn         = alloc(size_t(tot_M) * g_dyn * sizeof(float), false);
        bspec.df_o           = alloc(size_t(tot_M) * H * sizeof(float), false);
        bspec.df_q           = alloc(std::max(size_t(kv_rows) * H, size_t(tot_M) * Hq * Dh) * sizeof(float), false);
        bspec.df_k           = alloc(size_t(c.num_layers) * size_t(kv_rows) * Hkv * Dh * sizeof(float), false);
        bspec.df_v           = alloc(size_t(c.num_layers) * size_t(kv_rows) * Hkv * Dh * sizeof(float), false);
        bspec.df_q_h         = alloc(size_t(max_b) * Hq * 8u * Dh * sizeof(uint16_t), false);
        bspec.df_kn          = alloc(size_t(max_b) * Hkv * B_blk * Dh * sizeof(uint16_t), false);
        bspec.df_vn          = alloc(size_t(max_b) * Hkv * B_blk * Dh * sizeof(uint16_t), false);
        bspec.df_attn_out    = alloc(size_t(tot_M) * Hq * Dh * sizeof(uint16_t), false);
        bspec.df_split_o     = alloc(size_t(max_b) * BatchSpecState::kSplitSlotsPerSeq * Dh * sizeof(uint16_t), false);
        bspec.df_split_lse   = alloc(size_t(max_b) * BatchSpecState::kSplitSlotsPerSeq * sizeof(float), false);
        bspec.df_mlp_mid     = alloc(size_t(tot_M) * I_df * sizeof(uint16_t), false);
        bspec.df_topk_out    = alloc(size_t(tot_P) * df.sel_top_k * sizeof(LogitCand), true);
        bspec.df_sel_h       = alloc(size_t(tot_P) * static_cast<size_t>(c.selector_rank) * sizeof(uint16_t), true);
        bspec.df_draft_ids   = alloc(size_t(tot_M) * sizeof(int), true);
        bspec.df_draft_dists = alloc(size_t(tot_P) * sizeof(DraftDist), true);
        bspec.seen_words     = (static_cast<uint32_t>(info.vocab_size) + 31u) >> 5u;
        const size_t sb_bytes = size_t(max_b) * size_t(bspec.seen_words) * sizeof(uint32_t);
        bspec.seen_bitsets   = alloc(sb_bytes, true);
        std::memset([(id<MTLBuffer>)bspec.seen_bitsets contents], 0, sb_bytes);
        bspec.ready = true;
    }

    if (need_shared_logits && bspec.buf_vlogits_shared == nil) {
        bspec.buf_vlogits_shared = alloc(size_t(q4m::kQ4bMaxRows) * size_t(info.vocab_size) * sizeof(float), true);
    }

    if (ctx.supports_residency_set() && !new_allocs.empty()) {
        ctx.add_resident_allocations(new_allocs, /*commit_now=*/true, /*required=*/true);
        res_allocs.insert(res_allocs.end(), new_allocs.begin(), new_allocs.end());
    }
}

void Qwen4Model::Impl::encode_batch_spec_commit(id<MTLComputeCommandEncoder> enc) {
    BatchSpecState::PendingCommit& P = bspec.pending;
    if (!P.active || P.B == 0u) return;

    q4m::Q4bSlotPtrsHost sp{};
    for (uint32_t b = 0u; b < P.B; ++b) {
        sp.slot[b] = [(id<MTLBuffer>)slots[P.seqs[b]].state_buf gpuAddress];
    }
    if (!ctx.supports_residency_set()) {
        __unsafe_unretained id<MTLResource> res[kMaxSpecBatch];
        for (uint32_t b = 0u; b < P.B; ++b) res[b] = (id<MTLBuffer>)slots[P.seqs[b]].state_buf;
        [enc useResources:res count:P.B usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    }

    // 1. Commit GDN conv & SSM states across all recurrent layers concurrently.
    const uint32_t C_gdn = bd.C();
    q4m::Q4bGdnCommitParamsHost gcp{};
    gcp.B = P.B;
    gcp.S = P.S;
    gcp.Dk = bd.Dk;
    gcp.Dv = bd.Dv;
    for (uint32_t b = 0u; b < P.B; ++b) gcp.keep[b] = P.keep[b];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)batch_pso.gdn_conv_commit];
    [enc setBytes:&sp length:sizeof(sp) atIndex:1];
    for (size_t j = 0; j < gdn.size(); ++j) {
        gcp.conv_off_bytes = static_cast<uint32_t>(slot_layout.gdn_conv_off(j));
        gcp.ssm_off_bytes  = static_cast<uint32_t>(slot_layout.gdn_ssm_off(j));
        [enc setBuffer:(id<MTLBuffer>)bspec.gdn_qkv[j] offset:0 atIndex:0];
        [enc setBytes:&gcp length:sizeof(gcp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((C_gdn + 255u) / 256u, P.B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)batch_pso.gdn_commit];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    for (size_t j = 0; j < gdn.size(); ++j) {
        gcp.conv_off_bytes = static_cast<uint32_t>(slot_layout.gdn_conv_off(j));
        gcp.ssm_off_bytes  = static_cast<uint32_t>(slot_layout.gdn_ssm_off(j));
        bind_buffers(enc, {bspec.gdn_k[j], bspec.gdn_v[j], bspec.gdn_g[j], bspec.gdn_beta[j]});
        [enc setBytes:&gcp length:sizeof(gcp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(bd.Hv, P.B, 1)
            threadsPerThreadgroup:MTLSizeMake(batch_pso.gdn_rec_tg, 1, 1)];
    }

    // 2. Commit PLE conv ring states across all PLE layers concurrently.
    if (!ples.empty() && batch_pso.ple_commit != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)batch_pso.ple_commit];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        for (size_t pi = 0; pi < ples.size(); ++pi) {
            q4m::Q4bPleParamsHost pp{};
            pp.B = P.B;
            pp.dil = ples[pi]->ngram_size();
            pp.ple_off_bytes = static_cast<uint32_t>(slot_layout.ple_offs[pi]);
            pp.S = P.S;
            for (uint32_t b = 0u; b < P.B; ++b) {
                pp.head[b]  = P.ple_head[pi][b];
                pp.valid[b] = P.ple_valid[pi][b];
                pp.keep[b]  = P.keep[b];
            }
            [enc setBuffer:(id<MTLBuffer>)bspec.ple_nc[pi] offset:0 atIndex:0];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((dims.HC * dims.D + 255u) / 256u, P.B, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // 3. Commit QSA 4-row raw key tails across all attention layers concurrently.
    if (bd.qsa && !kv.empty() && batch_pso.qsa_tail_commit != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)batch_pso.qsa_tail_commit];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        q4m::Q4bQsaTailCommitParamsHost qtp{};
        qtp.B = P.B;
        qtp.S = P.S;
        for (uint32_t b = 0u; b < P.B; ++b) {
            qtp.old_pos[b] = P.old_pos[b];
            qtp.keep[b]    = P.keep[b];
        }
        for (size_t a = 0; a < kv.size(); ++a) {
            qtp.qsa_tail_off_bytes = static_cast<uint32_t>(slot_layout.qsa_tail_off(a));
            [enc setBuffer:(id<MTLBuffer>)bspec.qsa_k[a] offset:0 atIndex:0];
            [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, P.B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    // 4. Weight-shared batched DFlash 2 context commit into each slot's own KV ring.
    if (df.on && df.engine) {
        DFlashBatchContextStreamDesc cs[kMaxSpecBatch]{};
        for (uint32_t b = 0u; b < P.B; ++b) {
            SeqSlot& s = slots[P.seqs[b]];
            cs[b].row_off     = b * P.S;
            cs[b].n_rows      = P.keep[b];
            cs[b].pos_start   = P.old_pos[b];
            cs[b].rope_offset = P.rope_delta[b];
            cs[b].k_cache     = &s.df_k_cache;
            cs[b].v_cache     = &s.df_v_cache;
            s.df_kv_len       = static_cast<int>(P.old_pos[b] + P.keep[b]);
        }
        df.engine->encode_context_commit_batch(
            enc, df.pso, df.lin_exec,
            df.buf_capture, bspec.df_q, bspec.df_x, bspec.df_k, bspec.df_v,
            P.B * P.S, cs, P.B);
    }

    P.active = false;
}

void Qwen4Model::Impl::flush_batch_spec_commits() {
    if (!bspec.pending.active) return;
    // Defect #9: preserve deferred commit state if the command buffer fails.
    const BatchSpecState::PendingCommit saved_pending = bspec.pending;
    int saved_df_kv_len[kMaxSpecBatch] = {};
    for (uint32_t b = 0u; b < saved_pending.B; ++b) {
        saved_df_kv_len[b] = slots[saved_pending.seqs[b]].df_kv_len;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_batch_spec_commit(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            bspec.pending = saved_pending;
            for (uint32_t b = 0u; b < saved_pending.B; ++b) {
                slots[saved_pending.seqs[b]].df_kv_len = saved_df_kv_len[b];
            }
            MetalContext::check_command_buffer(cb, "qwen4 batch spec commit flush");
        }
    }
}

void Qwen4Model::forward_batch_spec(const SeqId* seqs, const int* anchor_tokens,
                                    Sampler* const* samplers, const int* max_tokens,
                                    int batch_size, std::vector<int>* out_tokens,
                                    StepStats* stats) {
    Impl& I = *impl_;
    if (batch_size <= 0 || !seqs || !anchor_tokens || !out_tokens)
        throw std::invalid_argument("qwen4: forward_batch_spec invalid arguments");
    if (batch_size == 1) {
        const int cap = (max_tokens && max_tokens[0] > 0) ? max_tokens[0] : 0;
        const bool greedy = (!samplers || !samplers[0] || samplers[0]->is_greedy());
        set_max_spec_tokens(cap);
        try {
            if (greedy) forward_seq_mtp_greedy(seqs[0], anchor_tokens[0], out_tokens[0], stats);
            else        forward_seq_mtp_sampled(seqs[0], anchor_tokens[0], *samplers[0], out_tokens[0], stats);
        } catch (...) {
            set_max_spec_tokens(0);
            throw;
        }
        set_max_spec_tokens(0);
        return;
    }
    if (!supports_batch_spec() || batch_size > max_batch_spec_seqs()) {
        Model::forward_batch_spec(seqs, anchor_tokens, samplers, max_tokens, batch_size, out_tokens, stats);
        return;
    }

    const uint32_t B = static_cast<uint32_t>(batch_size);
    const int V = I.info.vocab_size;
    uint32_t seen_mask = 0u;
    int min_ctx_rem = INT32_MAX;
    int max_tok_req = 1;
    bool all_greedy = true;
    int n_penalty_lanes = 0;

    for (uint32_t b = 0u; b < B; ++b) {
        const SeqId sid = seqs[b];
        if (!I.valid_seq_id(sid))
            throw std::invalid_argument("qwen4: forward_batch_spec invalid seq id " + std::to_string(sid));
        const uint32_t bit = 1u << static_cast<uint32_t>(sid);
        if ((seen_mask & bit) != 0u)
            throw std::invalid_argument("qwen4: forward_batch_spec duplicate seq id " + std::to_string(sid));
        seen_mask |= bit;
        if (anchor_tokens[b] < 0 || anchor_tokens[b] >= V)
            throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_tokens[b]) + " outside the vocabulary");
        const int rem_ctx = I.ctx_limit - seq_position(sid);
        if (rem_ctx <= 0)
            throw std::runtime_error("qwen4: forward_batch_spec sequence exceeds max_seq_len");
        min_ctx_rem = std::min(min_ctx_rem, rem_ctx);
        const int mt = (max_tokens && max_tokens[b] > 0) ? max_tokens[b] : rem_ctx;
        max_tok_req = std::max(max_tok_req, mt);
        if (samplers && samplers[b] && !samplers[b]->is_greedy()) {
            all_greedy = false;
            if (samplers[b]->has_penalties()) ++n_penalty_lanes;
        }
    }

    const DFlashConfig& c = I.df.engine->config();
    const uint32_t B_blk = static_cast<uint32_t>(c.block_size);
    const uint32_t P_df  = B_blk - 1u;

    // Choose verify block length S = 1 + k (env-overridable via MOMETAL_BATCH_SPEC_K).
    // Empirically tuned on M4 Max with Stage 3.5 M=9..16 fast paths (Tile288 NB=2 + fused MoE inject):
    //   B=2 -> K=3 (S=4, M=8):  310 tok/s (captures ~96% of max accept within M=8 expert footprint)
    //   B=3 -> K=3 (S=4, M=12): 328 tok/s greedy / 315 sampled (Stage 3.5 M=12 beats M=6 by +8.5% sampled)
    //   B=4 -> K=1 (S=2, M=8):  386 tok/s greedy / 390 sampled (~54 unique experts vs ~90 at M=16);
    //                           set MOMETAL_BATCH_SPEC_K=3 for high-acceptance structured/code streams.
    uint32_t target_k = (B <= 3u) ? 3u : 1u;
    if (auto env_k = options::get_int(options::OptionId::BatchSpecK)) {
        if (*env_k >= 1) target_k = static_cast<uint32_t>(*env_k);
    }
    const uint32_t max_S = std::min({
        B_blk,
        q4m::kQ4bMaxRows / B,
        static_cast<uint32_t>(min_ctx_rem),
        static_cast<uint32_t>(std::max(1, max_tok_req))
    });
    const uint32_t S = std::min(target_k + 1u, max_S);
    if (S <= 1u) {
        Model::forward_batch_spec(seqs, anchor_tokens, samplers, max_tokens, batch_size, out_tokens, stats);
        return;
    }
    const uint32_t M = B * S;
    const uint32_t D = I.dims.D, HC = I.dims.HC;

    // Park active slot if dirty (moving its DFlash ring into slots[active_seq]).
    if (I.active_dirty) I.sync_active_slot_out();
    I.spec_owner_seq = kInvalidSeq;
    I.ensure_batch_spec_buffers(/*need_shared_logits=*/!all_greedy);

    // Ensure every participating slot has state_buf + warm DFlash ring.
    for (uint32_t b = 0u; b < B; ++b) {
        Impl::SeqSlot& s = I.slots[seqs[b]];
        if (s.state_buf == nil) s.state_buf = I.acquire_slot_state_buf();
        if (s.pos == 0) I.zero_slot_state_buf(s.state_buf);
        if (s.df_k_cache.empty()) {
            I.acquire_df_ring(s.df_k_cache, s.df_v_cache);
            s.df_kv_len = s.pos;
            s.df_ring_valid_from = s.pos;
        }
    }

    // --------------------------------------------------------------------------------------------
    // Phase 1: CB 1 — Deferred previous-round commit + Weight-Shared Batched DFlash 2 Drafting
    // --------------------------------------------------------------------------------------------
    const uint32_t H_df  = static_cast<uint32_t>(c.hidden_size);
    const uint32_t Hq_df = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv_df = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh_df = static_cast<uint32_t>(c.head_dim);
    const uint32_t gpu_cores = static_cast<uint32_t>(std::max(1, I.ctx.estimated_gpu_cores()));
    const double bw_gbs = I.ctx.estimated_bandwidth_gbs();

    // Populate embedded [anchor_b, MASK, ..., MASK] for all B streams into bspec.df_h.
    {
        float* hd = static_cast<float*>([(id<MTLBuffer>)I.bspec.df_h contents]);
        for (uint32_t b = 0u; b < B; ++b) {
            float* hb = hd + static_cast<size_t>(b) * B_blk * H_df;
            I.embed.gather_f32(&anchor_tokens[b], 1, hb);
            for (uint32_t r = 1u; r < B_blk; ++r) {
                std::memcpy(hb + static_cast<size_t>(r) * H_df, I.df.mask_embed.data(), size_t(H_df) * sizeof(float));
            }
        }
    }

    // Defect #47: per-lane seen_bitsets keep GPU draft selection active for any number of penalty lanes.
    (void)n_penalty_lanes;
    const bool use_gpu_select = I.df.engine->has_gpu_codebooks() && I.df.pso.cand_select != nil;
    double draft_gpu_ms = 0.0;
    const bool had_pending = I.bspec.pending.active;
    const Impl::BatchSpecState::PendingCommit saved_pending = had_pending ? I.bspec.pending : Impl::BatchSpecState::PendingCommit{};
    int saved_df_kv_len[Impl::kMaxSpecBatch] = {};
    if (had_pending) {
        for (uint32_t b = 0u; b < saved_pending.B; ++b) {
            saved_df_kv_len[b] = I.slots[saved_pending.seqs[b]].df_kv_len;
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1a. Flush deferred commit from the previous batched spec round inside this CB (saves a full CB wait).
        if (I.bspec.pending.active) {
            I.encode_batch_spec_commit(enc);
            q4m::barrier(enc);
        }

        // 1b. Build per-stream DFlash descriptors AFTER pending commit has updated s.df_kv_len.
        DFlashBatchStreamDesc sdesc[Impl::kMaxSpecBatch]{};
        bool all_small_v = true;
        bool all_small_bs = true;
        for (uint32_t b = 0u; b < B; ++b) {
            const Impl::SeqSlot& s = I.slots[seqs[b]];
            const int valid_ctx = std::max(0, s.df_kv_len - s.df_ring_valid_from);
            const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, c.sliding_window));
            uint32_t ns = q4m::choose_splits(
                eff_ctx + B_blk, B_blk, Hq_df, Hkv_df, Dh_df, gpu_cores, bw_gbs,
                Impl::BatchSpecState::kSplitSlotsPerSeq, 16u, 16u, 32u);
            ns = std::clamp(ns, 1u, std::min(Impl::BatchSpecState::kSplitSlotsPerSeq / (B_blk * Hq_df),
                                             std::max(1u, (eff_ctx + B_blk + 31u) / 32u)));
            sdesc[b].start_pos       = static_cast<uint32_t>(s.pos);
            sdesc[b].kv_len          = static_cast<uint32_t>(s.df_kv_len);
            sdesc[b].ring_valid_from = static_cast<uint32_t>(std::max(0, s.df_ring_valid_from));
            sdesc[b].rope_delta      = static_cast<int32_t>(s.rope_delta);
            sdesc[b].num_splits      = ns;
            sdesc[b].k_cache         = &s.df_k_cache;
            sdesc[b].v_cache         = &s.df_v_cache;
            if (!(I.df.small_vocab != 0u && I.df.small_rows != 0u && I.df.buf_row_map != nil &&
                  s.df_n_high * 64u <= s.df_n_seen)) all_small_v = false;
            if (!(I.df.bs && I.df.bs_small != 0u && I.df.bs_head.has_small_table() &&
                  s.df_n_high * 64u <= s.df_n_seen)) all_small_bs = false;
        }

        // 1c. Weight-shared batched DFlash decoder layers + selector hidden_proj over only out_P = S - 1 rows/stream.
        const uint32_t out_P = S - 1u;
        const uint32_t tot_out_P = B * out_P;
        const DFlashDraftCoreBuffers db{
            I.bspec.df_h, I.bspec.df_x, I.bspec.df_x2, I.bspec.df_dyn,
            I.bspec.df_q, I.bspec.df_k, I.bspec.df_v,
            I.bspec.df_q_h, I.bspec.df_kn, I.bspec.df_vn, I.bspec.df_attn_out,
            I.bspec.df_split_o, I.bspec.df_split_lse, I.bspec.df_o, I.bspec.df_mlp_mid,
            I.df.buf_sk_part, I.bspec.df_sel_h, I.df.buf_dummy, nullptr, nullptr
        };
        I.df.engine->encode_draft_core_batch(enc, I.df.pso, I.df.lin_exec, db,
                                             sdesc, B, Impl::BatchSpecState::kSplitSlotsPerSeq, out_P);
        q4m::barrier(enc);

        // 1d. Draft LM head top-K over packed [B * out_P, H] rows (1 single pass whenever B * out_P <= P_df!).
        const bool run_bs = I.df.bs && I.df.bs_head.ready() && (I.df.bs_mode == 2 || !all_small_v);
        if (run_bs) {
            const bool small_bs = (I.df.bs_mode == 2) && all_small_bs;
            const uint32_t bs_cap = std::max<uint32_t>(1u, I.df.bs_head.max_batch());
            const size_t x_row_b  = size_t(H_df) * sizeof(uint16_t);
            const size_t tk_row_b = size_t(I.df.sel_top_k) * sizeof(LogitCand);
            for (uint32_t r0 = 0u; r0 < tot_out_P; r0 += bs_cap) {
                const uint32_t chunk = std::min(bs_cap, tot_out_P - r0);
                I.df.bs_head.encode_topk(enc, I.bspec.df_x,
                                         I.lm_head.w.buffer, I.lm_head.w.offset,
                                         I.lm_head.s.buffer, I.lm_head.s.offset,
                                         I.lm_head.b.buffer, I.lm_head.b.offset,
                                         chunk, small_bs, small_bs ? I.df.bs_extra_small : I.df.bs_extra,
                                         I.df.sel_top_k, I.bspec.df_topk_out,
                                         size_t(r0) * x_row_b, size_t(r0) * tk_row_b);
            }
        } else {
            DFlashGpuLmHeadArgs lha{};
            lha.x_f16_buf       = I.bspec.df_x;
            lha.logits_buf      = I.verify.vlogits;
            lha.row_map_buf     = all_small_v ? I.df.buf_row_map : nil;
            lha.part_cands_buf  = I.df.buf_topk_part;
            lha.out_cands_buf   = I.bspec.df_topk_out;
            lha.num_rows        = tot_out_P;
            lha.v_eff           = all_small_v ? I.df.small_rows : static_cast<uint32_t>(V);
            lha.max_part_chunks = std::max<uint32_t>(256u, q4m::ceil_div(static_cast<uint32_t>(V), 2048u));
            lha.top_k           = I.df.sel_top_k;
            I.df.engine->encode_lmhead_topk_fast(enc, I.df.pso.lmh_q4, I.df.pso.topk_p1_idx,
                                                 I.df.pso.topk_p2, I.lm_head.w, I.lm_head.s, I.lm_head.b, lha);
        }

        // 1e. Per-stream GPU CandidateSelector (all B streams execute concurrently in parallel!).
        if (use_gpu_select) {
            const size_t tk_stride = size_t(out_P) * I.df.sel_top_k * sizeof(LogitCand);
            const size_t sh_stride = size_t(out_P) * static_cast<size_t>(c.selector_rank) * sizeof(uint16_t);
            const size_t id_stride = size_t(B_blk) * sizeof(int);
            const size_t dd_stride = size_t(P_df) * sizeof(DraftDist);
            for (uint32_t b = 0u; b < B; ++b) {
                DFlashGpuSelectArgs sa{};
                sa.topk_cands_buf      = I.bspec.df_topk_out;
                sa.topk_cands_off      = size_t(b) * tk_stride;
                sa.sel_h_f16_buf       = I.bspec.df_sel_h;
                sa.sel_h_f16_off       = size_t(b) * sh_stride;
                sa.out_token_ids_buf   = I.bspec.df_draft_ids;
                sa.out_token_ids_off   = size_t(b) * id_stride;
                sa.out_draft_dists_buf = I.bspec.df_draft_dists;
                sa.out_draft_dists_off = size_t(b) * dd_stride;
                sa.anchor_token        = anchor_tokens[b];
                sa.write_anchor_at_0   = true;
                sa.cand_k              = I.df.sel_top_k;
                sa.num_pos             = out_P;
                Sampler* smp = samplers ? samplers[b] : nullptr;
                if (smp != nullptr) {
                    const SamplerConfig& sc = smp->config();
                    sa.sampled          = !smp->is_greedy();
                    sa.temperature      = sc.temperature;
                    sa.top_k            = sc.top_k;
                    sa.top_p            = sc.top_p;
                    sa.repeat_penalty   = sc.repeat_penalty;
                    sa.presence_penalty = sc.presence_penalty;
                    sa.seed             = smp->next_seed();
                    if (smp->has_penalties() && I.bspec.seen_bitsets != nil && I.bspec.seen_words > 0u) {
                        const size_t lane_off_bytes = size_t(b) * size_t(I.bspec.seen_words) * sizeof(uint32_t);
                        auto* lane_words = static_cast<uint32_t*>([(id<MTLBuffer>)I.bspec.seen_bitsets contents]) +
                                           size_t(b) * size_t(I.bspec.seen_words);
                        I.bspec.seen_mirrors[b].sync(smp, lane_words, static_cast<uint32_t>(V));
                        sa.seen_mask_buf = I.bspec.seen_bitsets;
                        sa.seen_mask_off = lane_off_bytes;
                        sa.seen_mask_len = static_cast<uint32_t>(V);
                    }
                }
                I.df.engine->encode_candidate_select(enc, I.df.pso.cand_select, sa, /*trailing_barrier=*/false);
            }
        }
        [enc endEncoding];
        [cb commit];
        mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            // Defect #9: restore deferred commit state on failed draft command buffer.
            if (had_pending) {
                I.bspec.pending = saved_pending;
                for (uint32_t b = 0u; b < saved_pending.B; ++b) {
                    I.slots[saved_pending.seqs[b]].df_kv_len = saved_df_kv_len[b];
                }
            }
            MetalContext::check_command_buffer(cb, "qwen4 batch spec draft");
        }
        draft_gpu_ms = q4m::cb_gpu_ms(cb);
    }

    // Collect drafted [B, S] token grid and per-stream DraftDists.
    std::vector<int> all_tokens(size_t(M), 0);
    std::vector<DraftDist> cpu_dists;
    const DraftDist* dds_base = static_cast<const DraftDist*>([(id<MTLBuffer>)I.bspec.df_draft_dists contents]);
    if (use_gpu_select) {
        const int* ids = static_cast<const int*>([(id<MTLBuffer>)I.bspec.df_draft_ids contents]);
        for (uint32_t b = 0u; b < B; ++b) {
            all_tokens[size_t(b) * S] = anchor_tokens[b];
            const int* row_ids = ids + size_t(b) * B_blk;
            for (uint32_t s = 1u; s < S; ++s) {
                const int tok = row_ids[s];
                all_tokens[size_t(b) * S + s] = (tok >= 0 && tok < V) ? tok : 0;
            }
        }
    } else {
        const uint32_t out_P = S - 1u;
        cpu_dists.resize(size_t(B) * P_df);
        const LogitCand* all_tk = static_cast<const LogitCand*>([(id<MTLBuffer>)I.bspec.df_topk_out contents]);
        const uint16_t* all_sh  = static_cast<const uint16_t*>([(id<MTLBuffer>)I.bspec.df_sel_h contents]);
        std::vector<int> tmp_ids(P_df, 0);
        for (uint32_t b = 0u; b < B; ++b) {
            const LogitCand* tk_b = all_tk + size_t(b) * out_P * I.df.sel_top_k;
            const uint16_t* sh_b  = all_sh + size_t(b) * out_P * static_cast<size_t>(c.selector_rank);
            Sampler* smp = samplers ? samplers[b] : nullptr;
            if (!smp || smp->is_greedy()) {
                I.df.engine->select_greedy(anchor_tokens[b], tk_b, sh_b, tmp_ids.data(),
                                           1.0f, 0.0f, nullptr, 0, static_cast<int>(I.df.sel_top_k),
                                           static_cast<int>(out_P));
            } else {
                const SamplerConfig& sc = smp->config();
                const uint32_t* seen_ptr = nullptr;
                size_t seen_bits_len = 0u;
                if (smp->has_penalties() && I.compactor.ready()) {
                    I.compactor.sync_seen(smp);
                    seen_ptr = I.compactor.seen_bitset_words();
                    seen_bits_len = static_cast<size_t>(I.compactor.seen_words()) * 32u;
                }
                I.df.engine->select_sampled(anchor_tokens[b], tk_b, sh_b, sc.temperature, smp->next_seed(),
                                            tmp_ids.data(), cpu_dists.data() + size_t(b) * P_df,
                                            sc.top_k, sc.top_p, sc.repeat_penalty, sc.presence_penalty,
                                            seen_ptr, seen_bits_len, static_cast<int>(I.df.sel_top_k),
                                            static_cast<int>(out_P));
            }
            all_tokens[size_t(b) * S] = anchor_tokens[b];
            for (uint32_t s = 1u; s < S; ++s) {
                const int tok = tmp_ids[s - 1u];
                all_tokens[size_t(b) * S + s] = (tok >= 0 && tok < V) ? tok : 0;
            }
        }
        dds_base = cpu_dists.data();
    }

    // --------------------------------------------------------------------------------------------
    // Phase 2: Prepare Paged COW KV for S speculative tokens per stream
    // --------------------------------------------------------------------------------------------
    std::vector<std::vector<RadixKvPool::CowCopyOp>> per_seq_cow(B);
    std::vector<int> old_pos(B, 0);
    bool cow_finished = false;
    OnUnwind kv_unwind([&]() {
        for (uint32_t b = 0u; b < B; ++b) {
            Impl::SeqSlot& s = I.slots[seqs[b]];
            if (!cow_finished && !per_seq_cow[b].empty()) {
                I.kv_pool.rollback_cow_ops(s.kv_pages, per_seq_cow[b]);
            }
            I.kv_pool.truncate_seq(s.kv_pages, old_pos[b]);
        }
    });

    for (uint32_t b = 0u; b < B; ++b) {
        Impl::SeqSlot& s = I.slots[seqs[b]];
        old_pos[b] = s.pos;
        I.prepare_kv_write_pages(s.kv_pages, old_pos[b], static_cast<int>(S), /*sync_single_pt=*/false, &per_seq_cow[b]);
    }
    std::vector<RadixKvPool::CowCopyOp> all_cow;
    for (uint32_t b = 0u; b < B; ++b) all_cow.insert(all_cow.end(), per_seq_cow[b].begin(), per_seq_cow[b].end());
    if (!all_cow.empty()) {
        I.execute_cow_ops(all_cow);
        for (uint32_t b = 0u; b < B; ++b) {
            if (!per_seq_cow[b].empty()) I.kv_pool.finish_cow_ops(per_seq_cow[b]);
        }
        cow_finished = true;
    }

    size_t max_pages = 1u;
    for (uint32_t b = 0u; b < B; ++b) max_pages = std::max(max_pages, I.slots[seqs[b]].kv_pages.size());
    const uint32_t pt_stride = static_cast<uint32_t>((max_pages + 7u) & ~size_t(7u));
    I.ensure_batch_pt_capacity(size_t(B) * pt_stride);
    uint32_t* pt_dst = static_cast<uint32_t*>([(id<MTLBuffer>)I.buf_batch_pt contents]);
    q4m::Q4bSlotPtrsHost slot_ptrs{};
    uint32_t max_pos = 0u, max_kv_len = 0u;
    bool any_sparse = false;
    for (uint32_t b = 0u; b < B; ++b) {
        const Impl::SeqSlot& s = I.slots[seqs[b]];
        slot_ptrs.slot[b] = [(id<MTLBuffer>)s.state_buf gpuAddress];
        const uint32_t last_sp = static_cast<uint32_t>(s.pos) + S - 1u;
        max_pos = std::max(max_pos, last_sp);
        max_kv_len = std::max(max_kv_len, last_sp + 1u);
        if (I.bd.qsa && (uint64_t(last_sp) + 1u) / I.bd.qsa_dims.compress > I.bd.qsa_dims.topk) {
            any_sparse = true;
        }
        uint32_t* row = pt_dst + size_t(b) * pt_stride;
        for (size_t p = 0; p < s.kv_pages.size(); ++p) row[p] = I.kv_pool.packed_id(s.kv_pages[p]);
    }

    const size_t n_ple = I.ples.size();
    std::vector<std::vector<std::vector<std::vector<int64_t>>>> ple_step_hists(n_ple);
    std::vector<std::vector<uint32_t>> pre_ple_head(n_ple, std::vector<uint32_t>(B, 0u));
    std::vector<std::vector<uint32_t>> pre_ple_valid(n_ple, std::vector<uint32_t>(B, 0u));
    for (size_t pi = 0; pi < n_ple; ++pi) {
        for (uint32_t b = 0u; b < B; ++b) {
            const Impl::SeqSlot& s = I.slots[seqs[b]];
            if (pi < s.ple_head.size())  pre_ple_head[pi][b]  = s.ple_head[pi];
            if (pi < s.ple_valid.size()) pre_ple_valid[pi][b] = s.ple_valid[pi];
        }
    }

    // Gather all M = B * S target embeddings into I.e.
    I.embed.gather_f32(all_tokens.data(), static_cast<int>(M), static_cast<float*>([(id<MTLBuffer>)I.e contents]));

    // --------------------------------------------------------------------------------------------
    // Phase 3: CB 2 — Qwen4 Target Batched Verify (M = B * S rows, non-mutating GDN/PLE/QSA)
    // --------------------------------------------------------------------------------------------
    const bool fast_m16 = (M <= q4m::Branches::kFastBatchRows);
    const MTLDispatchType enc_type = fast_m16 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
    auto bind_slot_res = [&](id<MTLComputeCommandEncoder> e) {
        if (I.ctx.supports_residency_set()) return;
        __unsafe_unretained id<MTLResource> res[Impl::kMaxSpecBatch];
        for (uint32_t b = 0u; b < B; ++b) res[b] = (id<MTLBuffer>)I.slots[seqs[b]].state_buf;
        [e useResources:res count:B usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    };

    bool lane_compacted[Impl::kMaxSpecBatch] = {};
    double verify_gpu_ms = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        std::vector<id<MTLCommandBuffer>> committed;
        auto end_enc = [&]() {
            if (enc != nil) { [enc endEncoding]; enc = nil; }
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
            for (id<MTLCommandBuffer> cbuf : committed) [cbuf waitUntilCompleted];
        });

        cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
        enc = [cb computeCommandEncoderWithDispatchType:enc_type];
        bind_slot_res(enc);

        I.hc.encode_tile(enc, I.e, I.h, M);
        q4m::barrier(enc);

        const uint32_t h_elems = M * HC * D;
        const uint32_t gqa = I.bd.Hq / I.bd.Hkv;
        const float attn_scale_log2 = (1.0f / std::sqrt(float(I.bd.Dh))) * 1.4426950408889634f;

        for (size_t si = 0; si < I.exec_steps.size(); ++si) {
            const Impl::ExecStep& st = I.exec_steps[si];
            const size_t li = st.layer_idx;
            const Impl::Layer& L = I.layers[li];

            if (st.save_anchor) {
                I.br.encode_copy_f32(enc, I.h, 0, I.h_anchor, 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.workspace_entry) {
                I.loop.encode_workspace_entry(enc, st.pass, I.h_anchor, I.h_sprev, I.h, M, /*precompute_mixers=*/true, 0u);
            }
            if (st.cross_mixer) {
                I.loop.encode_mixer(enc, st.pass, static_cast<int>(li), I.h, I.h_sprev, M, /*z_precomputed=*/true, 0u);
            }

            if (L.ple >= 0) {
                const size_t pi = static_cast<size_t>(L.ple);
                if (si > 0u) flush();
                std::vector<const std::vector<int64_t>*> in_ptrs(B);
                for (uint32_t b = 0u; b < B; ++b) {
                    in_ptrs[b] = (pi < I.slots[seqs[b]].ple_hist.size()) ? &I.slots[seqs[b]].ple_hist[pi] : nullptr;
                }
                I.ples[pi]->prepare_batch_spec(all_tokens.data(), B, S, in_ptrs.data(), ple_step_hists[pi]);
                I.ples[pi]->encode_batch_gate(enc, I.h, M);

                q4m::Q4bPleParamsHost pp{};
                pp.B = B;
                pp.dil = I.ples[pi]->ngram_size();
                pp.ple_off_bytes = static_cast<uint32_t>(I.slot_layout.ple_offs[pi]);
                pp.S = S;
                for (uint32_t b = 0u; b < B; ++b) {
                    pp.head[b]  = pre_ple_head[pi][b];
                    pp.valid[b] = pre_ple_valid[pi][b];
                }
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.ple_verify];
                bind_buffers(enc, {I.h, I.ples[pi]->key_buf(), I.ples[pi]->val_buf(),
                                   I.ples[pi]->sig_buf(), I.ples[pi]->cw_buf(), I.bspec.ple_nc[pi]});
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:6];
                [enc setBytes:&pp length:sizeof(pp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((HC * D + 255u) / 256u, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                q4m::barrier(enc);
            }

            I.hc.encode_mix(enc, L.attn_hc, I.h, I.x, I.inject, M);
            q4m::barrier(enc);

            // Capture DFlash 2 target layer hidden states for all M = B * S rows.
            if (li > 0u) {
                const bool cap_prev = (I.loop.active() && static_cast<int>(li) == I.loop.config().core_start)
                                          ? (st.pass == 0)
                                          : st.is_final_pass;
                if (cap_prev) {
                    const int df_slot = I.df.engine->target_capture_slot(static_cast<int>(li) - 1);
                    if (df_slot >= 0) I.encode_df_capture(enc, I.x, 0u, 0u, M, static_cast<uint32_t>(df_slot));
                }
            }

            const bool br_edit = I.edit.has_branch(li);
            const bool br_inj = fast_m16 && !br_edit;
            const size_t st_idx = static_cast<size_t>(st.state);

            if (L.attn) {
                const q4m::KvCache& kc = I.kv[st_idx];
                if (!I.ctx.supports_residency_set()) I.use_kv_slab_resources(enc, kc, I.kv_pool.num_slabs(), true);
                const bool has_qsa = I.bd.qsa && L.at.idx.proj.out != 0u;
                const bool use_sparse = has_qsa && any_sparse;

                I.br.encode_attn_in_proj(enc, L.at, I.x, M, use_sparse);
                q4m::barrier(enc);

                q4m::Q4bAttnPrepParamsHost ap{};
                ap.B = M;
                ap.pt_stride = pt_stride;
                ap.rotary_dim = I.bd.rotary_dim;
                ap.proj_stride = has_qsa ? (use_sparse ? (I.bd.qsa_dims.IH + 1u) * I.bd.qsa_dims.ID : I.bd.qsa_dims.ID) : 0u;
                ap.k_off = has_qsa ? (use_sparse ? I.bd.qsa_dims.IH * I.bd.qsa_dims.ID : 0u) : 0u;
                ap.do_q = use_sparse ? 1u : 0u;
                ap.qsa_tail_off_bytes = static_cast<uint32_t>(I.slot_layout.qsa_tail_off(st_idx));
                ap.S = S;
                ap.rope_theta = I.bd.rope_theta;
                ap.eps = I.bd.eps;
                const uint32_t cr = has_qsa ? I.bd.qsa_dims.compress : 0u;
                for (uint32_t b = 0u; b < B; ++b) {
                    const Impl::SeqSlot& s = I.slots[seqs[b]];
                    for (uint32_t j = 0u; j < S; ++j) {
                        const uint32_t row = b * S + j;
                        ap.seq_pos[row]      = static_cast<uint32_t>(s.pos) + j;
                        ap.seq_rope_pos[row] = static_cast<int32_t>(s.pos + static_cast<int>(j) + s.rope_delta);
                    }
                    if (cr > 1u && (static_cast<uint32_t>(s.pos) % cr) != 0u) {
                        const uint32_t first = static_cast<uint32_t>(s.pos) - (static_cast<uint32_t>(s.pos) % cr);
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
                [enc setBuffer:(id<MTLBuffer>)(has_qsa ? I.bspec.qsa_k[st_idx] : I.br.buf_dummy()) offset:0 atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(I.bd.Hq + I.bd.Hkv + (has_qsa ? (I.bd.qsa_dims.IH + 1u) : 0u), M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                q4m::barrier(enc);

                if (!use_sparse) {
                    uint32_t splits = q4m::choose_splits(
                        max_kv_len, M, I.bd.Hq, I.bd.Hkv, I.bd.Dh, gpu_cores, bw_gbs,
                        q4m::kMaxSplitSlots, gqa, I.bd.kv_bits, /*BK=*/8u);
                    splits = std::clamp(splits, 1u, std::max(1u, q4m::kMaxSplitSlots / (M * I.bd.Hq)));

                    q4m::Q4bAttnDecParamsHost dp{};
                    dp.B = M;
                    dp.pt_stride = pt_stride;
                    dp.num_splits = splits;
                    dp.S = S;
                    dp.scale_log2 = attn_scale_log2;
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t sp = static_cast<uint32_t>(I.slots[seqs[b]].pos);
                        for (uint32_t j = 0u; j < S; ++j) dp.seq_kv_len[b * S + j] = sp + j + 1u;
                    }
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.attn_dec];
                    bind_buffers(enc, {I.br.buf_yg(), kc.buf_slab_table, I.buf_batch_pt, I.br.buf_z(),
                                       splits == 1u ? I.br.buf_gn() : I.br.buf_split_o(),
                                       splits == 1u ? I.br.buf_dummy() : I.br.buf_split_lse()});
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(I.bd.Hkv, splits, M)
                        threadsPerThreadgroup:MTLSizeMake(32u * gqa, 1, 1)];
                    if (splits > 1u) {
                        q4m::barrier(enc);
                        I.br.encode_attn_combine(enc, M, splits);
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
                        (qd.topk + 1u) * qd.compress, M, I.bd.Hq, I.bd.Hkv, I.bd.Dh, gpu_cores, bw_gbs,
                        q4m::kMaxSplitSlots, gqa, I.bd.kv_bits);
                    splits = std::clamp(splits, 1u, std::max(1u, q4m::kMaxSplitSlots / (M * I.bd.Hq)));

                    q4m::Q4bQsaParamsHost qp{};
                    qp.B = M;
                    qp.pt_stride = pt_stride;
                    qp.score_stride = score_stride;
                    qp.topk = qd.topk;
                    qp.sel_stride = I.br.qsa().sel_stride();
                    qp.num_splits = splits;
                    qp.slice = slice;
                    qp.cand_stride = parts * qd.topk;
                    qp.score_div = std::sqrt(float(qd.ID));
                    qp.scale_log2 = attn_scale_log2;
                    qp.S = S;
                    for (uint32_t b = 0u; b < B; ++b) {
                        const uint32_t sp = static_cast<uint32_t>(I.slots[seqs[b]].pos);
                        for (uint32_t j = 0u; j < S; ++j) qp.seq_pos[b * S + j] = sp + j;
                    }

                    id scores_b = I.br.qsa().scores_buf();
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_score];
                    bind_buffers(enc, {I.br.qsa().q_buf(), kc.buf_slab_table, scores_b, I.buf_batch_pt});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(max_nb, 32u), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    q4m::barrier(enc);

                    if (parts > 0u) {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_topk_part];
                        bind_buffers(enc, {scores_b, I.br.qsa().cand_s_buf(), I.br.qsa().cand_i_buf()});
                        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(parts, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(I.batch_pso.qsa_topk_tg, 1, 1)];
                        q4m::barrier(enc);

                        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_topk_merge];
                        bind_buffers(enc, {I.br.qsa().cand_s_buf(), I.br.qsa().cand_i_buf(), I.br.qsa().sel(), I.br.qsa().cnt()});
                        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(I.batch_pso.qsa_topk_tg, 1, 1)];
                    } else {
                        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.qsa_topk_whole];
                        bind_buffers(enc, {scores_b, I.br.qsa().sel(), I.br.qsa().cnt()});
                        [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(I.batch_pso.qsa_topk_tg, 1, 1)];
                    }
                    q4m::barrier(enc);

                    id qsa_attn_pso = (M > 8u && splits == 1u) ? I.batch_pso.qsa_attn32 : I.batch_pso.qsa_attn16;
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)qsa_attn_pso];
                    bind_buffers(enc, {I.br.buf_yg(), kc.buf_slab_table, I.buf_batch_pt,
                                       I.br.qsa().sel(), I.br.qsa().cnt(), I.br.buf_z(),
                                       splits == 1u ? I.br.buf_gn() : I.br.buf_split_o(),
                                       splits == 1u ? I.br.buf_dummy() : I.br.buf_split_lse()});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(M, I.bd.Hkv, splits)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (splits > 1u) {
                        q4m::barrier(enc);
                        I.br.encode_attn_combine(enc, M, splits);
                    }
                    q4m::barrier(enc);
                }

                I.br.encode_out(enc, L.at.o, I.br.buf_gn(), I.y, M, br_inj ? I.h : nil, br_inj ? I.inject : nil);
                q4m::barrier(enc);
            } else {
                I.br.encode_gdn_in_proj(enc, L.gdn, I.x, M);
                q4m::barrier(enc);

                q4m::Q4bGdnParamsHost gp{};
                gp.B = B;
                gp.Dk = I.bd.Dk;
                gp.Dv = I.bd.Dv;
                gp.conv_off_bytes = static_cast<uint32_t>(I.slot_layout.gdn_conv_off(st_idx));
                gp.ssm_off_bytes  = static_cast<uint32_t>(I.slot_layout.gdn_ssm_off(st_idx));
                gp.eps_qk = 1e-6f / float(I.bd.Dk);
                gp.eps_norm = I.bd.eps;
                gp.S = S;

                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.gdn_prework_verify];
                bind_buffers(enc, {I.br.buf_qkv(), L.gdn.conv_w, I.br.buf_a(), I.br.buf_b(), L.gdn.A_log, L.gdn.dt_bias});
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:6];
                bind_buffers(enc, {I.br.buf_q(), I.bspec.gdn_k[st_idx], I.bspec.gdn_v[st_idx],
                                   I.bspec.gdn_g[st_idx], I.bspec.gdn_beta[st_idx], I.bspec.gdn_qkv[st_idx]}, 7);
                [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2u * I.bd.Hk + I.bd.Hv, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                q4m::barrier(enc);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.batch_pso.gdn_rec_verify];
                bind_buffers(enc, {I.br.buf_q(), I.bspec.gdn_k[st_idx], I.bspec.gdn_v[st_idx],
                                   I.bspec.gdn_g[st_idx], I.bspec.gdn_beta[st_idx], I.br.buf_z(), L.gdn.norm});
                [enc setBytes:&slot_ptrs length:sizeof(slot_ptrs) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)I.br.buf_gn() offset:0 atIndex:8];
                [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(I.bd.Hv, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(I.batch_pso.gdn_rec_tg, 1, 1)];
                q4m::barrier(enc);

                I.br.encode_out(enc, L.gdn.out, I.br.buf_gn(), I.y, M, br_inj ? I.h : nil, br_inj ? I.inject : nil);
                q4m::barrier(enc);
            }

            if (br_edit) {
                I.encode_edit(enc, I.edit.br_slot[li], I.edit.br_s[li], I.y, nil, nil, M);
                q4m::barrier(enc);
            }
            if (!br_inj) I.hc.encode_inject_mix(enc, L.mlp_hc, I.h, I.y, I.x, I.inject, M);
            else         I.hc.encode_mix(enc, L.mlp_hc, I.h, I.x, I.inject, M);
            q4m::barrier(enc);

            const bool mlp_edit = I.edit.has_moe(li);
            if (I.has_qtip_layer(li)) {
                const bool do_inj = fast_m16 && (M <= I.qtip_max_rows);
                I.encode_qtip_moe(enc, li, I.x, I.y, do_inj ? I.h : nil, do_inj ? I.inject : nil, M, do_inj);
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, do_inj ? I.h : nil, do_inj ? I.inject : nil, M);
                    q4m::barrier(enc);
                }
                if (!do_inj) {
                    I.hc.encode_inject(enc, I.h, I.y, I.inject, M);
                    q4m::barrier(enc);
                }
            } else if (fast_m16 && I.moe.encode_inject(enc, L.moe, I.x, I.y, I.h, I.inject, M)) {
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, I.h, I.inject, M);
                    q4m::barrier(enc);
                }
            } else {
                I.moe.encode(enc, L.moe, I.x, I.y, M);
                q4m::barrier(enc);
                if (mlp_edit) {
                    I.encode_edit(enc, I.edit.mlp_slot[li], I.edit.mlp_s[li], I.y, nil, nil, M);
                    q4m::barrier(enc);
                }
                I.hc.encode_inject(enc, I.h, I.y, I.inject, M);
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
                I.loop.encode_loop_cd(enc, I.h, ref_buf, I.h, M);
            }

            const size_t next_si = si + 1u;
            if (next_si < I.exec_steps.size() && next_si % 20u == 0u) flush();
        }

        I.hc.encode_final(enc, I.final_hc, I.h, I.x, M);
        q4m::barrier(enc);
        {
            const int df_last_slot = I.df.engine->target_capture_slot(static_cast<int>(I.layers.size()) - 1);
            if (df_last_slot >= 0) I.encode_df_capture(enc, I.x, 0u, 0u, M, static_cast<uint32_t>(df_last_slot));
        }

        id logits_out = all_greedy ? I.verify.vlogits : I.bspec.buf_vlogits_shared;
        if (all_greedy && I.can_use_fast_lmhead(M)) {
            I.fast_lmhead_enc.encode_argmax(enc, I.fast_lmhead_cache.view(), I.make_native_lm_head(),
                                            I.x, 0u, M, I.verify.vargmax, 0u, nil, 0u,
                                            I.fast_lmhead_k, /*x_is_f32=*/false);
        } else {
            I.br.encode_head_argmax_rows_at(enc, I.lm_head, I.x, 0, logits_out, 0, I.verify.vargmax, 0, M, /*write_logits=*/!all_greedy);
        }
        if (!all_greedy && I.compactor.ready()) {
            q4m::barrier(enc);
            for (uint32_t b = 0u; b < B; ++b) {
                Sampler* smp = samplers ? samplers[b] : nullptr;
                if (!smp || smp->is_greedy() || smp->compact_margin() <= 0.0f) continue;
                if (smp->has_penalties() && n_penalty_lanes > 1) continue;
                I.compactor.encode_from_argmax(enc, logits_out, I.verify.vargmax, S, smp, /*row_offset=*/b * S);
                lane_compacted[b] = true;
            }
        }

        end_enc();
        [cb commit];
        committed.push_back(cb);
        mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
        for (id<MTLCommandBuffer> cbuf : committed) MetalContext::check_command_buffer(cbuf, "qwen4 batch spec verify");
        verify_gpu_ms = q4m::cb_span_ms(committed.front(), cb);
    }

    // --------------------------------------------------------------------------------------------
    // Phase 4: Per-Stream Lossless Verification & Host Metadata Commit
    // --------------------------------------------------------------------------------------------
    const uint32_t* all_am = static_cast<const uint32_t*>([(id<MTLBuffer>)I.verify.vargmax contents]);
    const float* all_lg = all_greedy ? nullptr
        : static_cast<const float*>([(id<MTLBuffer>)I.bspec.buf_vlogits_shared contents]);
    const LogitCand* comp_cands = I.compactor.ready() ? I.compactor.cands_host() : nullptr;
    const uint32_t* comp_cnts   = I.compactor.ready() ? I.compactor.counts_host() : nullptr;
    const std::vector<int>& eos = I.info.eos_token_ids;
    auto is_eos = [&](int tok) { return std::find(eos.begin(), eos.end(), tok) != eos.end(); };

    Impl::BatchSpecState::PendingCommit& pend = I.bspec.pending;
    pend.active = true;
    pend.B = B;
    pend.S = S;
    pend.ple_head  = pre_ple_head;
    pend.ple_valid = pre_ple_valid;

    int total_drafted = 0, total_accepted = 0, total_emitted = 0;
    for (uint32_t b = 0u; b < B; ++b) {
        const SeqId sid = seqs[b];
        Impl::SeqSlot& s = I.slots[sid];
        const int* vt_b = all_tokens.data() + size_t(b) * S;
        const int rem_ctx = I.ctx_limit - old_pos[b];
        const int mt = (max_tokens && max_tokens[b] > 0) ? std::min(max_tokens[b], rem_ctx) : rem_ctx;
        const int k_b = std::min(static_cast<int>(S) - 1, std::max(0, mt - 1));
        Sampler* smp = samplers ? samplers[b] : nullptr;
        const bool greedy = (!smp || smp->is_greedy());

        int acc = 0;
        if (greedy) {
            const auto res = mi::spec::verify_greedy_linear(k_b, vt_b, all_am + size_t(b) * S, eos, out_tokens[b]);
            acc = res.accepted;
        } else {
            const float* lg_rows[q4m::kQ4bMaxRows]{};
            const LogitCand* gc_rows[q4m::kQ4bMaxRows]{};
            const uint32_t* cnts_b = lane_compacted[b] ? (comp_cnts + size_t(b) * S) : nullptr;
            bool use_gc = lane_compacted[b] && comp_cands != nullptr && cnts_b != nullptr;
            if (use_gc) {
                for (int j = 0; j <= k_b; ++j) {
                    if (cnts_b[j] == 0u || cnts_b[j] > Impl::Verify::kMaxVerifyCands) { use_gc = false; break; }
                }
            }
            for (int j = 0; j <= k_b; ++j) {
                lg_rows[j] = all_lg + (size_t(b) * S + size_t(j)) * size_t(V);
                gc_rows[j] = use_gc ? (comp_cands + (size_t(b) * S + size_t(j)) * Impl::Verify::kMaxVerifyCands) : nullptr;
            }
            int eos_for_call = eos.empty() ? -1 : eos[0];
            for (int j = 0; j < k_b; ++j) {
                if (is_eos(vt_b[j + 1])) { eos_for_call = vt_b[j + 1]; break; }
            }
            const LinearBlockVerifyResult lbr = smp->verify_linear_block(
                k_b, vt_b + 1, dds_base + size_t(b) * P_df,
                use_gc ? nullptr : lg_rows, V,
                use_gc ? gc_rows : nullptr, use_gc ? cnts_b : nullptr,
                use_gc ? Impl::Verify::kMaxVerifyCands : 0u,
                /*observe_tokens=*/true, eos_for_call);
            acc = lbr.accepted_count;
            for (int j = 0; j < acc; ++j) out_tokens[b].push_back(vt_b[j + 1]);
            out_tokens[b].push_back(lbr.bonus_token);
        }

        const uint32_t keep_b = static_cast<uint32_t>(acc + 1);
        pend.seqs[b]       = sid;
        pend.keep[b]       = keep_b;
        pend.old_pos[b]    = static_cast<uint32_t>(old_pos[b]);
        pend.rope_delta[b] = static_cast<int32_t>(s.rope_delta);

        // Update slot host metadata for the keep_b committed tokens.
        for (uint32_t j = 0u; j < keep_b; ++j) {
            const int p_j = old_pos[b] + static_cast<int>(j);
            const int32_t rp = static_cast<int32_t>(p_j + s.rope_delta);
            const uint32_t rslot = static_cast<uint32_t>(p_j) & (Impl::kPos3dRing - 1u);
            s.pos3d_ring[rslot][0] = rp;
            s.pos3d_ring[rslot][1] = rp;
            s.pos3d_ring[rslot][2] = rp;
            s.token_history.push_back(vt_b[j]);
        }
        s.pos = old_pos[b] + static_cast<int>(keep_b);
        I.kv_pool.commit_tokens(s.kv_pages, old_pos[b], vt_b, static_cast<int>(keep_b), s.rope_delta, s.img_sig);
        I.kv_pool.truncate_seq(s.kv_pages, s.pos);
        for (size_t pi = 0; pi < n_ple; ++pi) {
            const uint32_t ns = I.ples[pi]->ns_rows();
            if (ns > 0u) s.ple_head[pi] = (pre_ple_head[pi][b] + keep_b) % ns;
            s.ple_valid[pi] = 1u;
            if (b < ple_step_hists[pi].size() && (keep_b - 1u) < ple_step_hists[pi][b].size()) {
                s.ple_hist[pi] = std::move(ple_step_hists[pi][b][keep_b - 1u]);
            }
        }
        // Track adaptive vocab statistics per slot.
        const uint32_t lim = (I.df.bs && I.df.bs_mode == 2) ? I.df.bs_vocab : I.df.normal_vocab;
        const uint32_t thr = (I.df.bs && I.df.bs_mode == 2) ? I.df.bs_small : I.df.small_vocab;
        if (thr != 0u) {
            for (uint32_t j = 0u; j < keep_b; ++j) {
                if (vt_b[j] >= 0 && static_cast<uint32_t>(vt_b[j]) < lim) {
                    ++s.df_n_seen;
                    s.df_n_high += (static_cast<uint32_t>(vt_b[j]) >= thr) ? 1u : 0u;
                }
            }
        }

        total_drafted  += k_b;
        total_accepted += acc;
        total_emitted  += static_cast<int>(keep_b);
    }

    if (stats != nullptr) {
        stats->gpu_ms += draft_gpu_ms + verify_gpu_ms;
        stats->tokens_processed += total_emitted;
        stats->mtp_drafted += total_drafted;
        stats->mtp_accepted += total_accepted;
    }
}

} // namespace mi
