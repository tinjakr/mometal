#include "qwen4_impl.hpp"

namespace mi {

void Qwen4Model::Impl::encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off,
                                         uint32_t dst_row_off, uint32_t n_rows, uint32_t slot_idx) const {
    if (n_rows == 0u) return;
    const DFlashConfig& c = df.engine->config();
    const q4m::DFlashCaptureParams cp{n_rows, dims.D, static_cast<uint32_t>(c.target_layer_ids.size()),
                                      slot_idx, src_row_off, dst_row_off};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.capture_f16];
    bind_buffers(enc, {src_f16, df.buf_capture});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(dims.D >> 2, n_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen4Model::Impl::encode_df_linear(id<MTLComputeCommandEncoder> enc, const DFlashQ4Weight& w, const __strong id* pso_set,
                                        id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M) const {
    if (M == 0u) return;
    const uint32_t N = w.out_dim, K = w.in_dim;
    auto dispatch = [&](int role, uint32_t m, size_t xo, size_t yo, MTLSize grid, MTLSize tg) {
        const q4m::QmmParams p{m, N, K, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_set[role]];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    };
    if (M == 1u) {
        dispatch(mi::LIN1_ST, 1u, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 8u), 1, 1), MTLSizeMake(32, 4, 1));
        return;
    }
    if (M <= 8u) {
        if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u)
            dispatch(M == 2u ? mi::LIN2_ST : mi::LIN3_ST, M, x_off, y_off,
                     MTLSizeMake(q4m::ceil_div(N, 16u), 1, 1), MTLSizeMake(128, 1, 1));
        else
            dispatch(mi::LIN8_ST, M, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        return;
    }
    auto block = [&](uint32_t m, size_t xo, size_t yo) {
        if (m <= 8u)
            dispatch(mi::LIN8_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        else if (m <= 16u || (m >= 25u && m <= 32u))
            dispatch(mi::LIN16_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 32u), q4m::ceil_div(m, 16u), 1), MTLSizeMake(256, 1, 1));
        else
            dispatch(mi::LIN24_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 16u), q4m::ceil_div(m, 24u), 1), MTLSizeMake(256, 1, 1));
    };
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        dispatch(mi::LINT_ST, main_m, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 64u), main_m / 64u, 1), MTLSizeMake(128, 1, 1));
        block(M - main_m, x_off + size_t(main_m) * K * 2u, y_off + size_t(main_m) * N * 4u);
        return;
    }
    if (M <= 48u) { block(M, x_off, y_off); return; }
    dispatch(mi::LINT_ST, M, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 64u), q4m::ceil_div(M, 64u), 1), MTLSizeMake(128, 1, 1));
}

void Qwen4Model::Impl::encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off,
                                                uint32_t n_rows, uint32_t pos_start,
                                                int32_t rope_offset_override) const {
    if (n_rows == 0u) return;
    const int32_t eff_rope_offset = (rope_offset_override == INT32_MIN) ? static_cast<int32_t>(rope_delta) : rope_offset_override;
    const DFlashConfig& c = df.engine->config();
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const uint32_t n_tgt = static_cast<uint32_t>(c.target_layer_ids.size());
    const DFlashQ4Weight& fc_w = df.engine->fc();
    const TensorView& hnorm = df.engine->hidden_norm();

    uint32_t done = 0u;
    while (done < n_rows) {
        const uint32_t sub = std::min(n_rows - done, Df::kCtxChunk);
        const size_t cap_off = size_t(cap_row_off + done) * n_tgt * H * sizeof(uint16_t);
        if (sub <= 8u && fc_w.in_dim >= 6144u) {
            const uint32_t sk = (sub == 1u) ? 2u : df.fc_sk;
            const q4m::QmmSkParams sp{sub, fc_w.out_dim, fc_w.in_dim, 0u, sk};
            if (sub == 1u) {
                if (fc_w.tile.valid() && df.pso_fc_t288_p1 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc_t288_p1];
                    bind_buffers(enc, {fc_w.tile, {df.buf_capture, cap_off}, df.buf_sk_part});
                    [enc dispatchThreadgroups:MTLSizeMake(fc_w.out_dim / 32u, 1, 2u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc[mi::LIN1_P]];
                    bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {df.buf_capture, cap_off}, df.buf_sk_part});
                    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(fc_w.out_dim, 8u), 1, sk) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
            } else if (fc_w.tile.valid() && df.pso_fc_t288_p != nil) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc_t288_p];
                bind_buffers(enc, {fc_w.tile, {df.buf_capture, cap_off}, df.buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(fc_w.out_dim / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc[sk == 8u ? mi::LIN8_P8 : mi::LIN8_P]];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {df.buf_capture, cap_off}, df.buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(fc_w.out_dim, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            q4m::barrier(enc);
            const q4m::DFlashSkNormParams snp{sub, H, sk, c.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sk == 2u ? df.pso.sk_rmsnorm_2 : df.pso.sk_rmsnorm_fc)];
            bind_buffers(enc, {df.buf_sk_part, hnorm, df.buf_x});
            [enc setBytes:&snp length:sizeof(snp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        } else {
            encode_df_linear(enc, fc_w, df.pso_fc, df.buf_capture, cap_off, df.buf_q, 0, sub);
            q4m::barrier(enc);
            const q4m::DFlashNormParams np{sub, H, c.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.rmsnorm];
            bind_buffers(enc, {df.buf_q, hnorm, df.buf_x});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        }

        const q4m::DFlashKvWriteParams kp{sub, Hkv, Dh, pos_start + done, win, c.rope_theta, c.rms_eps, eff_rope_offset};
        const size_t kv_slice = size_t(sub) * Hkv * Dh * sizeof(float);
        if (sub <= 8u) {
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                df.engine->encode_qkv_fused(enc, df.pso.kv_fused, nullptr, dl.k_proj, dl.v_proj,
                                            df.buf_x, 0, nil, 0, df.buf_k, off, df.buf_v, off, sub, /*trailing_barrier=*/false);
            }
            q4m::barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.kv_write];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                bind_buffers(enc, {{df.buf_k, off}, {df.buf_v, off}, dl.k_norm,
                                   df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            q4m::barrier(enc);
        } else {
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                encode_df_linear(enc, dl.k_proj, df.pso_kv, df.buf_x, 0, df.buf_k, off, sub);
                encode_df_linear(enc, dl.v_proj, df.pso_kv, df.buf_x, 0, df.buf_v, off, sub);
            }
            q4m::barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.kv_write];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                bind_buffers(enc, {{df.buf_k, off}, {df.buf_v, off}, dl.k_norm,
                                   df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            q4m::barrier(enc);
        }
        done += sub;
    }
}

void Qwen4Model::Impl::encode_df_context_commit_mrope(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off,
                                                      uint32_t n_rows, uint32_t pos_start,
                                                      const int* pos3d_cap, int end_rope_delta) const {
    if (n_rows == 0u) return;
    if (pos3d_cap == nullptr) {
        encode_df_context_commit(enc, cap_row_off, n_rows, pos_start);
        return;
    }
    const int n = static_cast<int>(n_rows);
    int r = 0;
    while (r < n) {
        const int t_r = pos3d_cap[static_cast<size_t>(r) * 3u + 0u];
        const int d_r = t_r - (static_cast<int>(pos_start) + r);
        if (r + 1 < n && pos3d_cap[static_cast<size_t>(r + 1) * 3u + 0u] == t_r) {
            int end_img = r + 1;
            while (end_img < n && pos3d_cap[static_cast<size_t>(end_img) * 3u + 0u] == t_r) ++end_img;
            const int img_delta = (end_img < n)
                ? (pos3d_cap[static_cast<size_t>(end_img) * 3u + 0u] - (static_cast<int>(pos_start) + end_img))
                : end_rope_delta;
            int end_run = end_img;
            while (end_run < n) {
                const int tr = pos3d_cap[static_cast<size_t>(end_run) * 3u + 0u];
                if (end_run + 1 < n && pos3d_cap[static_cast<size_t>(end_run + 1) * 3u + 0u] == tr) break;
                if (tr - (static_cast<int>(pos_start) + end_run) != img_delta) break;
                ++end_run;
            }
            encode_df_context_commit(enc, cap_row_off + static_cast<uint32_t>(r),
                                     static_cast<uint32_t>(end_run - r),
                                     pos_start + static_cast<uint32_t>(r), img_delta);
            r = end_run;
        } else {
            int end_txt = r + 1;
            while (end_txt < n) {
                const int tr = pos3d_cap[static_cast<size_t>(end_txt) * 3u + 0u];
                if (end_txt + 1 < n && pos3d_cap[static_cast<size_t>(end_txt + 1) * 3u + 0u] == tr) break;
                if (tr - (static_cast<int>(pos_start) + end_txt) != d_r) break;
                ++end_txt;
            }
            encode_df_context_commit(enc, cap_row_off + static_cast<uint32_t>(r),
                                     static_cast<uint32_t>(end_txt - r),
                                     pos_start + static_cast<uint32_t>(r), d_r);
            r = end_txt;
        }
    }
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

void Qwen4Model::Impl::encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler) {
    const DFlashConfig& c = df.engine->config();
    const uint32_t B = static_cast<uint32_t>(c.block_size);
    const uint32_t P = B - 1u;
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t I_df = static_cast<uint32_t>(c.intermediate_size);
    const uint32_t Hq = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const float eps = c.rms_eps;

    // 0. Commit deferred captured context rows from the previous round into DFlash's KV ring.
    if (df.pending_commit > 0) {
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        df.kv_len = df.pending_pos + df.pending_commit;
        df.pending_commit = 0;
    }

    const int valid_ctx = std::max(0, df.kv_len - df.ring_valid_from);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, c.sliding_window));
    const uint32_t gqa = Hq / std::max(1u, Hkv);
    uint32_t num_splits = q4m::choose_splits(
        eff_ctx + B, B, Hq, Hkv, Dh, static_cast<uint32_t>(std::max(1, ctx.estimated_gpu_cores())),
        ctx.estimated_bandwidth_gbs(), Df::kMaxSplitSlots, 16u, 16u, 32u);
    num_splits = std::clamp(num_splits, 1u, std::min(Df::kMaxSplitSlots / (B * Hq), std::max(1u, (eff_ctx + B + 31u) / 32u)));

    const q4m::DFlashNormParams np_b{B, H, eps};
    const q4m::DFlashQkvPrepParams qkvp{B, Hq, Hkv, Dh, static_cast<uint32_t>(start_pos), c.rope_theta, eps, static_cast<int32_t>(rope_delta)};
    q4m::UnifiedAttnParams up{};
    up.Q_batch = B;
    up.kv_len = static_cast<uint32_t>(df.kv_len);
    up.q_start_pos = static_cast<uint32_t>(start_pos);
    up.num_splits = num_splits;
    up.scale_log2 = (1.0f / std::sqrt(static_cast<float>(Dh))) * 1.4426950408889634f;
    up.window_size = win;
    up.sink_tokens = static_cast<uint32_t>(std::max(0, df.ring_valid_from));
    up.ring_capacity = win;
    up.mask_mode = 2u;
    up.mask_base_pos = static_cast<uint32_t>(start_pos);
    up.min_q_pos = static_cast<uint32_t>(start_pos);
    up.max_q_pos = static_cast<uint32_t>(start_pos) + B - 1u;
    up.num_q_heads = Hq;
    up.num_kv_heads = Hkv;
    up.head_dim = Dh;
    up.flags = q4m::UATTN_FLAG_OUT_F16 | q4m::UATTN_FLAG_Q_HALF_H8;

    // 1. Layer-0 input layernorm (buf_h already populated on CPU by embed.gather_f32).
    if (c.num_layers > 0) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.rmsnorm];
        bind_buffers(enc, {df.buf_h, df.engine->layer(0).input_layernorm, df.buf_x});
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);
    }

    // 2. Five DFlash 2 layers (causal GQA + dynamic causal conv + SwiGLU MLP).
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = df.engine->layer(l);
        df.engine->encode_kernel_proj_conv_prep(enc, df.pso.kp_conv, dl.attn_kernel_proj, dl.attn_base_kernel,
                                                df.buf_x, 0, df.buf_dyn, 0, df.buf_x2, 0, B);
        df.engine->encode_qkv_fused(enc, df.pso.qkv_fused, &dl.q_proj, dl.k_proj, dl.v_proj,
                                    df.buf_x2, 0, df.buf_q, 0, df.buf_k, 0, df.buf_v, 0, B);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.qkv_prep];
        bind_buffers(enc, {df.buf_q, df.buf_k, df.buf_v, dl.q_norm, dl.k_norm, df.buf_q_h, df.buf_kn, df.buf_vn});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        q4m::barrier(enc);

        const uint32_t n_qtiles = q4m::ceil_div(B * gqa, 16u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.attn_p1];
        bind_buffers(enc, {df.buf_q_h, df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)],
                           df.buf_dummy, df.buf_dummy, df.buf_dummy,
                           num_splits == 1u ? df.buf_attn_out : df.buf_split_o,
                           num_splits == 1u ? df.buf_dummy : df.buf_split_lse});
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        bind_buffers(enc, {df.buf_dummy, df.buf_dummy, df.buf_dummy, df.buf_kn, df.buf_vn}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4m::barrier(enc);
        if (num_splits > 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.attn_p2];
            bind_buffers(enc, {df.buf_split_o, df.buf_split_lse, df.buf_dummy, df.buf_attn_out});
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4m::barrier(enc);
        }

        df.engine->encode_o_proj_conv_fin_norm(
            enc, df.pso.oproj_conv, df.pso.rms_apply, dl.o_proj, dl.attn_base_kernel,
            dl.post_attention_layernorm, df.buf_attn_out, 0, df.buf_dyn, 0, df.buf_h, 0,
            df.buf_o, 0, df.buf_x, 0, B, 0u);
        df.engine->encode_kernel_proj_conv_prep(enc, df.pso.kp_conv, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                                                df.buf_x, 0, df.buf_dyn, 0, df.buf_x2, 0, B);

        const q4m::QmmParams swp{B, I_df, H, 0u};
        if (dl.gate_proj.tile.valid() && df.pso_sw8_t576 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_sw8_t576];
            bind_buffers(enc, {dl.gate_proj.tile, df.buf_x2, df.buf_mlp_mid});
            [enc setBytes:&swp length:sizeof(swp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(I_df / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_sw8];
            bind_buffers(enc, {dl.gate_proj.w, dl.gate_proj.s, dl.gate_proj.b,
                               dl.up_proj.w, dl.up_proj.s, dl.up_proj.b, df.buf_x2, df.buf_mlp_mid});
            [enc setBytes:&swp length:sizeof(swp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(I_df, 16u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        q4m::barrier(enc);

        const bool is_last = (l + 1 == c.num_layers);
        const TensorView& next_norm_w = is_last ? df.engine->norm() : df.engine->layer(l + 1).input_layernorm;
        const uint32_t sk = df.down_sk;
        const q4m::QmmSkParams sp{B, H, I_df, 0u, sk};
        if (dl.down_proj.tile.valid() && df.pso_dn_t288_p != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dn_t288_p];
            bind_buffers(enc, {dl.down_proj.tile, df.buf_mlp_mid, df.buf_sk_part});
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(H / 32u, 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dn[sk == 8u ? mi::LIN8_P8 : mi::LIN8_P]];
            bind_buffers(enc, {dl.down_proj.w, dl.down_proj.s, dl.down_proj.b, df.buf_mlp_mid, df.buf_sk_part});
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(H, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        q4m::barrier(enc);
        if (H <= 2048u && sk <= 2u) {
            const q4m::DFlashSkConvNormParams scnp{B, H, static_cast<uint32_t>(c.conv_group_size), 1u, is_last ? 1u : 0u, sk, eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.sk_conv_fin_norm];
            bind_buffers(enc, {df.buf_sk_part, df.buf_dyn, dl.mlp_base_kernel, df.buf_h, next_norm_w, df.buf_x});
            [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        } else {
            df.engine->encode_sk_reduce_conv_fin_norm(
                enc, df.pso.sk_conv_add, df.pso.rms_apply, dl.mlp_base_kernel, next_norm_w,
                df.buf_sk_part, 0, df.buf_dyn, 0, df.buf_h, 0, df.buf_o, 0, df.buf_x, 0, B, sk, is_last ? 1u : 0u);
        }
    }

    // 3. Selector hidden projection + BitScreen (or Q4 MMA) lm_head top-K + GPU candidate selector.
    {
        const TensorView& hp = df.engine->selector_hidden_proj();
        const q4m::DFlashHiddenProjParams hpp{P, static_cast<uint32_t>(c.selector_rank), H};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso.hidden_proj];
        bind_buffers(enc, {df.buf_x, hp, df.buf_sel_h});
        [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(hpp.R, 4u), q4m::ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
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
        lha.logits_buf      = mtp.vlogits;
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
    if (df.engine->has_gpu_codebooks() && df.pso.cand_select != nil) {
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
    Mtp& T = mtp;
    if (!T.commit) return;
    for (const ExecStep& st : exec_steps) {
        const Layer& L = layers[st.layer_idx];
        if (!L.attn) br.encode_gdn_commit(enc, L.gdn, gdn[static_cast<size_t>(st.state)], T.gv[static_cast<size_t>(st.state)], T.keep, T.vM);
    }
    for (auto& p : ples) p->encode_keep(enc);
    T.commit = false;
}

// The MTP layer on `rows` rows: hidden states hin rows [0, rows), token embeddings e rows [e_row0, e_row0 + rows), RoPE
// positions pos0.. (its KV cache rows); output streams in mtp.h rows [0, rows).
void Qwen4Model::Impl::encode_mtp_layer(id<MTLComputeCommandEncoder> enc, uint32_t rows, uint32_t pos0, size_t e_row0,
                                        const q4m::RopeArgs& rope) {
    Mtp& T = mtp;
    const uint32_t D = dims.D, HC = dims.HC;
    struct RowNormRtHost { uint32_t M, D; float eps; };
    const RowNormRtHost pe{rows, D, dims.eps}, ph{rows, HC * D, dims.eps};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.rms_e];
    bind_buffers(enc, {{T.e, e_row0 * D * 4u}, T.w_e, T.ne});
    [enc setBytes:&pe length:sizeof(pe) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.rms_h];
    bind_buffers(enc, {T.hin, T.w_h, T.nh});
    [enc setBytes:&ph length:sizeof(ph) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    br.encode_linear(enc, T.fc_e, T.ne, 0, T.fe, 0, rows);
    br.encode_linear(enc, T.fc_h, T.nh, 0, T.fh, 0, rows * HC);
    q4m::barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.fuse];
    bind_buffers(enc, {T.fe, T.fh, T.h});
    [enc setBytes:&rows length:sizeof(rows) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(size_t(rows) * HC * D / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    hc.encode_mix(enc, T.attn_hc, T.h, x, inject, rows);
    q4m::barrier(enc);
    const bool fuse_inj = (rows <= 3u);
    if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, T.kv, mtp_pool.num_slabs(), true);
    br.encode_attn(enc, T.at, T.kv, x, y, rows, pos0, fuse_inj ? T.h : nil, fuse_inj ? inject : nil, buf_mtp_pt, rope);
    q4m::barrier(enc);
    if (fuse_inj) hc.encode_mix(enc, T.mlp_hc, T.h, x, inject, rows);
    else          hc.encode_inject_mix(enc, T.mlp_hc, T.h, y, x, inject, rows);
    q4m::barrier(enc);
    if (rows > q4m::Branches::kDecodeRows || !moe.encode_inject(enc, T.moe, x, y, T.h, inject, rows)) {
        moe.encode(enc, T.moe, x, y, rows);
        q4m::barrier(enc);
        hc.encode_inject(enc, T.h, y, inject, rows);
    }
}

// e rows [e_row0, e_row0 + rows) = the embeddings of the token ids in `ids` (uint, on the GPU).
void Qwen4Model::Impl::encode_embed_gpu(id<MTLComputeCommandEncoder> enc, id ids, uint32_t rows, size_t e_row0) {
    Mtp& T = mtp;
    const uint32_t KW = dims.D / 8u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_embed];
    bind_buffers(enc, {T.emb.w, T.emb.s, T.emb.b, ids, {T.e, e_row0 * dims.D * 4u}});
    [enc dispatchThreads:MTLSizeMake(KW, rows, 1) threadsPerThreadgroup:MTLSizeMake(KW, 1, 1)];
}

void Qwen4Model::Impl::encode_draft_head(id<MTLComputeCommandEncoder> enc) {
    Mtp& T = mtp;
    hc.encode_final(enc, T.final_hc, T.hlast, x, 1u);
    q4m::barrier(enc);
    if (!T.bs || !T.bs_head.ready()) {
        br.encode_head_argmax(enc, lm_head, x, 0, T.logits, T.argmax, 0, 0, /*skip_logits=*/true);
        return;
    }
    const bool small = T.use_small();
    T.bs_head.encode_argmax(enc, x,
                            lm_head.w.buffer, lm_head.w.offset,
                            lm_head.s.buffer, lm_head.s.offset,
                            lm_head.b.buffer, lm_head.b.offset,
                            1u, small, small ? T.bs_extra_small : T.bs_extra, T.argmax);
}

// Recorded behind a main-model call of M rows (tokens) at pos_before: the MTP layer on the pending row (if its next
// token is not the one it ran with: tokens[0]) and on the call's rows, row j with next token tokens[j + 1]; the last
// row's next token is the call's argmax on the GPU when the call ends in one (last), every row's own argmax for a
// verify. Then the draft head on the row of the last emitted token (a verify: row n, found on the GPU) and its
// main-model streams to hpend. Without an argmax (an inner prefill chunk) the last row stays pending.
void Qwen4Model::Impl::encode_mtp_sync(id<MTLComputeCommandEncoder> enc, const int* tokens, uint32_t M, uint32_t pos_before,
                                       bool last, bool verify, id hm, const float* const* vis_ptrs,
                                       id pos3d_buf, size_t pos3d_off, const int* batch_pos3d, uint32_t batch_pos0) {
    Mtp& T = mtp;
    const uint32_t D = dims.D, row = dims.HC * dims.D, R = dims.max_rows;
    float* ef = static_cast<float*>([(id<MTLBuffer>)T.e contents]);
    const bool pend_row = !verify && (T.pend == 1 || (T.pend == 2 && tokens[0] != T.guess));
    const bool gpu_last = verify || last;
    const uint32_t np = pend_row ? 1u : 0u, nc = gpu_last ? M : M - 1u;   // pending rows, call rows run now
    // CPU-known next tokens: the pending row's (tokens[0]), then call rows j < M - 1 outside a verify (tokens[j + 1]).
    std::vector<int> known;
    if (pend_row) known.push_back(tokens[0]);
    if (!verify) known.insert(known.end(), tokens + 1, tokens + M);
    // e rows: [pending][call rows]; the pending row alone first when both do not fit in R rows.
    const bool split = np + nc > R;
    if (pend_row) {
        br.encode_copy_f32(enc, T.hpend, 0, T.hin, 0, row);
        if (split) {
            embed.gather_f32(known.data(), 1, ef);
            if (vis_ptrs != nullptr && vis_ptrs[0] != nullptr)
                std::memcpy(ef, vis_ptrs[0], size_t(D) * sizeof(float));
            q4m::barrier(enc);
            const size_t pend_p3d_off = (pos3d_buf != nil && pos3d_off >= 3u * sizeof(int)) ? (pos3d_off - 3u * sizeof(int)) : 0u;
            encode_mtp_layer(enc, 1u, pos_before - 1u, 0,
                             make_rope_args(pos_before - 1u, static_cast<int32_t>(rope_delta),
                                            pos3d_buf, pend_p3d_off, batch_pos3d, batch_pos0));
            q4m::barrier(enc);
        }
    }
    const uint32_t r0 = split ? 0u : np;          // hin / e row of call row 0
    const size_t e0 = split ? size_t(R) : 0u;     // e row of hin row 0 in the call's pass
    if (nc > 0) br.encode_copy_f32(enc, hm, 0, T.hin, size_t(r0) * row * 4u, nc * row);
    const size_t n_known = split ? known.size() - 1u : known.size();
    if (n_known > 0) {
        embed.gather_f32(known.data() + (split ? 1 : 0), static_cast<int>(n_known), ef + e0 * D);
        if (vis_ptrs != nullptr) {
            if (r0 == 1u && vis_ptrs[0] != nullptr)
                std::memcpy(ef + e0 * D, vis_ptrs[0], size_t(D) * sizeof(float));
            if (!verify) {
                for (uint32_t j = 0; j + 1u < M; ++j) {
                    if (vis_ptrs[j + 1u] != nullptr)
                        std::memcpy(ef + (e0 + r0 + j) * D, vis_ptrs[j + 1u], size_t(D) * sizeof(float));
                }
            }
        }
    }
    if (verify) encode_embed_gpu(enc, T.vargmax, M, e0);
    else if (last) encode_embed_gpu(enc, argmax, 1u, e0 + r0 + M - 1u);
    const uint32_t rows = r0 + nc;
    if (rows > 0) {
        q4m::barrier(enc);
        const uint32_t mtp_pos0 = pos_before - r0;
        const size_t mtp_p3d_off = (pos3d_buf != nil && pos3d_off >= size_t(r0) * 3u * sizeof(int))
                                       ? (pos3d_off - size_t(r0) * 3u * sizeof(int))
                                       : 0u;
        encode_mtp_layer(enc, rows, mtp_pos0, e0,
                         make_rope_args(mtp_pos0, static_cast<int32_t>(rope_delta),
                                        pos3d_buf, mtp_p3d_off, batch_pos3d, batch_pos0));
    }
    q4m::barrier(enc);
    if (verify) {   // row n: n = the leading drafts equal to the verify's argmax rows
        const uint32_t k = M - 1u;
        id<MTLComputePipelineState> pick_pso = (id<MTLComputePipelineState>)T.p_pick;
        const NSUInteger pick_tg = std::max<NSUInteger>(32u, std::min<NSUInteger>(1024u, [pick_pso maxTotalThreadsPerThreadgroup]) & ~NSUInteger(31u));
        [enc setComputePipelineState:pick_pso];
        bind_buffers(enc, {T.dtok, T.vargmax, T.h, hm, T.hlast, T.hpend, T.nacc});
        [enc setBytes:&k length:sizeof(k) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(pick_tg, 1, 1)];
    } else {
        if (gpu_last) br.encode_copy_f32(enc, T.h, size_t(rows - 1u) * row * 4u, T.hlast, 0, row);
        br.encode_copy_f32(enc, hm, size_t(M - 1u) * row * 4u, T.hpend, 0, row);
    }
    if (gpu_last) {
        q4m::barrier(enc);
        encode_draft_head(enc);
    }
    T.pend = gpu_last ? 2 : 1;
}

// One draft step in its own command buffer: the MTP layer on one row at pos0 with `token`, whose hidden state is hpend
// (the main model's, the pending row) or hlast (the previous draft step's output streams); its streams to hlast, then
// the draft head (mtp.argmax). Returns GPU ms.
double Qwen4Model::Impl::run_mtp_step(uint32_t pos0, int token, bool from_pend, bool wait) {
  @autoreleasepool {
    Mtp& T = mtp;
    const uint32_t row = dims.HC * dims.D;
    embed.gather_f32(&token, 1, static_cast<float*>([(id<MTLBuffer>)T.e contents]));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_unretained_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    br.encode_copy_f32(enc, from_pend ? T.hpend : T.hlast, 0, T.hin, 0, row);
    q4m::barrier(enc);
    encode_mtp_layer(enc, 1u, pos0, 0, make_rope_args(pos0, static_cast<int32_t>(rope_delta)));
    q4m::barrier(enc);
    br.encode_copy_f32(enc, T.h, 0, T.hlast, 0, row);
    q4m::barrier(enc);
    encode_draft_head(enc);
    [enc endEncoding];
    [cb commit];
    if (!wait) {
        T.chain_cb = cb;
        return 0.0;
    }
    mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
    MetalContext::check_command_buffer(cb, "qwen4 MTP draft");
    return q4m::cb_gpu_ms(cb);
  }
}

double Qwen4Model::Impl::wait_mtp_step() {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)mtp.chain_cb;
    mtp.chain_cb = nil;
    if (cb == nil) return 0.0;
    mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
    MetalContext::check_command_buffer(cb, "qwen4 MTP draft");
    return q4m::cb_gpu_ms(cb);
  }
}

// After a sampled verify call at pos (before its advance): the MTP layer again on verify rows [h_row0, h_row0 + rows)
// (main-model streams h, still the verify's), row j with its real next token next_tokens[j - h_row0], at RoPE positions
// pos + h_row0..; it rewrites their MTP KV rows. The last row's streams to hpend and its MTP streams to hlast, then the
// draft head (mtp.argmax). Before the verify's commit is recorded. Returns GPU ms.
double Qwen4Model::Impl::run_mtp_rows(uint32_t h_row0, uint32_t rows, const int* next_tokens) {
  @autoreleasepool {
    Mtp& T = mtp;
    const uint32_t row = dims.HC * dims.D;
    embed.gather_f32(next_tokens, static_cast<int>(rows), static_cast<float*>([(id<MTLBuffer>)T.e contents]));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    br.encode_copy_f32(enc, h, size_t(h_row0) * row * 4u, T.hin, 0, rows * row);
    q4m::barrier(enc);
    const uint32_t mtp_pos0 = static_cast<uint32_t>(pos) + h_row0;
    encode_mtp_layer(enc, rows, mtp_pos0, 0, make_rope_args(mtp_pos0, static_cast<int32_t>(rope_delta)));
    q4m::barrier(enc);
    br.encode_copy_f32(enc, T.h, size_t(rows - 1u) * row * 4u, T.hlast, 0, row);
    br.encode_copy_f32(enc, h, size_t(h_row0 + rows - 1u) * row * 4u, T.hpend, 0, row);
    q4m::barrier(enc);
    encode_draft_head(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    MetalContext::check_command_buffer(cb, "qwen4 MTP rows");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
  }
}

// After the last command buffer of a call: the next round's first draft (a verify's guess is its row n's argmax: the
// caller sets it).
void Qwen4Model::Impl::mtp_after(bool last, bool verify) {
    if (!mtp.on || !(last || verify)) return;
    mtp.d1 = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)mtp.argmax contents]));
    mtp.c1 = draft_conf();
    if (!verify) mtp.guess = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)argmax contents]));
}

// Appends this chunk's rows to the dump files of the current forward call (number dump.seq, from 0):
//   <dir>/f<seq>_tokens.i32   int32 [n]          the input token ids
//   <dir>/f<seq>_argmax.i32   int32 [n]          argmax of every position
//   <dir>/f<seq>_logits.f32   float32 [r, V]     logits of the last r = min(n, keep) positions
// and for each layer i selected by MOMETAL_QWEN4_DUMP_LAYERS:


// One round: k draft tokens (the first from the last call's MTP pass when it ran with this anchor, else from one MTP
// step on the pending row; the rest one MTP row each, chained on the previous step's output streams; drafting stops
// early at an unlikely draft, see Mtp::tau), one verify call of the main model on [anchor, drafts] (k + 1 rows, each
// with the bits of a one-token step) that also runs the MTP pass for the next round, acceptance, and the commit of the
// accepted rows recorded at the start of the next command buffer.
void Qwen4Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if (impl_->df.on) { dflash_round(anchor_token, nullptr, out_tokens, stats); return; }
    mtp_round(anchor_token, nullptr, out_tokens, stats);
}

bool Qwen4Model::supports_mtp_sampled() const { return impl_->mtp.on || impl_->df.on; }

void Qwen4Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if (impl_->df.on) { dflash_round(anchor_token, &sampler, out_tokens, stats); return; }
    mtp_round(anchor_token, &sampler, out_tokens, stats);
}

void Qwen4Model::dflash_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
  @autoreleasepool {
    Impl& I = *impl_;
    Impl::Df& D = I.df;
    const DFlashConfig& c = D.engine->config();
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {
        if (sampler == nullptr) {
            out_tokens.push_back(forward_greedy(anchor_token, st));
        } else {
            const float* lg = forward(&anchor_token, 1, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");
    const int B = c.block_size, P = B - 1;
    int spec_cap_k = std::min(static_cast<int>(q4m::Branches::kVerifyRows) - 1, I.ctx_limit - I.pos - 1);
    if (I.mtp.max_spec > 0) spec_cap_k = std::min(spec_cap_k, I.mtp.max_spec - 1);
    const int df_max_k = std::min(P, spec_cap_k);
    if (df_max_k <= 0) {
        one_step(stats);
        return;
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    double ms = 0.0;
    static const bool trace = std::getenv("MOMETAL_QWEN4_MTP_TRACE") != nullptr;
    const auto w0 = std::chrono::steady_clock::now();

    // 1. Suffix-cache fast path: when an unambiguous prompt/session/repo continuation matches, verify it
    // directly and skip the DFlash 2 draft CB (run_chunk flushes df.pending_commit before capturing new hiddens).
    bool used_pld = false;
    bool from_suffix_stream = false;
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

    if (!used_pld) {
        // 1b. Gather anchor + cached MASK embeddings on CPU and run the DFlash 2 draft + candidate selection in one CB.
        float* h_dst = static_cast<float*>([(id<MTLBuffer>)D.buf_h contents]);
        I.embed.gather_f32(&anchor_token, 1, h_dst);
        const size_t H_sz = D.mask_embed.size();
        for (int j = 1; j < B; ++j)
            std::memcpy(h_dst + static_cast<size_t>(j) * H_sz, D.mask_embed.data(), H_sz * sizeof(float));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            I.encode_df_draft_step(enc, old_pos, anchor_token, sampler);
            [enc endEncoding];
            [cb commit];
            mi::CompletionSync::wait(cb, /*low_latency_spin=*/true);
            MetalContext::check_command_buffer(cb, "qwen4 DFlash draft");
            ms += q4m::cb_gpu_ms(cb);
        }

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
    } else {
        D.last_have_confs = false;
    }
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();

    // 2. Verify M = k + 1 tokens in one target forward (fuses previous GDN tape flush and captures target hiddens).
    const int k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/false);
    static const char* const prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, nullptr, /*write_vlogits=*/!is_greedy,
                is_greedy ? nullptr : sampler);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u, GPU ms:", M);
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }

    // 3. Exact lossless acceptance (greedy, optimal linear block verify with DraftDist, or deterministic PLD verify).
    int n = 0;
    bool hit_eos_stop = false;
    const std::vector<int>& eos = I.info.eos_token_ids;
    auto is_eos = [&](int tok) { return std::find(eos.begin(), eos.end(), tok) != eos.end(); };
    if (is_greedy) {
        const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vargmax contents]);
        const auto res = mi::spec::verify_greedy_linear(k, vt.data(), a, eos, out_tokens);
        n = res.accepted;
        hit_eos_stop = res.hit_eos;
    } else if (!used_pld) {
        // Linear block verification (Sun et al. 2024, Algorithm 2) with GPU-compacted target candidates.
        const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
        if (!need_full) {
            for (int j = 0; j <= k; ++j) {
                if (cand_cnts[j] == 0u || cand_cnts[j] > Impl::Mtp::kMaxVerifyCands) { need_full = true; break; }
            }
        }
        id tmp_lg = nil;
        const float* lg = need_full ? I.read_private_vlogits_tmp(static_cast<uint32_t>(k + 1), tmp_lg) : nullptr;
        const float* lg_rows[q4m::Branches::kVerifyRows]{};
        const LogitCand* gc_rows[q4m::Branches::kVerifyRows]{};
        for (int j = 0; j <= k; ++j) {
            lg_rows[j] = lg ? (lg + static_cast<size_t>(j) * V) : nullptr;
            gc_rows[j] = all_cands ? (all_cands + static_cast<size_t>(j) * Impl::Mtp::kMaxVerifyCands) : nullptr;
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
            all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
            /*observe_tokens=*/true, eos_for_call);
        n = lbr.accepted_count;
        for (int j = 0; j < n; ++j) out_tokens.push_back(vt[static_cast<size_t>(j + 1)]);
        out_tokens.push_back(lbr.bonus_token);
        hit_eos_stop = lbr.stopped_at_eos || is_eos(lbr.bonus_token);
    } else {
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        auto lazy_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const auto res = mi::spec::verify_sampled_deterministic_linear(
            k, vt.data(), *sampler, all_cands, cand_cnts, Impl::Mtp::kMaxVerifyCands, V, lazy_row_lg, eos, out_tokens);
        n = res.accepted;
        hit_eos_stop = res.hit_eos;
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
    }

    const auto w2 = std::chrono::steady_clock::now();
    const double draft_wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
    const double verify_wall_ms = std::chrono::duration<double, std::milli>(w2 - w1).count();
    if (!used_pld && D.last_have_confs) {
        D.dyn.observe(k, n, D.last_confs);
    }
    if (trace) {
        std::fprintf(stderr, "[dflash] pos %d k %d accepted %d%s | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms\n",
                     old_pos, k, n, used_pld ? " [pld]" : "", draft_wall_ms, draft_gpu,
                     verify_wall_ms, ms - draft_gpu, I.enc_ms);
    }

    for (auto& p : I.ples) p->keep(static_cast<uint32_t>(n + 1));
    D.note(vt.data(), static_cast<size_t>(n + 1));
    I.push_history(vt.data(), static_cast<size_t>(n + 1), /*reset_cursor=*/false);
    I.mtp.commit = true;
    I.mtp.keep = static_cast<uint32_t>(n + 1);
    I.mtp.vM = M;
    D.pending_commit = n + 1;
    D.pending_pos = old_pos;
    I.record_text_pos3d(old_pos, n + 1, I.rope_delta);
    I.pos += n + 1;
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, vt.data(), n + 1, I.rope_delta, I.active_img_sig);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += n + 1;
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
  }
}

void Qwen4Model::mtp_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
  @autoreleasepool {
    Impl& I = *impl_;
    Impl::Mtp& T = I.mtp;
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {   // a plain one-token step (which drafts for the next round)
        if (sampler == nullptr) {
            out_tokens.push_back(forward_greedy(anchor_token, st));
        } else {
            const float* lg = forward(&anchor_token, 1, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");
    int max_k = T.on ? static_cast<int>(q4m::Branches::kVerifyRows) - 1 : 0;
    if (T.max_spec > 0) max_k = std::min(max_k, T.max_spec - 1);
    max_k = std::min(max_k, I.ctx_limit - I.pos - 1);
    int k = std::min(T.on ? T.depth : 0, max_k);
    if (max_k <= 0 || k <= 0 || T.pend == 0) {
        one_step(stats);
        return;
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    double ms = 0.0;
    static const bool trace = std::getenv("MOMETAL_QWEN4_MTP_TRACE") != nullptr;
    const auto w0 = std::chrono::steady_clock::now();
    std::vector<int> vt{anchor_token};   // the verify call's tokens: anchor, then the drafts
    std::vector<float> conf;
    auto draft = [&]() { return static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)T.argmax contents])); };
    if (T.pend == 2 && T.guess == anchor_token) {
        vt.push_back(T.d1);
        conf.push_back(T.c1);
    } else {   // the pending row with the real next token
        I.prepare_kv_write(old_pos - 1, 1, /*is_mtp=*/true);
        ms += I.run_mtp_step(static_cast<uint32_t>(old_pos - 1), anchor_token, /*from_pend=*/true);
        I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos - 1, &anchor_token, 1, I.rope_delta, I.active_img_sig);
        I.sync_page_table_gpu(true, static_cast<size_t>((old_pos - 1) >> RadixKvPool::PAGE_SHIFT));
        vt.push_back(draft());
        conf.push_back(I.draft_conf());
        T.pend = 2;
        T.guess = anchor_token;
        T.d1 = vt.back();
        T.c1 = conf.back();
    }
    float p_all = conf.back();
    bool used_pld = false;
    SuffixResult sr{};
    if (I.pld_enabled && max_k >= 2 && I.token_history.size() >= 2u) {
        sr = I.suffix.lookup(I.token_history, anchor_token, vt[1], max_k, I.suffix_cursor, I.suffix_from_sess);
        if (sr.n_branches >= 1 && sr.b[0].cont_len >= 2) {
            const SuffixBranch& sb = sr.b[0];
            const bool greedy = (sampler == nullptr);
            const bool agrees = (sb.cont[0] == vt[1]);
            const bool long_ctx = (I.token_history.size() >= 4096u && I.suffix_cursor < 0);
            const bool hybrid_hit =
                agrees &&
                (greedy ? (long_ctx ? (sb.match_len >= 5 || (sb.match_len >= 4 && p_all >= 0.80f))
                                    : (sb.match_len >= 4 || (sb.match_len >= 3 && sb.count >= 2)))
                        : ((sb.match_len >= 4 && p_all >= 0.70f) || (sb.from_session && sb.match_len >= 5)));
            const bool strong_override =
                !agrees &&
                (greedy ? (sb.cont_len >= 3 &&
                           ((p_all < 0.85f || I.suffix_streak > 0)
                                ? (long_ctx ? (sb.match_len >= 6) : (sb.match_len >= 5 || (sb.match_len >= 4 && sb.count >= 2)))
                                : (sb.match_len >= 8)))
                        : (sb.cont_len >= 4 && sb.from_session && sb.match_len >= 6));
            if (hybrid_hit || strong_override) {
                int cap = (sampler == nullptr)
                              ? (I.suffix_streak >= 2 ? 31 : (I.suffix_streak >= 1 ? 15 : 7))
                              : 7;
                if (sb.match_len <= 3) cap = std::min(cap, 3);
                else if (sb.match_len == 4 && sb.count < 2 && I.suffix_cursor < 0) cap = std::min(cap, 5);
                const int take = std::min({cap, sb.cont_len, max_k});
                vt.resize(1);
                for (int j = 0; j < take; ++j) {
                    const int tok = sb.cont[j];
                    if (tok < 0 || tok >= V) break;
                    vt.push_back(tok);
                }
                if (vt.size() >= 3u) used_pld = true;
                else {
                    vt.resize(1);
                    vt.push_back(T.d1);
                }
            }
        }
    }
    if (!used_pld && T.bs && p_all < T.tau) {   // an unlikely first draft: a one-token step
        StepStats st{};
        one_step(&st);
        if (stats != nullptr) {
            stats->gpu_ms += ms + st.gpu_ms;
            stats->tokens_processed += st.tokens_processed;
        }
        return;
    }
    // Depth 2 (Mtp::tau2): the second draft's step overlaps the recording of the verify call.
    const bool overlap = !used_pld && (k == 2) && !(T.bs && p_all < T.tau2);
    if (!used_pld && k == 2 && !overlap) k = 1;
    for (int j = 2; j <= k && !overlap && !used_pld; ++j) {
        const int mp = old_pos - 2 + j;
        I.prepare_kv_write(mp, 1, /*is_mtp=*/true);
        ms += I.run_mtp_step(static_cast<uint32_t>(mp), vt.back(), /*from_pend=*/false);
        const float c = I.draft_conf();
        if (T.bs && p_all * c < T.tau) break;   // the chain step's MTP KV row is rewritten before it is read
        p_all *= c;
        vt.push_back(draft());
        conf.push_back(c);
    }
    std::function<void()> fill_last;
    uint32_t* dt = static_cast<uint32_t*>([(id<MTLBuffer>)T.dtok contents]);
    if (overlap) {
        // Reserve all 3 MTP KV slots before submitting the async chain step so we never mutate buf_mtp_pt/slab tables while chain_cb runs.
        I.prepare_kv_write(old_pos, 3, /*is_mtp=*/true);
        I.run_mtp_step(static_cast<uint32_t>(old_pos), vt.back(), /*from_pend=*/false, /*wait=*/false);
        vt.push_back(vt.back());   // a stand-in for the second draft until its step is done
        fill_last = [&]() {
            ms += I.wait_mtp_step();
            const int d2 = draft();
            conf.push_back(I.draft_conf());
            vt[2] = d2;
            dt[1] = static_cast<uint32_t>(d2);
            I.embed.gather_f32(&d2, 1, static_cast<float*>([(id<MTLBuffer>)I.e contents]) + size_t(2) * I.dims.D);
            for (auto& p : I.ples) p->refill_last(vt.data(), 3u);
        };
    }
    k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    for (int j = 0; j < k; ++j) dt[j] = static_cast<uint32_t>(vt[static_cast<size_t>(j) + 1]);
    I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/false);
    if (!overlap) I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/true);
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();
    static const char* const prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = (sampler != nullptr && !sampler->is_greedy()) ? sampler->compact_margin() : 0.0f;
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, fill_last, /*write_vlogits=*/(sampler != nullptr),
                (sampler != nullptr && !sampler->is_greedy()) ? sampler : nullptr);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u, GPU ms:", M);
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }
    const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)T.vargmax contents]);
    const uint32_t n_gpu = *static_cast<const uint32_t*>([(id<MTLBuffer>)T.nacc contents]);   // the greedy count
    int n = 0;
    uint32_t fix_rows = 0;   // sampled: MTP rows run again with their real next tokens (run_mtp_rows)
    if (sampler == nullptr) {
        const std::vector<int>& eos = I.info.eos_token_ids;
        uint32_t n_raw = 0;
        while (n_raw < static_cast<uint32_t>(k) && vt[n_raw + 1u] == static_cast<int>(a[n_raw])) ++n_raw;
        if (n_gpu != n_raw) throw std::logic_error("qwen4: the GPU and the CPU disagree on the accepted draft count");
        bool hit_eos = false;
        for (uint32_t j = 0; j < n_raw; ++j) {
            const int tok = static_cast<int>(a[j]);
            out_tokens.push_back(tok);
            if (std::find(eos.begin(), eos.end(), tok) != eos.end()) {   // accepted EOS ends the round uncommitted
                hit_eos = true;
                break;
            }
            ++n;
        }
        if (!hit_eos) {
            out_tokens.push_back(static_cast<int>(a[n]));
            T.guess = static_cast<int>(a[n]);
        } else {
            // An accepted EOS draft was not committed (n < n_gpu): restore MTP's pending row to row n.
            I.prepare_kv_write(old_pos + n, 1, /*is_mtp=*/true);
            ms += I.run_mtp_rows(static_cast<uint32_t>(n), 1u, &out_tokens.back());
            fix_rows = 1u;
            T.pend = 2;
            T.guess = out_tokens.back();
            T.d1 = draft();
            T.c1 = I.draft_conf();
        }
    } else {
        const bool has_vc = (v_margin > 0.0f && I.compactor.ready());
        const LogitCand* all_cands = has_vc ? I.compactor.cands_host() : nullptr;
        const uint32_t* cand_cnts = has_vc ? I.compactor.counts_host() : nullptr;
        auto lazy_mtp_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const std::vector<int>& eos = I.info.eos_token_ids;
        bool stopped = false;
        for (; n < k; ++n) {
            const int d = vt[static_cast<size_t>(n) + 1];
            bool ok = false;
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(n) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[n] : 0u;
            const int t = sampler->sample_or_accept_draft_dist(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                               lazy_mtp_row_lg(n), V, d, nullptr, ok);
            out_tokens.push_back(t);
            if (!ok) {
                stopped = true;
                break;
            }
            if (std::find(eos.begin(), eos.end(), d) != eos.end()) {   // an accepted EOS ends the round as its last token
                stopped = true;
                break;
            }
            sampler->observe(d);
        }
        if (!stopped) {
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(k) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[k] : 0u;
            out_tokens.push_back(sampler->sample_from_cands(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                            lazy_mtp_row_lg(k), V));
        }
        const int t_next = out_tokens.back();
        if (static_cast<uint32_t>(n) == n_gpu && t_next == static_cast<int>(a[n])) {
            T.guess = t_next;
        } else {
            const uint32_t first = std::min(static_cast<uint32_t>(n), n_gpu), rows = static_cast<uint32_t>(n) + 1u - first;
            std::vector<int> nx(vt.begin() + first + 1, vt.begin() + n + 1);
            nx.push_back(t_next);
            I.prepare_kv_write(old_pos + static_cast<int>(first), static_cast<int>(rows), /*is_mtp=*/true);
            ms += I.run_mtp_rows(first, rows, nx.data());
            fix_rows = rows;
            T.pend = 2;
            T.guess = t_next;
            T.d1 = draft();
            T.c1 = I.draft_conf();
        }
    }
    if (trace) {
        const auto w2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[mtp] pos %d k %d accepted %d | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms | conf", I.pos, k,
                     n, std::chrono::duration<double, std::milli>(w1 - w0).count(), draft_gpu,
                     std::chrono::duration<double, std::milli>(w2 - w1).count(), ms - draft_gpu, I.enc_ms);
        for (float c : conf) std::fprintf(stderr, " %.4f", c);
        if (sampler != nullptr) std::fprintf(stderr, " | gpu accepted %u, MTP rows run again %u", n_gpu, fix_rows);
        std::fprintf(stderr, "\n");
    }
    for (auto& p : I.ples) p->keep(static_cast<uint32_t>(n + 1));
    T.note(vt.data(), static_cast<size_t>(n) + 1u);
    if (used_pld && n > 0) {
        I.suffix_cursor = sr.b[0].best_pos + n;
        I.suffix_from_sess = sr.b[0].from_session;
        if (n == k) I.suffix_streak = std::min(I.suffix_streak + 1, 4);
        else if (n >= 4) I.suffix_streak = std::max(1, I.suffix_streak);
        else I.suffix_streak = 0;
    } else {
        I.suffix_cursor = -1;
        I.suffix_streak = 0;
    }
    I.push_history(vt.data(), static_cast<size_t>(n) + 1u, /*reset_cursor=*/false);
    T.commit = true;
    T.keep = static_cast<uint32_t>(n + 1);
    T.vM = M;
    I.record_text_pos3d(old_pos, n + 1, I.rope_delta);
    I.pos += n + 1;
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, vt.data(), n + 1, I.rope_delta, I.active_img_sig);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos, vt.data(), n + 1, I.rope_delta, I.active_img_sig);
    I.mtp_pool.truncate_seq(I.mtp_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(true, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += n + 1;
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
  }
}



} // namespace mi
