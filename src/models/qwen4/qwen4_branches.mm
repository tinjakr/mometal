#include "qwen4_impl.hpp"

namespace q4m {

// ------------------------------------------------------------------------------------------------ weights
GdnWeights load_gdn(const mi::SafetensorsStore& st, const std::string& prefix) {
    GdnWeights w;
    w.qkv = load_q4w(st, prefix + ".in_proj_qkv");
    w.z = load_q4w(st, prefix + ".in_proj_z");
    w.a = load_q4w(st, prefix + ".in_proj_a");
    w.b = load_q4w(st, prefix + ".in_proj_b");
    w.out = load_q4w(st, prefix + ".out_proj");
    w.conv_w = st.get(prefix + ".conv1d.weight");
    w.A_log = st.get(prefix + ".A_log");
    w.dt_bias = st.get(prefix + ".dt_bias");
    w.norm = st.get(prefix + ".norm.weight");
    for (const mi::TensorView* t : {&w.conv_w, &w.A_log, &w.dt_bias, &w.norm})
        if (t->dtype != mi::DType::BF16) throw std::runtime_error(prefix + ": conv1d, A_log, dt_bias and norm must be bf16");
    return w;
}

AttnWeights load_attn(const mi::SafetensorsStore& st, const std::string& prefix) {
    AttnWeights w;
    w.q = load_q4w(st, prefix + ".q_proj");
    w.k = load_q4w(st, prefix + ".k_proj");
    w.v = load_q4w(st, prefix + ".v_proj");
    w.o = load_q4w(st, prefix + ".o_proj");
    w.q_norm = st.get(prefix + ".q_norm.weight");
    w.k_norm = st.get(prefix + ".k_norm.weight");
    if (w.q_norm.dtype != mi::DType::BF16 || w.k_norm.dtype != mi::DType::BF16)
        throw std::runtime_error(prefix + ": q_norm and k_norm must be bf16");
    return w;
}

// ------------------------------------------------------------------------------------------------ branches
struct Branches::Impl {
    id<MTLDevice> dev = nil;
    BranchDims d;
    uint32_t gpu_cores = 16;
    double bw_gbs = 200.0;
    mi::blocks::LinearExec lin_exec;
    mi::blocks::GdnExec gdn_exec;
    mi::blocks::AttnExec attn_exec;
    mi::PlacementArena scratch_arena;
    id ab8 = nil, ab16 = nil, ab8_q8 = nil, ab16_q8 = nil;
    id head_max = nil, head_mma8 = nil, head_mma8_q8 = nil, head_t288_max = nil, head_t288_max_m16 = nil;
    id head_t272_max = nil, head_t272_max_m16 = nil, argmax1_f32 = nil, argmax2 = nil, copy = nil;
    __strong id head_rows_m[5] = {};   // MR in {2, 3, 4, 8, 16}
    uint32_t head_n = 0, head_k = 0;
    // Decode: fused GDN core (M <= kDecodeRows), output projections with HC inject, and fused multi-segment input GEMVs.
    id gdn_core_m1 = nil, gdn_core = nil, gdn_core_512_p1 = nil, gdn_core_512_p2 = nil;
    id gdn_in = nil, attn_in3 = nil, attn_in_dense = nil, attn_in_sparse = nil, attn_dec = nil, attn_dec_m2 = nil, attn_prep = nil, attn_prep_mrope = nil;
    uint32_t gdn_core_tg = 32u * kQ4dGdnSg;
    id gdn_in_m2 = nil, attn_in3_m2 = nil, attn_in_dense_m2 = nil, attn_in_sparse_m2 = nil;   // M = 2 fused input GEMV
    id gdn_in_m8 = nil, attn_in3_m8 = nil, attn_in_dense_m8 = nil, attn_in_sparse_m8 = nil;   // M = 3..8 fused register-MMA input
    id gdn_in_q8 = nil, attn_in3_q8 = nil, attn_in_dense_q8 = nil, attn_in_sparse_q8 = nil;   // M = 1 Q8 fused input GEMV
    id gdn_in_m2_q8 = nil, attn_in3_m2_q8 = nil, attn_in_dense_m2_q8 = nil, attn_in_sparse_m2_q8 = nil; // M = 2 Q8 fused input GEMV
    id gdn_in_m8_q8 = nil, attn_in3_m8_q8 = nil, attn_in_dense_m8_q8 = nil, attn_in_sparse_m8_q8 = nil; // M = 3..96 Q8 fused MMA input
    id gdn_in_t288_m8 = nil, attn_in3_t288_m8 = nil, attn_in_dense_t288_m8 = nil, attn_in_sparse_t288_m8 = nil; // Tile288 M=3..8
    id gdn_in_t288_m16 = nil, attn_in3_t288_m16 = nil, attn_in_dense_t288_m16 = nil, attn_in_sparse_t288_m16 = nil; // Tile288 M=9..16
    id gdn_in_t272_m8 = nil, attn_in3_t272_m8 = nil, attn_in_dense_t272_m8 = nil, attn_in_sparse_t272_m8 = nil; // Tile272 M=3..8
    id gdn_in_t272_m16 = nil, attn_in3_t272_m16 = nil, attn_in_dense_t272_m16 = nil, attn_in_sparse_t272_m16 = nil; // Tile272 M=9..16
    uint32_t gdn_in_m8_bn = 32u, attn_in3_m8_bn = 32u, attn_in_qsa_m8_bn = 32u;
    uint32_t gdn_in_m8_q8_bn = 32u, attn_in3_m8_q8_bn = 32u, attn_in_qsa_m8_q8_bn = 32u;
    id kv_copy_page = nil, kv_paged_transfer = nil;   // paged KV COW copy and MICACHE3 transfer
    // M <= 8 Adaptive BTV Tree pipelines (FP32 GDN Tree-WY + Qwen38 Tree RoPE Q/KV prep + paged KV compaction).
    id gdn_prework_tree = nil, gdn_prework_tree_commit = nil;
    id gdn_tree_wy_verify_norm_m8 = nil, gdn_tree_wy_commit_verify_norm_m8 = nil, gdn_tree_wy_commit = nil;
    id attn_q_prep_tree = nil, attn_kv_prep_tree = nil, kv_compact_paged = nil;
    uint32_t g1_r = kG1R, g1_nsg = kG1NSG;
    struct OutInjSet {
        uint32_t k = 0;
        __strong id pso1 = nil;
        __strong id pso_m[3] = {};   // MR in {2, 3, 8} (128-thread fallback)
        __strong id pso_m8 = nil;    // M = 3..8 register-MMA with fused HC inject
        __strong id pso1_q8 = nil;   // M = 1 Q8 GEMV with fused HC inject
        __strong id pso_m_q8[3] = {}; // MR in {2, 3, 8} Q8 GEMV with fused HC inject
        __strong id pso_m8_q8 = nil; // M = 3..16 Q8 register-MMA with fused HC inject
        __strong id pso_t288_m8 = nil;  // M = 3..8 slab-major Tile288 register-MMA with fused HC inject (TN=1, KS=4)
        __strong id pso_t288_m16 = nil; // M = 9..16 slab-major Tile288 NB=2 register-MMA with fused HC inject (TN=1, KS=4)
        __strong id pso_t272_m8 = nil;  // M = 3..8 slab-major Tile272 register-MMA with fused HC inject (TN=1, KS=4)
        __strong id pso_t272_m16 = nil; // M = 9..16 slab-major Tile272 NB=2 register-MMA with fused HC inject (TN=1, KS=4)
        uint32_t m8_bn = 16u;
    };
    static constexpr uint32_t kOutInjMr[3] = {2, 3, 8};
    static constexpr uint32_t kHeadRowsMr[5] = {2, 3, 4, 8, 16};
    static uint32_t head_bucket(uint32_t M) { return (M <= 2u) ? 0u : (M <= 3u ? 1u : (M <= 4u ? 2u : (M <= 8u ? 3u : 4u))); }
    uint32_t out_inj_n = 0;
    std::vector<OutInjSet> out_inj;   // (in features, pipelines): Hv Dv (GDN out_proj) and Hq Dh (o_proj)
    id tr_h2h = nil, tr_h2f = nil;   // kgen_ane transposes between token-major rows and the ANE's [channel][token] planes
    // Scratch. The attention buffers alias recurrent ones: the two branches never run at the same time.
    id qkv = nil, z = nil, a = nil, b = nil, qkvc = nil, q = nil, k = nil, g = nil, beta = nil, yg = nil, gn = nil;
    id split_o = nil, split_lse = nil, parts = nil, q8_head_tmp = nil, dummy = nil, wy_decay = nil;
    mutable Qsa qsa;   // keeps scratch and pipelines; encode_* run from const paths
    bool has_qsa = false;

    static bool is_q8(const Q4W& w) noexcept { return w.quant == mi::QuantKind::MLX_Q8_G64; }

    // LM head on M <= kVerifyRows rows: fused univ_head_argmax1 for M=1, fused Q8 head_mma8 for M>=2, fallback otherwise.
    void encode_head_q8(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, size_t logits_off,
                        id argmax_out, size_t argmax_off, uint32_t M, bool write_logits) const {
        if (argmax1_f32 == nil || head.out != head_n || head.in != head_k)
            throw std::runtime_error("qwen4: Q8 LM head kernels not initialized");
        if (M == 0u || M > kVerifyRows) throw std::runtime_error("qwen4: Q8 LM head M out of range");
        if (M == 1u && (!write_logits || logits_off == 0u)) {
            const uint32_t n_tg = ceil_div(head.out, 8u);
            lin_exec.encode_head_argmax1(enc, as_q4_ref(head), x, x_off, write_logits ? logits : nil, parts,
                                         /*skip_logits=*/!write_logits, /*softcap=*/0.0f);
            barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax2];
            bind_buffers(enc, {parts, {argmax_out, argmax_off}});
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (M >= 2u && is_q8(head) && head_mma8_q8 != nil) {
            const uint32_t n_tg = head.out / 32u;
            for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                const uint32_t cm = std::min(8u, M - m0);
                const size_t parts_off = size_t(m0) * ceil_div(head.out, 8u) * 8u;
                const QmmParams qp{cm, head.out, head.in, write_logits ? 0u : 1u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)head_mma8_q8];
                bind_buffers(enc, {head.w, head.s, head.b, {x, x_off + size_t(m0) * head.in * 2u},
                                   {write_logits ? logits : dummy, write_logits ? (logits_off + size_t(m0) * head.out * 4u) : 0u},
                                   {parts, parts_off}});
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax2];
                bind_buffers(enc, {{parts, parts_off}, {argmax_out, argmax_off + size_t(m0) * 4u}});
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, cm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (m0 + cm < M) barrier(enc);
            }
            return;
        }
        id dst_buf = write_logits ? logits : q8_head_tmp;
        const size_t dst_off = write_logits ? logits_off : 0u;
        lin_exec.encode_linear(enc, as_q4_ref(head), x, x_off, dst_buf, dst_off, M, /*add_res=*/false);
        barrier(enc);
        const uint32_t n_tg = 256u;
        const uint32_t V = head.out;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax1_f32];
        bind_buffers(enc, {{dst_buf, dst_off}, parts});
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax2];
        bind_buffers(enc, {parts, {argmax_out, argmax_off}});
        [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_ab(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, id x, uint32_t M) const {
        const bool q4_ab = w.a.is_q4() && w.b.is_q4();
        const bool q8_ab = is_q8(w.a) && is_q8(w.b) && ab8_q8 != nil && ab16_q8 != nil;
        if (q4_ab || q8_ab) {
            const QmmParams qp{M, d.Hv, d.D, 0u};
            id pso = q8_ab ? (M <= 8u ? ab8_q8 : ab16_q8) : (M <= 8u ? ab8 : ab16);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, a, b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        lin_exec.encode_linear(enc, as_q4_ref(w.a), x, 0u, a, 0u, M, /*add_res=*/false);
        lin_exec.encode_linear(enc, as_q4_ref(w.b), x, 0u, b, 0u, M, /*add_res=*/false);
    }

    // LM head on M <= kVerifyRows rows (head_mma_max for M = 2..8, gemv_rows otherwise, then argmax2 per row).
    void head_rows_impl(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, size_t logits_off,
                        id argmax_out, size_t argmax_off, uint32_t M, uint32_t parts_row0, bool write_logits) const {
        if (head_rows_m[0] == nil || head.out != head_n || head.in != head_k)
            throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
        if (parts_row0 + M > kVerifyRows) throw std::runtime_error("qwen4: LM head rows past the argmax scratch");
        const bool is_t272 = head.is_tile272();
        id pso_t_m8  = is_t272 ? head_t272_max     : head_t288_max;
        id pso_t_m16 = is_t272 ? head_t272_max_m16 : head_t288_max_m16;
        const bool use_t288_m16 = (M >= 9u && M <= 16u && head.tile.valid() && pso_t_m16 != nil);
        const bool use_t288 = (M >= 2u && M <= 8u && head.tile.valid() && pso_t_m8 != nil);
        const bool use_mma8 = use_t288 || (M >= 2u && M <= 8u && head_mma8 != nil);
        const uint32_t n_tg = (use_t288_m16 || use_mma8) ? (head.out / 32u) : ceil_div(head.out, 8u);
        const size_t parts_off = size_t(parts_row0) * ceil_div(head.out, 8u) * 8u;   // ArgmaxOut is 8 bytes
        const QmmParams qp{M, head.out, head.in, write_logits ? 0u : 1u};
        if (use_t288_m16 || use_t288) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_t288_m16 ? pso_t_m16 : pso_t_m8)];
            bind_buffers(enc, {head.tile, {x, x_off}, {logits, logits_off}, {parts, parts_off}});
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            if (is_t272) {
                const uint32_t eb = head.tile_exp_base0;
                [enc setBytes:&eb length:sizeof(eb) atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            id pso = use_mma8 ? head_mma8 : ((M == 1u) ? head_max : head_rows_m[head_bucket(M)]);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {head.w, head.s, head.b, {x, x_off}, {logits, logits_off}, {parts, parts_off}});
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                threadsPerThreadgroup:use_mma8 ? MTLSizeMake(256, 1, 1) : MTLSizeMake(32, 4, 1)];
        }
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax2];
        bind_buffers(enc, {{parts, parts_off}, {argmax_out, argmax_off}});
        [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    id buffer(size_t bytes, bool shared = false) {
        id buf = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:(shared ? MTLResourceStorageModeShared
                                                                                       : MTLResourceStorageModePrivate)];
        if (buf == nil) throw std::runtime_error("qwen4: buffer allocation of " + std::to_string(bytes) + " bytes failed");
        return buf;
    }

    // Fused 1..96 row GDN 4-segment input projection (qkv, z, a, b in one dispatch; Q4 or Q8).
    bool try_encode_gdn_in_fused(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, id x, id qkv_dst, uint32_t M) const {
        const bool all_q4 = w.qkv.is_q4() && w.z.is_q4() && w.a.is_q4() && w.b.is_q4();
        const bool all_q8 = is_q8(w.qkv) && is_q8(w.z) && is_q8(w.a) && is_q8(w.b);
        if (!all_q4 && !all_q8) return false;
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        if (all_q8) {
            if (!(M <= 96u && ((M == 1u && gdn_in_q8 != nil) || (M == 2u && gdn_in_m2_q8 != nil) ||
                               (M >= 3u && gdn_in_m8_q8 != nil))))
                return false;
            if (M == 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_q8];
                bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                                   x, qkv_dst, z, a, b});
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M == 2u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_m2_q8];
                bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                                   x, qkv_dst, z, a, b});
                [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
            } else {
                const QmmParams qp{M, total_n, d.D, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_m8_q8];
                bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                                   x, qkv_dst, z, a, b});
                [enc setBytes:&qp length:sizeof(qp) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / gdn_in_m8_q8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return true;
        }
        if (!(M <= 96u && ((M <= 2u && gdn_in != nil) || (M >= 3u && gdn_in_m8 != nil)))) return false;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, z, a, b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_m2];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, z, a, b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
        } else {
            const bool any_272 = w.qkv.is_tile272() || w.z.is_tile272() || w.a.is_tile272() || w.b.is_tile272();
            id t_pso = (M >= 9u) ? (any_272 ? gdn_in_t272_m16 : gdn_in_t288_m16)
                                 : (any_272 ? gdn_in_t272_m8  : gdn_in_t288_m8);
            if (t_pso != nil && w.qkv.tile.valid() && w.z.tile.valid() && w.a.tile.valid() && w.b.tile.valid()) {
                const QmmParams qp{M, total_n, d.D, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t_pso];
                bind_buffers(enc, {w.qkv.tile, w.z.tile, w.a.tile, w.b.tile, x, qkv_dst, z, a, b});
                [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                if (any_272) {
                    const uint32_t ebs[4] = {
                        w.qkv.is_tile272() ? uint32_t(w.qkv.tile_exp_base0) : 0u,
                        w.z.is_tile272()   ? uint32_t(w.z.tile_exp_base0)   : 0u,
                        w.a.is_tile272()   ? uint32_t(w.a.tile_exp_base0)   : 0u,
                        w.b.is_tile272()   ? uint32_t(w.b.tile_exp_base0)   : 0u,
                    };
                    [enc setBytes:ebs length:sizeof(ebs) atIndex:10];
                }
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, (M >= 9u) ? ceil_div(M, 16u) : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                const QmmParams qp{M, total_n, d.D, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_in_m8];
                bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                                   x, qkv_dst, z, a, b});
                [enc setBytes:&qp length:sizeof(qp) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / gdn_in_m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        return true;
    }

    // Fused 1..96 row Attention 3/4-segment input projection (q, k, v, optional QSA index_qk_proj; Q4 or Q8).
    bool try_encode_attn_in_fused(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, id x, uint32_t M,
                                  bool qsa_on, bool sparse) const {
        const Q4W& iw = qsa_on ? (sparse ? w.idx.proj : w.idx.proj_k) : w.v;
        const bool qkv_q4 = w.q.is_q4() && w.k.is_q4() && w.v.is_q4();
        const bool qkv_q8 = is_q8(w.q) && is_q8(w.k) && is_q8(w.v);
        if (qkv_q8) {
            const bool fuse_idx = qsa_on && is_q8(iw);
            const bool can_m1 = (M == 1u) && (fuse_idx ? (attn_in_dense_q8 != nil && attn_in_sparse_q8 != nil) : (attn_in3_q8 != nil));
            const bool can_m2 = (M == 2u) && (fuse_idx ? (attn_in_dense_m2_q8 != nil && attn_in_sparse_m2_q8 != nil) : (attn_in3_m2_q8 != nil));
            const bool can_m8 = (M >= 3u && M <= 96u) && (fuse_idx ? (attn_in_dense_m8_q8 != nil && attn_in_sparse_m8_q8 != nil) : (attn_in3_m8_q8 != nil));
            if (!can_m1 && !can_m2 && !can_m8) return false;
            const Q4W& seg3_w = fuse_idx ? iw : w.v;
            id out3 = fuse_idx ? qsa.proj() : dummy;
            const uint32_t total_n = w.q.out + w.k.out + w.v.out + (fuse_idx ? iw.out : 0u);
            if (M == 1u) {
                id pso = fuse_idx ? (sparse ? attn_in_sparse_q8 : attn_in_dense_q8) : attn_in3_q8;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, seg3_w.w, seg3_w.s, seg3_w.b,
                                   x, qkv, q, k, out3});
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M == 2u) {
                id pso = fuse_idx ? (sparse ? attn_in_sparse_m2_q8 : attn_in_dense_m2_q8) : attn_in3_m2_q8;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, seg3_w.w, seg3_w.s, seg3_w.b,
                                   x, qkv, q, k, out3});
                [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
            } else {
                const QmmParams qpm{M, total_n, d.D, 0u};
                id pso = fuse_idx ? (sparse ? attn_in_sparse_m8_q8 : attn_in_dense_m8_q8) : attn_in3_m8_q8;
                const uint32_t bn = fuse_idx ? attn_in_qsa_m8_q8_bn : attn_in3_m8_q8_bn;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, seg3_w.w, seg3_w.s, seg3_w.b,
                                   x, qkv, q, k, out3});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (qsa_on && !fuse_idx) {
                lin_exec.encode_linear(enc, as_q4_ref(iw), x, 0u, qsa.proj(), 0u, M, /*add_res=*/false);
            }
            return true;
        }
        if (!qkv_q4 || (qsa_on && !iw.is_q4())) return false;
        const bool can_m2 = (M <= 2u) && ((qsa_on && attn_in_dense != nil && attn_in_sparse != nil) || (!qsa_on && attn_in3 != nil));
        const bool can_m16 = (M >= 3u && M <= 96u) && ((qsa_on && attn_in_dense_m8 != nil && attn_in_sparse_m8 != nil) || (!qsa_on && attn_in3_m8 != nil));
        if (!can_m2 && !can_m16) return false;
        id out3 = qsa_on ? qsa.proj() : dummy;
        const uint32_t total_n = w.q.out + w.k.out + w.v.out + (qsa_on ? iw.out : 0u);
        if (M == 1u) {
            id pso = qsa_on ? (sparse ? attn_in_sparse : attn_in_dense) : attn_in3;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qkv, q, k, out3});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
        } else if (M == 2u) {
            id pso = qsa_on ? (sparse ? attn_in_sparse_m2 : attn_in_dense_m2) : attn_in3_m2;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qkv, q, k, out3});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (g1_r * g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * g1_nsg, 1, 1)];
        } else {
            const QmmParams qpm{M, total_n, d.D, 0u};
            const bool is_m16 = (M >= 9u);
            const bool any_272 = w.q.is_tile272() || w.k.is_tile272() || w.v.is_tile272() || (qsa_on && iw.is_tile272());
            id t_pso = any_272
                           ? (is_m16
                                  ? (qsa_on ? (sparse ? attn_in_sparse_t272_m16 : attn_in_dense_t272_m16) : attn_in3_t272_m16)
                                  : (qsa_on ? (sparse ? attn_in_sparse_t272_m8  : attn_in_dense_t272_m8)  : attn_in3_t272_m8))
                           : (is_m16
                                  ? (qsa_on ? (sparse ? attn_in_sparse_t288_m16 : attn_in_dense_t288_m16) : attn_in3_t288_m16)
                                  : (qsa_on ? (sparse ? attn_in_sparse_t288_m8  : attn_in_dense_t288_m8)  : attn_in3_t288_m8));
            if (t_pso != nil && w.q.tile.valid() && w.k.tile.valid() && w.v.tile.valid() && (!qsa_on || iw.tile.valid())) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)t_pso];
                bind_buffers(enc, {w.q.tile, w.k.tile, w.v.tile, iw.tile, x, qkv, q, k, out3});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:9];
                if (any_272) {
                    const uint32_t ebs[4] = {
                        w.q.is_tile272()              ? uint32_t(w.q.tile_exp_base0) : 0u,
                        w.k.is_tile272()              ? uint32_t(w.k.tile_exp_base0) : 0u,
                        w.v.is_tile272()              ? uint32_t(w.v.tile_exp_base0) : 0u,
                        (qsa_on && iw.is_tile272())   ? uint32_t(iw.tile_exp_base0)  : 0u,
                    };
                    [enc setBytes:ebs length:sizeof(ebs) atIndex:10];
                }
                [enc dispatchThreadgroups:MTLSizeMake(total_n / 32u, (M >= 9u) ? ceil_div(M, 16u) : 1u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                id m8_pso = qsa_on ? (sparse ? attn_in_sparse_m8 : attn_in_dense_m8) : attn_in3_m8;
                const uint32_t bn = qsa_on ? attn_in_qsa_m8_bn : attn_in3_m8_bn;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)m8_pso];
                bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                                   x, qkv, q, k, out3});
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(total_n / bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        return true;
    }

    // Fused decode attention + optional QSA prep (paged KV).
    void encode_attn_prep_decode(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, uint32_t M,
                                 uint32_t pos, bool qsa_on, bool sparse, id phys_pt, const RopeArgs& rope) const {
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q;
            int32_t rope_offset;
            float rope_theta, eps;
            int32_t partial_pos3d[3];
            uint32_t has_partial_pos3d;
        } apr{M,
              pos,
              d.rotary_dim,
              qsa_on ? (sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u,
              qsa_on ? (sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u,
              qsa_on ? qsa.ring_mask() : 0u,
              sparse ? 1u : 0u,
              rope.rope_offset,
              d.rope_theta,
              d.eps,
              {rope.partial_pos3d[0], rope.partial_pos3d[1], rope.partial_pos3d[2]},
              rope.has_partial_pos3d ? 1u : 0u};
        const bool use_mrope = (rope.pos3d != nil && attn_prep_mrope != nil);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_mrope ? attn_prep_mrope : attn_prep)];
        if (qsa_on) {
            bind_buffers(enc, {qkv, q, k, w.q_norm, w.k_norm, yg, z, c.buf_slab_table, phys_pt,
                               qsa.proj(), w.idx.q_ln, w.idx.k_ln, qsa.q_buf(), c.idx.ring});
        } else {
            bind_buffers(enc, {qkv, q, k, w.q_norm, w.k_norm, yg, z, c.buf_slab_table, phys_pt,
                               dummy, dummy, dummy, dummy, dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:14];
        if (use_mrope) [enc setBuffer:(id<MTLBuffer>)rope.pos3d offset:rope.pos3d_off atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq + d.Hkv + (qsa_on ? (d.qsa_dims.IH + 1u) : 0u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Dense causal paged attention (short decode FlashDecoding vs 2D simdgroup-MMA + split combine).
    void encode_attn_dense(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t M, uint32_t pos, id phys_pt) {
        const uint32_t kv_len = pos + M;
        const uint32_t BQ = 24u;
        if (M <= kDecodeRows && !(M >= 2u && kv_len >= 512u && M * kv_len >= 2560u)) {
            const bool m2_batched = (M == 2u && attn_dec_m2 != nil);
            const uint32_t grid_m = m2_batched ? 1u : M;
            uint32_t splits = 1u;
            if (kv_len > 64u) {
                const uint32_t target_tgs = 2u * gpu_cores;
                const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
                const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
                splits = std::min({ceil_div(target_tgs, std::max(1u, grid_m * d.Hkv)), max_by_len, max_by_ws, 64u});
                const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
                splits = std::max(1u, ceil_div(kv_len, chunk));
            }
            UnifiedAttnParams up{};
            up.Q_batch = M;
            up.kv_len = kv_len;
            up.q_start_pos = pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.use_page_table = 1u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(m2_batched ? attn_dec_m2 : attn_dec)];
            bind_buffers(enc, {yg, c.buf_slab_table, phys_pt, z, splits == 1u ? gn : split_o, splits == 1u ? dummy : split_lse});
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, grid_m) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
            if (splits > 1u) {
                barrier(enc);
                attn_exec.encode_combine(enc, split_o, split_lse, z, gn, up);
            }
            barrier(enc);
            return;
        }
        const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, gpu_cores, bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.kv_len = kv_len;
        up.q_start_pos = pos;
        up.num_splits = splits;
        up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
        up.mask_mode = 0u;
        up.mask_base_pos = pos;
        up.min_q_pos = pos;
        up.max_q_pos = pos + M - 1u;
        up.use_page_table = 2u;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
        attn_exec.encode_2d_with_combine(enc, yg, c.buf_slab_table, phys_pt, nil, nil, z, gn, split_o, split_lse, dummy, up, BQ);
        barrier(enc);
    }
};

Branches::Branches() : impl_(std::make_unique<Impl>()) {}
Branches::~Branches() = default;
const BranchDims& Branches::dims() const { return impl_->d; }

void Branches::init(id<MTLDevice> dev, const BranchDims& d, const std::vector<const Q4W*>& linears, const Q4W* head,
                    int gpu_cores, double bw_gbs, mi::MetalContext* opt_ctx) {
    Impl& I = *impl_;
    I.dev = dev;
    I.d = d;
    I.gpu_cores = static_cast<uint32_t>(std::max(1, gpu_cores));
    I.bw_gbs = bw_gbs;
    if (d.conv_kernel != 4) throw std::runtime_error("qwen4: the GDN templates need linear_conv_kernel_dim 4");
    if (d.Dh != 256 || d.rotary_dim % 64 != 0 || d.rotary_dim > d.Dh || d.Hkv == 0 || d.Hq % d.Hkv != 0)
        throw std::runtime_error("qwen4: the attention templates need head_dim 256, rotary_dim a multiple of 64 and Hq % Hkv == 0");
    if (d.kv_bits != 16u && d.kv_bits != 8u && d.kv_bits != 4u)
        throw std::runtime_error("qwen4: unsupported kv_bits (expected 16, 8, or 4)");
    if (d.max_rows == 0 || d.max_rows % 64u != 0)
        throw std::runtime_error("qwen4: max_rows must be a positive multiple of 64");
    const auto t0 = std::chrono::steady_clock::now();

    // Linear sets (store epilogue), LM head 1-row argmax, row copy via offline tfc_linear_m30.metallib.
    constexpr uint32_t roles = (1u << mi::LIN2_ST) | (1u << mi::LIN8_ST) |
                               (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    std::vector<mi::LinearShape> shapes;
    bool any_tiled = false;
    bool any_q8 = false;
    auto raw_aligned16 = [](const Q4W& w) -> bool {
        return w.is_q4() && (w.w.offset & 15u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u && (w.in & 31u) == 0u;
    };
    for (const Q4W* w : linears) {
        if (w == nullptr || w->out == 0) continue;
        if (w->experts != 0) throw std::runtime_error("qwen4: Branches::init takes plain matrices, not stacked experts");
        if (!w->is_q4()) {
            any_q8 = true;
            continue;
        }
        if (w->tile.valid()) any_tiled = true;
        std::string why;
        if (!mi::linear_supported(w->out, w->in, &why)) continue;   // the a/b projections (out = Hv) have their own kernels
        const bool al = raw_aligned16(*w);
        bool have = false;
        for (const auto& s : shapes) have = have || (s.N == w->out && s.K == w->in && s.a16 == al);
        if (!have) shapes.push_back(mi::LinearShape{w->out, w->in, al, roles});
        if (w->tile.valid() && !al) {
            bool have_t = false;
            for (const auto& s : shapes) have_t = have_t || (s.N == w->out && s.K == w->in && s.a16 == true);
            if (!have_t) shapes.push_back(mi::LinearShape{w->out, w->in, true, roles});
        }
    }
    if (head != nullptr) {
        if (head->in != d.D || head->out % 8u != 0u) throw std::runtime_error("qwen4: lm_head must be [V, hidden] with V % 8 == 0");
        if (!head->is_q4()) any_q8 = true;
        I.head_n = head->out;
        I.head_k = head->in;
    }

    // Validate recurrent and attention decode shapes for offline tfc_gdn_m30 / tfc_q4dec_m30 metallibs.
    if (!(d.Hk > 0 && d.Hv > 0 && d.Hv % d.Hk == 0 && d.Dk == 128 && d.Dv == 128 && d.conv_kernel == 4)) {
        throw std::runtime_error("qwen4: GDN requires Hv % Hk == 0, Dk == Dv == 128 and conv_kernel == 4");
    }
    if (!(d.Dh == 256 && d.Hkv > 0 && d.Hq % d.Hkv == 0 && (d.Hq / d.Hkv) <= 32 &&
          (d.kv_bits == 16u || d.kv_bits == 8u || d.kv_bits == 4u))) {
        throw std::runtime_error("qwen4: attention decode requires Dh == 256, GQA <= 32, kv_bits in {16, 8, 4}");
    }

    I.out_inj_n = d.D;
    std::vector<uint32_t> inj_k = {d.Hv * d.Dv};
    if (d.Hq * d.Dh != d.Hv * d.Dv) inj_k.push_back(d.Hq * d.Dh);

    auto pick_seg_tn = [](const std::vector<uint32_t>& segs, uint32_t K) -> uint32_t {
        if (K % 64u != 0u) return 0u;
        for (uint32_t tn : {4u, 2u, 1u}) {
            bool ok = true;
            for (uint32_t n : segs) ok = ok && (n > 0u && (n % (8u * tn) == 0u));
            if (ok) return tn;
        }
        return 0u;
    };
    const uint32_t g1_blk = I.g1_r * I.g1_nsg;
    const bool has_gdn_in = (d.C() % g1_blk == 0u && (d.Hv * d.Dv) % g1_blk == 0u && d.Hv % g1_blk == 0u);
    const bool has_gdn_in_q8 = (d.C() % 8u == 0u && (d.Hv * d.Dv) % 8u == 0u && d.Hv % 8u == 0u);
    const std::vector<uint32_t> gdn_segs = {d.C(), d.Hv * d.Dv, d.Hv, d.Hv};
    const uint32_t gdn_m8_tn = pick_seg_tn(gdn_segs, d.D);
    if (gdn_m8_tn > 0u) I.gdn_in_m8_bn = 8u * gdn_m8_tn;

    const uint32_t qn = 2u * d.Hq * d.Dh, kvn = d.Hkv * d.Dh;
    const bool has_attn_in3 = (qn % g1_blk == 0u && kvn % g1_blk == 0u);
    const bool has_attn_in3_q8 = (qn % 8u == 0u && kvn % 8u == 0u);
    const std::vector<uint32_t> attn3_segs = {qn, kvn, kvn};
    const uint32_t attn3_m8_tn = pick_seg_tn(attn3_segs, d.D);
    if (attn3_m8_tn > 0u) I.attn_in3_m8_bn = 8u * attn3_m8_tn;

    const bool has_attn_in_qsa = has_attn_in3 && d.qsa && (d.qsa_dims.ID % g1_blk == 0u) &&
                                 (((d.qsa_dims.IH + 1u) * d.qsa_dims.ID) % g1_blk == 0u);
    const bool has_attn_in_qsa_q8 = has_attn_in3_q8 && d.qsa && (d.qsa_dims.ID % 8u == 0u) &&
                                    (((d.qsa_dims.IH + 1u) * d.qsa_dims.ID) % 8u == 0u);
    const std::vector<uint32_t> attn_dense_segs = {qn, kvn, kvn, d.qsa ? d.qsa_dims.ID : 0u};
    const std::vector<uint32_t> attn_sparse_segs = {qn, kvn, kvn, d.qsa ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : 0u};
    const uint32_t attn_qsa_m8_tn = d.qsa ? std::min(pick_seg_tn(attn_dense_segs, d.D), pick_seg_tn(attn_sparse_segs, d.D)) : 0u;
    if (attn_qsa_m8_tn > 0u) I.attn_in_qsa_m8_bn = 8u * attn_qsa_m8_tn;

    mi::blocks::LinearExecConfig lin_cfg;
    lin_cfg.cache_tag = "tfc_qwen4";
    lin_cfg.enable_metal4_nax = (opt_ctx != nullptr);
    lin_cfg.enable_q4d_gemv1 = true;
    lin_cfg.enable_tile_q4 = any_tiled;
    lin_cfg.q4d_g1_r = I.g1_r;
    lin_cfg.q4d_g1_nsg = I.g1_nsg;
    lin_cfg.imm_mask = 0x7u;
    lin_cfg.tg_mult32 = true;
    if (any_q8) lin_cfg.quant_kinds.push_back(mi::QuantKind::MLX_Q8_G64);
    I.lin_exec.init(dev, shapes, {}, lin_cfg, opt_ctx);

    mi::blocks::GdnExecConfig gdn_cfg;
    gdn_cfg.Hk = d.Hk;
    gdn_cfg.Hv = d.Hv;
    gdn_cfg.Dk = d.Dk;
    gdn_cfg.Dv = d.Dv;
    gdn_cfg.gate_sigmoid = d.gate_sigmoid;
    gdn_cfg.state_f32 = true;
    gdn_cfg.need_f16_path = false;
    gdn_cfg.need_f32_path = true;
    gdn_cfg.need_wy = true;
    gdn_cfg.need_tree_commit = false;
    gdn_cfg.cache_tag = "tfc_qwen4";
    I.gdn_exec.init(dev, gdn_cfg);

    mi::blocks::AttnExecConfig attn_cfg;
    attn_cfg.Hq = d.Hq;
    attn_cfg.Hkv = d.Hkv;
    attn_cfg.Dh = d.Dh;
    attn_cfg.kv_bits = d.kv_bits;
    attn_cfg.enable_p1_scalar = false;
    attn_cfg.enable_p1_2d = true;
    attn_cfg.enable_prep = true;
    attn_cfg.enable_mrope = true;
    attn_cfg.paged_kv = true;
    attn_cfg.cache_tag = "tfc_qwen4";
    I.attn_exec.init(dev, attn_cfg);

    @autoreleasepool {
        id<MTLLibrary> tfc_lin_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (tfc_lin_lib == nil) throw std::runtime_error("qwen4: embedded tfc_linear_m30.metallib unavailable");
        id<MTLLibrary> tfc_head_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
        if (tfc_head_lib == nil) throw std::runtime_error("qwen4: embedded tfc_head_m30.metallib unavailable");
        I.ab8 = make_tfc_pipeline(dev, tfc_head_lib, "tfc_ab_proj8",
                                  {{mi::fc::FC_DIM_N, d.Hv}, {mi::fc::FC_DIM_K, d.D}}, {}, 0x3Fu, true);
        I.ab16 = make_tfc_pipeline(dev, tfc_head_lib, "tfc_ab_proj16",
                                   {{mi::fc::FC_DIM_N, d.Hv}, {mi::fc::FC_DIM_K, d.D}}, {}, 0x3Fu, true);
        if (any_q8) {
            I.ab8_q8 = make_tfc_pipeline(dev, tfc_head_lib, "tfc_ab_proj8",
                                         {{mi::fc::FC_DIM_N, d.Hv}, {mi::fc::FC_DIM_K, d.D}, {mi::fc::FC_QUANT_SCHEME, 2u}},
                                         {}, 0x3Fu, true);
            I.ab16_q8 = make_tfc_pipeline(dev, tfc_head_lib, "tfc_ab_proj16",
                                          {{mi::fc::FC_DIM_N, d.Hv}, {mi::fc::FC_DIM_K, d.D}, {mi::fc::FC_QUANT_SCHEME, 2u}},
                                          {}, 0x3Fu, true);
            if ([(id<MTLComputePipelineState>)I.ab8_q8 maxTotalThreadsPerThreadgroup] < 128u) I.ab8_q8 = nil;
            if ([(id<MTLComputePipelineState>)I.ab16_q8 maxTotalThreadsPerThreadgroup] < 128u) I.ab16_q8 = nil;
        }
        I.argmax1_f32 = make_pipeline(dev, tfc_head_lib, "tfc_argmax1_f32", 0x1u);
        I.argmax2 = make_pipeline(dev, tfc_head_lib, "tfc_argmax2", 0x0u);
        I.copy = make_pipeline(dev, tfc_lin_lib, "tfc_copy_f32", 0x0u, /*tg_mult32=*/false);
        id<MTLLibrary> tfc_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
        if (tfc_lib == nil) throw std::runtime_error("qwen4: embedded tfc_ops_m30.metallib unavailable");
        I.tr_h2h = make_pipeline(dev, tfc_lib, "tfc_ane_transpose_f16_f16", 0x0u);
        I.tr_h2f = make_pipeline(dev, tfc_lib, "tfc_ane_transpose_f16_f32", 0x0u);
        if (head != nullptr) {
            I.head_max = make_tfc_pipeline(
                dev, tfc_lin_lib, "tfc_lin_gemv1_argmax",
                {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}}, {}, 0x7u, true);
            const bool head_a16 = raw_aligned16(*head);
            if (head->out % 32u == 0u && head->in % 64u == 0u) {
                I.head_mma8 = make_tfc_pipeline(
                    dev, tfc_head_lib, "tfc_head_mma_max",
                    {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}},
                    {{mi::fc::FC_ALIGNED16, head_a16}}, 0x7u, true);
                if (Impl::is_q8(*head)) {
                    I.head_mma8_q8 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_mma_max",
                        {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}, {mi::fc::FC_QUANT_SCHEME, 2u}},
                        {{mi::fc::FC_ALIGNED16, false}}, 0x7u, true);
                    if ([(id<MTLComputePipelineState>)I.head_mma8_q8 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_mma8_q8 = nil;
                }
                if (head->tile.valid()) {
                    I.head_t288_max = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_t288_max",
                        {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}},
                        {}, 0x1u, true);
                    if ([(id<MTLComputePipelineState>)I.head_t288_max maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_t288_max = nil;
                    I.head_t288_max_m16 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_t288_max_m16",
                        {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}},
                        {}, 0x1u, true);
                    if ([(id<MTLComputePipelineState>)I.head_t288_max_m16 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_t288_max_m16 = nil;
                    I.head_t272_max = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_t288_max",
                        {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}, {mi::fc::FC_QUANT_SCHEME, 1u}},
                        {}, 0x1u, true);
                    if ([(id<MTLComputePipelineState>)I.head_t272_max maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_t272_max = nil;
                    I.head_t272_max_m16 = make_tfc_pipeline(
                        dev, tfc_head_lib, "tfc_head_t288_max_m16",
                        {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}, {mi::fc::FC_QUANT_SCHEME, 1u}},
                        {}, 0x1u, true);
                    if ([(id<MTLComputePipelineState>)I.head_t272_max_m16 maxTotalThreadsPerThreadgroup] < 256u)
                        I.head_t272_max_m16 = nil;
                }
            }
            for (uint32_t bi = 0; bi < 5u; ++bi) {
                const uint32_t mr = Impl::kHeadRowsMr[bi];
                I.head_rows_m[bi] = make_tfc_pipeline(
                    dev, tfc_lib, "tfc_gemv_q4_m" + std::to_string(mr),
                    {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}, {mi::fc::FC_EPILOGUE, 1u}},
                    {{mi::fc::FC_ALIGNED16, head_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}},
                    0x7u, true);
            }
        }

        id<MTLLibrary> q4d_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
        if (q4d_lib == nil) throw std::runtime_error("qwen4: embedded tfc_q4dec_m30.metallib unavailable");
        const std::vector<std::pair<uint32_t, uint32_t>> gdn_dec_u32 = {
            {mi::fc::FC_GDN_HK, d.Hk}, {mi::fc::FC_GDN_HV, d.Hv}
        };
        const std::vector<std::pair<uint32_t, bool>> gdn_dec_bool = {
            {mi::fc::FC_GATE_SIGMOID, d.gate_sigmoid}
        };
        I.gdn_core = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_m8", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
        I.gdn_core_m1 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_m1", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
        I.gdn_core_tg = 32u * kQ4dGdnSg;
        const bool force_gdn_512 = mi::options::get_bool(mi::options::OptionId::Qwen4Gdn512, false);
        if (force_gdn_512 || [(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < I.gdn_core_tg) {
            I.gdn_core = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_512", gdn_dec_u32, gdn_dec_bool, 0x04C2u, true);
            I.gdn_core_m1 = nil;
            I.gdn_core_512_p1 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_512_p1", gdn_dec_u32, {}, 0x00C2u, true);
            I.gdn_core_512_p2 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gdn_core_512_p2", gdn_dec_u32, gdn_dec_bool, 0x0004u, true);
            I.gdn_core_tg = 32u * kQ4dGdnSgFallback;
        } else if ([(id<MTLComputePipelineState>)I.gdn_core_m1 maxTotalThreadsPerThreadgroup] < I.gdn_core_tg) {
            I.gdn_core_m1 = nil;
        }

        const std::vector<std::pair<uint32_t, uint32_t>> attn_dec_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, d.Hq}, {mi::fc::FC_NUM_KV_HEADS, d.Hkv}, {mi::fc::FC_KV_BITS, d.kv_bits}
        };
        I.attn_dec    = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_attn_dec_paged", attn_dec_u32, {}, 0x0u, true);
        I.attn_dec_m2 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_attn_dec_m2_paged", attn_dec_u32, {}, 0x0u, true);
        const std::vector<std::pair<uint32_t, uint32_t>> attn_prep_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, d.Hq}, {mi::fc::FC_NUM_KV_HEADS, d.Hkv}, {mi::fc::FC_KV_BITS, d.kv_bits},
            {mi::fc::FC_IDX_HEADS, d.qsa ? d.qsa_dims.IH : 0u}, {mi::fc::FC_IDX_COMPRESS, d.qsa ? d.qsa_dims.compress : 0u}
        };
        const char* prep_fn = d.bkeys_f16 ? "tfc_q4d_attn_prep_paged_f16" : "tfc_q4d_attn_prep_paged_f32";
        I.attn_prep = make_tfc_pipeline(dev, q4d_lib, prep_fn, attn_prep_u32, {{mi::fc::FC_M_ROPE, false}}, 0x0C18u, true);
        I.attn_prep_mrope = make_tfc_pipeline(dev, q4d_lib, prep_fn, attn_prep_u32, {{mi::fc::FC_M_ROPE, true}}, 0x0C18u, true);
        const std::vector<std::pair<uint32_t, uint32_t>> kv_u32 = {
            {mi::fc::FC_NUM_KV_HEADS, d.Hkv}, {mi::fc::FC_KV_BITS, d.kv_bits}
        };
        const std::vector<std::pair<uint32_t, bool>> kv_bool = {{mi::fc::FC_BKEYS_F16, d.bkeys_f16}};
        I.kv_copy_page      = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_kv_copy_page", kv_u32, kv_bool, 0x0u, true);
        I.kv_paged_transfer = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_kv_paged_transfer", kv_u32, kv_bool, 0x0u, true);
        auto check_tg128 = [](__strong id& p) {
            if (p != nil && [(id<MTLComputePipelineState>)p maxTotalThreadsPerThreadgroup] < 128u) p = nil;
        };
        auto check_tg256 = [](__strong id& p) {
            if (p != nil && [(id<MTLComputePipelineState>)p maxTotalThreadsPerThreadgroup] < 256u) p = nil;
        };
        auto mk_seg = [&](const char* fn, uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t imm, uint32_t quant = 0u) {
            std::vector<std::pair<uint32_t, uint32_t>> u32 = {
                {mi::fc::FC_DIM_K, d.D},
                {mi::fc::FC_SEG_N0, n0}, {mi::fc::FC_SEG_N1, n1},
                {mi::fc::FC_SEG_N2, n2}, {mi::fc::FC_SEG_N3, n3}};
            if (quant != 0u) u32.emplace_back(mi::fc::FC_QUANT_SCHEME, quant);
            return make_tfc_pipeline(dev, q4d_lib, fn, u32, {}, imm, true);
        };
        auto seg_m8_fn = [](uint32_t tn) { return "tfc_q4d_seg4_m8_tn" + std::to_string(tn); };
        auto mk_seg_m8_q8 = [&](uint32_t max_tn, uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t& out_bn) -> id {
            for (uint32_t tn : {4u, 2u, 1u}) {
                if (tn > max_tn) continue;
                id p = mk_seg(seg_m8_fn(tn).c_str(), n0, n1, n2, n3, 0x0FFFu, 2u);
                check_tg256(p);
                if (p != nil) {
                    out_bn = 8u * tn;
                    return p;
                }
            }
            return nil;
        };
        if (has_gdn_in) {
            I.gdn_in    = mk_seg("tfc_q4d_gemv4",    d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu);
            I.gdn_in_m2 = mk_seg("tfc_q4d_gemv4_m2", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu);
            if (any_q8) {
                if (has_gdn_in_q8) {
                    I.gdn_in_q8 = mk_seg("tfc_q4d_gemv4", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu, 2u);
                    check_tg128(I.gdn_in_q8);
                }
                I.gdn_in_m2_q8 = mk_seg("tfc_q4d_gemv4_m2", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu, 2u);
                check_tg128(I.gdn_in_m2_q8);
            }
        }
        if (gdn_m8_tn > 0u) {
            I.gdn_in_m8 = mk_seg(seg_m8_fn(gdn_m8_tn).c_str(), d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x0FFFu);
            check_tg256(I.gdn_in_m8);
            if (any_q8) {
                I.gdn_in_m8_q8 = mk_seg_m8_q8(gdn_m8_tn, d.C(), d.Hv * d.Dv, d.Hv, d.Hv, I.gdn_in_m8_q8_bn);
            }
            if (gdn_m8_tn == 4u) {
                I.gdn_in_t288_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu, 0u);
                I.gdn_in_t288_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu, 0u);
                I.gdn_in_t272_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu, 1u);
                I.gdn_in_t272_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, 0x000Fu, 1u);
                check_tg256(I.gdn_in_t288_m8);
                check_tg256(I.gdn_in_t288_m16);
                check_tg256(I.gdn_in_t272_m8);
                check_tg256(I.gdn_in_t272_m16);
            }
        }
        if (has_attn_in3) {
            I.attn_in3    = mk_seg("tfc_q4d_gemv4",    qn, kvn, kvn, 0u, 0x0FFFu);
            I.attn_in3_m2 = mk_seg("tfc_q4d_gemv4_m2", qn, kvn, kvn, 0u, 0x0FFFu);
            if (any_q8) {
                if (has_attn_in3_q8) {
                    I.attn_in3_q8 = mk_seg("tfc_q4d_gemv4", qn, kvn, kvn, 0u, 0x0FFFu, 2u);
                    check_tg128(I.attn_in3_q8);
                }
                I.attn_in3_m2_q8 = mk_seg("tfc_q4d_gemv4_m2", qn, kvn, kvn, 0u, 0x0FFFu, 2u);
                check_tg128(I.attn_in3_m2_q8);
            }
        }
        if (attn3_m8_tn > 0u) {
            I.attn_in3_m8 = mk_seg(seg_m8_fn(attn3_m8_tn).c_str(), qn, kvn, kvn, 0u, 0x0FFFu);
            check_tg256(I.attn_in3_m8);
            if (any_q8) {
                I.attn_in3_m8_q8 = mk_seg_m8_q8(attn3_m8_tn, qn, kvn, kvn, 0u, I.attn_in3_m8_q8_bn);
            }
            if (attn3_m8_tn == 4u) {
                I.attn_in3_t288_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, 0u, 0x000Fu, 0u);
                I.attn_in3_t288_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, 0u, 0x000Fu, 0u);
                I.attn_in3_t272_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, 0u, 0x000Fu, 1u);
                I.attn_in3_t272_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, 0u, 0x000Fu, 1u);
                check_tg256(I.attn_in3_t288_m8);
                check_tg256(I.attn_in3_t288_m16);
                check_tg256(I.attn_in3_t272_m8);
                check_tg256(I.attn_in3_t272_m16);
            }
        }
        if (has_attn_in_qsa) {
            I.attn_in_dense     = mk_seg("tfc_q4d_gemv4",    qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu);
            I.attn_in_sparse    = mk_seg("tfc_q4d_gemv4",    qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu);
            I.attn_in_dense_m2  = mk_seg("tfc_q4d_gemv4_m2", qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu);
            I.attn_in_sparse_m2 = mk_seg("tfc_q4d_gemv4_m2", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu);
            if (any_q8) {
                if (has_attn_in_qsa_q8) {
                    I.attn_in_dense_q8  = mk_seg("tfc_q4d_gemv4", qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu, 2u);
                    I.attn_in_sparse_q8 = mk_seg("tfc_q4d_gemv4", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu, 2u);
                    check_tg128(I.attn_in_dense_q8);
                    check_tg128(I.attn_in_sparse_q8);
                }
                I.attn_in_dense_m2_q8  = mk_seg("tfc_q4d_gemv4_m2", qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu, 2u);
                I.attn_in_sparse_m2_q8 = mk_seg("tfc_q4d_gemv4_m2", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu, 2u);
                check_tg128(I.attn_in_dense_m2_q8);
                check_tg128(I.attn_in_sparse_m2_q8);
            }
        }
        if (attn_qsa_m8_tn > 0u) {
            const std::string fn = seg_m8_fn(attn_qsa_m8_tn);
            I.attn_in_dense_m8  = mk_seg(fn.c_str(), qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu);
            I.attn_in_sparse_m8 = mk_seg(fn.c_str(), qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu);
            check_tg256(I.attn_in_dense_m8);
            check_tg256(I.attn_in_sparse_m8);
            if (any_q8) {
                uint32_t bn_d = 0u, bn_s = 0u;
                I.attn_in_dense_m8_q8  = mk_seg_m8_q8(attn_qsa_m8_tn, qn, kvn, kvn, d.qsa_dims.ID, bn_d);
                I.attn_in_sparse_m8_q8 = mk_seg_m8_q8(attn_qsa_m8_tn, qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, bn_s);
                if (bn_d == 0u || bn_s == 0u || bn_d != bn_s) {
                    const uint32_t common_tn = std::min(bn_d, bn_s) / 8u;
                    if (common_tn > 0u) {
                        I.attn_in_dense_m8_q8  = mk_seg(seg_m8_fn(common_tn).c_str(), qn, kvn, kvn, d.qsa_dims.ID, 0x0FFFu, 2u);
                        I.attn_in_sparse_m8_q8 = mk_seg(seg_m8_fn(common_tn).c_str(), qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x0FFFu, 2u);
                        check_tg256(I.attn_in_dense_m8_q8);
                        check_tg256(I.attn_in_sparse_m8_q8);
                        I.attn_in_qsa_m8_q8_bn = 8u * common_tn;
                    } else {
                        I.attn_in_dense_m8_q8 = nil;
                        I.attn_in_sparse_m8_q8 = nil;
                    }
                } else {
                    I.attn_in_qsa_m8_q8_bn = bn_d;
                }
            }
            if (attn_qsa_m8_tn == 4u) {
                I.attn_in_dense_t288_m8   = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu, 0u);
                I.attn_in_sparse_t288_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu, 0u);
                I.attn_in_dense_t288_m16  = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu, 0u);
                I.attn_in_sparse_t288_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu, 0u);
                I.attn_in_dense_t272_m8   = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu, 1u);
                I.attn_in_sparse_t272_m8  = mk_seg("tfc_q4d_seg4_t288_m8_tn4",  qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu, 1u);
                I.attn_in_dense_t272_m16  = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, d.qsa_dims.ID, 0x000Fu, 1u);
                I.attn_in_sparse_t272_m16 = mk_seg("tfc_q4d_seg4_t288_m16_tn4", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, 0x000Fu, 1u);
                check_tg256(I.attn_in_dense_t288_m8);
                check_tg256(I.attn_in_sparse_t288_m8);
                check_tg256(I.attn_in_dense_t288_m16);
                check_tg256(I.attn_in_sparse_t288_m16);
                check_tg256(I.attn_in_dense_t272_m8);
                check_tg256(I.attn_in_sparse_t272_m8);
                check_tg256(I.attn_in_dense_t272_m16);
                check_tg256(I.attn_in_sparse_t272_m16);
            }
        }
        for (uint32_t k : inj_k) {
            Impl::OutInjSet set;
            set.k = k;
            const std::vector<std::pair<uint32_t, uint32_t>> inj_u32 = {
                {mi::fc::FC_DIM_N, I.out_inj_n}, {mi::fc::FC_DIM_K, k}, {mi::fc::FC_HC_BRANCHES, d.hc}
            };
            std::vector<std::pair<uint32_t, uint32_t>> inj_u32_272 = inj_u32;
            inj_u32_272.emplace_back(mi::fc::FC_QUANT_SCHEME, 1u);
            set.pso1 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gemv_inj", inj_u32, {}, 0x7u, true);
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                set.pso_m[bi] = make_tfc_pipeline(dev, q4d_lib,
                                                  "tfc_q4d_gemv_rows_inj_m" + std::to_string(Impl::kOutInjMr[bi]),
                                                  inj_u32, {}, 0x7u, true);
            }
            if (I.out_inj_n % 16u == 0u && k % 64u == 0u) {
                set.pso_m8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_mma_out_inj_m8_tn2", inj_u32, {}, 0x7u, true);
                check_tg256(set.pso_m8);
                set.m8_bn = 16u;
            }
            if (any_q8) {
                std::vector<std::pair<uint32_t, uint32_t>> inj_u32_q8 = inj_u32;
                inj_u32_q8.emplace_back(mi::fc::FC_QUANT_SCHEME, 2u);
                if (I.out_inj_n % 8u == 0u) {
                    set.pso1_q8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_gemv_inj", inj_u32_q8, {}, 0x7u, true);
                    check_tg128(set.pso1_q8);
                }
                for (uint32_t bi = 0; bi < 3u; ++bi) {
                    set.pso_m_q8[bi] = make_tfc_pipeline(dev, q4d_lib,
                                                         "tfc_q4d_gemv_rows_inj_m" + std::to_string(Impl::kOutInjMr[bi]),
                                                         inj_u32_q8, {}, 0x7u, true);
                }
                if (I.out_inj_n % 16u == 0u && k % 64u == 0u) {
                    set.pso_m8_q8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_mma_out_inj_m8_tn2", inj_u32_q8, {}, 0x7u, true);
                    check_tg256(set.pso_m8_q8);
                }
            }
            if (I.out_inj_n % 32u == 0u && k % 64u == 0u) {
                set.pso_t288_m8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t288_m8_tn1", inj_u32, {}, 0x1u, true);
                if ([(id<MTLComputePipelineState>)set.pso_t288_m8 maxTotalThreadsPerThreadgroup] < 128u)
                    set.pso_t288_m8 = nil;
                set.pso_t288_m16 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t288_m16_tn1", inj_u32, {}, 0x1u, true);
                if ([(id<MTLComputePipelineState>)set.pso_t288_m16 maxTotalThreadsPerThreadgroup] < 128u)
                    set.pso_t288_m16 = nil;
                set.pso_t272_m8 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t288_m8_tn1", inj_u32_272, {}, 0x1u, true);
                if ([(id<MTLComputePipelineState>)set.pso_t272_m8 maxTotalThreadsPerThreadgroup] < 128u)
                    set.pso_t272_m8 = nil;
                set.pso_t272_m16 = make_tfc_pipeline(dev, q4d_lib, "tfc_q4d_out_inj_t288_m16_tn1", inj_u32_272, {}, 0x1u, true);
                if ([(id<MTLComputePipelineState>)set.pso_t272_m16 maxTotalThreadsPerThreadgroup] < 128u)
                    set.pso_t272_m16 = nil;
            }
            I.out_inj.push_back(std::move(set));
        }
        if ([(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < I.gdn_core_tg)
            throw std::runtime_error("qwen4: the GDN decode core needs " + std::to_string(I.gdn_core_tg) + " threads per threadgroup");
        if ([(id<MTLComputePipelineState>)I.attn_dec maxTotalThreadsPerThreadgroup] < 32u * (d.Hq / d.Hkv))
            throw std::runtime_error("qwen4: the attention decode kernel needs more threads per threadgroup");

        // M <= 8 Adaptive BTV Tree pipelines (exact FP32 GDN Tree-WY + Tree RoPE Q/KV prep + paged KV path compaction).
        id<MTLLibrary> gdn_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_gdn_m30.metallib");
        id<MTLLibrary> q38_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "qwen38_m30.metallib");
        if (gdn_lib != nil && q38_lib != nil && d.Dk == 128u && d.Dv == 128u && d.conv_kernel == 4u) {
            const std::vector<std::pair<uint32_t, uint32_t>> gdn_u32 = {
                {mi::fc::FC_GDN_HK, d.Hk}, {mi::fc::FC_GDN_HV, d.Hv}, {mi::fc::FC_HEAD_DIM, d.Dv}
            };
            I.gdn_prework_tree = make_tfc_pipeline(
                dev, gdn_lib, "tfc_gdn_prework_tree", gdn_u32,
                {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x0602u, true);
            I.gdn_prework_tree_commit = make_tfc_pipeline(
                dev, gdn_lib, "tfc_gdn_prework_tree", gdn_u32,
                {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x0602u, true);
            I.gdn_tree_wy_verify_norm_m8 = make_tfc_pipeline(
                dev, gdn_lib, "tfc_gdn_tree_wy_verify_norm_m8", gdn_u32,
                {{mi::fc::FC_GATE_SIGMOID, d.gate_sigmoid}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_GDN_STATE_BF16, false}},
                0x0080u, true);
            I.gdn_tree_wy_commit_verify_norm_m8 = make_tfc_pipeline(
                dev, gdn_lib, "tfc_gdn_tree_wy_verify_norm_m8", gdn_u32,
                {{mi::fc::FC_GATE_SIGMOID, d.gate_sigmoid}, {mi::fc::FC_ADD_RESIDUAL, true}, {mi::fc::FC_GDN_STATE_BF16, false}},
                0x0080u, true);
            I.gdn_tree_wy_commit = make_tfc_pipeline(
                dev, gdn_lib, "tfc_gdn_tree_wy_commit", gdn_u32,
                {{mi::fc::FC_GDN_STATE_BF16, false}}, 0x0007u, true);
            check_tg256(I.gdn_tree_wy_verify_norm_m8);
            check_tg256(I.gdn_tree_wy_commit_verify_norm_m8);
            I.attn_q_prep_tree = mi::MetalContext::pipeline_fc_cached(
                dev, "tfc_qwen4", q38_lib, "qwen_full_attn_q_prep_unified",
                {{1u, 2u}}, {}, mi::PipelineHints::immutable_buffers(0x2u, true));
            I.attn_kv_prep_tree = mi::MetalContext::pipeline_fc_cached(
                dev, "tfc_qwen4", q38_lib, "qwen_full_attn_kv_prep_unified",
                {{0u, d.kv_bits}, {1u, 2u}}, {}, mi::PipelineHints::immutable_buffers(0x4u, true));
            I.kv_compact_paged = mi::MetalContext::pipeline_fc_cached(
                dev, "tfc_qwen4", q38_lib, "qwen_kv_compact_paged_unified",
                {}, {}, mi::PipelineHints::immutable_buffers(0x0u, true));
        }
    }
    if (d.qsa) {   // library 6: the QSA indexer and the sparse attention pass
        QsaDims qd = d.qsa_dims;
        qd.D = d.D;
        qd.Hq = d.Hq;
        qd.Hkv = d.Hkv;
        qd.Dh = d.Dh;
        qd.rotary_dim = d.rotary_dim;
        qd.rope_theta = d.rope_theta;
        qd.eps = d.eps;
        qd.max_rows = d.max_rows;
        qd.kv_bits = d.kv_bits;
        qd.bkeys_f16 = d.bkeys_f16;
        I.qsa.init(dev, qd);
        I.has_qsa = true;
    }

    // Scratch packed into one interval-colored PlacementArena (tracked private MTLHeap).
    const size_t R = d.max_rows, C = d.C(), VD = size_t(d.Hv) * d.Dv, QD = size_t(d.Hq) * d.Dh, KVD = size_t(d.Hkv) * d.Dh;
    // The chunkwise GDN recurrence (encode_gdn, M >= kWyMinRows) keeps its W and U factors (float32 [chunks, Hv, 64, Dk]
    // each) in qkv and its M factor (float32 [chunks, Hv, 64, 64]) in gn: both are sized for that too.
    const size_t R64 = size_t(ceil_div(d.max_rows, 64u)) * 64u;
    const size_t wy_wu = 2 * R64 * d.Hv * d.Dk * 4, wy_m = R64 * d.Hv * 64u * 4;
    enum : uint64_t {
        P_GDN_IN     = 1ull << 0,
        P_GDN_DECODE = 1ull << 1,
        P_GDN_PREP   = 1ull << 2,
        P_GDN_REC    = 1ull << 3,
        P_GDN_WY     = 1ull << 4,
        P_GDN_NORM   = 1ull << 5,
        P_ATTN_IN    = 1ull << 6,
        P_ATTN_PREP  = 1ull << 7,
        P_ATTN_CORE  = 1ull << 8,
        P_LMHEAD     = 1ull << 9,
    };
    I.scratch_arena.reset();
    const uint32_t h_qkv       = I.scratch_arena.declare("qkv",       std::max(R * std::max<size_t>(C, 2 * QD) * 4, wy_wu),
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP | P_GDN_WY | P_ATTN_IN | P_ATTN_PREP);
    const uint32_t h_z         = I.scratch_arena.declare("z",         R * std::max(VD, QD) * 4,
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP | P_GDN_REC | P_GDN_WY | P_GDN_NORM | P_ATTN_PREP | P_ATTN_CORE);
    const uint32_t h_a         = I.scratch_arena.declare("a",         R * d.Hv * 4,
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP);
    const uint32_t h_b         = I.scratch_arena.declare("b",         R * d.Hv * 4,
                                                         P_GDN_IN | P_GDN_DECODE | P_GDN_PREP);
    const uint32_t h_qkvc      = I.scratch_arena.declare("qkvc",      R * C * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY);
    const uint32_t h_q         = I.scratch_arena.declare("q",         R * std::max<size_t>(size_t(d.Hk) * d.Dk, KVD) * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY | P_ATTN_IN | P_ATTN_PREP);
    const uint32_t h_k         = I.scratch_arena.declare("k",         R * std::max<size_t>(size_t(d.Hk) * d.Dk, KVD) * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY | P_ATTN_IN | P_ATTN_PREP);
    const uint32_t h_g         = I.scratch_arena.declare("g",         R * d.Hv * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY);
    const uint32_t h_beta      = I.scratch_arena.declare("beta",      R * d.Hv * 4,
                                                         P_GDN_PREP | P_GDN_REC | P_GDN_WY);
    const uint32_t h_yg        = I.scratch_arena.declare("yg",        R * std::max(VD, QD) * 4,
                                                         P_GDN_REC | P_GDN_WY | P_GDN_NORM | P_ATTN_PREP | P_ATTN_CORE);
    const uint32_t h_gn        = I.scratch_arena.declare("gn",        std::max(R * std::max(VD, QD) * 2, wy_m),
                                                         P_GDN_DECODE | P_GDN_WY | P_GDN_NORM | P_ATTN_CORE);
    const uint32_t h_split_o   = I.scratch_arena.declare("split_o",   size_t(kMaxSplitSlots) * d.Dh * 2, P_ATTN_CORE);
    const uint32_t h_split_lse = I.scratch_arena.declare("split_lse", size_t(kMaxSplitSlots) * 4,        P_ATTN_CORE);
    const uint32_t h_parts     = I.scratch_arena.declare("parts",     size_t(kVerifyRows) * std::max<size_t>(256u, ceil_div(I.head_n, 8u)) * 8, P_LMHEAD);
    const bool need_q8_head_tmp = (head != nullptr && !head->is_q4());
    const uint32_t h_q8_head_tmp = need_q8_head_tmp
        ? I.scratch_arena.declare("q8_head_tmp", size_t(kVerifyRows) * size_t(I.head_n) * sizeof(float), P_LMHEAD)
        : 0u;
    const uint32_t h_wy_decay  = I.scratch_arena.declare("wy_decay",  size_t(ceil_div(d.max_rows, 64u)) * d.Hv * 132u * 4u, P_GDN_WY);
    I.scratch_arena.finalize(dev, /*untracked=*/false);
    I.qkv       = I.scratch_arena.buffer(h_qkv);
    I.z         = I.scratch_arena.buffer(h_z);
    I.a         = I.scratch_arena.buffer(h_a);
    I.b         = I.scratch_arena.buffer(h_b);
    I.qkvc      = I.scratch_arena.buffer(h_qkvc);
    I.q         = I.scratch_arena.buffer(h_q);
    I.k         = I.scratch_arena.buffer(h_k);
    I.g         = I.scratch_arena.buffer(h_g);
    I.beta      = I.scratch_arena.buffer(h_beta);
    I.yg        = I.scratch_arena.buffer(h_yg);
    I.gn        = I.scratch_arena.buffer(h_gn);
    I.split_o   = I.scratch_arena.buffer(h_split_o);
    I.split_lse = I.scratch_arena.buffer(h_split_lse);
    I.parts     = I.scratch_arena.buffer(h_parts);
    I.q8_head_tmp = need_q8_head_tmp ? I.scratch_arena.buffer(h_q8_head_tmp) : nil;
    I.wy_decay  = I.scratch_arena.buffer(h_wy_decay);
    I.dummy     = I.buffer(256);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[qwen4] tfc: %zu linear shapes%s, scratch %.1f/%.1f MiB, specialized in %.0f ms\n",
                 shapes.size(), I.lin_exec.metal4_nax_active() ? " (Metal4-NAX)" : "",
                 I.scratch_arena.heap_bytes() / (1024.0 * 1024.0),
                 I.scratch_arena.naive_bytes() / (1024.0 * 1024.0), ms);
}

GdnState Branches::new_gdn_state() {
    const BranchDims& d = impl_->d;
    GdnState s;
    s.conv = impl_->buffer(size_t(d.conv_kernel - 1) * d.C() * 4, true);
    s.ssm = impl_->buffer(size_t(d.Hv) * d.Dv * d.Dk * 4, true);
    s.conv_next = impl_->buffer(size_t(d.conv_kernel - 1) * d.C() * 4, true);
    zero(s);
    return s;
}

GdnVerify Branches::new_gdn_verify() {
    const BranchDims& d = impl_->d;
    const size_t C = d.C();
    const size_t tape_row = size_t(d.Hk) * d.Dk + size_t(d.Hv) * d.Dv + 2u * d.Hv;
    GdnVerify v;
    v.qkv[0] = impl_->buffer(size_t(kVerifyRows) * C * 4);
    v.qkv[1] = impl_->buffer(size_t(kDecodeRows) * C * 4);
    v.tape[0] = impl_->buffer(size_t(kVerifyRows) * tape_row * 4);
    v.tape[1] = impl_->buffer(size_t(kDecodeRows) * tape_row * 4);
    const size_t wy_k_b = size_t(kDecodeRows) * d.Hk * d.Dk * 4u;
    const size_t wy_u_b = size_t(kDecodeRows) * d.Hv * d.Dv * 4u;
    const size_t wy_g_b = size_t(kDecodeRows) * d.Hv * 8u;
    for (int b = 0; b < 2; ++b) {
        v.wy_k[b] = impl_->buffer(wy_k_b);
        v.wy_u[b] = impl_->buffer(wy_u_b);
        v.wy_gamma[b] = impl_->buffer(wy_g_b);
        v.bank_is_wy[b] = false;
    }
    v.cur = 0;
    return v;
}

KvCache Branches::new_kv_cache() {
    KvCache c;
    c.buf_slab_table = impl_->buffer(sizeof(Q4KvSlabTableHost), true);
    std::memset([(id<MTLBuffer>)c.buf_slab_table contents], 0, sizeof(Q4KvSlabTableHost));
    if (impl_->has_qsa) {
        c.idx = impl_->qsa.new_state();
        c.idx.bkeys = c.buf_slab_table;
    }
    return c;
}

size_t Branches::kv_bytes(const BranchDims& d, uint32_t tokens) {
    QsaDims qd = d.qsa_dims;
    qd.max_rows = d.max_rows;
    qd.bkeys_f16 = d.bkeys_f16;
    const size_t row_bytes = (d.kv_bits == 16u) ? (size_t(d.Dh) * 2u) : ((d.kv_bits == 8u) ? (size_t(d.Dh) + 16u) : (size_t(d.Dh) / 2u + 16u));
    return size_t(tokens) * d.Hkv * row_bytes * 2u + (d.qsa ? Qsa::state_bytes(qd, tokens) : 0u);
}

Qsa& Branches::qsa() { return impl_->qsa; }
const Qsa& Branches::qsa() const { return impl_->qsa; }

void Branches::zero(const GdnState& s) {
    for (id b : {s.conv, s.ssm}) std::memset([(id<MTLBuffer>)b contents], 0, [(id<MTLBuffer>)b length]);
}

void Branches::encode_linear(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, size_t x_off, id y, size_t y_off,
                             uint32_t M) {
    impl_->lin_exec.encode_linear(enc, as_q4_ref(w), x, x_off, y, y_off, M, /*add_res=*/false);
}

void Branches::encode_gdn(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M, id h,
                          id inject, GdnVerify* v, uint32_t flush_keep, GdnVerify* flush_v) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_gdn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.a.out != d.Hv || w.b.out != d.Hv || w.qkv.out != d.C() || w.z.out != d.Hv * d.Dv || w.out.out != d.D)
        throw std::runtime_error("qwen4: GatedDeltaNet weights do not match the configured shapes");
    if (h != nil && M > kFastBatchRows) throw std::runtime_error("qwen4: encode_gdn fuses the inject only up to kFastBatchRows rows");
    if (v != nullptr) {
        if (M > kVerifyRows) throw std::runtime_error("qwen4: a verify call takes at most " + std::to_string(kVerifyRows) + " rows");
        encode_gdn_verify(enc, w, s, x, y, M, *v, h, inject, flush_keep);
        return;
    }

    if (flush_keep > 0u && flush_v != nullptr && flush_v->bank_is_wy[flush_v->cur]) {
        uint32_t lin_path[kDecodeRows];
        const uint32_t clen = std::min(flush_keep, kDecodeRows);
        for (uint32_t j = 0u; j < clen; ++j) lin_path[j] = j;
        encode_gdn_tree_commit(enc, w, s, *flush_v, lin_path, clen);
        barrier(enc);
        flush_keep = 0u;
    }

    if (M > kDecodeRows && flush_keep > 0u && flush_v != nullptr) {
        encode_gdn_commit(enc, w, s, *flush_v, flush_keep, kVerifyRows);
        barrier(enc);
        flush_keep = 0u;
    }

    if ((M <= kDecodeRows || ((h != nil || M <= 96u) && I.gdn_core_512_p1 == nil)) && I.try_encode_gdn_in_fused(enc, w, x, I.qkv, M)) {
        barrier(enc);
        const bool has_flush = (flush_keep > 0u && flush_v != nullptr);
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, has_flush ? flush_keep : 0u, 2u, 0u};
        id gdn_pso = (M <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, has_flush ? flush_v->qkv[flush_v->cur] : I.dummy,
                           has_flush ? flush_v->tape[flush_v->cur] : I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        std::swap(s.conv, s.conv_next);
        barrier(enc);
        encode_out(enc, w.out, I.gn, y, M, h, inject);
        return;
    }

    // Projections: qkv [M, C], z [M, Hv Dv] (float32). With the chunkwise recurrence, z runs alongside the recurrence over
    // the chunks (few threadgroups, one chunk after another) instead of here.
    const bool wy = M >= kWyMinRows;
    encode_linear(enc, w.qkv, x, 0, I.qkv, 0, M);
    if (!wy) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    encode_gdn_core(enc, w, s, x, M, /*z_ready=*/!wy, flush_keep, flush_v);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

// A speculative verify call: qkv goes to v.qkv[next_bank] and the compact recurrence tape (k_norm, v_silu, g, beta) goes
// to v.tape[next_bank]. When flush_keep > 0, the previous verify's accepted rows are replayed in registers from
// v.tape[prev_bank] into s.ssm and s.conv is advanced in O(1) before running the M new rows (no shadow ssm buffer).
void Branches::encode_gdn_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M,
                                 GdnVerify& v, id h, id inject, uint32_t flush_keep) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    const uint32_t prev_bank = v.cur;
    const uint32_t next_bank = (M <= kDecodeRows) ? (v.cur ^ 1u) : 0u;
    if (flush_keep > 0u && v.bank_is_wy[prev_bank]) {
        uint32_t lin_path[kDecodeRows];
        const uint32_t clen = std::min(flush_keep, kDecodeRows);
        for (uint32_t j = 0u; j < clen; ++j) lin_path[j] = j;
        encode_gdn_tree_commit(enc, w, s, v, lin_path, clen);
        barrier(enc);
        flush_keep = 0u;
    } else if (flush_keep > 0u && next_bank == prev_bank) {
        encode_gdn_commit(enc, w, s, v, flush_keep, kVerifyRows);
        barrier(enc);
        flush_keep = 0u;
    }
    id qkv_dst = v.qkv[next_bank];
    if (!((M <= kDecodeRows || h != nil) && I.try_encode_gdn_in_fused(enc, w, x, qkv_dst, M))) {
        encode_linear(enc, w.qkv, x, 0, qkv_dst, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        I.encode_ab(enc, w, x, M);
    }
    barrier(enc);
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, flush_keep, 1u, 0u};
    if (M > kDecodeRows && I.gdn_core_512_p1 != nil && I.gdn_core_512_p2 != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p1];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        bind_buffers(enc, {flush_keep > 0u ? v.qkv[prev_bank] : I.dummy, v.tape[next_bank], I.qkv}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p2];
        bind_buffers(enc, {s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        bind_buffers(enc, {s.ssm, flush_keep > 0u ? v.tape[prev_bank] : I.dummy, v.tape[next_bank], I.qkv}, 5);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    } else {
        id gdn_pso = (M <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, flush_keep > 0u ? v.qkv[prev_bank] : I.dummy,
                           flush_keep > 0u ? v.tape[prev_bank] : I.dummy, v.tape[next_bank]}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    }
    if (flush_keep > 0u) std::swap(s.conv, s.conv_next);
    v.bank_is_wy[next_bank] = false;
    v.cur = next_bank;
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

bool Branches::supports_tree_verify() const noexcept {
    const Impl& I = *impl_;
    return I.gdn_prework_tree != nil && I.gdn_prework_tree_commit != nil &&
           I.gdn_tree_wy_verify_norm_m8 != nil && I.gdn_tree_wy_commit_verify_norm_m8 != nil &&
           I.gdn_tree_wy_commit != nil && I.attn_q_prep_tree != nil &&
           I.attn_kv_prep_tree != nil && I.kv_compact_paged != nil;
}

void Branches::encode_gdn_tree_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y,
                                      uint32_t M, GdnVerify& v, const TreeParams& tp, const GdnTreeWyParams& wyp,
                                      id h, id inject, uint32_t prev_commit_len, const uint32_t* prev_commit_path) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (!supports_tree_verify()) throw std::runtime_error("qwen4: Tree-WY GDN pipelines unavailable");
    if (M == 0u || M > kDecodeRows) throw std::runtime_error("qwen4: encode_gdn_tree_verify requires M in 1..8");
    const uint32_t prev_bank = v.cur;
    const uint32_t next_bank = v.cur ^ 1u;
    if (prev_commit_len > 0u && !v.bank_is_wy[prev_bank]) {
        encode_gdn_commit(enc, w, s, v, prev_commit_len, kVerifyRows);
        barrier(enc);
        prev_commit_len = 0u;
    }
    const bool fold_commit = (prev_commit_len > 0u && v.bank_is_wy[prev_bank]);
    id qkv_dst = v.qkv[next_bank];
    if (!I.try_encode_gdn_in_fused(enc, w, x, qkv_dst, M)) {
        encode_linear(enc, w.qkv, x, 0, qkv_dst, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        I.encode_ab(enc, w, x, M);
    }
    barrier(enc);

    struct GdnPrepRtHost { uint32_t M, Hk, Dk, Hv, C; float eps; };
    struct GdnPrevConvHost { uint32_t prev_len, pad0, pad1, pad2; uint32_t prev_path[8]; };
    struct GdnFusedCommitHost { uint32_t prev_len, sr_salt; float norm_eps; uint32_t pad0; uint32_t prev_path[8]; };
    static_assert(sizeof(GdnPrepRtHost) == 24, "GdnPrepRtHost ABI");
    static_assert(sizeof(GdnPrevConvHost) == 48, "GdnPrevConvHost ABI");
    static_assert(sizeof(GdnFusedCommitHost) == 48, "GdnFusedCommitHost ABI");

    const GdnPrepRtHost pp{M, d.Hk, d.Dk, d.Hv, d.C(), 1e-6f / float(d.Dk)};
    GdnPrevConvHost pcp{};
    GdnFusedCommitHost fcp{};
    fcp.norm_eps = d.eps;
    if (fold_commit) {
        const uint32_t plen = std::min(prev_commit_len, kDecodeRows);
        pcp.prev_len = plen;
        fcp.prev_len = plen;
        for (uint32_t j = 0u; j < plen; ++j) {
            const uint32_t pnode = prev_commit_path ? prev_commit_path[j] : j;
            pcp.prev_path[j] = pnode;
            fcp.prev_path[j] = pnode;
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_prework_tree_commit];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.qkvc, I.q, v.wy_k[next_bank],
                           I.a, I.b, w.A_log, w.dt_bias, I.g, I.beta});
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&tp length:sizeof(tp) atIndex:14];
        [enc setBuffer:(id<MTLBuffer>)v.qkv[prev_bank] offset:0 atIndex:15];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:16];
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_prework_tree];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv, I.qkvc, I.q, v.wy_k[next_bank],
                           I.a, I.b, w.A_log, w.dt_bias, I.g, I.beta});
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&tp length:sizeof(tp) atIndex:14];
    }
    [enc dispatchThreadgroups:MTLSizeMake(2u * d.Hk + d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (fold_commit) std::swap(s.conv, s.conv_next);
    barrier(enc);

    id wy_pso = fold_commit ? I.gdn_tree_wy_commit_verify_norm_m8 : I.gdn_tree_wy_verify_norm_m8;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)wy_pso];
    bind_buffers(enc, {I.q, v.wy_k[next_bank], I.qkvc, I.g, I.beta, s.ssm, I.z, w.norm, I.gn});
    [enc setBytes:&wyp length:sizeof(wyp) atIndex:9];
    bind_buffers(enc, {v.wy_u[next_bank], v.wy_gamma[next_bank],
                       fold_commit ? v.wy_k[prev_bank] : I.dummy,
                       fold_commit ? v.wy_u[prev_bank] : I.dummy,
                       fold_commit ? v.wy_gamma[prev_bank] : I.dummy}, 10);
    [enc setBytes:&fcp length:sizeof(fcp) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(1, d.Hv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    v.bank_is_wy[next_bank] = true;
    v.cur = next_bank;
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_gdn_tree_commit(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, GdnVerify& v,
                                      const uint32_t* path, uint32_t len) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (len == 0u) return;
    if (!v.bank_is_wy[v.cur]) {
        encode_gdn_commit(enc, w, s, v, len, kVerifyRows);
        return;
    }
    if (!supports_tree_verify()) throw std::runtime_error("qwen4: Tree-WY GDN commit pipelines unavailable");
    const uint32_t clen = std::min(len, kDecodeRows);
    struct GdnPrepRtHost { uint32_t M, Hk, Dk, Hv, C; float eps; };
    struct GdnPrevConvHost { uint32_t prev_len, pad0, pad1, pad2; uint32_t prev_path[8]; };
    struct GdnCommitRtHost {
        uint32_t len, Hk, Hv, Dk, Dv, k_slot_base, u_slot_base, sr_salt;
        uint16_t path[192];
    };
    static_assert(sizeof(GdnCommitRtHost) == 416, "GdnCommitRtHost ABI");

    const GdnPrepRtHost pp{0u, d.Hk, d.Dk, d.Hv, d.C(), 1e-6f / float(d.Dk)};
    const TreeParams empty_tp{};
    GdnPrevConvHost pcp{};
    pcp.prev_len = clen;
    GdnCommitRtHost crp{};
    crp.len = clen;
    crp.Hk = d.Hk;
    crp.Hv = d.Hv;
    crp.Dk = d.Dk;
    crp.Dv = d.Dv;
    for (uint32_t j = 0u; j < clen; ++j) {
        const uint32_t pnode = path ? path[j] : j;
        pcp.prev_path[j] = pnode;
        crp.path[j] = static_cast<uint16_t>(pnode);
    }

    // Conv-state advance (M = 0) and rank-L SSM state commit touch disjoint buffers (s.conv_next vs s.ssm),
    // so both dispatches run concurrently across all GDN layers without inter-layer barriers!
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_prework_tree_commit];
    bind_buffers(enc, {I.dummy, w.conv_w, s.conv, s.conv_next, s.conv_next, s.conv_next, s.conv_next,
                       I.dummy, I.dummy, w.A_log, w.dt_bias, s.conv_next, s.conv_next});
    [enc setBytes:&pp length:sizeof(pp) atIndex:13];
    [enc setBytes:&empty_tp length:sizeof(empty_tp) atIndex:14];
    [enc setBuffer:(id<MTLBuffer>)v.qkv[v.cur] offset:0 atIndex:15];
    [enc setBytes:&pcp length:sizeof(pcp) atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(2u * d.Hk + d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    std::swap(s.conv, s.conv_next);

    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_tree_wy_commit];
    bind_buffers(enc, {v.wy_k[v.cur], v.wy_u[v.cur], v.wy_gamma[v.cur], s.ssm, s.ssm});
    [enc setBytes:&crp length:sizeof(crp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.Dv, 32u), d.Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Branches::encode_attn_tree(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y,
                                uint32_t M, uint32_t pos, const TreeParams& tp, const uint32_t* dag_masks,
                                uint32_t min_q_pos, uint32_t max_kv_pos, id h, id inject, id phys_pt,
                                const RopeArgs& rope, id qsa_k_out) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (!supports_tree_verify()) throw std::runtime_error("qwen4: Tree attention pipelines unavailable");
    if (M == 0u || M > kDecodeRows) throw std::runtime_error("qwen4: encode_attn_tree requires M in 1..8");
    const bool qsa_on = I.has_qsa && w.idx.proj.out != 0u && qsa_k_out != nil;
    if (!I.try_encode_attn_in_fused(enc, w, x, M, qsa_on, /*sparse=*/false)) {
        encode_linear(enc, w.q, x, 0, I.qkv, 0, M);
        encode_linear(enc, w.k, x, 0, I.q, 0, M);
        encode_linear(enc, w.v, x, 0, I.k, 0, M);
        if (qsa_on) encode_linear(enc, w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    }
    barrier(enc);

    const uint32_t kv_len = max_kv_pos + 1u;
    const FullAttnParams fp{M, d.Hq, d.Hkv, d.Dh, d.rotary_dim, pos, kv_len, d.rope_theta, d.eps,
                            1.0f / std::sqrt(float(d.Dh)), 1u, rope.rope_offset, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_q_prep_tree];
    bind_buffers(enc, {I.qkv, w.q_norm, I.yg, I.z});
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_kv_prep_tree];
    bind_buffers(enc, {I.q, I.k, w.k_norm});
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)c.buf_slab_table offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)phys_pt offset:0 atIndex:9];
    [enc setBytes:&tp length:sizeof(tp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (qsa_on) {
        encode_copy_f32(enc, I.qsa.proj(), 0, qsa_k_out, 0, M * d.qsa_dims.ID);
    }
    barrier(enc);

    const uint32_t BQ = 24u;
    const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
    UnifiedAttnParams up{};
    up.Q_batch = M;
    up.kv_len = kv_len;
    up.q_start_pos = pos;
    up.num_splits = splits;
    up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
    up.mask_mode = 1u;
    up.mask_base_pos = pos;
    up.min_q_pos = min_q_pos;
    up.max_q_pos = max_kv_pos;
    up.use_page_table = 2u;
    up.num_q_heads = d.Hq;
    up.num_kv_heads = d.Hkv;
    up.head_dim = d.Dh;
    up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
    I.attn_exec.encode_2d_with_combine(enc, I.yg, c.buf_slab_table, phys_pt, nil, nil, I.z, I.gn,
                                       I.split_o, I.split_lse, I.dummy, up, BQ,
                                       nil, dag_masks, size_t(M) * 8u * sizeof(uint32_t));
    barrier(enc);
    encode_out(enc, w.o, I.gn, y, M, h, inject);
}

void Branches::encode_kv_compact_path(id<MTLComputeCommandEncoder> enc, const KvCache& c, id phys_pt, uint32_t pre_pos,
                                      const uint32_t* path, uint32_t len) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (len == 0u || I.kv_compact_paged == nil) return;
    struct PathReplayHost {
        uint32_t len, pre_pos, Hkv, D, kv_bits, pad0, pad1, pad2;
        uint32_t path[16];
    };
    static_assert(sizeof(PathReplayHost) == 96, "PathReplayHost ABI");
    PathReplayHost pr{};
    pr.len = std::min(len, 16u);
    pr.pre_pos = pre_pos;
    pr.Hkv = d.Hkv;
    pr.D = d.Dh;
    pr.kv_bits = d.kv_bits;
    for (uint32_t j = 0u; j < pr.len; ++j) pr.path[j] = path[j];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_compact_paged];
    bind_buffers(enc, {c.buf_slab_table, phys_pt});
    [enc setBytes:&pr length:sizeof(pr) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Branches::encode_qsa_commit_keys(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id qsa_k_buf,
                                      uint32_t len, uint32_t pre_pos, id phys_pt, const RopeArgs& rope) {
    Impl& I = *impl_;
    if (len == 0u || !I.has_qsa || w.idx.proj.out == 0u || qsa_k_buf == nil) return;
    I.qsa.encode_prep_from(enc, w.idx, c.idx, qsa_k_buf, len, pre_pos, /*with_q=*/false, phys_pt, rope);
}

void Branches::encode_gdn_commit(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, GdnVerify& v, uint32_t keep,
                                 uint32_t M) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (keep == 0 || keep > M || M > kVerifyRows) throw std::runtime_error("qwen4: encode_gdn_commit keep/M out of range");
    // Standalone tape flush: replay `keep` rows from v.tape[v.cur] into s.ssm and advance s.conv in O(1) (M = 0).
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), -1.0f, d.Dk, d.Dv, 0u, keep, 0u, 0u};
    id gdn_pso = (I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
    // Unused read-only inputs bind I.dummy; unused write slots (11, 16) bind this layer's own write targets
    // so concurrent encode_gdn_commit dispatches across layers share no write-slot alias.
    bind_buffers(enc, {I.dummy, w.conv_w, s.conv, s.conv_next, I.dummy, I.dummy, w.A_log, w.dt_bias, s.ssm, I.dummy, w.norm, s.conv_next});
    [enc setBytes:&cp length:sizeof(cp) atIndex:12];
    bind_buffers(enc, {s.ssm, v.qkv[v.cur], v.tape[v.cur], s.ssm}, 13);
    [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    std::swap(s.conv, s.conv_next);
}

void Branches::encode_gdn_core(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, uint32_t M, bool z_ready,
                               uint32_t flush_keep, GdnVerify* flush_v) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    const bool wy = M >= kWyMinRows;
    if (M <= kDecodeRows && !z_ready) throw std::runtime_error("qwen4: encode_gdn_core needs z for up to kDecodeRows rows");
    I.encode_ab(enc, w, x, M);
    barrier(enc);

    if (M <= kDecodeRows) {   // one dispatch for the core of all M tokens; the new conv taps go to conv_next
        const bool has_flush = (flush_keep > 0u && flush_v != nullptr);
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, has_flush ? flush_keep : 0u, 2u, 0u};
        id gdn_pso = (M <= 1u && I.gdn_core_m1 != nil) ? I.gdn_core_m1 : I.gdn_core;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)gdn_pso];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, has_flush ? flush_v->qkv[flush_v->cur] : I.dummy,
                           has_flush ? flush_v->tape[flush_v->cur] : I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        std::swap(s.conv, s.conv_next);
        barrier(enc);
        return;
    }

    // conv1d + SiLU over the conv taps, q/k normalized, g = exp(-exp(A_log) softplus(a + dt_bias)), beta = sigmoid(b).
    I.gdn_exec.encode_prework(enc, I.qkv, w.conv_w, s.conv, I.qkvc, I.q, I.k, I.a, I.b,
                              w.A_log, w.dt_bias, I.g, I.beta, M, 1e-6f / float(d.Dk), /*use_f16=*/false);
    barrier(enc);
    I.gdn_exec.encode_conv_update(enc, I.qkv, s.conv, M);
    if (wy) {
        const uint32_t nc = ceil_div(M, 64u);
        const size_t w_bytes = size_t(nc) * d.Hv * 64u * d.Dk * 4u;
        barrier(enc);
        I.gdn_exec.encode_wy_factor(enc, I.q, I.k, I.qkvc, size_t(2) * d.Hk * d.Dk * 4u,
                                    I.g, I.beta, I.qkv, 0, I.qkv, w_bytes, I.gn, 0, I.wy_decay, 0, M);
        barrier(enc);
        I.gdn_exec.encode_wy_recurrence(enc, I.q, I.k, I.qkv, 0, I.qkv, w_bytes, I.gn, 0, I.wy_decay, 0,
                                        s.ssm, I.yg, 0, s.ssm, M);
        if (!z_ready) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    } else {
        I.gdn_exec.encode_recurrence(enc, I.q, I.k, I.qkvc, I.g, I.beta, s.ssm, s.ssm, I.yg, 0, M, /*use_f16=*/false);
    }
    barrier(enc);
    I.gdn_exec.encode_gated_norm(enc, I.yg, 0, I.z, w.norm, I.gn, M, d.eps, /*use_f16=*/false);
    barrier(enc);
}

void Branches::encode_out(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, id y, uint32_t M, id h, id inject) {
    const Impl& I = *impl_;
    if (h == nil) {
        encode_linear(enc, w, x, 0, y, 0, M);
        return;
    }
    const Impl::OutInjSet* found = nullptr;
    for (const Impl::OutInjSet& s : I.out_inj)
        if (s.k == w.in) found = &s;
    if (found == nullptr || w.out != I.out_inj_n || M == 0 || M > kFastBatchRows)
        throw std::runtime_error("qwen4: no fused output projection for this shape or row count");
    if (Impl::is_q8(w)) {
        if (M == 1u && found->pso1_q8 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso1_q8];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
            [enc dispatchThreadgroups:MTLSizeMake(w.out / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (M >= 3u && found->pso_m8_q8 != nil) {
            const QmmParams qp{M, w.out, w.in, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m8_q8];
            bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(w.out / found->m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (M <= kDecodeRows) {
            const uint32_t bi = (M == 2u) ? 0u : (M == 3u ? 1u : 2u);
            if (found->pso_m_q8[bi] != nil) {
                const QmmParams qp{M, w.out, w.in, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m_q8[bi]];
                bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
                [enc setBytes:&qp length:sizeof(qp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(w.out / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        throw std::runtime_error("qwen4: no fused Q8 output projection for this shape or row count");
    }
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso1];
        bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
        [enc dispatchThreadgroups:MTLSizeMake(w.out / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        return;
    }
    const bool w_t272 = w.is_tile272();
    id t_m16 = w_t272 ? found->pso_t272_m16 : found->pso_t288_m16;
    if (M >= 9u && w.tile.valid() && t_m16 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)t_m16];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        if (w_t272) {
            const uint32_t eb = w.tile_exp_base0;
            [enc setBytes:&eb length:sizeof(eb) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    id t_m8 = w_t272 ? found->pso_t272_m8 : found->pso_t288_m8;
    if (M >= 3u && M <= 8u && w.tile.valid() && t_m8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)t_m8];
        bind_buffers(enc, {w.tile, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        if (w_t272) {
            const uint32_t eb = w.tile_exp_base0;
            [enc setBytes:&eb length:sizeof(eb) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(w.out / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (M >= 3u && found->pso_m8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m8];
        bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / found->m8_bn, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (M > kDecodeRows)
        throw std::runtime_error("qwen4: no M=9..16 fused output projection for this shape");
    const uint32_t bi = (M == 2u) ? 0u : (M == 3u ? 1u : 2u);
    const QmmParams qp{M, w.out, w.in, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m[bi]];
    bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
    [enc setBytes:&qp length:sizeof(qp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(w.out / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Branches::encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                           uint32_t pos, id h, id inject, id phys_pt, const RopeArgs& rope) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.q.out != 2u * d.Hq * d.Dh || w.k.out != d.Hkv * d.Dh || w.v.out != d.Hkv * d.Dh || w.o.out != d.D)
        throw std::runtime_error("qwen4: attention weights do not match the configured shapes");
    if (h != nil && M > kFastBatchRows) throw std::runtime_error("qwen4: encode_attn fuses the inject only up to kFastBatchRows rows");
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    if ((M <= 96u || h != nil) && I.try_encode_attn_in_fused(enc, w, x, M, qsa, sparse)) {
        barrier(enc);
        I.encode_attn_prep_decode(enc, w, c, M, pos, qsa, sparse, phys_pt, rope);
        barrier(enc);
        if (sparse) encode_attn_sparse(enc, c, M, pos, phys_pt);
        else        I.encode_attn_dense(enc, c, M, pos, phys_pt);
        encode_out(enc, w.o, I.gn, y, M, h, inject);
        return;
    }
    encode_linear(enc, w.q, x, 0, I.qkv, 0, M);
    encode_linear(enc, w.k, x, 0, I.q, 0, M);
    encode_linear(enc, w.v, x, 0, I.k, 0, M);
    encode_attn_core(enc, w, c, x, M, pos, /*proj_barrier=*/true, /*idx_ready=*/false, phys_pt, rope);
    encode_out(enc, w.o, I.gn, y, M, h, inject);
}

// proj_barrier: the caller recorded the q/k/v projections without a barrier after them (this records the indexer projection
// next to them, then the barrier); else it put a barrier after them (the indexer projection gets its own).
void Branches::encode_attn_core(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, uint32_t M, uint32_t pos,
                                bool proj_barrier, bool idx_ready, id phys_pt, const RopeArgs& rope) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    const uint32_t kv_len = pos + M;
    // QSA: the full index_qk_proj when this chunk selects, else only its key rows (the block keys are kept from the start).
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    if (qsa && !idx_ready) encode_linear(enc, sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    if (proj_barrier || (qsa && !idx_ready)) barrier(enc);

    if (M <= kDecodeRows) {
        I.encode_attn_prep_decode(enc, w, c, M, pos, qsa, sparse, phys_pt, rope);
    } else {
        const FullAttnParams fp{M, d.Hq, d.Hkv, d.Dh, d.rotary_dim, pos, kv_len, d.rope_theta, d.eps,
                                1.0f / std::sqrt(float(d.Dh)), 1u, rope.rope_offset, 0u, 0u};
        I.attn_exec.encode_q_prep(enc, I.qkv, w.q_norm, I.yg, I.z, fp, rope.pos3d, rope.pos3d_off);
        I.attn_exec.encode_kv_prep(enc, I.q, I.k, w.k_norm, fp, c.buf_slab_table, phys_pt, /*paged=*/true, rope.pos3d, rope.pos3d_off);
        if (qsa) I.qsa.encode_prep(enc, w.idx, c.idx, M, pos, sparse, phys_pt, rope);
    }
    barrier(enc);
    if (sparse) {
        encode_attn_sparse(enc, c, M, pos, phys_pt);
        return;
    }
    I.encode_attn_dense(enc, c, M, pos, phys_pt);
}

void Branches::encode_kv_copy_page(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t src_entry, uint32_t dst_entry,
                                   uint32_t num_tokens, bool copy_bkeys) {
    const Impl& I = *impl_;
    if (I.kv_copy_page == nil || num_tokens == 0u) return;
    const struct { uint32_t src_entry, dst_entry, num_tokens, copy_bkeys; } cp{
        src_entry, dst_entry, num_tokens, copy_bkeys ? 1u : 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_copy_page];
    [enc setBuffer:(id<MTLBuffer>)c.buf_slab_table offset:0 atIndex:0];
    [enc setBytes:&cp length:sizeof(cp) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Branches::encode_kv_paged_transfer(id<MTLComputeCommandEncoder> enc, const KvCache& c, id phys_pt, id flat_buf, size_t k_off,
                                        size_t v_off, size_t ks_off, size_t vs_off, size_t bk_off, uint32_t start_tok,
                                        uint32_t num_tokens, bool load, bool has_bkeys) {
    const Impl& I = *impl_;
    if (I.kv_paged_transfer == nil || num_tokens == 0u) return;
    const struct { uint32_t start_tok, num_tokens, dir, has_bkeys; } tp{
        start_tok, num_tokens, load ? 1u : 0u, has_bkeys ? 1u : 0u};
    const bool has_sb = I.d.kv_bits < 16u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_paged_transfer];
    bind_buffers(enc, {c.buf_slab_table, phys_pt, {flat_buf, k_off}, {flat_buf, v_off}});
    [enc setBuffer:(id<MTLBuffer>)(has_sb ? flat_buf : I.dummy) offset:(has_sb ? ks_off : 0u) atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)(has_sb ? flat_buf : I.dummy) offset:(has_sb ? vs_off : 0u) atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)(has_bkeys ? flat_buf : I.dummy) offset:(has_bkeys ? bk_off : 0u) atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

id Branches::proj_buf(bool attn, int i) const {
    const Impl& I = *impl_;
    if (attn) return i == 0 ? I.qkv : (i == 1 ? I.q : I.k);
    return i == 0 ? I.qkv : I.z;
}

id Branches::core_out() const { return impl_->gn; }
id Branches::buf_qkv() const { return impl_->qkv; }
id Branches::buf_z() const { return impl_->z; }
id Branches::buf_a() const { return impl_->a; }
id Branches::buf_b() const { return impl_->b; }
id Branches::buf_q() const { return impl_->q; }
id Branches::buf_k() const { return impl_->k; }
id Branches::buf_qkvc() const { return impl_->qkvc; }
id Branches::buf_g() const { return impl_->g; }
id Branches::buf_beta() const { return impl_->beta; }
id Branches::buf_yg() const { return impl_->yg; }
id Branches::buf_gn() const { return impl_->gn; }
id Branches::buf_split_o() const { return impl_->split_o; }
id Branches::buf_split_lse() const { return impl_->split_lse; }
id Branches::buf_dummy() const { return impl_->dummy; }

void Branches::encode_gdn_in_proj(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, id x, uint32_t M) {
    const Impl& I = *impl_;
    if (I.try_encode_gdn_in_fused(enc, w, x, I.qkv, M)) return;
    encode_linear(enc, w.qkv, x, 0, I.qkv, 0, M);
    encode_linear(enc, w.z, x, 0, I.z, 0, M);
    I.encode_ab(enc, w, x, M);
}

void Branches::encode_attn_in_proj(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, id x, uint32_t M, bool sparse) {
    const Impl& I = *impl_;
    const bool qsa = I.has_qsa && w.idx.proj.out != 0u;
    if (I.try_encode_attn_in_fused(enc, w, x, M, qsa, sparse)) return;
    encode_linear(enc, w.q, x, 0, I.qkv, 0, M);
    encode_linear(enc, w.k, x, 0, I.q, 0, M);
    encode_linear(enc, w.v, x, 0, I.k, 0, M);
    if (qsa) encode_linear(enc, sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
}

void Branches::encode_attn_combine(id<MTLComputeCommandEncoder> enc, uint32_t M, uint32_t splits) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    UnifiedAttnParams up{};
    up.Q_batch = M;
    up.num_splits = splits;
    up.num_q_heads = d.Hq;
    up.num_kv_heads = d.Hkv;
    up.head_dim = d.Dh;
    up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
    I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, I.z, I.gn, up);
}

void Branches::encode_transpose(id<MTLComputeCommandEncoder> enc, bool to_float, id src, size_t src_off, uint32_t ss, id dst,
                                size_t dst_off, uint32_t ds, uint32_t R, uint32_t C) {
    if (R == 0 || C == 0) return;
    struct { uint32_t R, C, ss, ds; } const rt{R, C, ss, ds};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(to_float ? impl_->tr_h2f : impl_->tr_h2h)];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&rt length:sizeof(rt) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(C, 32u), ceil_div(R, 32u), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

void Branches::encode_attn_sparse(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t M, uint32_t pos, id phys_pt) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    id aq = I.yg, gate = I.z, ao = I.gn;   // as in encode_attn
    I.qsa.encode_select(enc, c.idx, M, pos, 3, phys_pt);
    barrier(enc);
    // Each token reads at most topk + 1 blocks; one threadgroup per (token, KV head) and split.
    const QsaDims& qd = I.qsa.dims();
    const uint32_t splits = choose_splits((qd.topk + 1u) * qd.compress, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots,
                                          d.Hq / d.Hkv, d.kv_bits);
    I.qsa.encode_attn(enc, aq, c.buf_slab_table, phys_pt, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse, M, pos, splits);
    if (splits > 1u) {
        barrier(enc);
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.num_splits = splits;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
        I.attn_exec.encode_combine(enc, I.split_o, I.split_lse, gate, ao, up);
    }
    barrier(enc);
}

void Branches::encode_head_argmax(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                  id argmax_out, size_t logits_off, size_t argmax_off, bool skip_logits) {
    const Impl& I = *impl_;
    if (!head.is_q4()) {
        I.encode_head_q8(enc, head, x, x_off, logits, logits_off, argmax_out, argmax_off, 1u, !skip_logits);
        return;
    }
    if (I.head_max == nil || head.out != I.head_n || head.in != I.head_k)
        throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
    const uint32_t n_tg = ceil_div(head.out, 8u);
    const QmmParams qp{1u, head.out, head.in, skip_logits ? 1u : 0u};   // add_residual=1 skips writing [V] shared logits
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.head_max];
    bind_buffers(enc, {head.w, head.s, head.b, {x, x_off}, {logits, logits_off}, I.parts});
    [enc setBytes:&qp length:sizeof(qp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.argmax2];
    bind_buffers(enc, {I.parts, {argmax_out, argmax_off}});
    [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Branches::encode_head_argmax_rows(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, id logits, id argmax_out,
                                       uint32_t M, bool write_logits) {
    encode_head_argmax_rows_at(enc, head, x, 0, logits, 0, argmax_out, 0, M, write_logits);
}

void Branches::encode_head_argmax_rows_at(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                          size_t logits_off, id argmax_out, size_t argmax_off, uint32_t M, bool write_logits) {
    if (M == 0 || M > kVerifyRows) throw std::runtime_error("qwen4: encode_head_argmax_rows takes 1.." + std::to_string(kVerifyRows) + " rows");
    if (!head.is_q4()) {
        impl_->encode_head_q8(enc, head, x, x_off, logits, logits_off, argmax_out, argmax_off, M, write_logits);
        return;
    }
    const size_t D = impl_->head_k, V = impl_->head_n;
    const uint32_t step = (head.tile.valid() && (head.is_tile272() ? impl_->head_t272_max_m16 : impl_->head_t288_max_m16) != nil)
                              ? 16u
                              : ((impl_->head_mma8 != nil) ? 8u : 16u);
    for (uint32_t m0 = 0; m0 < M; m0 += step)
        impl_->head_rows_impl(enc, head, x, x_off + size_t(m0) * D * 2u, logits,
                              write_logits ? (logits_off + size_t(m0) * V * 4u) : logits_off, argmax_out,
                              argmax_off + size_t(m0) * 4u, std::min(step, M - m0), m0, write_logits);
}

void Branches::encode_s2_gather(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, uint32_t M,
                                id cand_ids, id cand_vals, uint32_t K_sh) const {
    impl_->lin_exec.encode_s2_gather(enc, as_q4_ref(head), x, x_off, M,
                                     cand_ids, 0u, cand_vals, 0u, K_sh, /*softcap=*/0.0f);
}

void Branches::encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n) {
    [enc setComputePipelineState:(id<MTLComputePipelineState>)impl_->copy];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace q4m
