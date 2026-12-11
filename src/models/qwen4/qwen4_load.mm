#include "qwen4_impl.hpp"

namespace mi {

namespace {

// Normalizes mlx-vlm Qwen4 checkpoints in-memory so downstream loaders see the standard mlx-lm layout:
//  1) Strips the "language_model." prefix.
//  2) Concatenates separate block_inject_weight.{weight,scales,biases} onto input_mix_weight_down
//     (losslessly promoting lower-bit or larger-group rows when down and inject have different QuantSpecs).
//  3) Folds +1.0 into Gemma-style RMSNorm weights (all norms except linear_attn.norm) when block_inject_weight was unfused.
//  4) Dequantizes quantized mlp.gate routers (any affine bits/group_size) to BF16.
//     mlp.shared_expert_gate is kept at its native dynamic quantization (no lossy Q4 re-packing).
void normalize_qwen4_vlm_weights(id<MTLDevice> dev, SafetensorsStore& store, int n_layers, const std::vector<bool>& is_attn,
                                 const std::vector<int>& ple_layers, const QuantConfigMap& qcfg, const q4m::Dims& dm) {
    const bool stripped_vlm = store.has("language_model.lm_head.weight") ||
                              store.has("language_model.model.hyper_connection_mixer.hc_norm.weight");
    if (stripped_vlm) store.strip_key_prefix("language_model.");

    auto bf16_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };
    auto read_sb_bf16_vec = [&](const TensorView& tv) -> std::vector<uint16_t> {
        const size_t n = static_cast<size_t>(tv.numel());
        std::vector<uint16_t> out(n);
        if (tv.dtype == DType::BF16) {
            std::memcpy(out.data(), tv.host_ptr, n * 2u);
        } else if (tv.dtype == DType::F16) {
            for (size_t i = 0; i < n; ++i) {
                __fp16 h = 0;
                std::memcpy(&h, tv.host_ptr + i * 2u, 2);
                out[i] = f32_to_bf16(static_cast<float>(h));
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                float f = 0.0f;
                std::memcpy(&f, tv.host_ptr + i * 4u, 4);
                out[i] = f32_to_bf16(f);
            }
        }
        return out;
    };
    auto dequant_router = [&](const std::string& pfx, const TensorView& w, const TensorView& s, const TensorView& b,
                              std::vector<float>& out, uint32_t& rows, uint32_t& cols) {
        if (w.dtype != DType::U32 || w.shape.size() != 2 || s.shape.size() != 2 || b.shape != s.shape || s.shape[0] != w.shape[0])
            throw std::runtime_error("qwen4: unsupported quantized router tensor shape/dtype for " + pfx);
        rows = static_cast<uint32_t>(w.shape[0]);
        QuantSpec sp{};
        cols = qcfg.resolve_in_dim(pfx, w.shape[1], s.shape[1], dm.D, &sp);
        const std::vector<uint16_t> s_bf = read_sb_bf16_vec(s);
        const std::vector<uint16_t> b_bf = read_sb_bf16_vec(b);
        const size_t w_rb = sp.row_bytes(cols);
        const size_t g_cnt = sp.groups(cols);
        out.resize(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            dequant_mlx_row_f32(w.host_ptr + static_cast<size_t>(r) * w_rb,
                                s_bf.data() + static_cast<size_t>(r) * g_cnt,
                                b_bf.data() + static_cast<size_t>(r) * g_cnt,
                                cols, sp, out.data() + static_cast<size_t>(r) * cols);
        }
    };

    const uint32_t hc_in = dm.HC * dm.D;
    int fused_hc = 0, promoted_hc = 0, folded_norms = 0, deq_gates = 0;
    for (int i = 0; i < n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i);
        for (const char* sub : {".attn_hyper_connection", ".mlp_hyper_connection"}) {
            const std::string hc = p + sub;
            if (!store.has(hc + ".block_inject_weight.weight")) continue;
            const std::string dn_pfx = hc + ".input_mix_weight_down";
            const std::string ij_pfx = hc + ".block_inject_weight";
            const TensorView dn_w = store.get(dn_pfx + ".weight");
            const TensorView ij_w = store.get(ij_pfx + ".weight");
            const bool dn_q = store.has(dn_pfx + ".scales") && dn_w.dtype == DType::U32;
            const bool ij_q = store.has(ij_pfx + ".scales") && ij_w.dtype == DType::U32;
            if (!dn_q && !ij_q && dn_w.dtype == ij_w.dtype && dn_w.shape.size() == 2 && ij_w.shape.size() == 2 &&
                dn_w.shape[1] == ij_w.shape[1]) {
                std::vector<uint8_t> cat(dn_w.nbytes + ij_w.nbytes);
                std::memcpy(cat.data(), dn_w.host_ptr, dn_w.nbytes);
                std::memcpy(cat.data() + dn_w.nbytes, ij_w.host_ptr, ij_w.nbytes);
                store.add_owned_tensor(dev, dn_pfx + ".weight", dn_w.dtype, {dn_w.shape[0] + ij_w.shape[0], dn_w.shape[1]},
                                       cat.data(), cat.size());
                ++fused_hc;
                continue;
            }
            if (!dn_q || !ij_q || dn_w.shape.size() != 2 || ij_w.shape.size() != 2) {
                throw std::runtime_error("qwen4: " + hc + " mixed quantized/unquantized down+inject unsupported");
            }
            const TensorView dn_s = store.get(dn_pfx + ".scales"), dn_b = store.get(dn_pfx + ".biases");
            const TensorView ij_s = store.get(ij_pfx + ".scales"), ij_b = store.get(ij_pfx + ".biases");
            const QuantSpec sp_dn = qcfg.resolve_quantized(dn_pfx, dn_w.shape[1], dn_s.shape[1], hc_in);
            const QuantSpec sp_ij = qcfg.resolve_quantized(ij_pfx, ij_w.shape[1], ij_s.shape[1], hc_in);
            if (sp_dn == sp_ij && dn_s.dtype == ij_s.dtype && dn_b.dtype == ij_b.dtype) {
                for (const char* sfx : {".weight", ".scales", ".biases"}) {
                    const TensorView dn = store.get(dn_pfx + sfx);
                    const TensorView ij = store.get(ij_pfx + sfx);
                    if (dn.dtype != ij.dtype || dn.shape.size() != 2 || ij.shape.size() != 2 || dn.shape[1] != ij.shape[1])
                        throw std::runtime_error("qwen4: " + hc + " input_mix_weight_down and block_inject_weight shape/dtype mismatch");
                    std::vector<uint8_t> cat(dn.nbytes + ij.nbytes);
                    std::memcpy(cat.data(), dn.host_ptr, dn.nbytes);
                    std::memcpy(cat.data() + dn.nbytes, ij.host_ptr, ij.nbytes);
                    store.add_owned_tensor(dev, dn_pfx + sfx, dn.dtype, {dn.shape[0] + ij.shape[0], dn.shape[1]},
                                           cat.data(), cat.size());
                }
            } else {
                // Lossless bit-width / group-size harmonization (e.g. oQ3e-mtp 5-bit down + 6-bit inject -> 6-bit fused).
                const QuantSpec dst_sp{
                    std::max(sp_dn.bits, sp_ij.bits),
                    std::min(sp_dn.group_size, sp_ij.group_size),
                    0u
                };
                const uint32_t dn_rows = static_cast<uint32_t>(dn_w.shape[0]);
                const uint32_t ij_rows = static_cast<uint32_t>(ij_w.shape[0]);
                const uint32_t tot_rows = dn_rows + ij_rows;
                const size_t dst_w_rb = dst_sp.row_bytes(hc_in);
                const size_t dst_g    = dst_sp.groups(hc_in);
                std::vector<uint8_t> cat_w(size_t(tot_rows) * dst_w_rb);
                std::vector<uint16_t> cat_s(size_t(tot_rows) * dst_g);
                std::vector<uint16_t> cat_b(size_t(tot_rows) * dst_g);
                const std::vector<uint16_t> dn_s_bf = read_sb_bf16_vec(dn_s);
                const std::vector<uint16_t> dn_b_bf = read_sb_bf16_vec(dn_b);
                const std::vector<uint16_t> ij_s_bf = read_sb_bf16_vec(ij_s);
                const std::vector<uint16_t> ij_b_bf = read_sb_bf16_vec(ij_b);
                promote_mlx_affine_rows(dn_w.host_ptr, dn_s_bf.data(), dn_b_bf.data(), dn_rows, hc_in, sp_dn,
                                        cat_w.data(), cat_s.data(), cat_b.data(), dst_sp);
                promote_mlx_affine_rows(ij_w.host_ptr, ij_s_bf.data(), ij_b_bf.data(), ij_rows, hc_in, sp_ij,
                                        cat_w.data() + size_t(dn_rows) * dst_w_rb,
                                        cat_s.data() + size_t(dn_rows) * dst_g,
                                        cat_b.data() + size_t(dn_rows) * dst_g, dst_sp);
                store.add_owned_tensor(dev, dn_pfx + ".weight", DType::U32, {tot_rows, static_cast<int64_t>(dst_w_rb / 4u)},
                                       cat_w.data(), cat_w.size());
                store.add_owned_tensor(dev, dn_pfx + ".scales", DType::BF16, {tot_rows, static_cast<int64_t>(dst_g)},
                                       cat_s.data(), cat_s.size() * 2u);
                store.add_owned_tensor(dev, dn_pfx + ".biases", DType::BF16, {tot_rows, static_cast<int64_t>(dst_g)},
                                       cat_b.data(), cat_b.size() * 2u);
                ++promoted_hc;
            }
            ++fused_hc;
        }
    }

    if (fused_hc > 0) {
        auto fold_norm = [&](const std::string& key) {
            if (!store.has(key)) return;
            const TensorView tv = store.get(key);
            if (tv.dtype != DType::BF16) throw std::runtime_error("qwen4: expected bf16 norm weight for " + key);
            const size_t n = static_cast<size_t>(tv.numel());
            std::vector<uint16_t> out(n);
            for (size_t j = 0; j < n; ++j) {
                uint16_t b = 0;
                std::memcpy(&b, tv.host_ptr + j * 2u, 2);
                out[j] = f32_to_bf16(bf16_to_f32(b) + 1.0f);
            }
            store.add_owned_tensor(dev, key, DType::BF16, tv.shape, out.data(), out.size() * 2u);
            ++folded_norms;
        };
        fold_norm("model.hyper_connection_mixer.hc_norm.weight");
        for (int i = 0; i < n_layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            fold_norm(p + ".attn_hyper_connection.hc_norm.weight");
            fold_norm(p + ".mlp_hyper_connection.hc_norm.weight");
            if (is_attn[static_cast<size_t>(i)]) {
                fold_norm(p + ".self_attn.q_norm.weight");
                fold_norm(p + ".self_attn.k_norm.weight");
                fold_norm(p + ".self_attn.indexer.q_layernorm.weight");
                fold_norm(p + ".self_attn.indexer.k_layernorm.weight");
            }
        }
        for (int l : ple_layers) {
            const std::string pl = "model.layers." + std::to_string(l) + ".ple.";
            fold_norm(pl + "norm_key.weight");
            fold_norm(pl + "norm_query.weight");
            fold_norm(pl + "norm_conv.weight");
        }
    }

    for (int i = 0; i < n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i);
        const std::string gpre = p + ".mlp.gate";
        if (store.has(gpre + ".scales") && store.get(gpre + ".weight").dtype == DType::U32) {
            std::vector<float> f32;
            uint32_t rows = 0, cols = 0;
            dequant_router(gpre, store.get(gpre + ".weight"), store.get(gpre + ".scales"), store.get(gpre + ".biases"), f32, rows, cols);
            std::vector<uint16_t> bf16(f32.size());
            for (size_t j = 0; j < f32.size(); ++j) bf16[j] = f32_to_bf16(f32[j]);
            store.add_owned_tensor(dev, gpre + ".weight", DType::BF16, {rows, cols}, bf16.data(), bf16.size() * 2u);
            ++deq_gates;
        }
    }

    if (stripped_vlm || fused_hc > 0 || deq_gates > 0) {
        std::fprintf(stderr, "[qwen4] normalized mlx-vlm layout (prefix=%s, fused_hc=%d, promoted_hc=%d, folded_norms=%d, deq_gates=%d)\n",
                     stripped_vlm ? "language_model." : "none", fused_hc, promoted_hc, folded_norms, deq_gates);
    }
}

void normalize_qwen4_mtp_vlm_weights(id<MTLDevice> dev, SafetensorsStore& store, const QuantConfigMap& qcfg, const q4m::Dims& dm) {
    if (store.has("model.mtp.fc_embedding.weight")) store.strip_key_prefix("model.");
    if (!store.has("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight") &&
        !store.has("mtp.layers.0.mlp.gate.scales")) return;

    auto bf16_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };
    auto read_sb_bf16_vec = [&](const TensorView& tv) -> std::vector<uint16_t> {
        const size_t n = static_cast<size_t>(tv.numel());
        std::vector<uint16_t> out(n);
        if (tv.dtype == DType::BF16) {
            std::memcpy(out.data(), tv.host_ptr, n * 2u);
        } else {
            for (size_t i = 0; i < n; ++i) {
                float f = 0.0f;
                if (tv.dtype == DType::F16) { __fp16 h = 0; std::memcpy(&h, tv.host_ptr + i * 2u, 2); f = float(h); }
                else std::memcpy(&f, tv.host_ptr + i * 4u, 4);
                out[i] = f32_to_bf16(f);
            }
        }
        return out;
    };

    const uint32_t hc_in = dm.HC * dm.D;
    int fused_hc = 0;
    for (const char* sub : {"mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection"}) {
        const std::string hc(sub);
        if (!store.has(hc + ".block_inject_weight.weight")) continue;
        const std::string dn_pfx = hc + ".input_mix_weight_down";
        const std::string ij_pfx = hc + ".block_inject_weight";
        const TensorView dn_w = store.get(dn_pfx + ".weight"), dn_s = store.get(dn_pfx + ".scales"), dn_b = store.get(dn_pfx + ".biases");
        const TensorView ij_w = store.get(ij_pfx + ".weight"), ij_s = store.get(ij_pfx + ".scales"), ij_b = store.get(ij_pfx + ".biases");
        const QuantSpec sp_dn = qcfg.resolve_quantized(dn_pfx, dn_w.shape[1], dn_s.shape[1], hc_in);
        const QuantSpec sp_ij = qcfg.resolve_quantized(ij_pfx, ij_w.shape[1], ij_s.shape[1], hc_in);
        const QuantSpec dst_sp{std::max(sp_dn.bits, sp_ij.bits), std::min(sp_dn.group_size, sp_ij.group_size), 0u};
        const uint32_t dn_rows = static_cast<uint32_t>(dn_w.shape[0]), ij_rows = static_cast<uint32_t>(ij_w.shape[0]);
        const uint32_t tot_rows = dn_rows + ij_rows;
        const size_t dst_w_rb = dst_sp.row_bytes(hc_in), dst_g = dst_sp.groups(hc_in);
        std::vector<uint8_t> cat_w(size_t(tot_rows) * dst_w_rb);
        std::vector<uint16_t> cat_s(size_t(tot_rows) * dst_g), cat_b(size_t(tot_rows) * dst_g);
        const auto dn_s_bf = read_sb_bf16_vec(dn_s), dn_b_bf = read_sb_bf16_vec(dn_b);
        const auto ij_s_bf = read_sb_bf16_vec(ij_s), ij_b_bf = read_sb_bf16_vec(ij_b);
        promote_mlx_affine_rows(dn_w.host_ptr, dn_s_bf.data(), dn_b_bf.data(), dn_rows, hc_in, sp_dn,
                                cat_w.data(), cat_s.data(), cat_b.data(), dst_sp);
        promote_mlx_affine_rows(ij_w.host_ptr, ij_s_bf.data(), ij_b_bf.data(), ij_rows, hc_in, sp_ij,
                                cat_w.data() + size_t(dn_rows) * dst_w_rb,
                                cat_s.data() + size_t(dn_rows) * dst_g,
                                cat_b.data() + size_t(dn_rows) * dst_g, dst_sp);
        store.add_owned_tensor(dev, dn_pfx + ".weight", DType::U32, {tot_rows, static_cast<int64_t>(dst_w_rb / 4u)}, cat_w.data(), cat_w.size());
        store.add_owned_tensor(dev, dn_pfx + ".scales", DType::BF16, {tot_rows, static_cast<int64_t>(dst_g)}, cat_s.data(), cat_s.size() * 2u);
        store.add_owned_tensor(dev, dn_pfx + ".biases", DType::BF16, {tot_rows, static_cast<int64_t>(dst_g)}, cat_b.data(), cat_b.size() * 2u);
        ++fused_hc;
    }
    if (fused_hc > 0) {
        auto fold_norm = [&](const std::string& key) {
            if (!store.has(key)) return;
            const TensorView tv = store.get(key);
            if (tv.dtype != DType::BF16) return;
            const size_t n = static_cast<size_t>(tv.numel());
            std::vector<uint16_t> out(n);
            for (size_t j = 0; j < n; ++j) {
                uint16_t b = 0;
                std::memcpy(&b, tv.host_ptr + j * 2u, 2);
                out[j] = f32_to_bf16(bf16_to_f32(b) + 1.0f);
            }
            store.add_owned_tensor(dev, key, DType::BF16, tv.shape, out.data(), out.size() * 2u);
        };
        for (const char* k : {"mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
                              "mtp.hyper_connection_mixer.hc_norm.weight",
                              "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                              "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
                              "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
                              "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
                              "mtp.layers.0.self_attn.indexer.k_layernorm.weight"}) {
            fold_norm(k);
        }
    }
    const std::string gpre = "mtp.layers.0.mlp.gate";
    if (store.has(gpre + ".scales") && store.get(gpre + ".weight").dtype == DType::U32) {
        const TensorView w = store.get(gpre + ".weight"), s = store.get(gpre + ".scales"), b = store.get(gpre + ".biases");
        QuantSpec sp{};
        const uint32_t rows = static_cast<uint32_t>(w.shape[0]);
        const uint32_t cols = qcfg.resolve_in_dim(gpre, w.shape[1], s.shape[1], dm.D, &sp);
        const auto s_bf = read_sb_bf16_vec(s), b_bf = read_sb_bf16_vec(b);
        const size_t w_rb = sp.row_bytes(cols), g_cnt = sp.groups(cols);
        std::vector<float> f32(size_t(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            dequant_mlx_row_f32(w.host_ptr + size_t(r) * w_rb, s_bf.data() + size_t(r) * g_cnt,
                                b_bf.data() + size_t(r) * g_cnt, cols, sp, f32.data() + size_t(r) * cols);
        }
        std::vector<uint16_t> bf16(f32.size());
        for (size_t j = 0; j < f32.size(); ++j) bf16[j] = f32_to_bf16(f32[j]);
        store.add_owned_tensor(dev, gpre + ".weight", DType::BF16, {rows, cols}, bf16.data(), bf16.size() * 2u);
    }
}

}  // namespace


Qwen4Model::Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len, const Qwen4AneConfig& ane_cfg,
                       const std::string& mtp_dir, int mtp_depth, bool enable_pld, int kv_bits, const std::string& dflash_dir,
                       const q4m::LoopOptions& loop_opt, const q4m::EditOptions& edit_opt)
    : impl_(std::make_unique<Impl>(ctx)) {
    Impl& I = *impl_;
    if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4)
        throw std::runtime_error("Unsupported --kv-bits value for Qwen4 (expected 16, 8, or 4): " + std::to_string(kv_bits));
    I.pld_enabled = enable_pld;
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

    // ---- config.json
    const Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    I.qcfg = QuantConfigMap::from_json(cfg);
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    q4m::Dims& dm = I.dims;
    dm.D = static_cast<uint32_t>(cfg_int(tc, "hidden_size", 2048));
    dm.HC = static_cast<uint32_t>(cfg_int(tc, "hc_count", 4));
    dm.R = static_cast<uint32_t>(cfg_int(tc, "hc_lowrank", 256));
    dm.E = static_cast<uint32_t>(cfg_int(tc, "num_experts", 256));
    dm.K = static_cast<uint32_t>(cfg_int(tc, "num_experts_per_tok", 8));
    dm.I = static_cast<uint32_t>(cfg_int(tc, "moe_intermediate_size", 512));
    dm.SI = static_cast<uint32_t>(cfg_int(tc, "shared_expert_intermediate_size", 512));
    dm.eps = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    const uint64_t ws_bytes = ctx.recommended_max_working_set_size();
    uint64_t phys_ram = 0;
    {
        size_t rlen = sizeof(phys_ram);
        if (sysctlbyname("hw.memsize", &phys_ram, &rlen, nullptr, 0) != 0) phys_ram = 0;
    }
    // Prefill chunk: 2048 rows give the MoE ~64 rows per routed expert; scale down to 512 on tight-RAM Macs
    // (e.g. 24 GiB where macOS's default GPU working set is ~16-18 GiB) to save ~330 MiB of runtime scratch.
    dm.max_rows = (ws_bytes > 0 && ws_bytes < (22ull << 30)) ? 512u : 2048u;
    q4m::BranchDims& bd = I.bd;
    bd.D = dm.D;
    bd.Hk = static_cast<uint32_t>(cfg_int(tc, "linear_num_key_heads", 16));
    bd.Hv = static_cast<uint32_t>(cfg_int(tc, "linear_num_value_heads", 32));
    bd.Dk = static_cast<uint32_t>(cfg_int(tc, "linear_key_head_dim", 128));
    bd.Dv = static_cast<uint32_t>(cfg_int(tc, "linear_value_head_dim", 128));
    bd.conv_kernel = static_cast<uint32_t>(cfg_int(tc, "linear_conv_kernel_dim", 4));
    bd.Hq = static_cast<uint32_t>(cfg_int(tc, "num_attention_heads", 16));
    bd.Hkv = static_cast<uint32_t>(cfg_int(tc, "num_key_value_heads", 2));
    bd.Dh = static_cast<uint32_t>(cfg_int(tc, "head_dim", 256));
    double rope_theta = 1e7, partial_rot = tc["partial_rotary_factor"].as_double(0.25);
    if (tc["rope_parameters"].is_object()) {
        const Json& rp = tc["rope_parameters"];
        rope_theta = rp["rope_theta"].as_double(rope_theta);
        partial_rot = rp["partial_rotary_factor"].as_double(partial_rot);
    } else {
        rope_theta = tc["rope_theta"].as_double(rope_theta);
    }
    bd.rope_theta = static_cast<float>(rope_theta);
    bd.rotary_dim = static_cast<uint32_t>(std::lround(double(bd.Dh) * partial_rot));
    bd.eps = dm.eps;
    const std::string gate_type = tc["output_gate_type"].is_string() ? tc["output_gate_type"].as_string()
                                                                     : (tc["hidden_act"].is_string() ? tc["hidden_act"].as_string() : "silu");
    if (gate_type != "sigmoid" && gate_type != "silu") throw std::runtime_error("qwen4: unsupported output_gate_type " + gate_type);
    bd.gate_sigmoid = (gate_type == "sigmoid");
    bd.max_rows = dm.max_rows;
    bd.hc = dm.HC;
    bd.kv_bits = static_cast<uint32_t>(kv_bits);
    bd.paged_kv = true;
    bd.bkeys_f16 = (std::getenv("MOMETAL_QWEN4_BKEYS_F32") == nullptr);
    // QSA indexer (one key head: indexer_kv_heads 1). Paged KV slabs grow lazily via RadixKvPool up to 1M tokens.
    q4m::QsaDims& qd = bd.qsa_dims;
    qd.D = dm.D;
    qd.IH = static_cast<uint32_t>(cfg_int(tc, "indexer_n_heads", 4));
    qd.ID = static_cast<uint32_t>(cfg_int(tc, "indexer_head_dim", 128));
    qd.compress = static_cast<uint32_t>(cfg_int(tc, "indexer_compress_ratio", 4));
    if (qd.compress == 0 || cfg_int(tc, "indexer_kv_heads", 1) != 1) throw std::runtime_error("qwen4: the QSA indexer needs indexer_kv_heads 1");
    qd.topk = static_cast<uint32_t>(cfg_int(tc, "indexer_budget", 2048) / qd.compress);
    const int64_t max_pos = cfg_int(tc, "max_position_embeddings", 1048576);
    I.ctx_limit = static_cast<int>(std::min<int64_t>(max_seq_len > 0 ? max_seq_len : kDefaultMaxContext, max_pos));
    if (I.ctx_limit <= 0) throw std::runtime_error("qwen4: the context limit must be positive");
    bd.kv_capacity = static_cast<uint32_t>(std::min(I.ctx_limit, 1024));
    if (tc["tie_word_embeddings"].as_bool(false)) throw std::runtime_error("qwen4: tied word embeddings are not supported");

    const int n_layers = static_cast<int>(cfg_int(tc, "num_hidden_layers", 40));
    const int vocab = static_cast<int>(cfg_int(tc, "vocab_size", 248320));
    std::vector<bool> is_attn(static_cast<size_t>(n_layers), false);
    const Json::Array& lt = tc["layer_types"].as_array();
    if (!lt.empty()) {
        if (static_cast<int>(lt.size()) != n_layers) throw std::runtime_error("qwen4: layer_types has the wrong length");
        for (int i = 0; i < n_layers; ++i) {
            const std::string& t = lt[static_cast<size_t>(i)].as_string();
            if (t == "full_attention" || t == "indexed_attention") is_attn[static_cast<size_t>(i)] = true;
            else if (t != "linear_attention") throw std::runtime_error("qwen4: unknown layer type " + t);
        }
    } else {
        const int k = static_cast<int>(cfg_int(tc, "full_attention_interval", 4));
        for (int i = 0; i < n_layers; ++i) is_attn[static_cast<size_t>(i)] = ((i + 1) % k == 0);
    }
    std::vector<int> ple_layers;   // 0-based
    for (const Json& v : tc["ple_layer_ids"].as_array()) ple_layers.push_back(static_cast<int>(v.as_int(0)) - 1);
    int32_t text_eos = 248044;
    if (tc["eos_token_id"].is_array() && !tc["eos_token_id"].as_array().empty()) text_eos = static_cast<int32_t>(tc["eos_token_id"][0].as_int(text_eos));
    else if (tc["eos_token_id"].is_number()) text_eos = static_cast<int32_t>(tc["eos_token_id"].as_int(text_eos));
    I.image_token_id = static_cast<int>(cfg_int(cfg, "image_token_id", 248056));
    I.vision = QwenVisionTower::create_lazy(ctx, model_dir);
    if (I.vision && I.vision->ready()) {
        if (I.vision->out_hidden_size() != static_cast<int>(dm.D)) {
            std::fprintf(stderr, "[qwen4] Warning: vision out_hidden_size (%d) != text hidden_size (%u); disabling vision\n",
                         I.vision->out_hidden_size(), dm.D);
            I.vision.reset();
        } else {
            std::fprintf(stderr, "[qwen4] vision: lazy-ready (out_dim=%d, image_token_id=%d)\n",
                         I.vision->out_hidden_size(), I.image_token_id);
        }
    }

    I.loop.init(dev, loop_opt, dm, n_layers, model_dir);
    I.load_edit(dev, edit_opt, n_layers);

    // Start ANE pack loading concurrently with weight mmap, Metal kgen compilation, PLE and MTP setup.
    // Pure-recurrence loop adapters have zero core LoRAs, so existing ANE linear packs cover every looped visit too.
    std::string ane_fmt_bg, ane_err_bg;
    std::unique_ptr<q4m::AneProj> ane_bg;
    std::thread ane_thread;
    OnUnwind join_ane([&]() {
        if (ane_thread.joinable()) ane_thread.join();
    });
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        for (int pl : ple_layers)
            if (pl >= lc.core_start && pl < lc.core_end) I.loop_ple_in_core = true;
        if (I.loop_ple_in_core) {
            throw std::runtime_error(
                "qwen4: looped execution with PLE layers inside the looped core [" +
                std::to_string(lc.core_start) + ", " + std::to_string(lc.core_end) +
                ") is unsupported (disable --loop or exclude PLE layers from the core)");
        }
    }
    if (!ane_cfg.dir.empty() && !I.loop_ple_in_core) {
        const uint32_t out_in = (bd.Hv * bd.Dv == bd.Hq * bd.Dh) ? (bd.Hv * bd.Dv) : 0u;
        const uint32_t ch_bg[q4m::AneProj::PLANES] = {
            dm.D, bd.C() + bd.Hv * bd.Dv, 2u * bd.Hq * bd.Dh + 2u * bd.Hkv * bd.Dh, dm.D, out_in};
        const int max_chunk_bg = static_cast<int>(dm.max_rows);
        ane_thread = std::thread([dev, ane_cfg, is_attn, ch_bg, max_chunk_bg, &ane_bg, &ane_fmt_bg, &ane_err_bg]() {
            @autoreleasepool {
                try {
                    std::string fmt = ane_cfg.format;
                    for (const char* f : {"f16", "i8"}) {
                        NSString* p = [NSString stringWithUTF8String:(ane_cfg.dir + "/L0_in_" + f + ".mlmodelc").c_str()];
                        if (fmt.empty() && [[NSFileManager defaultManager] fileExistsAtPath:p]) fmt = f;
                    }
                    if (fmt.empty()) throw std::runtime_error("no L0_in_<format>.mlmodelc in " + ane_cfg.dir);
                    ane_fmt_bg = fmt;
                    ane_bg = std::make_unique<q4m::AneProj>(dev, ane_cfg.dir, fmt, is_attn, ch_bg, max_chunk_bg, ane_cfg.verified);
                } catch (const std::exception& e) {
                    ane_err_bg = e.what();
                    ane_bg.reset();
                }
            }
        });
    }

    // ---- weights
    std::vector<std::string> skip = {"model.vision_tower.", "model.visual.", "vision_tower.", "visual.", "mtp.", "model.mtp.",
                                     "model.embed_tokens.", "language_model.model.embed_tokens."};
    for (int l : ple_layers) {
        skip.push_back("model.layers." + std::to_string(l) + ".ple.ple_embedding.");
        skip.push_back("language_model.model.layers." + std::to_string(l) + ".ple.ple_embedding.");
    }
    I.store.load_dir(ctx.device(), model_dir, skip, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
    normalize_qwen4_vlm_weights(dev, I.store, n_layers, is_attn, ple_layers, I.qcfg, dm);
    if (!I.embed.open(model_dir, "model.embed_tokens", dm.D, &I.qcfg) &&
        !I.embed.open(model_dir, "language_model.model.embed_tokens", dm.D, &I.qcfg))
        throw std::runtime_error("qwen4: model.embed_tokens not found in " + model_dir);
    if (I.embed.in_dim() != dm.D || static_cast<int>(I.embed.out_dim()) != vocab)
        throw std::runtime_error("qwen4: embed_tokens is " + std::to_string(I.embed.out_dim()) + " x " + std::to_string(I.embed.in_dim()) +
                                 ", config.json implies " + std::to_string(vocab) + " x " + std::to_string(dm.D));
    I.lm_head = q4m::load_q4w(I.store, "lm_head", &I.qcfg, dm.D);
    if (I.lm_head.out != static_cast<uint32_t>(vocab) || I.lm_head.in != dm.D) throw std::runtime_error("qwen4: lm_head shape mismatch");
    I.final_hc = q4m::load_hc(I.store, "model.hyper_connection_mixer", &I.qcfg, dm.R);
    I.layers.resize(static_cast<size_t>(n_layers));
    int n_gdn = 0, n_attn = 0;
    std::vector<const q4m::Q4W*> linears;
    for (int i = 0; i < n_layers; ++i) {
        Impl::Layer& L = I.layers[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i);
        L.attn = is_attn[static_cast<size_t>(i)];
        L.attn_hc = q4m::load_hc(I.store, p + ".attn_hyper_connection", &I.qcfg, dm.R);
        L.mlp_hc = q4m::load_hc(I.store, p + ".mlp_hyper_connection", &I.qcfg, dm.R);
        L.moe = q4m::load_moe(I.store, p + ".mlp", &I.qcfg);
        if (L.attn) {
            L.at = q4m::load_attn(I.store, p + ".self_attn", &I.qcfg, &bd);
            L.at.idx = q4m::load_qsa(I.store, p + ".self_attn.indexer", bd.qsa_dims, &I.qcfg);
            L.state = n_attn++;
            for (const q4m::Q4W* w : {&L.at.q, &L.at.k, &L.at.v, &L.at.o, &L.at.idx.proj, &L.at.idx.proj_k}) linears.push_back(w);
        } else {
            L.gdn = q4m::load_gdn(I.store, p + ".linear_attn", &I.qcfg, &bd);
            L.state = n_gdn++;
            for (const q4m::Q4W* w : {&L.gdn.qkv, &L.gdn.z, &L.gdn.out}) linears.push_back(w);
        }
    }
    // Optional disk-backed MAP_SHARED Tile288 weight cache for Qwen4's dense Q4_G64 weights (~1.19 GiB).
    // Skipped for non-Q4_G64 dynamic-quant tensors, on tight-RAM Macs (working set < 22 GiB), or when MOMETAL_NO_TILE_CACHE=1.
    const bool allow_tile_cache = (ws_bytes == 0 || ws_bytes >= (22ull << 30)) || (std::getenv("MOMETAL_TILE_CACHE") != nullptr);
    if (allow_tile_cache && (std::getenv("MOMETAL_NO_TILE_CACHE") == nullptr || std::string(std::getenv("MOMETAL_NO_TILE_CACHE")) != "1")) {
        const std::string raw_pfx = TileQ4Cache::detect_key_prefix(model_dir, "lm_head.weight", {"", "language_model."});
        const bool hc_down_fused_on_disk = !I.store.has("model.layers.0.attn_hyper_connection.block_inject_weight.weight");
        std::vector<TileSpec> specs;
        specs.reserve(static_cast<size_t>(n_layers) * 9u + 4u);
        auto add_t288 = [&](const std::string& key, const std::string& pfx, const q4m::Q4W& q) {
            if (!q.is_q4_g64() || q.out == 0u || q.in == 0u || (q.in & 63u) != 0u) return;
            specs.push_back(TileSpec{key, raw_pfx + pfx, "", q.out, q.in, TileKind::TILE288});
        };
        add_t288("lm_head", "lm_head", I.lm_head);
        add_t288("final_hc.down", "model.hyper_connection_mixer.input_mix_weight_down", I.final_hc.down);
        add_t288("final_hc.up",   "model.hyper_connection_mixer.input_mix_weight_up",   I.final_hc.up);
        for (int i = 0; i < n_layers; ++i) {
            const Impl::Layer& L = I.layers[static_cast<size_t>(i)];
            const std::string p = "model.layers." + std::to_string(i);
            const std::string kp = "L" + std::to_string(i);
            if (hc_down_fused_on_disk) {
                add_t288(kp + ".ahc.dn", p + ".attn_hyper_connection.input_mix_weight_down", L.attn_hc.down);
                add_t288(kp + ".mhc.dn", p + ".mlp_hyper_connection.input_mix_weight_down",  L.mlp_hc.down);
            }
            add_t288(kp + ".ahc.up", p + ".attn_hyper_connection.input_mix_weight_up", L.attn_hc.up);
            add_t288(kp + ".mhc.up", p + ".mlp_hyper_connection.input_mix_weight_up",  L.mlp_hc.up);
            if (L.attn) {
                add_t288(kp + ".q", p + ".self_attn.q_proj", L.at.q);
                add_t288(kp + ".k", p + ".self_attn.k_proj", L.at.k);
                add_t288(kp + ".v", p + ".self_attn.v_proj", L.at.v);
                add_t288(kp + ".o", p + ".self_attn.o_proj", L.at.o);
                if (L.at.idx.proj.out > 0u) add_t288(kp + ".idx", p + ".self_attn.indexer.index_qk_proj", L.at.idx.proj);
            } else {
                add_t288(kp + ".qkv", p + ".linear_attn.in_proj_qkv", L.gdn.qkv);
                add_t288(kp + ".z",   p + ".linear_attn.in_proj_z",   L.gdn.z);
                add_t288(kp + ".a",   p + ".linear_attn.in_proj_a",   L.gdn.a);
                add_t288(kp + ".b",   p + ".linear_attn.in_proj_b",   L.gdn.b);
                add_t288(kp + ".out", p + ".linear_attn.out_proj",    L.gdn.out);
            }
        }
        if (!specs.empty() && I.tile_cache.open_or_build(dev, model_dir, specs, /*prefetch_now=*/true)) {
            auto bind_t = [&](const std::string& key, q4m::Q4W& q) {
                if (I.tile_cache.has(key)) q.tile = I.tile_cache.get(key);
            };
            bind_t("lm_head", I.lm_head);
            bind_t("final_hc.down", I.final_hc.down);
            bind_t("final_hc.up",   I.final_hc.up);
            for (int i = 0; i < n_layers; ++i) {
                Impl::Layer& L = I.layers[static_cast<size_t>(i)];
                const std::string kp = "L" + std::to_string(i);
                bind_t(kp + ".ahc.dn", L.attn_hc.down);
                bind_t(kp + ".mhc.dn", L.mlp_hc.down);
                bind_t(kp + ".ahc.up", L.attn_hc.up);
                bind_t(kp + ".mhc.up", L.mlp_hc.up);
                if (L.attn) {
                    bind_t(kp + ".q", L.at.q);
                    bind_t(kp + ".k", L.at.k);
                    bind_t(kp + ".v", L.at.v);
                    bind_t(kp + ".o", L.at.o);
                    if (L.at.idx.proj.out > 0u) {
                        bind_t(kp + ".idx", L.at.idx.proj);
                        const uint32_t k_lo = bd.qsa_dims.IH * bd.qsa_dims.ID;
                        const uint32_t k_n  = bd.qsa_dims.ID;
                        if (L.at.idx.proj.tile.valid() && (k_lo & 31u) == 0u && (k_n & 31u) == 0u) {
                            const size_t slab_bytes = static_cast<size_t>(L.at.idx.proj.in / 64u) * 4u * 288u;
                            TensorView tv = L.at.idx.proj.tile;
                            tv.offset += static_cast<size_t>(k_lo / 32u) * slab_bytes;
                            if (tv.host_ptr != nullptr) tv.host_ptr += static_cast<size_t>(k_lo / 32u) * slab_bytes;
                            tv.nbytes = static_cast<size_t>(k_n / 32u) * slab_bytes;
                            L.at.idx.proj_k.tile = tv;
                        }
                    }
                } else {
                    bind_t(kp + ".qkv", L.gdn.qkv);
                    bind_t(kp + ".z",   L.gdn.z);
                    bind_t(kp + ".a",   L.gdn.a);
                    bind_t(kp + ".b",   L.gdn.b);
                    bind_t(kp + ".out", L.gdn.out);
                }
            }
            std::fprintf(stderr, "[qwen4] Tile288 dense cache ready (%.2f GiB mapped, %zu entries)\n",
                         double(I.tile_cache.mapped_bytes()) / double(1ull << 30), specs.size());
        }
    }
    I.exec_steps.clear();
    if (!I.loop.active()) {
        I.exec_steps.reserve(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) {
            Impl::ExecStep st;
            st.layer_idx = static_cast<size_t>(i);
            st.state = I.layers[static_cast<size_t>(i)].state;
            st.is_final_pass = true;
            I.exec_steps.push_back(st);
        }
    } else {
        const q4m::LoopConfig& lc = I.loop.config();
        const int cs = lc.core_start, ce = lc.core_end, T = lc.num_passes;
        const bool want_cd = (lc.loop_cd_omega != 0.0f);
        const bool cd_ref_first = (lc.loop_cd_ref == "first");
        I.exec_steps.reserve(static_cast<size_t>(cs + (ce - cs) * T + (n_layers - ce)));
        for (int i = 0; i < cs; ++i) {
            Impl::ExecStep st;
            st.layer_idx = static_cast<size_t>(i);
            st.state = I.layers[static_cast<size_t>(i)].state;
            st.is_final_pass = true;
            I.exec_steps.push_back(st);
        }
        for (int p = 0; p < T; ++p) {
            for (int i = cs; i < ce; ++i) {
                const Impl::Layer& L = I.layers[static_cast<size_t>(i)];
                Impl::ExecStep st;
                st.layer_idx = static_cast<size_t>(i);
                st.pass = p;
                st.state = (p == 0) ? L.state : (L.attn ? n_attn++ : n_gdn++);
                st.save_anchor = (p == 0 && i == cs);
                st.workspace_entry = (p >= 1 && i == cs);
                st.cross_mixer = (p >= 1 && I.loop.has_mixer(i));
                st.save_s0 = (want_cd && T >= 3 && cd_ref_first && p == 0 && i == ce - 1);
                st.save_sprev = (p + 1 < T && i == ce - 1);
                st.apply_loop_cd = (want_cd && p + 1 == T && i == ce - 1);
                st.is_final_pass = (p + 1 == T);
                I.exec_steps.push_back(st);
            }
        }
        for (int i = ce; i < n_layers; ++i) {
            Impl::ExecStep st;
            st.layer_idx = static_cast<size_t>(i);
            st.state = I.layers[static_cast<size_t>(i)].state;
            st.is_final_pass = true;
            I.exec_steps.push_back(st);
        }
    }

    // ---- parts and kernels (compile HyperConn, MoE, PLE, and Branches concurrently)
    std::exception_ptr ex_hc, ex_moe;
    std::thread th_hc([&]() {
        @autoreleasepool {
            try { I.hc.init(dev, dm); } catch (...) { ex_hc = std::current_exception(); }
        }
    });
    std::thread th_moe([&]() {
        @autoreleasepool {
            try { I.moe.init(dev, dm); } catch (...) { ex_moe = std::current_exception(); }
        }
    });
    std::exception_ptr ex_main;
    try {
        for (size_t j = 0; j < ple_layers.size(); ++j) {
            const int l = ple_layers[j];
            if (l < 0 || l >= n_layers) throw std::runtime_error("qwen4: ple_layer_ids out of range");
            q4m::PleConfig pc;
            pc.layer = static_cast<uint32_t>(l);
            pc.ple_index = static_cast<uint32_t>(j);
            pc.ngram_size = static_cast<uint32_t>(cfg_int(tc, "ngram_size", pc.ngram_size));
            pc.heads_per_ngram = static_cast<uint32_t>(cfg_int(tc, "heads_per_ngram", pc.heads_per_ngram));
            pc.ngram_vocab_size_base = static_cast<uint64_t>(cfg_int(tc, "ngram_vocab_size_base", static_cast<int64_t>(pc.ngram_vocab_size_base)));
            pc.ple_embed_dim = static_cast<uint32_t>(cfg_int(tc, "ple_embed_dim", pc.ple_embed_dim));
            pc.conv_kernel = static_cast<uint32_t>(cfg_int(tc, "ple_conv_kernel_size", pc.conv_kernel));
            pc.seed = static_cast<uint64_t>(cfg_int(tc, "seed", static_cast<int64_t>(pc.seed)));
            pc.vocab_size = static_cast<uint32_t>(vocab);
            pc.eos_token_id = text_eos;
            auto ple = std::make_unique<q4m::Ple>();
            ple->init(dev, model_dir, I.store, pc, dm, &I.qcfg);
            I.layers[static_cast<size_t>(l)].ple = static_cast<int>(I.ples.size());
            I.ples.push_back(std::move(ple));
        }
        I.load_dflash(model_dir, dflash_dir);
        if (!I.df.on) I.load_mtp(model_dir, mtp_dir, mtp_depth);
        if (I.mtp.on)
            for (const q4m::Q4W* w : {&I.mtp.fc_e, &I.mtp.fc_h, &I.mtp.at.q, &I.mtp.at.k, &I.mtp.at.v, &I.mtp.at.o, &I.mtp.at.idx.proj,
                                      &I.mtp.at.idx.proj_k})
                linears.push_back(w);
        I.br.init(dev, bd, linears, &I.lm_head, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);
    } catch (...) {
        ex_main = std::current_exception();
    }
    th_hc.join();
    th_moe.join();
    for (const std::exception_ptr& e : {ex_main, ex_hc, ex_moe})
        if (e) std::rethrow_exception(e);
    if (I.moe.metal4_nax_active()) {
        std::fprintf(stderr, "[qwen4] moe: Metal4-NAX prefill active (routed+shared)\n");
    }
    for (int j = 0; j < n_gdn; ++j) I.gdn.push_back(I.br.new_gdn_state());
    for (int j = 0; j < n_attn; ++j) I.kv.push_back(I.br.new_kv_cache());

    // ---- activations
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: buffer allocation failed");
        return b;
    };
    const size_t max_pages = (static_cast<size_t>(I.ctx_limit) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
    I.buf_kv_pt = buf(std::max<size_t>(max_pages, 64u) * sizeof(uint32_t), true);
    std::memset([(id<MTLBuffer>)I.buf_kv_pt contents], 0, [(id<MTLBuffer>)I.buf_kv_pt length]);
    if (!I.kv.empty()) {
        const uint32_t s0 = RadixKvPool::SLAB_SCHEDULE[0];
        if (!I.alloc_kv_slab(0u, s0, /*is_mtp=*/false)) throw std::runtime_error("qwen4: failed to allocate initial KV slab");
        I.kv_pool.register_slab(0u, s0);
    }
    const size_t R = dm.max_rows;
    I.e = buf(R * dm.D * 4, true);
    I.h = buf(R * dm.HC * dm.D * 4, false);
    I.x = buf(R * dm.D * 2, false);
    I.y = buf(R * dm.D * 4, false);
    I.inject = buf(R * dm.HC * 4, false);
    I.h_last = buf(size_t(dm.HC) * dm.D * 4, false);
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        I.h_anchor = buf(R * dm.HC * dm.D * 4, false);
        I.h_sprev = buf(R * dm.HC * dm.D * 4, false);
        if (lc.loop_cd_omega != 0.0f && lc.num_passes >= 3 && lc.loop_cd_ref == "first")
            I.h_s0 = buf(R * dm.HC * dm.D * 4, false);
    }
    I.logits = buf(size_t(vocab) * 4, true);
    I.argmax = buf(16, true);
    if (I.mtp.on) {
        Impl::Mtp& T = I.mtp;
        I.mtp_has_qsa = (T.at.idx.proj.out != 0);
        T.kv = I.br.new_kv_cache();
        I.buf_mtp_pt = buf(std::max<size_t>(max_pages, 64u) * sizeof(uint32_t), true);
        std::memset([(id<MTLBuffer>)I.buf_mtp_pt contents], 0, [(id<MTLBuffer>)I.buf_mtp_pt length]);
        {
            const uint32_t s0 = RadixKvPool::SLAB_SCHEDULE[0];
            if (!I.alloc_kv_slab(0u, s0, /*is_mtp=*/true)) throw std::runtime_error("qwen4: failed to allocate initial MTP KV slab");
            I.mtp_pool.register_slab(0u, s0);
        }
        for (int j = 0; j < n_gdn; ++j) T.gv.push_back(I.br.new_gdn_verify());
        const size_t D = dm.D, HCD = size_t(dm.HC) * dm.D;
        T.e = buf(2 * R * D * 4, true);
        T.ne = buf(R * D * 2, false);
        T.fe = buf(R * D * 4, false);
        T.nh = buf(R * HCD * 2, false);
        T.fh = buf(R * HCD * 4, false);
        T.h = buf(R * HCD * 4, false);
        T.hin = buf(R * HCD * 4, false);
        T.hlast = buf(HCD * 4, false);
        T.hpend = buf(HCD * 4, false);
        T.dtok = buf(size_t(q4m::Branches::kVerifyRows) * 4, true);
        T.nacc = buf(16, true);
        T.logits = buf(size_t(vocab) * 4, false);
        T.argmax = buf(16, true);
        T.vlogits = buf(size_t(q4m::Branches::kVerifyRows) * vocab * 4, false);
        T.vargmax = buf(size_t(q4m::Branches::kVerifyRows) * 4, true);
        I.init_verify_compact();
        // BitScreen draft head over the first bs_vocab rows (all whole 2048-row blocks) and the first bs_small rows, the
        // EOS ids past them as extra candidates (see Mtp::bs_small).
        const char* head_env = std::getenv("MOMETAL_QWEN4_MTP_HEAD");
        T.bs = !(head_env != nullptr && std::string(head_env) == "q4") && vocab >= 4096 && dm.D % 64 == 0 && dm.D <= 8192;
        T.bs_vocab = static_cast<uint32_t>(vocab) / 2048u * 2048u;
        T.bs_small = 98304u;
        if (const char* e = std::getenv("MOMETAL_QWEN4_MTP_BS_VOCAB"))
            T.bs_small = std::max<uint32_t>(static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) / 2048u * 2048u, 4096u);
        if (T.bs_small >= T.bs_vocab) T.bs_small = 0;
        @autoreleasepool {
            id<MTLLibrary> tfc_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
            if (tfc_lib == nil) throw std::runtime_error("qwen4: embedded tfc_ops_m30.metallib unavailable for MTP helpers");
            T.rms_e = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_rmsnorm_rows",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(D)}},
                {{mi::fc::FC_OUT_F16, true}, {mi::fc::FC_NORM_PLUS_ONE, false}});
            T.rms_h = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_rmsnorm_rows",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(HCD)}},
                {{mi::fc::FC_OUT_F16, true}, {mi::fc::FC_NORM_PLUS_ONE, false}});
            T.fuse = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_mtp_fuse",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(D)}, {mi::fc::FC_HC_BRANCHES, dm.HC}});
            std::vector<std::pair<uint32_t, uint32_t>> emb_u32 = {
                {mi::fc::FC_DIM_D, dm.D}, {mi::fc::FC_DIM_VOCAB, T.emb.out}
            };
            if (T.emb.scheme_code() != 0u) emb_u32.push_back({mi::fc::FC_QUANT_SCHEME, T.emb.scheme_code()});
            T.p_embed = q4m::make_tfc_pipeline(dev, tfc_lib, "tfc_embed_q4_rows", emb_u32);
            T.p_pick = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_mtp_pick",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(D)}, {mi::fc::FC_HC_BRANCHES, dm.HC}});
            if (T.bs) {
                mi::spec::BitScreenHead::InitOptions bso{};
                bso.hidden_size = dm.D;
                bso.bs_vocab = T.bs_vocab;
                bso.bs_small = T.bs_small;
                bso.max_batch_p = 1u;
                bso.need_argmax = true;
                bso.shared_rescore_out = true;
                bso.p_mask = 1u;
                bso.lm_qscheme = I.lm_head.scheme_code();
                T.bs_head.init(ctx, I.lm_head.w.buffer, I.lm_head.w.offset,
                               I.lm_head.s.buffer, I.lm_head.s.offset,
                               I.lm_head.b.buffer, I.lm_head.b.offset, bso);
            }
        }
    }

    if (I.df.on) I.init_dflash_runtime(dev, n_gdn, vocab);

    // ---- ANE prefill (launched concurrently above)
    if (!ane_cfg.dir.empty() && !I.loop_ple_in_core) {
        if (ane_thread.joinable()) ane_thread.join();
        if (ane_bg) {
            I.ane = std::move(ane_bg);
            I.ane_min = std::max(2, ane_cfg.min_tokens);
            I.e1 = buf(R * dm.D * 4, true);
            I.h1 = buf(R * dm.HC * dm.D * 4, false);
            I.x1 = buf(R * dm.D * 2, false);
            I.y1 = buf(R * dm.D * 4, false);
            I.inject1 = buf(R * dm.HC * 4, false);
            if (I.loop.active()) {
                I.h_anchor1 = buf(R * dm.HC * dm.D * 4, false);
                I.h_sprev1  = buf(R * dm.HC * dm.D * 4, false);
                if (I.h_s0 != nil) I.h_s01 = buf(R * dm.HC * dm.D * 4, false);
            }
            if (I.ane->has_out()) {
                I.e2 = buf(R * dm.D * 4, true);
                I.h2 = buf(R * dm.HC * dm.D * 4, false);
                I.x2 = buf(R * dm.D * 2, false);
                I.y2 = buf(R * dm.D * 4, false);
                I.inject2 = buf(R * dm.HC * 4, false);
                if (I.loop.active()) {
                    I.h_anchor2 = buf(R * dm.HC * dm.D * 4, false);
                    I.h_sprev2  = buf(R * dm.HC * dm.D * 4, false);
                    if (I.h_s0 != nil) I.h_s02 = buf(R * dm.HC * dm.D * 4, false);
                }
            }
            const size_t n_packs = I.layers.size() * (1u + (I.ane->has_sh() ? 1u : 0u) + (I.ane->has_out() ? 1u : 0u));
            std::fprintf(stderr, "[qwen4] ANE prefill: %zu packs (%s, %d rows%s%s%s) from %s, loaded in %.0f ms\n",
                         n_packs, ane_fmt_bg.c_str(), I.ane->rows(), I.ane->has_sh() ? ", sh" : "",
                         I.ane->has_out() ? ", out" : "", I.loop.active() ? ", loop-aware" : "",
                         ane_cfg.dir.c_str(), I.ane->load_ms());
        } else {
            std::fprintf(stderr, "[qwen4] ANE prefill unavailable (%s); running on the GPU only\n", ane_err_bg.c_str());
            I.ane.reset();
        }
    }
    reset();
    {
        auto sum_buf_bytes = [](const std::vector<id>& v) -> uint64_t {
            uint64_t s = 0;
            for (id b : v)
                if (b != nil) s += static_cast<uint64_t>([(id<MTLBuffer>)b length]);
            return s;
        };
        const uint64_t weight_bytes = sum_buf_bytes(I.store.mtl_buffers()) +
                                      (I.tile_cache.ready() ? sum_buf_bytes(I.tile_cache.mtl_buffers()) : 0ull);
        uint64_t est_gpu_bytes = weight_bytes + sum_buf_bytes(I.resident_slab_bufs) + (256ull << 20);
        if (I.df.on && I.df.engine) est_gpu_bytes += I.df.engine->gpu_weight_bytes() + I.df.engine->gpu_codebook_bytes();
        if (I.mtp.on) est_gpu_bytes += sum_buf_bytes(I.mtp.store.mtl_buffers()) + sum_buf_bytes(I.mtp.estore.mtl_buffers());
        const bool over_ws = (ws_bytes > 0 && est_gpu_bytes > ws_bytes);
        if (phys_ram > 0 && weight_bytes >= phys_ram) {
            std::fprintf(stderr, "[qwen4] Warning: wired model weights (%.1f GiB) meet or exceed system RAM (%.0f GiB); "
                                 "Qwen4-35B-A3B requires at least 24 GiB RAM\n",
                         double(weight_bytes) / double(1ull << 30), double(phys_ram) / double(1ull << 30));
        } else if (over_ws) {
            const uint64_t suggest_mb = ((est_gpu_bytes + (1536ull << 20)) >> 20);
            std::fprintf(stderr, "[qwen4] Warning: GPU working set (~%.1f GiB) exceeds macOS's default Metal wired limit "
                                 "(%.1f GiB of %.0f GiB RAM).\n"
                                 "[qwen4] If Metal fails with OutOfMemory, raise the wired limit: "
                                 "sudo sysctl iogpu.wired_limit_mb=%llu%s\n",
                         double(est_gpu_bytes) / double(1ull << 30),
                         double(ws_bytes) / double(1ull << 30),
                         double(phys_ram) / double(1ull << 30),
                         static_cast<unsigned long long>(suggest_mb),
                         I.df.on ? " (and/or pass --no-dflash)" : "");
        }
        if (ctx.supports_residency_set()) {
            std::vector<id> weight_allocs;
            std::vector<id> state_allocs;
            auto push_vec = [&](std::vector<id>& dst, const std::vector<id>& v) {
                for (id b : v)
                    if (b != nil) dst.push_back(b);
            };
            auto push_list = [&](std::vector<id>& dst, std::initializer_list<id> v) {
                for (id b : v)
                    if (b != nil) dst.push_back(b);
            };
            // Direct-bound weight shards are optional residency allocations capped by MemoryGovernor::residency_cap_bytes.
            if (!over_ws) {
                push_vec(weight_allocs, I.store.mtl_buffers());
                if (I.tile_cache.ready()) push_vec(weight_allocs, I.tile_cache.mtl_buffers());
            }
            for (const q4m::GdnState& s : I.gdn) push_list(state_allocs, {s.conv, s.ssm, s.conv_next});
            for (const q4m::KvCache& c : I.kv) push_list(state_allocs, {c.buf_slab_table, c.idx.ring});
            push_list(state_allocs, {I.buf_kv_pt, I.buf_mtp_pt, I.e, I.h, I.x, I.y, I.inject, I.h_last, I.logits, I.argmax,
                       I.h_anchor, I.h_sprev, I.h_s0, I.h_anchor1, I.h_sprev1, I.h_s01, I.h_anchor2, I.h_sprev2, I.h_s02,
                       I.e1, I.h1, I.x1, I.y1, I.inject1, I.e2, I.h2, I.x2, I.y2, I.inject2});
            if (I.loop.active()) push_vec(state_allocs, I.loop.resident_buffers());
            if (I.ane) push_vec(state_allocs, I.ane->all_buffers());
            if (I.mtp.on) {
                if (!over_ws) {
                    push_vec(weight_allocs, I.mtp.store.mtl_buffers());
                    push_vec(weight_allocs, I.mtp.estore.mtl_buffers());
                }
                push_list(state_allocs, {I.mtp.kv.buf_slab_table, I.mtp.kv.idx.ring,
                           I.mtp.e, I.mtp.ne, I.mtp.fe, I.mtp.nh, I.mtp.fh, I.mtp.h, I.mtp.hin, I.mtp.hlast, I.mtp.hpend,
                           I.mtp.logits, I.mtp.argmax, I.mtp.dtok, I.mtp.nacc, I.mtp.vlogits, I.mtp.vargmax});
                if (I.mtp.bs_head.ready()) push_vec(state_allocs, I.mtp.bs_head.buffers());
                for (const q4m::GdnVerify& gv : I.mtp.gv) push_list(state_allocs, {gv.qkv[0], gv.qkv[1], gv.tape[0], gv.tape[1]});
            }
            if (I.df.on) {
                for (id b : I.df.k_cache) push_list(state_allocs, {b});
                for (id b : I.df.v_cache) push_list(state_allocs, {b});
                push_list(state_allocs, {I.df.buf_capture, I.df.buf_h, I.df.buf_x, I.df.buf_x2, I.df.buf_dyn, I.df.buf_o,
                           I.df.buf_q, I.df.buf_k, I.df.buf_v, I.df.buf_q_h, I.df.buf_kn, I.df.buf_vn, I.df.buf_attn_out,
                           I.df.buf_split_o, I.df.buf_split_lse, I.df.buf_mlp_mid, I.df.buf_sk_part,
                           I.df.buf_topk_part, I.df.buf_topk_out, I.df.buf_sel_h, I.df.buf_draft_ids, I.df.buf_draft_dists,
                           I.df.buf_dummy, I.df.buf_row_map,
                           I.mtp.vlogits, I.mtp.vargmax});
                if (I.df.bs_head.ready()) push_vec(state_allocs, I.df.bs_head.buffers());
                for (const q4m::GdnVerify& gv : I.mtp.gv) push_list(state_allocs, {gv.qkv[0], gv.qkv[1], gv.tape[0], gv.tape[1]});
            }
            if (I.compactor.ready()) push_vec(state_allocs, I.compactor.buffers());
            if (I.edit.on && I.edit.buf_b != nil) push_list(state_allocs, {I.edit.buf_b});
            I.res_allocs.reserve(state_allocs.size() + weight_allocs.size());
            I.res_allocs.insert(I.res_allocs.end(), state_allocs.begin(), state_allocs.end());
            I.res_allocs.insert(I.res_allocs.end(), weight_allocs.begin(), weight_allocs.end());
            if (!state_allocs.empty()) ctx.add_resident_allocations(state_allocs, /*commit_now=*/weight_allocs.empty(), /*required=*/true);
            if (!weight_allocs.empty()) ctx.add_resident_allocations(weight_allocs, /*commit_now=*/true, /*required=*/false);
        }
    }

    // ---- info
    std::vector<QuantSpec> used_specs;
    used_specs.push_back(I.embed.quant_spec());
    used_specs.push_back(I.lm_head.qspec);
    used_specs.push_back(I.final_hc.down.qspec);
    used_specs.push_back(I.final_hc.up.qspec);
    for (const Impl::Layer& L : I.layers) {
        used_specs.push_back(L.attn_hc.down.qspec);
        used_specs.push_back(L.attn_hc.up.qspec);
        used_specs.push_back(L.mlp_hc.down.qspec);
        used_specs.push_back(L.mlp_hc.up.qspec);
        used_specs.push_back(L.moe.gate.qspec);
        used_specs.push_back(L.moe.up.qspec);
        used_specs.push_back(L.moe.down.qspec);
        used_specs.push_back(L.moe.sh_gate.qspec);
        used_specs.push_back(L.moe.sh_up.qspec);
        used_specs.push_back(L.moe.sh_down.qspec);
        used_specs.push_back(L.moe.sh_router.qspec);
        if (L.attn) {
            used_specs.push_back(L.at.q.qspec);
            used_specs.push_back(L.at.k.qspec);
            used_specs.push_back(L.at.v.qspec);
            used_specs.push_back(L.at.o.qspec);
            if (L.at.idx.proj.out > 0u) used_specs.push_back(L.at.idx.proj.qspec);
        } else {
            used_specs.push_back(L.gdn.qkv.qspec);
            used_specs.push_back(L.gdn.z.qspec);
            used_specs.push_back(L.gdn.a.qspec);
            used_specs.push_back(L.gdn.b.qspec);
            used_specs.push_back(L.gdn.out.qspec);
        }
    }
    for (const auto& p : I.ples) {
        used_specs.push_back(p->key_quant_spec());
        used_specs.push_back(p->val_quant_spec());
        used_specs.push_back(p->table_quant_spec());
    }
    ModelInfo& info = I.info;
    info.arch = "qwen4";
    info.model_dir = model_dir;
    info.quant_desc = summarize_quant_specs(used_specs) + ", " +
                      (kv_bits == 16 ? "f16" : ("kv" + std::to_string(kv_bits))) + " KV" +
                      (bd.bkeys_f16 ? "" : " (bk32)");
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        info.quant_desc += ", loop T=" + std::to_string(lc.num_passes);
        if (lc.loop_cd_omega != 0.0f) {
            char cdb[32];
            std::snprintf(cdb, sizeof(cdb), " cd=%.2f(%s)", lc.loop_cd_omega, lc.loop_cd_ref.c_str());
            info.quant_desc += cdb;
        }
    }
    if (I.edit.on) {
        char edb[96];
        std::snprintf(edb, sizeof(edb), ", edit r=%u s=%.2f #%08x", I.edit.rank, I.edit.max_s,
                      static_cast<uint32_t>(I.edit.fingerprint & 0xFFFFFFFFull));
        info.quant_desc += edb;
    }
    info.vocab_size = vocab;
    info.hidden_size = static_cast<int>(dm.D);
    info.num_layers = n_layers;
    info.num_visits = I.loop.active() ? static_cast<int>(I.exec_steps.size()) : 0;
    info.max_seq_len = I.ctx_limit;
    auto add_eos = [&](int id) {
        if (id >= 0 && std::find(info.eos_token_ids.begin(), info.eos_token_ids.end(), id) == info.eos_token_ids.end())
            info.eos_token_ids.push_back(id);
    };
    auto add_eos_json = [&](const Json& j) {
        if (!j.is_object() || !j.contains("eos_token_id")) return;
        const Json& e = j["eos_token_id"];
        if (e.is_array()) {
            for (const Json& v : e.as_array()) add_eos(static_cast<int>(v.as_int(-1)));
        } else if (e.is_number()) {
            add_eos(static_cast<int>(e.as_int(-1)));
        }
    };
    add_eos_json(cfg);
    {
        std::error_code ec;
        const std::string gcfg_path = model_dir + "/generation_config.json";
        if (std::filesystem::is_regular_file(gcfg_path, ec) && !ec) {
            try { add_eos_json(parse_json(read_file_to_string(gcfg_path))); } catch (...) {}
        }
    }
    add_eos(text_eos);
    if (I.df.on) {
        const uint32_t bs_lo = I.df.bs ? (I.df.bs_small != 0u ? I.df.bs_small : I.df.bs_vocab) : 0u;
        const uint32_t q4_lo = (I.df.small_vocab != 0u && I.df.buf_row_map != nil) ? I.df.small_vocab : 0u;
        uint32_t extra_lo = 0u;
        if (bs_lo != 0u && q4_lo != 0u) extra_lo = std::min(bs_lo, q4_lo);
        else extra_lo = bs_lo != 0u ? bs_lo : q4_lo;
        std::vector<uint32_t> extra;
        if (extra_lo != 0u) {
            auto push_extra = [&](int t) {
                if (t >= 0 && static_cast<uint32_t>(t) >= extra_lo && t < vocab)
                    extra.push_back(static_cast<uint32_t>(t));
            };
            for (int t : info.eos_token_ids) push_extra(t);
            {
                std::error_code ec;
                const std::string tcfg_path = model_dir + "/tokenizer_config.json";
                if (std::filesystem::is_regular_file(tcfg_path, ec) && !ec) {
                    try {
                        const Json tj = parse_json(read_file_to_string(tcfg_path));
                        if (tj.is_object() && tj.contains("added_tokens_decoder") && tj["added_tokens_decoder"].is_object()) {
                            for (const auto& kv : tj["added_tokens_decoder"].as_object()) {
                                char* endp = nullptr;
                                const long idv = std::strtol(kv.first.c_str(), &endp, 10);
                                if (endp != kv.first.c_str() && *endp == '\0') push_extra(static_cast<int>(idv));
                            }
                        }
                    } catch (...) {}
                }
            }
            std::sort(extra.begin(), extra.end());
            extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
        }
        if (I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::vector<uint32_t> q4_ex;
            for (uint32_t t : extra)
                if (t >= I.df.small_vocab) q4_ex.push_back(t);
            if (q4_ex.size() > 256u) q4_ex.resize(256u);
            uint32_t* rmap = static_cast<uint32_t*>([(id<MTLBuffer>)I.df.buf_row_map contents]);
            for (uint32_t i = 0; i < I.df.small_vocab; ++i) rmap[i] = i;
            for (size_t i = 0; i < q4_ex.size(); ++i) rmap[I.df.small_vocab + i] = q4_ex[i];
            I.df.small_rows = I.df.small_vocab + static_cast<uint32_t>(q4_ex.size());
        }
        if (I.df.bs && I.df.bs_head.ready()) {
            std::vector<uint32_t> bs_ids;
            for (uint32_t t : extra)
                if (t >= bs_lo) bs_ids.push_back(t);
            std::sort(bs_ids.rbegin(), bs_ids.rend());   // largest first: IDs >= bs_vocab form a prefix
            if (bs_ids.size() > 128u) bs_ids.resize(128u);
            if (!bs_ids.empty()) std::memcpy(I.df.bs_head.extra_ids_host(), bs_ids.data(), bs_ids.size() * 4u);
            I.df.bs_extra_small = static_cast<uint32_t>(bs_ids.size());
            I.df.bs_extra = static_cast<uint32_t>(
                std::count_if(bs_ids.begin(), bs_ids.end(), [&](uint32_t t) { return t >= I.df.bs_vocab; }));
        }
        if (I.df.bs && I.df.bs_mode == 2) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: BitScreen over %u (+%u special) rows%s\n",
                         I.df.bs_vocab, I.df.bs_extra,
                         I.df.bs_small != 0u
                             ? (", adaptive " + std::to_string(I.df.bs_small) + " (+" + std::to_string(I.df.bs_extra_small) +
                                " special) rows while <= 1/64 tokens past them").c_str()
                             : "");
        } else if (I.df.bs && I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: Q4 MMA over %u (+%u special) rows, BitScreen over %u (+%u special) rows for full vocab\n",
                         I.df.small_vocab, I.df.small_rows - I.df.small_vocab, I.df.bs_vocab, I.df.bs_extra);
        } else if (I.df.bs) {
            std::fprintf(stderr, "[qwen4] DFlash 2 draft head: BitScreen over %u (+%u special) rows\n",
                         I.df.bs_vocab, I.df.bs_extra);
        } else if (I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: Q4 MMA over %d rows, adaptive %u (+%u special) rows while <= 1/64 tokens past them\n",
                         vocab, I.df.small_vocab, I.df.small_rows - I.df.small_vocab);
        } else {
            std::fprintf(stderr, "[qwen4] DFlash 2 draft head: Q4 MMA over %d rows\n", vocab);
        }
    }
    if (I.mtp.on) {   // the EOS ids past the screened rows join every BitScreen candidate list
        Impl::Mtp& T = I.mtp;
        if (T.bs && T.bs_head.ready()) {
            const uint32_t lo = T.bs_small != 0 ? T.bs_small : T.bs_vocab;
            std::vector<uint32_t> ids;
            for (int t : info.eos_token_ids)
                if (t >= 0 && static_cast<uint32_t>(t) >= lo && t < vocab && std::find(ids.begin(), ids.end(), uint32_t(t)) == ids.end())
                    ids.push_back(static_cast<uint32_t>(t));
            std::sort(ids.rbegin(), ids.rend());   // largest first: the ids past bs_vocab are a prefix
            if (ids.size() > 128u) ids.resize(128u);
            if (!ids.empty()) std::memcpy(T.bs_head.extra_ids_host(), ids.data(), ids.size() * 4u);
            T.bs_extra_small = static_cast<uint32_t>(ids.size());
            T.bs_extra = static_cast<uint32_t>(std::count_if(ids.begin(), ids.end(), [&](uint32_t t) { return t >= T.bs_vocab; }));
        }
        std::fprintf(stderr, "[qwen4] MTP draft head: %s\n",
                     T.bs ? ("BitScreen over " + std::to_string(T.bs_vocab) + " rows (" + std::to_string(T.bs_extra) + " extra ids)" +
                             (T.bs_small != 0 ? ", and over " + std::to_string(T.bs_small) + " rows (" + std::to_string(T.bs_extra_small) +
                                                    " extra ids) while at most 1/64 of the token ids are past them" : std::string()))
                                .c_str()
                          : "Q4 LM head");
    }
    info.mapped_weight_bytes = I.store.total_mapped_bytes();
    I.gdn_state_bytes = size_t(n_gdn) * (size_t(bd.conv_kernel - 1) * bd.C() + size_t(bd.Hv) * bd.Dv * bd.Dk) * 4u;
    I.update_kv_cache_bytes();
    info.load_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4Model::~Qwen4Model() = default;

const ModelInfo& Qwen4Model::info() const { return impl_->info; }
int Qwen4Model::position() const { return impl_->pos; }


// ------------------------------------------------------------------------------------------------ runtime rank-r output edit
void Qwen4Model::Impl::load_edit(id<MTLDevice> dev, const q4m::EditOptions& opt, int n_layers) {
    namespace fs = std::filesystem;
    if (opt.path.empty() || opt.path == "off" || opt.path == "none") return;
    std::string path = opt.path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) path = (fs::path(path) / "edit.safetensors").string();
    if (!fs::is_regular_file(path, ec)) throw std::runtime_error("qwen4: runtime edit file not found: " + path);
    if ((dims.D & 3u) != 0u || dims.HC > 8u)
        throw std::runtime_error("qwen4: runtime edit requires hidden_size % 4 == 0 and hc_count <= 8");

    const uint64_t fsize = fs::file_size(path, ec);
    if (ec || fsize < 16u) throw std::runtime_error("qwen4: invalid runtime edit file: " + path);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) throw std::runtime_error("qwen4: cannot open runtime edit file: " + path);
        const size_t nread = std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        if (nread != raw.size()) throw std::runtime_error("qwen4: short read on runtime edit file: " + path);
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, raw.data(), 8);
    if (hlen > fsize - 8u || hlen > (64ull << 20)) throw std::runtime_error("qwen4: corrupt safetensors header in " + path);
    const size_t data_base = 8u + static_cast<size_t>(hlen);
    const Json hdr = parse_json(std::string_view(reinterpret_cast<const char*>(raw.data() + 8), static_cast<size_t>(hlen)));
    if (!hdr.is_object()) throw std::runtime_error("qwen4: corrupt safetensors JSON in " + path);

    auto read_f32 = [&](const Json& info, const std::string& key, std::vector<int64_t>& shape) -> std::vector<float> {
        const std::string dt = info["dtype"].as_string();
        const auto& sh = info["shape"].as_array();
        const auto& offs = info["data_offsets"].as_array();
        if (offs.size() != 2) throw std::runtime_error("qwen4 edit: bad data_offsets for " + key);
        const int64_t o0 = offs[0].as_int(-1), o1 = offs[1].as_int(-1);
        if (o0 < 0 || o1 < o0) throw std::runtime_error("qwen4 edit: negative or inverted data_offsets for " + key);
        const size_t s0 = static_cast<size_t>(o0), s1 = static_cast<size_t>(o1);
        if (s1 > raw.size() - data_base) throw std::runtime_error("qwen4 edit: data_offsets out of range for " + key);
        shape.clear();
        size_t numel = 1;
        for (const Json& d : sh) {
            const int64_t v = d.as_int(-1);
            if (v < 0) throw std::runtime_error("qwen4 edit: negative shape dim in " + key);
            shape.push_back(v);
            const size_t sv = static_cast<size_t>(v);
            if (sv != 0u && numel > (std::numeric_limits<size_t>::max() / 4u) / sv)
                throw std::runtime_error("qwen4 edit: tensor shape overflow in " + key);
            numel *= sv;
        }
        const uint8_t* p = raw.data() + data_base + s0;
        std::vector<float> out(numel);
        if (dt == "F32") {
            if (s1 - s0 != numel * 4u) throw std::runtime_error("qwen4 edit: size mismatch for " + key);
            std::memcpy(out.data(), p, numel * 4u);
        } else if (dt == "BF16") {
            if (s1 - s0 != numel * 2u) throw std::runtime_error("qwen4 edit: size mismatch for " + key);
            for (size_t i = 0; i < numel; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, p + i * 2u, 2);
                const uint32_t u = static_cast<uint32_t>(b) << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else if (dt == "F16") {
            if (s1 - s0 != numel * 2u) throw std::runtime_error("qwen4 edit: size mismatch for " + key);
            for (size_t i = 0; i < numel; ++i) {
                __fp16 h = 0;
                std::memcpy(&h, p + i * 2u, 2);
                out[i] = static_cast<float>(h);
            }
        } else {
            throw std::runtime_error("qwen4 edit: unsupported dtype " + dt + " for " + key);
        }
        return out;
    };

    struct ParsedEntry {
        int layer = -1;
        bool is_branch = false;
        uint32_t rank = 0;
        float scale = 0.0f;
        std::vector<float> bt;   // [rank, D]
    };
    std::vector<ParsedEntry> entries;
    uint32_t max_r = 0u;
    const uint32_t D = dims.D;
    const auto& obj = hdr.as_object();
    for (const auto& [k, info] : obj) {
        if (k == "__metadata__" || k.size() < 3u || k.compare(k.size() - 2u, 2u, ".B") != 0) continue;
        const std::string base = k.substr(0, k.size() - 2u);
        auto sit = obj.find(base + ".s");
        if (sit == obj.end()) throw std::runtime_error("qwen4 edit: missing scale tensor " + base + ".s");

        std::string s = base;
        for (const char* pfx : {"model.language_model.", "language_model.model.", "model."}) {
            const size_t pl = std::strlen(pfx);
            if (s.compare(0, pl, pfx) == 0) { s.erase(0, pl); break; }
        }
        if (s.compare(0, 7, "layers.") != 0) throw std::runtime_error("qwen4 edit: unsupported tensor key " + base);
        if (std::isinf(opt.scale)) throw std::invalid_argument("qwen4 edit: scale override must be finite or NaN");
        const size_t dot = s.find('.', 7);
        if (dot == std::string::npos || dot == 7) throw std::runtime_error("qwen4 edit: malformed layer key " + base);
        const std::string li_str = s.substr(7, dot - 7);
        char* li_end = nullptr;
        const long li_val = std::strtol(li_str.c_str(), &li_end, 10);
        if (li_end != li_str.c_str() + li_str.size() || li_val < 0 || li_val >= n_layers)
            throw std::runtime_error("qwen4 edit: layer index out of range in " + base);
        const int li = static_cast<int>(li_val);
        std::string sub = s.substr(dot + 1);
        if (sub.size() > 7u && sub.compare(sub.size() - 7u, 7u, ".weight") == 0) sub.erase(sub.size() - 7u);

        bool is_branch = false;
        if (sub == "linear_attn.out_proj" || sub == "self_attn.o_proj") {
            is_branch = true;
        } else if (sub == "mlp.experts.down_proj" || sub == "mlp.switch_mlp.down_proj" || sub == "mlp.shared_expert.down_proj") {
            is_branch = false;
        } else {
            throw std::runtime_error("qwen4 edit: unsupported output projection target " + sub + " in " + base);
        }

        std::vector<int64_t> bsh, ssh;
        const std::vector<float> bv = read_f32(info, k, bsh);
        const std::vector<float> sv = read_f32(sit->second, base + ".s", ssh);
        if (bsh.size() != 2 || static_cast<uint32_t>(bsh[0]) != D || bsh[1] < 1 || bsh[1] > 32)
            throw std::runtime_error("qwen4 edit: expected B shape [" + std::to_string(D) + ", 1..32] for " + k);
        if (sv.size() != 1u || !std::isfinite(sv[0])) throw std::runtime_error("qwen4 edit: expected scalar finite s for " + base + ".s");
        const uint32_t r = static_cast<uint32_t>(bsh[1]);
        max_r = std::max(max_r, r);
        ParsedEntry pe;
        pe.layer = li;
        pe.is_branch = is_branch;
        pe.rank = r;
        pe.scale = std::isfinite(opt.scale) ? opt.scale : sv[0];
        pe.bt.resize(size_t(r) * D);
        for (uint32_t d = 0; d < D; ++d)
            for (uint32_t j = 0; j < r; ++j)
                pe.bt[size_t(j) * D + d] = bv[size_t(d) * r + j];
        entries.push_back(std::move(pe));
    }
    if (entries.empty()) throw std::runtime_error("qwen4 edit: no *.B / *.s pairs found in " + path);

    edit.br_slot.assign(static_cast<size_t>(n_layers), -1);
    edit.mlp_slot.assign(static_cast<size_t>(n_layers), -1);
    edit.br_s.assign(static_cast<size_t>(n_layers), 0.0f);
    edit.mlp_s.assign(static_cast<size_t>(n_layers), 0.0f);

    std::vector<std::vector<float>> unique_slots;
    auto intern_slot = [&](const ParsedEntry& pe) -> int32_t {
        std::vector<float> padded(size_t(max_r) * D, 0.0f);
        std::memcpy(padded.data(), pe.bt.data(), pe.bt.size() * sizeof(float));
        for (size_t si = 0; si < unique_slots.size(); ++si) {
            float max_d = 0.0f;
            for (size_t i = 0; i < padded.size(); ++i)
                max_d = std::max(max_d, std::fabs(unique_slots[si][i] - padded[i]));
            if (max_d <= 1e-6f) return static_cast<int32_t>(si);
        }
        unique_slots.push_back(std::move(padded));
        return static_cast<int32_t>(unique_slots.size() - 1u);
    };

    for (const ParsedEntry& pe : entries) {
        const int32_t slot = intern_slot(pe);
        const size_t li = static_cast<size_t>(pe.layer);
        int32_t& dst_slot = pe.is_branch ? edit.br_slot[li] : edit.mlp_slot[li];
        float& dst_s = pe.is_branch ? edit.br_s[li] : edit.mlp_s[li];
        if (dst_slot >= 0) {
            if (dst_slot != slot || std::fabs(dst_s - pe.scale) > 1e-5f)
                throw std::runtime_error("qwen4 edit: layer " + std::to_string(pe.layer) +
                                         " routed and shared MLP down_proj edits have different (B, s); runtime output projection requires a shared subspace");
        } else {
            dst_slot = slot;
            dst_s = pe.scale;
        }
    }

    const size_t slot_floats = size_t(max_r) * D;
    const size_t total_bytes = unique_slots.size() * slot_floats * sizeof(float);
    edit.buf_b = [dev newBufferWithLength:std::max<size_t>(total_bytes, 16u) options:MTLResourceStorageModeShared];
    if (edit.buf_b == nil) throw std::runtime_error("qwen4 edit: failed to allocate Metal buffer");
    float* dst = static_cast<float*>([(id<MTLBuffer>)edit.buf_b contents]);
    for (size_t si = 0; si < unique_slots.size(); ++si)
        std::memcpy(dst + si * slot_floats, unique_slots[si].data(), slot_floats * sizeof(float));

    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lib == nil) throw std::runtime_error("qwen4 edit: embedded tfc_linear_m30.metallib unavailable");
        edit.pso = q4m::make_pipeline(dev, lib, "tfc_proj_edit", /*imm_mask=*/0x2u);
    }

    edit.on = true;
    edit.rank = max_r;
    edit.n_slots = static_cast<uint32_t>(unique_slots.size());
    edit.n_br_layers = 0;
    edit.n_mlp_layers = 0;
    float mn = std::numeric_limits<float>::infinity(), mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_layers; ++i) {
        if (edit.br_slot[static_cast<size_t>(i)] >= 0) {
            ++edit.n_br_layers;
            mn = std::min(mn, edit.br_s[static_cast<size_t>(i)]);
            mx = std::max(mx, edit.br_s[static_cast<size_t>(i)]);
        }
        if (edit.mlp_slot[static_cast<size_t>(i)] >= 0) {
            ++edit.n_mlp_layers;
            mn = std::min(mn, edit.mlp_s[static_cast<size_t>(i)]);
            mx = std::max(mx, edit.mlp_s[static_cast<size_t>(i)]);
        }
    }
    edit.min_s = std::isfinite(mn) ? mn : 0.0f;
    edit.max_s = std::isfinite(mx) ? mx : 0.0f;

    uint64_t fp = 14695981039346656037ull;
    auto hash_bytes = [&](const void* ptr, size_t n) {
        const auto* u = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) fp = (fp ^ u[i]) * 1099511628211ull;
    };
    hash_bytes(dst, total_bytes);
    hash_bytes(edit.br_slot.data(), edit.br_slot.size() * sizeof(int32_t));
    hash_bytes(edit.br_s.data(), edit.br_s.size() * sizeof(float));
    hash_bytes(edit.mlp_slot.data(), edit.mlp_slot.size() * sizeof(int32_t));
    hash_bytes(edit.mlp_s.data(), edit.mlp_s.size() * sizeof(float));
    edit.fingerprint = fp;

    std::fprintf(stderr, "[qwen4] Runtime edit loaded from %s: %u branch + %u MLP layers (%u unique rank-%u bases, %.1f KiB, s=%.2f%s)\n",
                 path.c_str(), edit.n_br_layers, edit.n_mlp_layers, edit.n_slots, edit.rank, total_bytes / 1024.0,
                 edit.max_s, (std::fabs(edit.max_s - edit.min_s) > 1e-4f) ? " (varied)" : "");
}



// ------------------------------------------------------------------------------------------------ DFlash 2 drafter
void Qwen4Model::Impl::load_dflash(const std::string& model_dir, const std::string& dflash_dir) {
    if (dflash_dir.empty() || dflash_dir == "off" || dflash_dir == "none") return;
    const std::string dir = (dflash_dir == "auto") ? Qwen4Model::find_dflash(model_dir) : dflash_dir;
    if (dir.empty()) return;
    try {
        df.engine = std::make_unique<DFlashEngine>(ctx, dir);
        if (!df.engine->ready()) throw std::runtime_error("failed to initialize DFlash 2 engine");
        const DFlashConfig& c = df.engine->config();
        if (static_cast<uint32_t>(c.hidden_size) != dims.D || static_cast<uint32_t>(c.vocab_size) != lm_head.out)
            throw std::runtime_error("DFlash 2 hidden_size/vocab_size mismatch with Qwen4 target model");
        if (c.block_size < 2 || c.block_size > 8)
            throw std::runtime_error("unsupported DFlash 2 block_size " + std::to_string(c.block_size));
        if (c.head_dim != 128 || c.num_heads <= 0 || c.num_kv_heads <= 0 || (c.num_heads % c.num_kv_heads) != 0)
            throw std::runtime_error("unsupported DFlash 2 attention head geometry");
        if (c.conv_kernel_size != 2 || c.conv_group_size <= 0 || (c.hidden_size % c.conv_group_size) != 0)
            throw std::runtime_error("unsupported DFlash 2 conv geometry");
        for (int tid : c.target_layer_ids) {
            if (tid < 0 || tid >= static_cast<int>(layers.size()))
                throw std::runtime_error("DFlash 2 target_layer_id " + std::to_string(tid) + " out of range");
        }
        if (df.engine->fc().out_dim != dims.D ||
            df.engine->fc().in_dim != static_cast<uint32_t>(c.target_layer_ids.size()) * dims.D)
            throw std::runtime_error("DFlash 2 fc.weight shape mismatch");
        df.on = true;
        std::fprintf(stderr, "[qwen4] DFlash 2 loaded from %s: %d layers, block=%d, causal=%d, top_k=%d, taps=[",
                     dir.c_str(), c.num_layers, c.block_size, c.is_causal ? 1 : 0, c.selector_top_k);
        for (size_t i = 0; i < c.target_layer_ids.size(); ++i)
            std::fprintf(stderr, "%s%d", i ? "," : "", c.target_layer_ids[i]);
        std::fprintf(stderr, "]\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[qwen4] Warning: DFlash 2 disabled (%s)\n", e.what());
        df.engine.reset();
        df.on = false;
    }
}

void Qwen4Model::Impl::init_dflash_runtime(id<MTLDevice> dev, int n_gdn, int vocab) {
    const DFlashConfig& c = df.engine->config();
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: DFlash buffer allocation failed");
        return b;
    };
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t I_df = static_cast<uint32_t>(c.intermediate_size);
    const uint32_t Hq = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t B = static_cast<uint32_t>(c.block_size);
    const uint32_t P = B - 1u;
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const uint32_t n_tgt = static_cast<uint32_t>(c.target_layer_ids.size());
    const uint32_t g_dyn = 2u * static_cast<uint32_t>(c.conv_kernel_size) * (H / static_cast<uint32_t>(c.conv_group_size));

    df.sel_top_k = std::clamp<uint32_t>(static_cast<uint32_t>(c.selector_top_k), 1u, 32u);
    df.cap_rows = std::max<uint32_t>(dims.max_rows, win);

    df.pso = df.engine->build_pipelines(ctx, lm_head.w, lm_head.s, lm_head.b, df.sel_top_k, lm_head.scheme_code());
    df.fc_sk = df.pso.fc_sk;
    df.down_sk = df.pso.down_sk;

    auto a16 = [](const DFlashQ4Weight& w) {
        return (w.w.offset & 15u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u && (w.in_dim & 31u) == 0u;
    };
    bool dn_a16 = true, kv_a16 = true, sw_a16 = true;
    const bool fc_a16 = a16(df.engine->fc());
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = df.engine->layer(l);
        dn_a16 = dn_a16 && a16(dl.down_proj);
        kv_a16 = kv_a16 && a16(dl.k_proj) && a16(dl.v_proj);
        sw_a16 = sw_a16 && a16(dl.gate_proj) && a16(dl.up_proj);
    }

    const uint32_t fc_roles = (1u << mi::LIN1_ST) | (1u << mi::LIN1_P) | (1u << mi::LIN2_ST) | (1u << mi::LIN3_ST) |
                              (1u << mi::LIN8_ST) | (1u << mi::LIN8_P) | (1u << mi::LIN8_P8) |
                              (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    const uint32_t dn_roles = (1u << mi::LIN8_ST) | (1u << mi::LIN8_P) | (1u << mi::LIN8_P8);
    const uint32_t kv_roles = (1u << mi::LIN1_ST) | (1u << mi::LIN2_ST) | (1u << mi::LIN3_ST) | (1u << mi::LIN8_ST) |
                              (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);

    @autoreleasepool {
        id<MTLLibrary> lib_lin = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lib_lin == nil) throw std::runtime_error("qwen4: embedded tfc_linear_m30.metallib unavailable for DFlash");
        const mi::TfcLinearArgs swa = mi::swiglu_tfc_args(sw_a16 ? mi::SW8_A16 : mi::SW8_U, I_df, H);
        df.pso_sw8 = q4m::make_tfc_pipeline(dev, lib_lin, swa.fn, swa.u32, swa.b, 0x3Fu, true);
        auto load_lin = [&](__strong id* dst, uint32_t N, uint32_t K, bool al, uint32_t roles) {
            std::string why;
            if (!mi::linear_supported(N, K, &why)) throw std::runtime_error("qwen4 DFlash: " + why);
            for (int r = 0; r < mi::LIN_COUNT; ++r) {
                if ((roles >> r) & 1u) {
                    const mi::TfcLinearArgs a = mi::linear_tfc_args(r, N, K, al);
                    dst[r] = q4m::make_tfc_pipeline(dev, lib_lin, a.fn, a.u32, a.b, 0x7u, true);
                }
            }
        };
        load_lin(df.pso_fc, H, n_tgt * H, fc_a16, fc_roles);
        load_lin(df.pso_dn, H, I_df, dn_a16, dn_roles);
        load_lin(df.pso_kv, Hkv * Dh, H, kv_a16, kv_roles);
        if (df.engine->has_tiled_mlp() && (I_df % 32u) == 0u && (H % 64u) == 0u && (I_df % 64u) == 0u) {
            df.pso_sw8_t576 = q4m::make_tfc_pipeline(
                dev, lib_lin, "tfc_sw_t576_nb1", {{mi::fc::FC_DIM_N, I_df}, {mi::fc::FC_DIM_K, H}}, {}, 0x1u, true);
            df.pso_dn_t288_p = q4m::make_tfc_pipeline(
                dev, lib_lin, "tfc_lin_t288_nb1_part",
                {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I_df}, {mi::fc::FC_SPLIT_K, df.down_sk}}, {}, 0x1u, true);
            if ((n_tgt * H) % 64u == 0u) {
                df.pso_fc_t288_p1 = q4m::make_tfc_pipeline(
                    dev, lib_lin, "tfc_lin_t288_gemv1_part",
                    {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, n_tgt * H}, {mi::fc::FC_SPLIT_K, 2u}}, {}, 0x1u, true);
                df.pso_fc_t288_p = q4m::make_tfc_pipeline(
                    dev, lib_lin, "tfc_lin_t288_nb1_part",
                    {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, n_tgt * H}, {mi::fc::FC_SPLIT_K, df.fc_sk}}, {}, 0x1u, true);
            }
        }
    }

    // Shared verify state (reuses mtp.gv / mtp.vlogits / mtp.vargmax with the GDN verify tape).
    for (int j = 0; j < n_gdn; ++j) mtp.gv.push_back(br.new_gdn_verify());
    mtp.vlogits = buf(size_t(q4m::Branches::kVerifyRows) * vocab * 4u, false);
    mtp.vargmax = buf(size_t(q4m::Branches::kVerifyRows) * 4u, true);
    init_verify_compact();
    df.dyn.init_priors(static_cast<int>(exec_steps.size()), static_cast<int>(layers.size()));

    const size_t ring_sz = size_t(Hkv) * win * Dh * sizeof(uint16_t);
    df.k_cache.resize(static_cast<size_t>(c.num_layers), nil);
    df.v_cache.resize(static_cast<size_t>(c.num_layers), nil);
    for (int l = 0; l < c.num_layers; ++l) {
        df.k_cache[static_cast<size_t>(l)] = buf(ring_sz, false);
        df.v_cache[static_cast<size_t>(l)] = buf(ring_sz, false);
    }
    const size_t max_chunks = std::max<size_t>(256u, q4m::ceil_div(static_cast<uint32_t>(vocab), 2048u));
    const size_t kv_chunk_bytes = size_t(Df::kCtxChunk) * Hkv * Dh * sizeof(float);
    const uint32_t max_sk = std::max({2u, df.fc_sk, df.down_sk});
    df.buf_capture     = buf(size_t(df.cap_rows) * n_tgt * H * sizeof(uint16_t), false);
    df.buf_h           = buf(size_t(B) * H * sizeof(float), true);
    df.buf_x           = buf(size_t(std::max(Df::kCtxChunk, B)) * H * sizeof(uint16_t), false);
    df.buf_x2          = buf(size_t(B) * H * sizeof(uint16_t), false);
    df.buf_dyn         = buf(size_t(B) * g_dyn * sizeof(float), false);
    df.buf_o           = buf(std::max<size_t>(size_t(B) * H * sizeof(float), DFlashEngine::part_sq_bytes(B, H)), false);
    df.buf_q           = buf(std::max<size_t>(size_t(Df::kCtxChunk) * H * sizeof(float), size_t(B) * Hq * Dh * sizeof(float)), false);
    df.buf_k           = buf(std::max<size_t>(size_t(c.num_layers) * kv_chunk_bytes, size_t(B) * Hkv * Dh * sizeof(float)), false);
    df.buf_v           = buf(std::max<size_t>(size_t(c.num_layers) * kv_chunk_bytes, size_t(B) * Hkv * Dh * sizeof(float)), false);
    df.buf_q_h         = buf(size_t(Hq) * 8u * Dh * sizeof(uint16_t), false);
    df.buf_kn          = buf(size_t(Hkv) * B * Dh * sizeof(uint16_t), false);
    df.buf_vn          = buf(size_t(Hkv) * B * Dh * sizeof(uint16_t), false);
    df.buf_attn_out    = buf(size_t(B) * Hq * Dh * sizeof(uint16_t), false);
    df.buf_split_o     = buf(size_t(Df::kMaxSplitSlots) * Dh * sizeof(uint16_t), false);
    df.buf_split_lse   = buf(size_t(Df::kMaxSplitSlots) * sizeof(float), false);
    df.buf_mlp_mid     = buf(size_t(B) * I_df * sizeof(uint16_t), false);
    df.buf_sk_part     = buf(size_t(max_sk) * std::max<size_t>(B, 8u) * H * sizeof(float), false);
    df.buf_topk_part   = buf(size_t(P) * max_chunks * df.sel_top_k * sizeof(LogitCand), false);
    df.buf_topk_out    = buf(size_t(P) * df.sel_top_k * sizeof(LogitCand), true);
    df.buf_sel_h       = buf(size_t(P) * static_cast<size_t>(c.selector_rank) * sizeof(uint16_t), true);
    df.buf_draft_ids   = buf(size_t(B) * sizeof(int), true);
    df.buf_draft_dists = buf(size_t(P) * sizeof(DraftDist), true);
    df.buf_dummy       = buf(std::max<size_t>(256u, sizeof(DraftDist)), false);
    df.mask_embed.resize(H);
    {
        const int mid = c.mask_token_id;
        embed.gather_f32(&mid, 1, df.mask_embed.data());
    }

    // Adaptive draft vocabulary: exact Q4 MMA over small_vocab (98,304 + special tokens) for 100% top-16 recall,
    // switching to 1-bit BitScreen for full-vocab (248k) multilingual contexts (-0.4 ms/round). Target verify always uses full vocab.
    const char* df_head_env = std::getenv("MOMETAL_QWEN4_DF_HEAD");
    if (df_head_env != nullptr && std::string(df_head_env) == "q4") df.bs_mode = 0;
    else if (df_head_env != nullptr && std::string(df_head_env) == "bs") df.bs_mode = 2;
    else df.bs_mode = 1;
    df.bs = (df.bs_mode != 0) && vocab >= 4096 && H % 64u == 0u && H <= 8192u && P >= 1u && P <= 8u;
    df.normal_vocab = std::min<uint32_t>(static_cast<uint32_t>(vocab), 248000u);
    df.small_vocab = std::min<uint32_t>(98304u, df.normal_vocab);
    df.bs_vocab = static_cast<uint32_t>(vocab) / 2048u * 2048u;
    df.bs_small = (df.bs_mode == 2) ? std::min<uint32_t>(98304u, df.bs_vocab) : 0u;
    if (const char* ev = std::getenv("MOMETAL_QWEN4_DF_VOCAB")) {
        const uint32_t req = static_cast<uint32_t>(std::strtoul(ev, nullptr, 10));
        df.small_vocab = (req == 0u || req >= static_cast<uint32_t>(vocab)) ? 0u : (req & ~31u);
        if (df.bs_mode == 2)
            df.bs_small = (req == 0u || req >= df.bs_vocab) ? 0u : std::max<uint32_t>(req / 2048u * 2048u, 4096u);
    }
    if (df.small_vocab >= static_cast<uint32_t>(vocab)) df.small_vocab = 0u;
    if (df.bs_small >= df.bs_vocab) df.bs_small = 0u;
    if (df.bs_mode != 2 && df.small_vocab != 0u) {
        df.buf_row_map = buf(size_t(df.small_vocab + 256u) * sizeof(uint32_t), true);
    }
    if (df.bs) {
        mi::spec::BitScreenHead::InitOptions bso{};
        bso.hidden_size = H;
        bso.bs_vocab = df.bs_vocab;
        bso.bs_small = df.bs_small;
        bso.max_batch_p = P;
        bso.need_topk = true;
        bso.p_mask = 1u << (P - 1u);
        bso.lm_qscheme = lm_head.scheme_code();
        df.bs_head.init(ctx, lm_head.w.buffer, lm_head.w.offset,
                        lm_head.s.buffer, lm_head.s.offset,
                        lm_head.b.buffer, lm_head.b.offset, bso);
    }
}

void Qwen4Model::Impl::init_verify_compact() {
    if (compactor.ready()) return;
    compactor.init(ctx, static_cast<uint32_t>(info.vocab_size), q4m::Branches::kVerifyRows, Mtp::kMaxVerifyCands);
}



// ------------------------------------------------------------------------------------------------ multi-token prediction
void Qwen4Model::Impl::load_mtp(const std::string& model_dir, const std::string& mtp_dir, int depth) {
    namespace fs = std::filesystem;
    std::string dir = mtp_dir;
    if (dir.empty() || dir == "off" || dir == "none") return;
    if (dir == "auto") {
        dir = Qwen4Model::find_mtp(model_dir);
        if (dir.empty()) return;
    }
    Mtp& T = mtp;
    if (fs::is_directory(dir)) {
        std::error_code ec_idx;
        if (fs::is_regular_file(dir + "/model.safetensors.index.json", ec_idx) && !ec_idx) {
            T.store.load_dir_only(ctx.device(), dir, {"mtp.", "model.mtp."}, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
        } else {
            bool any = false;
            for (const auto& entry : fs::directory_iterator(dir))
                if (entry.path().extension() == ".safetensors") {
                    T.store.load_file(ctx.device(), entry.path().string(), /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
                    any = true;
                }
            if (!any) throw std::runtime_error("qwen4: no .safetensors file in the MTP directory " + dir);
        }
    } else {
        T.store.load_file(ctx.device(), dir, /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
    }
    normalize_qwen4_mtp_vlm_weights((id<MTLDevice>)ctx.device(), T.store, qcfg, dims);
    if (!T.store.has("mtp.fc_embedding.weight"))
        throw std::runtime_error("qwen4: " + dir + " holds no mtp.fc_embedding (a Qwen4 MTP head is expected)");
    const uint32_t D = dims.D, HC = dims.HC;
    T.fc_e = q4m::load_q4w(T.store, "mtp.fc_embedding", &qcfg, D);
    T.fc_h = q4m::load_q4w(T.store, "mtp.fc_hidden", &qcfg, D);
    T.w_e = T.store.get("mtp.pre_fc_norm_embedding.weight");
    T.w_h = T.store.get("mtp.pre_fc_norm_hidden.weight");
    if (T.fc_e.out != D || T.fc_e.in != D || T.fc_h.out != D || T.fc_h.in != D || T.w_e.dtype != DType::BF16 ||
        T.w_h.dtype != DType::BF16 || T.w_e.numel() != int64_t(D) || T.w_h.numel() != int64_t(HC) * D)
        throw std::runtime_error("qwen4: MTP fc_embedding / fc_hidden / pre_fc norms do not match hidden_size and hc_count");
    T.attn_hc = q4m::load_hc(T.store, "mtp.layers.0.attn_hyper_connection", &qcfg, dims.R);
    T.mlp_hc = q4m::load_hc(T.store, "mtp.layers.0.mlp_hyper_connection", &qcfg, dims.R);
    T.final_hc = q4m::load_hc(T.store, "mtp.hyper_connection_mixer", &qcfg, dims.R);
    T.at = q4m::load_attn(T.store, "mtp.layers.0.self_attn", &qcfg, &bd);
    if (bd.qsa && T.store.has("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"))   // past 2048 tokens: sparse, as the main model
        T.at.idx = q4m::load_qsa(T.store, "mtp.layers.0.self_attn.indexer", bd.qsa_dims, &qcfg);
    T.moe = q4m::load_moe(T.store, "mtp.layers.0.mlp", &qcfg);
    // The token embedding table on the GPU (pages of the model's own shard, no copy) for the rows whose token the GPU
    // chose.
    T.estore.load_dir_only(ctx.device(), model_dir, {"model.embed_tokens.", "language_model.model.embed_tokens."},
                           /*prefetch_now=*/false, /*allow_unaligned_q4=*/true);
    if (T.estore.has("language_model.model.embed_tokens.weight")) T.estore.strip_key_prefix("language_model.");
    T.emb = q4m::load_q4w(T.estore, "model.embed_tokens", &qcfg, D);
    if (T.emb.in != D) throw std::runtime_error("qwen4: model.embed_tokens is not [vocab, hidden_size]");
    T.depth = depth > 0 ? depth : 1;   // one draft per round: as fast as two (tau2 0.7-0.9) on the 4 greedy prompts, simpler
    if (const char* e = std::getenv("MOMETAL_QWEN4_MTP_TAU")) T.tau = std::strtof(e, nullptr);
    if (T.tau <= 0.0f) T.tau2 = 0.0f;
    if (const char* e = std::getenv("MOMETAL_QWEN4_MTP_TAU2")) T.tau2 = std::strtof(e, nullptr);
    T.on = true;
    std::fprintf(stderr, "[qwen4] MTP head loaded from %s: %d draft tokens per round\n", dir.c_str(), T.depth);
}

// The commit of the last verify call: the recurrent layers advanced by the kept rows, the PLE conv state recomputed for
// them.


std::string Qwen4Model::mtp_cache_dir(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    const fs::path p(m);
    std::string name = p.filename().string();
    // A hub snapshot: .../models--<org>--<name>/snapshots/<revision>
    if (p.has_parent_path() && p.parent_path().filename() == "snapshots") {
        const std::string repo = p.parent_path().parent_path().filename().string();
        const size_t k = repo.rfind("--");
        if (repo.rfind("models--", 0) == 0 && k != std::string::npos) name = repo.substr(k + 2);
    }
    const char* home = std::getenv("HOME");
    if (home == nullptr || name.empty()) return "";
    return std::string(home) + "/.cache/mometal/mtp/" + name;
}

std::string Qwen4Model::find_mtp(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    if (fs::is_regular_file(m + "/model-mtp.safetensors", ec)) return m + "/model-mtp.safetensors";
    if (fs::is_directory(m + "-mtp", ec)) return m + "-mtp";
    const std::string c = mtp_cache_dir(model_dir);
    if (!c.empty() && fs::is_regular_file(c + "/model-mtp.safetensors", ec)) return c;
    if (fs::is_regular_file(m + "/model.safetensors.index.json", ec) && !ec) {
        try {
            const Json idx = parse_json(read_file_to_string(m + "/model.safetensors.index.json"));
            if (idx.is_object() && idx.contains("weight_map") && idx["weight_map"].is_object()) {
                const auto& wm = idx["weight_map"].as_object();
                if (wm.count("mtp.fc_embedding.weight") > 0 || wm.count("model.mtp.fc_embedding.weight") > 0) return m;
            }
        } catch (...) {}
    }
    return "";
}

std::string Qwen4Model::find_dflash(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto is_valid = [&](const fs::path& dir) -> bool {
        if (!fs::is_directory(dir, ec) || ec) return false;
        const fs::path cfg_p = dir / "config.json";
        if (!fs::is_regular_file(cfg_p, ec) || ec) return false;
        bool has_st = false;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.path().extension() == ".safetensors") { has_st = true; break; }
        }
        if (!has_st) return false;
        try {
            const Json j = parse_json(read_file_to_string(cfg_p.string()));
            if (!j.is_object()) return false;
            const Json& mc = (j.contains("model_config") && j["model_config"].is_object()) ? j["model_config"] : j;
            const int h = static_cast<int>(mc.contains("hidden_size") && mc["hidden_size"].is_number()
                                               ? mc["hidden_size"].as_int(0)
                                               : (j.contains("hidden_size") && j["hidden_size"].is_number() ? j["hidden_size"].as_int(0) : 0));
            if (h != 2048) return false;
            return j.contains("dflash_config") || j.contains("target_layer_ids") || mc.contains("target_layer_ids");
        } catch (...) {
            return false;
        }
    };
    auto newest_snapshot = [&](const fs::path& snap_root) -> std::string {
        if (!fs::is_directory(snap_root, ec) || ec) return "";
        std::vector<std::pair<fs::file_time_type, fs::path>> cands;
        for (const auto& e : fs::directory_iterator(snap_root, ec)) {
            if (ec) break;
            if (is_valid(e.path())) {
                std::error_code tec;
                auto t = fs::last_write_time(e.path(), tec);
                cands.push_back({tec ? fs::file_time_type::min() : t, e.path()});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        return cands.empty() ? "" : cands.front().second.string();
    };
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    if (is_valid(fs::path(m) / "dflash")) return (fs::path(m) / "dflash").string();
    if (is_valid(fs::path(m + "-dflash"))) return m + "-dflash";
    if (const char* home = std::getenv("HOME")) {
        const fs::path h(home);
        for (const fs::path& p : {h / "models" / "Qwen4-35B-A3B-Dflash2",
                                  h / "models" / "Qwen4-35B-A3B-DFlash2"}) {
            if (is_valid(p)) return p.string();
        }
        const std::string snap = newest_snapshot(h / ".cache" / "huggingface" / "hub" / "models--RadixArk--Qwen4-35B-A3B-Dflash2" / "snapshots");
        if (!snap.empty()) return snap;
    }
    return "";
}

std::string Qwen4Model::find_loop(const std::string& model_dir, int desired_depth) {
    return q4m::LoopAdapter::find_loop(model_dir, desired_depth);
}

int Qwen4Model::loop_passes() const { return impl_->loop.active() ? impl_->loop.config().num_passes : 1; }

bool Qwen4Model::has_mtp() const { return impl_->mtp.on || impl_->df.on; }
bool Qwen4Model::has_dflash() const { return impl_->df.on; }
spec::SpecCapabilities Qwen4Model::spec_capabilities() const {
    return spec::SpecCapabilities::qwen4_moe(impl_->df.on, impl_->mtp.on);
}
int Qwen4Model::mtp_depth() const {
    if (impl_->df.on && impl_->df.engine) return impl_->df.engine->config().block_size - 1;
    return impl_->mtp.on ? impl_->mtp.depth : 0;
}
void Qwen4Model::set_max_spec_tokens(int max_tokens) { impl_->mtp.max_spec = max_tokens; }
void Qwen4Model::add_suffix_corpus(const int* tokens, int n_tokens) { impl_->suffix.add_repo_doc(tokens, n_tokens); }
bool Qwen4Model::ane_prefill() const { return impl_->ane != nullptr; }



} // namespace mi
