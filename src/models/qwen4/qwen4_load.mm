#include "qwen4_impl.hpp"
#include "ane_builder.hpp"
#include "ane_policy.hpp"

#include <mach-o/dyld.h>

namespace mi {

namespace {

// Normalizes mlx-vlm Qwen4 checkpoints in-memory so downstream loaders see the standard mlx-lm layout:
//  1) Strips the "language_model." prefix.
//  2) Concatenates separate block_inject_weight.{weight,scales,biases} onto input_mix_weight_down.
//  3) Folds +1.0 into Gemma-style RMSNorm weights (all norms except linear_attn.norm) when block_inject_weight was unfused.
//  4) Dequantizes quantized mlp.gate routers (e.g. 8-bit g64) to BF16 and re-packs 8-bit mlp.shared_expert_gate to Q4_g64.
void normalize_qwen4_vlm_weights(id<MTLDevice> dev, SafetensorsStore& store, int n_layers, const std::vector<bool>& is_attn,
                                 const std::vector<int>& ple_layers) {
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
    auto read_sb = [&](const TensorView& tv, size_t idx) -> float {
        if (tv.dtype == DType::BF16) {
            uint16_t b = 0;
            std::memcpy(&b, tv.host_ptr + idx * 2u, 2);
            return bf16_to_f32(b);
        }
        if (tv.dtype == DType::F16) {
            __fp16 h = 0;
            std::memcpy(&h, tv.host_ptr + idx * 2u, 2);
            return static_cast<float>(h);
        }
        float v = 0.0f;
        std::memcpy(&v, tv.host_ptr + idx * 4u, 4);
        return v;
    };
    auto dequant_affine_g64 = [&](const TensorView& w, const TensorView& s, const TensorView& b,
                                  std::vector<float>& out, uint32_t& rows, uint32_t& cols) {
        if (w.dtype != DType::U32 || w.shape.size() != 2 || s.shape.size() != 2 || b.shape != s.shape || s.shape[0] != w.shape[0])
            throw std::runtime_error("qwen4: unsupported quantized router tensor shape/dtype");
        rows = static_cast<uint32_t>(w.shape[0]);
        const uint32_t groups = static_cast<uint32_t>(s.shape[1]);
        const uint32_t w_words = static_cast<uint32_t>(w.shape[1]);
        cols = groups * 64u;
        if (cols == 0 || (w_words * 32u) % cols != 0) throw std::runtime_error("qwen4: quantized router width mismatch");
        const uint32_t bits = (w_words * 32u) / cols;
        if (bits != 8u && bits != 4u) throw std::runtime_error("qwen4: unsupported router quantization bits " + std::to_string(bits));
        const uint32_t per_word = 32u / bits;
        const uint32_t mask = (1u << bits) - 1u;
        const uint32_t words_per_g = 64u / per_word;
        out.resize(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* wr = w.host_ptr + static_cast<size_t>(r) * w_words * 4u;
            float* dst = out.data() + static_cast<size_t>(r) * cols;
            for (uint32_t g = 0; g < groups; ++g) {
                const float sc = read_sb(s, static_cast<size_t>(r) * groups + g);
                const float bi = read_sb(b, static_cast<size_t>(r) * groups + g);
                for (uint32_t wi = 0; wi < words_per_g; ++wi) {
                    uint32_t word = 0;
                    std::memcpy(&word, wr + (static_cast<size_t>(g) * words_per_g + wi) * 4u, 4);
                    for (uint32_t k = 0; k < per_word; ++k) {
                        const uint32_t q = (word >> (k * bits)) & mask;
                        dst[g * 64u + wi * per_word + k] = static_cast<float>(q) * sc + bi;
                    }
                }
            }
        }
    };

    int fused_hc = 0, folded_norms = 0, deq_gates = 0, req_sh = 0;
    for (int i = 0; i < n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i);
        for (const char* sub : {".attn_hyper_connection", ".mlp_hyper_connection"}) {
            const std::string hc = p + sub;
            if (!store.has(hc + ".block_inject_weight.weight")) continue;
            for (const char* sfx : {".weight", ".scales", ".biases"}) {
                const TensorView dn = store.get(hc + ".input_mix_weight_down" + sfx);
                const TensorView ij = store.get(hc + ".block_inject_weight" + sfx);
                if (dn.dtype != ij.dtype || dn.shape.size() != 2 || ij.shape.size() != 2 || dn.shape[1] != ij.shape[1])
                    throw std::runtime_error("qwen4: " + hc + " input_mix_weight_down and block_inject_weight shape/dtype mismatch");
                std::vector<uint8_t> cat(dn.nbytes + ij.nbytes);
                std::memcpy(cat.data(), dn.host_ptr, dn.nbytes);
                std::memcpy(cat.data() + dn.nbytes, ij.host_ptr, ij.nbytes);
                store.add_owned_tensor(dev, hc + ".input_mix_weight_down" + sfx, dn.dtype, {dn.shape[0] + ij.shape[0], dn.shape[1]},
                                       cat.data(), cat.size());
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
            dequant_affine_g64(store.get(gpre + ".weight"), store.get(gpre + ".scales"), store.get(gpre + ".biases"), f32, rows, cols);
            std::vector<uint16_t> bf16(f32.size());
            for (size_t j = 0; j < f32.size(); ++j) bf16[j] = f32_to_bf16(f32[j]);
            store.add_owned_tensor(dev, gpre + ".weight", DType::BF16, {rows, cols}, bf16.data(), bf16.size() * 2u);
            ++deq_gates;
        }
        const std::string spre = p + ".mlp.shared_expert_gate";
        if (store.has(spre + ".scales")) {
            const TensorView sw = store.get(spre + ".weight"), ss = store.get(spre + ".scales"), sb = store.get(spre + ".biases");
            if (sw.dtype == DType::U32 && sw.shape.size() == 2 && ss.shape.size() == 2 && sw.shape[1] * 8 != ss.shape[1] * 64) {
                std::vector<float> f32;
                uint32_t rows = 0, cols = 0;
                dequant_affine_g64(sw, ss, sb, f32, rows, cols);
                const uint32_t groups = cols / 64u, words = cols / 8u;
                std::vector<uint32_t> q4w(static_cast<size_t>(rows) * words, 0u);
                std::vector<uint16_t> q4s(static_cast<size_t>(rows) * groups, 0u);
                std::vector<uint16_t> q4b(static_cast<size_t>(rows) * groups, 0u);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t g = 0; g < groups; ++g) {
                        const float* src = f32.data() + static_cast<size_t>(r) * cols + g * 64u;
                        float lo = src[0], hi = src[0];
                        for (uint32_t j = 1; j < 64u; ++j) {
                            lo = std::min(lo, src[j]);
                            hi = std::max(hi, src[j]);
                        }
                        const float sc_raw = (hi > lo) ? ((hi - lo) / 15.0f) : 0.0f;
                        const uint16_t sc_bf = f32_to_bf16(sc_raw), bi_bf = f32_to_bf16(lo);
                        q4s[static_cast<size_t>(r) * groups + g] = sc_bf;
                        q4b[static_cast<size_t>(r) * groups + g] = bi_bf;
                        const float sc_q = bf16_to_f32(sc_bf), bi_q = bf16_to_f32(bi_bf);
                        for (uint32_t wi = 0; wi < 8u; ++wi) {
                            uint32_t word = 0u;
                            for (uint32_t k = 0; k < 8u; ++k) {
                                const float v = src[wi * 8u + k];
                                uint32_t q = 0u;
                                if (sc_q > 0.0f) {
                                    long qi = std::lround((v - bi_q) / sc_q);
                                    q = static_cast<uint32_t>(std::clamp<long>(qi, 0L, 15L));
                                }
                                word |= (q << (4u * k));
                            }
                            q4w[static_cast<size_t>(r) * words + g * 8u + wi] = word;
                        }
                    }
                }
                store.add_owned_tensor(dev, spre + ".weight", DType::U32, {rows, words}, q4w.data(), q4w.size() * 4u);
                store.add_owned_tensor(dev, spre + ".scales", DType::BF16, {rows, groups}, q4s.data(), q4s.size() * 2u);
                store.add_owned_tensor(dev, spre + ".biases", DType::BF16, {rows, groups}, q4b.data(), q4b.size() * 2u);
                ++req_sh;
            }
        }
    }

    if (stripped_vlm || fused_hc > 0 || deq_gates > 0 || req_sh > 0) {
        std::fprintf(stderr, "[qwen4] normalized mlx-vlm layout (prefix=%s, fused_hc=%d, folded_norms=%d, deq_gates=%d, q4_sh_gates=%d)\n",
                     stripped_vlm ? "language_model." : "none", fused_hc, folded_norms, deq_gates, req_sh);
    }
}

std::string resolve_runtime_shader_dir(const char* probe_file) {
    namespace fs = std::filesystem;
    auto has_probe = [&](const std::string& dir) -> bool {
        if (dir.empty()) return false;
        std::error_code ec;
        return fs::is_regular_file(fs::path(dir) / probe_file, ec) && !ec;
    };
    if (auto ov = options::get_string(options::OptionId::ShaderOverrideDir); ov.has_value() && has_probe(*ov)) {
        return *ov;
    }
    if (has_probe("shaders")) return "shaders";
    uint32_t sz = 0u;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0u) {
        std::string exe_buf(sz, '\0');
        if (_NSGetExecutablePath(exe_buf.data(), &sz) == 0) {
            std::error_code ec;
            fs::path exe_p = fs::weakly_canonical(fs::path(exe_buf.c_str()), ec);
            const fs::path exe_d = (ec ? fs::path(exe_buf.c_str()) : exe_p).parent_path();
            for (const fs::path& cand : {exe_d / ".." / "share" / "mometal" / "shaders",
                                         exe_d / "shaders",
                                         exe_d / ".." / "shaders",
                                         exe_d}) {
                const std::string s = cand.lexically_normal().string();
                if (has_probe(s)) return s;
            }
        }
    }
#ifdef MOMETAL_SHADER_DIR
    if (has_probe(MOMETAL_SHADER_DIR)) return std::string(MOMETAL_SHADER_DIR);
#endif
    return "shaders";
}

const char* fast_lmhead_short_name(FastLmHeadMode m) noexcept {
    switch (m) {
        case FastLmHeadMode::SlcQ2: return "slc_q2";
        case FastLmHeadMode::SlcQ4: return "slc_q4";
        case FastLmHeadMode::HqQ2:  return "hq_q2";
        case FastLmHeadMode::HqQ4:  return "hq_q4";
        default:                    return "off";
    }
}

}  // namespace


Qwen4Model::Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len, const Qwen4AneConfig& ane_cfg,
                       const std::string& mtp_dir, int mtp_depth, bool enable_pld, int kv_bits, const std::string& dflash_dir,
                       const q4m::LoopOptions& loop_opt, const q4m::EditOptions& edit_opt,
                       const std::string& dyn_prec_mode, bool dflash_explicit)
    : impl_(std::make_unique<Impl>(ctx)) {
    Impl& I = *impl_;
    I.dyn_prec_mode = parse_dyn_prec_mode(dyn_prec_mode);
    I.qtip_mode = parse_qtip_moe_mode(options::get_string(options::OptionId::QtipMoe).value_or("off"));
    if (I.qtip_mode != QtipMoeMode::Off && I.dyn_prec_mode != DynPrecMode::Off) {
        std::fprintf(stderr, "[qwen4] Warning: --qtip-moe (%s) overrides --dyn-prec (%s); disabling DynPrec MoE\n",
                     qtip_moe_mode_name(I.qtip_mode), dyn_prec_mode_name(I.dyn_prec_mode));
        I.dyn_prec_mode = DynPrecMode::Off;
    }
    if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4)
        throw std::runtime_error("Unsupported --kv-bits value for Qwen4 (expected 16, 8, or 4): " + std::to_string(kv_bits));
    if (!ctx.supports_register_direct_lane()) {
        throw std::runtime_error(
            "qwen4: refusing to run because GPU simdgroup lane-layout probe did not pass (" +
            ctx.lane_probe().detail + ")");
    }
    I.pld_enabled = enable_pld;
    (void)mtp_depth;
    if (!mtp_dir.empty() && mtp_dir != "auto" && mtp_dir != "off" && mtp_dir != "none") {
        throw std::runtime_error(
            "qwen4: --mtp is not supported (legacy 1-layer MTP was retired; use --dflash <dir> for speculative decoding)");
    }
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

    // ---- config.json
    const Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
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
    bd.bkeys_f16 = !options::get_bool(options::OptionId::Qwen4BkeysF32, false);
    // QSA indexer (one key head: indexer_kv_heads 1). Paged KV slabs grow lazily via RadixKvPool up to 1M tokens.
    q4m::QsaDims& qd = bd.qsa_dims;
    qd.D = dm.D;
    qd.IH = static_cast<uint32_t>(cfg_int(tc, "indexer_n_heads", 4));
    qd.ID = static_cast<uint32_t>(cfg_int(tc, "indexer_head_dim", 128));
    qd.compress = static_cast<uint32_t>(cfg_int(tc, "indexer_compress_ratio", 4));
    if (qd.compress == 0 || cfg_int(tc, "indexer_kv_heads", 1) != 1) throw std::runtime_error("qwen4: the QSA indexer needs indexer_kv_heads 1");
    qd.topk = static_cast<uint32_t>(cfg_int(tc, "indexer_budget", 2048) / qd.compress);
    const int64_t max_pos = cfg_int(tc, "max_position_embeddings", static_cast<int64_t>(mi::kMaxRopePosition));
    const int64_t req_ctx = (max_seq_len > 0) ? static_cast<int64_t>(max_seq_len) : static_cast<int64_t>(kDefaultMaxContext);
    if (req_ctx <= 0 || req_ctx > static_cast<int64_t>(mi::kMaxRopePosition)) {
        mi::validate_max_seq_len(max_seq_len, "qwen4");
    }
    I.ctx_limit = static_cast<int>(std::min<int64_t>(req_ctx, std::min<int64_t>(max_pos, static_cast<int64_t>(mi::kMaxRopePosition))));
    mi::validate_max_seq_len(I.ctx_limit, "qwen4");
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
    I.ple_eos_token_id = text_eos;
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

    // Start ANE pack building/loading concurrently with weight mmap, Metal kgen compilation, PLE and MTP setup.
    // Pure-recurrence loop adapters have zero core LoRAs, so existing ANE linear packs cover every looped visit too.
    bool loop_ple_in_core = false;
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        for (int pl : ple_layers)
            if (pl >= lc.core_start && pl < lc.core_end) loop_ple_in_core = true;
        if (loop_ple_in_core) {
            throw std::runtime_error(
                "qwen4: looped execution with PLE layers inside the looped core [" +
                std::to_string(lc.core_start) + ", " + std::to_string(lc.core_end) +
                ") is unsupported (disable --loop or exclude PLE layers from the core)");
        }
    }
    if (options::get_bool(options::OptionId::Qwen4AneUnaligned, false)) {
        I.ane_unaligned.store(true, std::memory_order_relaxed);
    }
    if (!ane_cfg.dir.empty()) {
        const uint32_t out_in = (bd.Hv * bd.Dv == bd.Hq * bd.Dh) ? (bd.Hv * bd.Dv) : 0u;
        const uint32_t ch_bg[q4m::AneProj::PLANES] = {
            dm.D, bd.C() + bd.Hv * bd.Dv, 2u * bd.Hq * bd.Dh + 2u * bd.Hkv * bd.Dh, dm.D, out_in};
        const int max_chunk_bg = static_cast<int>(dm.max_rows);
        I.ane_bg_active = true;
        I.ane_bg_dir = ane_cfg.dir;
        I.ane_min = (ane_cfg.min_tokens >= 2) ? ane_cfg.min_tokens : 0;
        Impl* Ip = &I;
        I.ane_bg_thread = std::thread([dev, ane_cfg, is_attn, ch_bg, max_chunk_bg, Ip]() {
            @autoreleasepool {
                try {
                    @try {
                        do {
                            auto detect_dir_fmt = [&](const std::string& d) -> std::string {
                                if (auto env_fmt = options::get_string(options::OptionId::Qwen4AneFormat);
                                    env_fmt.has_value() && is_ane_linear_format(*env_fmt)) {
                                    NSString* p = [NSString stringWithUTF8String:(d + "/L0_in_" + *env_fmt + ".mlmodelc").c_str()];
                                    if ([[NSFileManager defaultManager] fileExistsAtPath:p]) return *env_fmt;
                                }
                                const bool prefer_w8a8 = is_h16_or_newer_ane_arch(detect_ane_arch());
                                const char* fmts_h16[3] = {"w8a8", "f16", "i8"};
                                const char* fmts_old[3] = {"f16", "w8a8", "i8"};
                                for (const char* f : (prefer_w8a8 ? fmts_h16 : fmts_old)) {
                                    NSString* p = [NSString stringWithUTF8String:(d + "/L0_in_" + f + ".mlmodelc").c_str()];
                                    if ([[NSFileManager defaultManager] fileExistsAtPath:p]) return f;
                                }
                                return {};
                            };
                            std::string fmt = (ane_cfg.format == "auto") ? std::string{} : ane_cfg.format;
                            if (fmt.empty()) {
                                fmt = detect_dir_fmt(ane_cfg.dir);
                                if (fmt.empty()) {
                                    if (auto env_fmt = options::get_string(options::OptionId::Qwen4AneFormat);
                                        env_fmt.has_value() && !env_fmt->empty()) {
                                        fmt = *env_fmt;
                                    }
                                }
                            }
                            bool verified_ok = ane_cfg.verified;
                            if (!verified_ok && !ane_cfg.model_dir_for_build.empty()) {
                                if (Ip->ane_bg_cancel.load(std::memory_order_relaxed)) {
                                    Ip->ane_bg_err = "cancelled";
                                    break;
                                }
                                AneLinearBuildOptions lo;
                                lo.model_dir = ane_cfg.model_dir_for_build;
                                lo.out_dir = ane_cfg.dir;
                                lo.format = fmt.empty() ? (is_h16_or_newer_ane_arch(detect_ane_arch()) ? "w8a8" : "f16") : fmt;
                                lo.rows = ane_cfg.build_rows;
                                lo.packs = qwen4_ane_linear_packs(ane_cfg.model_dir_for_build);
                                lo.cancel = &Ip->ane_bg_cancel;
                                std::string why;
                                verified_ok = verify_ane_linear_packs(lo, ane_cfg.dir, &why);
                                if (!verified_ok) {
                                    if (!ane_cfg.auto_build) throw std::runtime_error(why.empty() ? "ANE packs invalid" : why);
                                    if (Ip->ane_bg_cancel.load(std::memory_order_relaxed)) {
                                        Ip->ane_bg_err = "cancelled";
                                        break;
                                    }
                                    const AneBuildResult br = build_ane_linear_packs(lo);
                                    if (!br.ok) throw std::runtime_error(br.error.empty() ? "background ANE build failed" : br.error);
                                    verified_ok = true;
                                }
                                fmt = lo.format;
                            }
                            if (Ip->ane_bg_cancel.load(std::memory_order_relaxed)) {
                                Ip->ane_bg_err = "cancelled";
                                break;
                            }
                            if (fmt.empty()) fmt = detect_dir_fmt(ane_cfg.dir);
                            if (fmt.empty()) throw std::runtime_error("no L0_in_<format>.mlmodelc in " + ane_cfg.dir);
                            Ip->ane_bg_fmt = fmt;
                            Ip->ane_bg_staged = std::make_unique<q4m::AneProj>(
                                dev, ane_cfg.dir, fmt, is_attn, ch_bg, max_chunk_bg, verified_ok, &Ip->ane_bg_cancel);
                        } while (false);
                    } @catch (NSException* ex) {
                        std::string msg = "ObjC exception";
                        if (ex != nil) {
                            if (ex.name != nil) msg = std::string([ex.name UTF8String]);
                            if (ex.reason != nil) msg += std::string(": ") + [ex.reason UTF8String];
                        }
                        Ip->ane_bg_err = std::move(msg);
                        Ip->ane_bg_staged.reset();
                    }
                } catch (const std::exception& e) {
                    Ip->ane_bg_err = e.what();
                    Ip->ane_bg_staged.reset();
                } catch (...) {
                    Ip->ane_bg_err = "unknown exception during ANE background init";
                    Ip->ane_bg_staged.reset();
                }
                Ip->ane_bg_done.store(true, std::memory_order_release);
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
    // Optional Apple9 Zero-LUT QTIP-256st (L=8) MoE engine:
    //   1. If a standalone `<model_dir>/qtip_moe.bin` is bundled inside the checkpoint (and not explicitly
    //      disabled with `--qtip-moe off`), open it automatically with 0 ms encode time.
    //   2. Otherwise, when `--qtip-moe <mode>` is set, open/build the MAP_SHARED cache (optionally encoding
    //      natively from BF16 when `MOMETAL_QTIP_BF16_SRC` points to a BF16 checkpoint).
    const std::string standalone_qtip_path = model_dir + "/qtip_moe.bin";
    const auto qtip_env_opt = options::get_string(options::OptionId::QtipMoe);
    const bool qtip_explicit_off = qtip_env_opt.has_value() && (*qtip_env_opt == "off" || *qtip_env_opt == "0" || *qtip_env_opt == "none");
    std::error_code qtip_fs_ec;
    const bool has_standalone_qtip = !qtip_explicit_off && std::filesystem::is_regular_file(standalone_qtip_path, qtip_fs_ec) && !qtip_fs_ec;

    if (has_standalone_qtip || I.qtip_mode != QtipMoeMode::Off) {
        const uint32_t qtip_cap = (dm.K > 0u) ? std::min({Impl::kQtipMaxRows, dm.max_rows, 4096u / dm.K}) : 0u;
        const bool qtip_geom_ok = (dm.D > 0u && (dm.D % 256u) == 0u &&
                                   dm.I > 0u && (dm.I % 256u) == 0u &&
                                   dm.E > 0u && dm.E <= 1024u &&
                                   dm.K > 0u && qtip_cap >= 16u);
        if (!qtip_geom_ok) {
            std::fprintf(stderr, "[qwen4] Warning: QTIP-MoE unsupported geometry (E=%u, D=%u, I=%u, K=%u); falling back to Q4 MoE\n",
                         dm.E, dm.D, dm.I, dm.K);
            I.qtip_mode = QtipMoeMode::Off;
        } else {
            const std::string qtip_shader_dir = resolve_runtime_shader_dir("qtip_moe.metal");
            bool qtip_ok = false;
            try {
                if (has_standalone_qtip && I.qtip_mode == QtipMoeMode::Off) {
                    qtip_ok = I.qtip_cache.open_standalone(dev, standalone_qtip_path,
                                                           static_cast<uint32_t>(n_layers), dm.E, dm.D, dm.I) &&
                              I.qtip_enc.init(ctx, qtip_shader_dir, dm.E, dm.D, dm.I, dm.K, dm.HC, qtip_cap);
                    if (qtip_ok) {
                        I.qtip_mode = I.qtip_cache.mode();
                        I.dyn_prec_mode = DynPrecMode::Off;
                    }
                } else {
                    std::vector<QtipMoeLayerSpec> qspecs = QtipMoeCache::build_qwen4_specs(
                        I.qtip_mode, static_cast<uint32_t>(n_layers), dm.E, dm.D, dm.I, /*use_q4_for_r35_tiers=*/false);
                    const std::string qtip_mpfx = TileQ4Cache::detect_key_prefix(
                        model_dir, "layers.0.mlp.switch_mlp.gate_proj.weight",
                        {"model.", "language_model.model.", "model.language_model."});
                    if (qtip_mpfx == "model.language_model.") {
                        for (auto& sp : qspecs) {
                            sp.src_prefix = qtip_mpfx + "layers." + std::to_string(sp.layer_idx) + ".mlp.switch_mlp";
                        }
                    }
                    const std::string bf16_src = options::get_string(options::OptionId::QtipBf16Src).value_or("");
                    const std::string hess_path = options::get_string(options::OptionId::QtipHessianPath).value_or("");
                    qtip_ok = I.qtip_cache.open_or_build(dev, model_dir, qspecs, I.qtip_mode, "", &ctx, bf16_src, hess_path) &&
                              I.qtip_enc.init(ctx, qtip_shader_dir, dm.E, dm.D, dm.I, dm.K, dm.HC, qtip_cap);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[qwen4] Warning: QTIP-MoE init failed (%s); falling back to Q4 MoE\n", e.what());
                qtip_ok = false;
            }
            if (qtip_ok) {
                I.qtip_max_rows = qtip_cap;
                size_t n_qtip_layers = 0u;
                for (int i = 0; i < n_layers; ++i) {
                    if (I.qtip_cache.has_qtip_layer(static_cast<size_t>(i))) {
                        const std::string ls = std::to_string(i);
                        skip.push_back("model.layers." + ls + ".mlp.switch_mlp.");
                        skip.push_back("language_model.model.layers." + ls + ".mlp.switch_mlp.");
                        skip.push_back("model.language_model.layers." + ls + ".mlp.switch_mlp.");
                        ++n_qtip_layers;
                    }
                }
                std::fprintf(stderr, "[qwen4] QTIP-MoE (%s) ready: %.2f GiB mapped (%zu/%d QTIP layers, raw Q4 skipped)\n",
                             qtip_moe_mode_name(I.qtip_mode),
                             double(I.qtip_cache.mapped_bytes()) / double(1ull << 30),
                             n_qtip_layers, n_layers);
            } else {
                std::fprintf(stderr, "[qwen4] Warning: QTIP-MoE (%s) unavailable; falling back to Q4 MoE\n",
                             qtip_moe_mode_name(I.qtip_mode));
                I.qtip_enc.release();
                I.qtip_cache.release();
                I.qtip_mode = QtipMoeMode::Off;
            }
        }
    }
    const bool split_moe_store = (I.dyn_prec_mode != DynPrecMode::Off && (dm.D % 512u) == 0u && (dm.I % 512u) == 0u);
    std::vector<std::string> moe_prefixes;
    if (split_moe_store) {
        // Keep ~17 GiB raw Q4 switch_mlp weights in separate MTLBuffers from the ~1.6 GiB dense store so
        // decode CBs (which bind dyn_moe_cache ~22.7 GiB + dense store ~1.6 GiB) never wire raw switch_mlp
        // simultaneously (keeping peak wired GPU memory ~26 GiB instead of ~44 GiB on 48 GiB Macs).
        moe_prefixes.reserve(static_cast<size_t>(n_layers) * 2u);
        for (int i = 0; i < n_layers; ++i) {
            const std::string p0 = "model.layers." + std::to_string(i) + ".mlp.switch_mlp.";
            const std::string p1 = "language_model.model.layers." + std::to_string(i) + ".mlp.switch_mlp.";
            moe_prefixes.push_back(p0);
            moe_prefixes.push_back(p1);
            skip.push_back(p0);
            skip.push_back(p1);
        }
    }
    I.store.load_dir(ctx.device(), model_dir, skip, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
    normalize_qwen4_vlm_weights(dev, I.store, n_layers, is_attn, ple_layers);
    if (split_moe_store) {
        I.store_moe_prefill.load_dir_only(ctx.device(), model_dir, moe_prefixes, /*prefetch_now=*/false, /*allow_unaligned_q4=*/true);
        if (I.store_moe_prefill.has("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight")) {
            I.store_moe_prefill.strip_key_prefix("language_model.");
        }
    }
    if (!I.embed.open(model_dir, "model.embed_tokens", dm.D) && !I.embed.open(model_dir, "language_model.model.embed_tokens", dm.D))
        throw std::runtime_error("qwen4: model.embed_tokens not found in " + model_dir);
    if (I.embed.in_dim() != dm.D || static_cast<int>(I.embed.out_dim()) != vocab)
        throw std::runtime_error("qwen4: embed_tokens is " + std::to_string(I.embed.out_dim()) + " x " + std::to_string(I.embed.in_dim()) +
                                 ", config.json implies " + std::to_string(vocab) + " x " + std::to_string(dm.D));
    I.lm_head = q4m::load_q4w(I.store, "lm_head");
    if (I.lm_head.out != static_cast<uint32_t>(vocab) || I.lm_head.in != dm.D) throw std::runtime_error("qwen4: lm_head shape mismatch");
    I.final_hc = q4m::load_hc(I.store, "model.hyper_connection_mixer");
    I.layers.resize(static_cast<size_t>(n_layers));
    int n_gdn = 0, n_attn = 0;
    std::vector<const q4m::Q4W*> linears;
    for (int i = 0; i < n_layers; ++i) {
        Impl::Layer& L = I.layers[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i);
        L.attn = is_attn[static_cast<size_t>(i)];
        L.attn_hc = q4m::load_hc(I.store, p + ".attn_hyper_connection");
        L.mlp_hc = q4m::load_hc(I.store, p + ".mlp_hyper_connection");
        L.moe = q4m::load_moe(I.store, p + ".mlp", split_moe_store ? &I.store_moe_prefill : nullptr,
                              /*skip_routed=*/I.has_qtip_layer(static_cast<size_t>(i)));
        if (L.attn) {
            L.at = q4m::load_attn(I.store, p + ".self_attn");
            L.at.idx = q4m::load_qsa(I.store, p + ".self_attn.indexer", bd.qsa_dims);
            L.state = n_attn++;
            for (const q4m::Q4W* w : {&L.at.q, &L.at.k, &L.at.v, &L.at.o, &L.at.idx.proj, &L.at.idx.proj_k}) linears.push_back(w);
        } else {
            L.gdn = q4m::load_gdn(I.store, p + ".linear_attn");
            L.state = n_gdn++;
            for (const q4m::Q4W* w : {&L.gdn.qkv, &L.gdn.z, &L.gdn.out}) linears.push_back(w);
            if (!L.gdn.a.is_q4()) linears.push_back(&L.gdn.a);
            if (!L.gdn.b.is_q4()) linears.push_back(&L.gdn.b);
        }
    }
    bool has_q8_hc = (!I.final_hc.down.is_q4() || !I.final_hc.up.is_q4());
    bool has_q8_dense = false;
    for (int i = 0; i < n_layers; ++i) {
        const Impl::Layer& L = I.layers[static_cast<size_t>(i)];
        if (!L.attn_hc.down.is_q4() || !L.attn_hc.up.is_q4() || !L.mlp_hc.down.is_q4() || !L.mlp_hc.up.is_q4())
            has_q8_hc = true;
        if (L.attn) {
            if (!L.at.q.is_q4() || !L.at.k.is_q4() || !L.at.v.is_q4() || !L.at.o.is_q4()) has_q8_dense = true;
        } else {
            if (!L.gdn.qkv.is_q4() || !L.gdn.z.is_q4() || !L.gdn.a.is_q4() || !L.gdn.b.is_q4() || !L.gdn.out.is_q4())
                has_q8_dense = true;
        }
    }
    const bool has_q8_embed = (I.embed.bits() == 8u);
    const bool has_q8_head  = !I.lm_head.is_q4();
    // Optional disk-backed MAP_SHARED Tile288 weight cache for Qwen4's dense Q4 weights (~1.19 GiB).
    // Skipped on tight-RAM Macs (working set < 22 GiB) or when MOMETAL_NO_TILE_CACHE=1; falls back cleanly to raw Q4.
    const bool allow_tile_cache = (ws_bytes == 0 || ws_bytes >= (22ull << 30)) || options::get_bool(options::OptionId::TileCacheForce, false);
    if (allow_tile_cache && !options::get_bool(options::OptionId::NoTileCache, false)) {
        const std::string raw_pfx = TileQ4Cache::detect_key_prefix(model_dir, "lm_head.weight", {"", "language_model."});
        const bool hc_down_fused_on_disk = !I.store.has("model.layers.0.attn_hyper_connection.block_inject_weight.weight");
        std::vector<TileSpec> specs;
        specs.reserve(static_cast<size_t>(n_layers) * 9u + 4u);
        auto add_t288 = [&](const std::string& key, const std::string& pfx, const q4m::Q4W& q) {
            if (!q.is_q4() || q.out == 0u || q.in == 0u || (q.in & 63u) != 0u) return;
            // Request bit-exact packed-SB Tile272; tile_cache.mm falls back per-tensor to Tile288 if ineligible.
            specs.push_back(TileSpec{key, raw_pfx + pfx, "", q.out, q.in, TileKind::TILE272});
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
        if (I.tile_cache.open_or_build(dev, model_dir, specs, /*prefetch_now=*/true)) {
            size_t n_t272 = 0u, n_t288 = 0u;
            auto bind_t = [&](const std::string& key, q4m::Q4W& q) {
                if (I.tile_cache.has(key)) {
                    q.tile = I.tile_cache.get(key);
                    const TileMeta tm = I.tile_cache.meta(key);
                    q.tile_kind = tm.kind;
                    q.tile_exp_base0 = tm.exp_base0;
                    if (q.is_tile272()) ++n_t272;
                    else                ++n_t288;
                }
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
                            const size_t tile_b = L.at.idx.proj.is_tile272() ? 272u : 288u;
                            const size_t slab_bytes = static_cast<size_t>(L.at.idx.proj.in / 64u) * 4u * tile_b;
                            TensorView tv = L.at.idx.proj.tile;
                            tv.offset += static_cast<size_t>(k_lo / 32u) * slab_bytes;
                            if (tv.host_ptr != nullptr) tv.host_ptr += static_cast<size_t>(k_lo / 32u) * slab_bytes;
                            tv.nbytes = static_cast<size_t>(k_n / 32u) * slab_bytes;
                            L.at.idx.proj_k.tile = tv;
                            L.at.idx.proj_k.tile_kind = L.at.idx.proj.tile_kind;
                            L.at.idx.proj_k.tile_exp_base0 = L.at.idx.proj.tile_exp_base0;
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
            std::fprintf(stderr, "[qwen4] TileQ4 dense cache ready (%.2f GiB mapped, %zu T272, %zu T288)\n",
                         double(I.tile_cache.mapped_bytes()) / double(1ull << 30), n_t272, n_t288);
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

    // ---- parts and kernels (compile HyperConn, MoE, FastLmHead, PLE, and Branches concurrently)
    {
        const std::string fl_opt = options::get_string(options::OptionId::FastLmHead).value_or("auto");
        if (fl_opt.empty() || fl_opt == "auto") {
            I.fast_lmhead_mode = (vocab >= 65536 && dm.D >= 2048u) ? FastLmHeadMode::SlcQ2 : FastLmHeadMode::Off;
        } else {
            I.fast_lmhead_mode = parse_fast_lmhead_mode(fl_opt);
        }
        if (I.fast_lmhead_mode != FastLmHeadMode::Off) {
            const uint32_t fl_r = fast_lmhead_rank(I.fast_lmhead_mode);
            const bool head_ok = I.lm_head.is_q4() || (I.lm_head.quant == QuantKind::MLX_Q8_G64);
            if (!head_ok || vocab < 64 || (dm.D % 64u) != 0u || fl_r == 0u || fl_r > dm.D) {
                I.fast_lmhead_mode = FastLmHeadMode::Off;
            }
        }
    }
    FastLmHeadSpec fl_spec = FastLmHeadSpec::for_qwen4(static_cast<uint32_t>(vocab), dm.D);
    if (n_layers > 0) {
        const int last_li = n_layers - 1;
        const std::string last_lp = "model.layers." + std::to_string(last_li);
        fl_spec.last_o_proj_prefix   = last_lp + (is_attn[static_cast<size_t>(last_li)] ? ".self_attn.o_proj" : ".linear_attn.out_proj");
        fl_spec.o_proj_in_dim        = is_attn[static_cast<size_t>(last_li)] ? (bd.Hq * bd.Dh) : (bd.Hv * bd.Dv);
        fl_spec.last_down_prefix     = last_lp + ".mlp.shared_expert.down_proj";
        fl_spec.last_moe_down_prefix = last_lp + ".mlp.switch_mlp.down_proj";
        fl_spec.down_in_dim          = dm.SI;
        fl_spec.moe_expert_dim       = dm.I;
        fl_spec.moe_top_k            = dm.K;
        fl_spec.moe_num_sample       = std::min<uint32_t>(64u, dm.E);
        fl_spec.hc_num_streams       = dm.HC;
    }
    id fl_lib = (I.fast_lmhead_mode != FastLmHeadMode::Off)
        ? MetalContext::load_embedded_library(ctx.device(), "fast_lmhead_m30.metallib")
        : nil;
    const std::string fl_shader_path = (I.fast_lmhead_mode != FastLmHeadMode::Off && fl_lib == nil)
        ? (resolve_runtime_shader_dir("fast_lmhead.metal") + "/fast_lmhead.metal")
        : std::string{};
    std::string fl_err;
    std::thread th_fast_lmh;
    if (I.fast_lmhead_mode != FastLmHeadMode::Off) {
        th_fast_lmh = std::thread([dev, &I, &model_dir, fl_spec, fl_lib, fl_shader_path, vocab, &fl_err]() {
            @autoreleasepool {
                try {
                    const uint32_t fl_k = std::min<uint32_t>(
                        fast_lmhead_default_k(I.fast_lmhead_mode, I.dims.D),
                        std::max<uint32_t>(64u, static_cast<uint32_t>(vocab) / 2u));
                    bool cache_ok = false;
                    if (I.lm_head.is_q4()) {
                        cache_ok = I.fast_lmhead_cache.open_or_build(dev, model_dir, fl_spec, I.fast_lmhead_mode);
                    } else {
                        auto bf16_to_f32 = [](uint16_t b) noexcept -> float {
                            const uint32_t u = static_cast<uint32_t>(b) << 16;
                            float v = 0.0f;
                            std::memcpy(&v, &u, 4);
                            return v;
                        };
                        auto dequant_rows = [bf16_to_f32](const q4m::Q4W& m, uint32_t r0, uint32_t rc, float* dst) -> bool {
                            if (!dst || rc == 0u || r0 >= m.out || rc > m.out - r0 || (m.in % 64u) != 0u) return false;
                            if (!m.w.host_ptr || !m.s.host_ptr || !m.b.host_ptr) return false;
                            if (m.s.dtype != DType::BF16 || m.b.dtype != DType::BF16) return false;
                            const uint32_t K = m.in, G = K >> 6u;
                            const uint16_t* s_all = reinterpret_cast<const uint16_t*>(m.s.host_ptr);
                            const uint16_t* b_all = reinterpret_cast<const uint16_t*>(m.b.host_ptr);
                            if (m.quant == QuantKind::MLX_Q8_G64) {
                                for (uint32_t ri = 0u; ri < rc; ++ri) {
                                    const uint32_t row = r0 + ri;
                                    const uint8_t* wr = m.w.host_ptr + static_cast<size_t>(row) * K;
                                    const uint16_t* sr = s_all + static_cast<size_t>(row) * G;
                                    const uint16_t* br = b_all + static_cast<size_t>(row) * G;
                                    float* dr = dst + static_cast<size_t>(ri) * K;
                                    for (uint32_t g = 0u; g < G; ++g) {
                                        const float sc = bf16_to_f32(sr[g]);
                                        const float bi = bf16_to_f32(br[g]);
                                        const uint8_t* wg = wr + static_cast<size_t>(g) * 64u;
                                        float* dg = dr + static_cast<size_t>(g) * 64u;
                                        for (uint32_t j = 0u; j < 64u; ++j) dg[j] = static_cast<float>(wg[j]) * sc + bi;
                                    }
                                }
                                return true;
                            }
                            if (m.is_q4()) {
                                const size_t row_bytes = static_cast<size_t>(K) >> 1u;
                                for (uint32_t ri = 0u; ri < rc; ++ri) {
                                    const uint32_t row = r0 + ri;
                                    const uint8_t* wr = m.w.host_ptr + static_cast<size_t>(row) * row_bytes;
                                    const uint16_t* sr = s_all + static_cast<size_t>(row) * G;
                                    const uint16_t* br = b_all + static_cast<size_t>(row) * G;
                                    float* dr = dst + static_cast<size_t>(ri) * K;
                                    for (uint32_t g = 0u; g < G; ++g) {
                                        const float sc = bf16_to_f32(sr[g]);
                                        const float bi = bf16_to_f32(br[g]);
                                        const uint8_t* wg = wr + static_cast<size_t>(g) * 32u;
                                        float* dg = dr + static_cast<size_t>(g) * 64u;
                                        for (uint32_t j = 0u; j < 32u; ++j) {
                                            const uint8_t byte = wg[j];
                                            dg[2u * j]      = static_cast<float>(byte & 0x0Fu) * sc + bi;
                                            dg[2u * j + 1u] = static_cast<float>(byte >> 4u)   * sc + bi;
                                        }
                                    }
                                }
                                return true;
                            }
                            return false;
                        };
                        std::vector<std::string> st_files;
                        std::error_code ec;
                        for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
                            if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
                                st_files.push_back(entry.path().string());
                            }
                        }
                        std::sort(st_files.begin(), st_files.end());
                        std::string salt;
                        for (const auto& sp : st_files) {
                            struct stat sst{};
                            if (stat(sp.c_str(), &sst) == 0) {
                                salt += std::filesystem::path(sp).filename().string() + ":" +
                                        std::to_string(sst.st_size) + ":" +
                                        std::to_string(sst.st_mtimespec.tv_sec) + ":" +
                                        std::to_string(sst.st_mtimespec.tv_nsec) + ";";
                            }
                        }
                        FastLmHeadUniversalSpec uspec{};
                        uspec.model_tag = "qwen4";
                        uspec.fingerprint_salt = salt + "|qwen4|q=" + std::to_string(static_cast<uint32_t>(I.lm_head.quant)) +
                                                 "|hc=" + std::to_string(I.dims.HC);
                        uspec.V = static_cast<uint32_t>(vocab);
                        uspec.D = I.dims.D;
                        uspec.alpha_w = fl_spec.alpha_w;
                        uspec.hadamard_seed = fl_spec.hadamard_seed;
                        uspec.final_norm_gamma.assign(I.dims.D, 1.0f);
                        const uint32_t streams = std::max<uint32_t>(1u, I.dims.HC);
                        if (I.final_hc.norm.host_ptr &&
                            I.final_hc.norm.dtype == DType::BF16 &&
                            I.final_hc.norm.nbytes >= static_cast<size_t>(streams) * I.dims.D * 2u) {
                            const uint16_t* gp = reinterpret_cast<const uint16_t*>(I.final_hc.norm.host_ptr);
                            const float inv_s = 1.0f / static_cast<float>(streams);
                            for (uint32_t d = 0u; d < I.dims.D; ++d) {
                                float ss = 0.0f;
                                for (uint32_t s = 0u; s < streams; ++s) {
                                    const float v = bf16_to_f32(gp[static_cast<size_t>(s) * I.dims.D + d]);
                                    ss += v * v;
                                }
                                uspec.final_norm_gamma[d] = std::sqrt(ss * inv_s);
                            }
                        }
                        uspec.lm_head_reader = [&I, dequant_rows](uint32_t r0, uint32_t rc, float* dst) -> bool {
                            return dequant_rows(I.lm_head, r0, rc, dst);
                        };
                        if (!I.layers.empty()) {
                            const Impl::Layer& last = I.layers.back();
                            const q4m::Q4W& mix_out = last.attn ? last.at.o : last.gdn.out;
                            if (mix_out.out == I.dims.D && mix_out.in > 0u && mix_out.w.host_ptr != nullptr) {
                                uspec.cov_mats.push_back(FastLmHeadUniversalSpec::CovMat{
                                    I.dims.D, mix_out.in, 1.0f,
                                    [&mix_out, dequant_rows](uint32_t r0, uint32_t rc, float* dst) -> bool {
                                        return dequant_rows(mix_out, r0, rc, dst);
                                    }
                                });
                            }
                            if (last.moe.sh_down.out == I.dims.D && last.moe.sh_down.in > 0u &&
                                last.moe.sh_down.w.host_ptr != nullptr) {
                                const q4m::Q4W& sh_down = last.moe.sh_down;
                                uspec.cov_mats.push_back(FastLmHeadUniversalSpec::CovMat{
                                    I.dims.D, sh_down.in, 1.0f,
                                    [&sh_down, dequant_rows](uint32_t r0, uint32_t rc, float* dst) -> bool {
                                        return dequant_rows(sh_down, r0, rc, dst);
                                    }
                                });
                            }
                        }
                        cache_ok = I.fast_lmhead_cache.open_or_build_universal(dev, uspec, I.fast_lmhead_mode);
                    }
                    const bool enc_ok = cache_ok && (
                        fl_lib != nil
                            ? I.fast_lmhead_enc.init_with_library(dev, fl_lib, static_cast<uint32_t>(vocab), I.dims.D,
                                                                  q4m::Branches::kVerifyRows, I.fast_lmhead_cache.view().r, fl_k)
                            : I.fast_lmhead_enc.init(dev, fl_shader_path, static_cast<uint32_t>(vocab), I.dims.D,
                                                     q4m::Branches::kVerifyRows, I.fast_lmhead_cache.view().r, fl_k));
                    if (enc_ok) {
                        I.fast_lmhead_k = fl_k;
                    } else {
                        fl_err = "cache or encoder init returned false";
                        I.fast_lmhead_enc.release();
                        I.fast_lmhead_cache.release();
                        I.fast_lmhead_mode = FastLmHeadMode::Off;
                        I.fast_lmhead_k = 0u;
                    }
                } catch (const std::exception& e) {
                    fl_err = e.what();
                    I.fast_lmhead_enc.release();
                    I.fast_lmhead_cache.release();
                    I.fast_lmhead_mode = FastLmHeadMode::Off;
                    I.fast_lmhead_k = 0u;
                }
            }
        });
    }
    std::exception_ptr ex_hc, ex_moe;
    std::thread th_hc([&]() {
        @autoreleasepool {
            try { I.hc.init(dev, dm, has_q8_hc); } catch (...) { ex_hc = std::current_exception(); }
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
            ple->init(dev, model_dir, I.store, pc, dm);
            I.layers[static_cast<size_t>(l)].ple = static_cast<int>(I.ples.size());
            I.ples.push_back(std::move(ple));
        }
        I.load_dflash(model_dir, dflash_dir, dflash_explicit);
        I.br.init(dev, bd, linears, &I.lm_head, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);
    } catch (...) {
        ex_main = std::current_exception();
    }
    th_hc.join();
    th_moe.join();
    if (th_fast_lmh.joinable()) th_fast_lmh.join();
    for (const std::exception_ptr& e : {ex_main, ex_hc, ex_moe})
        if (e) std::rethrow_exception(e);
    if (I.has_fast_lmhead()) {
        std::fprintf(stderr, "[qwen4] FastLmHead (%s, r=%u, K=%u) ready: %.1f MiB mapped (%.2fs build)\n",
                     fast_lmhead_short_name(I.fast_lmhead_mode),
                     I.fast_lmhead_cache.view().r, I.fast_lmhead_k,
                     double(I.fast_lmhead_cache.mapped_bytes()) / (1024.0 * 1024.0),
                     I.fast_lmhead_cache.last_build_s());
    } else if (!fl_err.empty()) {
        std::fprintf(stderr, "[qwen4] Warning: FastLmHead unavailable (%s); using native lm_head\n", fl_err.c_str());
    }

    if (I.dyn_prec_mode != DynPrecMode::Off && (dm.D % 512u) == 0u && (dm.I % 512u) == 0u) {
        std::vector<DynPrecMoeSpec> mspecs = DynPrecMoeCache::build_qwen4_specs(
            static_cast<uint32_t>(n_layers), dm.E, dm.D, dm.I);
        const std::string mpfx = TileQ4Cache::detect_key_prefix(
            model_dir, "layers.0.mlp.switch_mlp.gate_proj.weight", {"language_model.model.", "model."});
        if (!mpfx.empty() && mpfx != "model.") {
            for (auto& sp : mspecs) {
                sp.src_prefix = mpfx + "layers." + std::to_string(sp.layer_idx) + ".mlp.switch_mlp";
            }
        }
        const std::string shader_dir = resolve_runtime_shader_dir("dyn_prec_moe.metal");
        if (I.dyn_moe_cache.open_or_build(dev, model_dir, mspecs) &&
            I.moe.init_dyn_prec(ctx, shader_dir, I.dyn_prec_mode)) {
            for (int i = 0; i < n_layers; ++i) {
                I.layers[static_cast<size_t>(i)].moe.dyn_moe = &I.dyn_moe_cache.layer(static_cast<size_t>(i));
            }
            std::fprintf(stderr, "[qwen4] DynPrec MoE (%s, Cubic-246+H32) ready: %.2f GiB mapped (%d layers)\n",
                         dyn_prec_mode_name(I.dyn_prec_mode),
                         double(I.dyn_moe_cache.mapped_bytes()) / double(1ull << 30), n_layers);
        } else {
            std::fprintf(stderr, "[qwen4] Warning: DynPrec MoE unavailable; falling back to standard Q4 MoE\n");
            I.dyn_prec_mode = DynPrecMode::Off;
            I.dyn_moe_cache.release();
        }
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
        if (!I.alloc_kv_slab(0u, s0)) throw std::runtime_error("qwen4: failed to allocate initial KV slab");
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
    // Defect 8 (M1): populate I.info.vocab_size BEFORE init_dflash_runtime() so LogitCompactor
    // allocates the seen-token bitset for the real vocabulary instead of 0.
    I.info.vocab_size = vocab;

    if (I.df.on) I.init_dflash_runtime(dev, n_gdn, vocab);
    I.init_batch_runtime(dev, phys_ram);

    // ---- ANE prefill (launched concurrently above)
    if (I.ane_bg_active) {
        if (!ane_cfg.async_init) {
            std::thread th_join;
            {
                std::lock_guard<std::mutex> lk(I.ane_mtx);
                if (I.ane_bg_thread.joinable()) th_join = std::move(I.ane_bg_thread);
            }
            if (th_join.joinable()) th_join.join();
            I.ane_bg_done.store(true, std::memory_order_release);
            I.poll_ane_ready();
        } else if (I.ane_bg_done.load(std::memory_order_acquire)) {
            I.poll_ane_ready();
        } else {
            std::fprintf(stderr, "[qwen4] ANE prefill: background init in progress (%s; GPU-only until ready)\n",
                         ane_cfg.dir.c_str());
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
        const uint64_t store_bytes = sum_buf_bytes(I.store.mtl_buffers());
        const uint64_t moe_prefill_bytes = sum_buf_bytes(I.store_moe_prefill.mtl_buffers());
        const uint64_t dyn_moe_bytes = I.dyn_moe_cache.ready() ? sum_buf_bytes(I.dyn_moe_cache.mtl_buffers()) : 0ull;
        const uint64_t qtip_bytes = I.qtip_cache.ready() ? sum_buf_bytes(I.qtip_cache.mtl_buffers()) : 0ull;
        const uint64_t tile_bytes = I.tile_cache.ready() ? sum_buf_bytes(I.tile_cache.mtl_buffers()) : 0ull;
        const uint64_t fast_lmhead_bytes = I.fast_lmhead_cache.ready() ? sum_buf_bytes(I.fast_lmhead_cache.mtl_buffers()) : 0ull;
        const uint64_t weight_bytes =
            store_bytes +
            (I.dyn_moe_cache.ready() ? std::max(dyn_moe_bytes, moe_prefill_bytes) : moe_prefill_bytes) +
            qtip_bytes + tile_bytes + fast_lmhead_bytes;
        uint64_t est_gpu_bytes = weight_bytes + sum_buf_bytes(I.resident_slab_bufs) + (256ull << 20);
        if (I.df.on && I.df.engine) est_gpu_bytes += I.df.engine->gpu_weight_bytes() + I.df.engine->gpu_codebook_bytes();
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
            std::vector<id> df_ring_allocs;
            auto push_vec = [&](std::vector<id>& dst, const std::vector<id>& v) {
                for (id b : v)
                    if (b != nil) dst.push_back(b);
            };
            auto push_list = [&](std::vector<id>& dst, std::initializer_list<id> v) {
                for (id b : v)
                    if (b != nil) dst.push_back(b);
            };
            // Direct-bound weight shards are optional residency allocations capped by MemoryGovernor::residency_cap_bytes.
            // When DynPrec MoE is active alongside raw Q4 prefill weights, avoid pinning both MoE stores into
            // MTLResidencySet if holding both simultaneously would exceed the Metal wired working set
            // (so prefill wires store_moe_prefill and decode wires dyn_moe_cache without exceeding wired limits).
            const uint64_t dual_weight_bytes = I.dyn_moe_cache.ready()
                ? (dyn_moe_bytes + store_bytes + moe_prefill_bytes + tile_bytes + fast_lmhead_bytes + (2ull << 30))
                : 0ull;
            const bool pin_dyn_moe = I.dyn_moe_cache.ready() && (ws_bytes == 0 || dual_weight_bytes <= ws_bytes);
            if (!over_ws) {
                push_vec(weight_allocs, I.store.mtl_buffers());
                if (I.dyn_moe_cache.ready()) {
                    if (pin_dyn_moe) {
                        push_vec(weight_allocs, I.dyn_moe_cache.mtl_buffers());
                        push_vec(weight_allocs, I.store_moe_prefill.mtl_buffers());
                    }
                } else {
                    push_vec(weight_allocs, I.store_moe_prefill.mtl_buffers());
                }
                if (I.qtip_cache.ready()) push_vec(weight_allocs, I.qtip_cache.mtl_buffers());
                if (I.tile_cache.ready()) push_vec(weight_allocs, I.tile_cache.mtl_buffers());
                if (I.fast_lmhead_cache.ready()) push_vec(weight_allocs, I.fast_lmhead_cache.mtl_buffers());
            }
            for (const q4m::GdnState& s : I.gdn) push_list(state_allocs, {s.conv, s.ssm, s.conv_next});
            for (const q4m::KvCache& c : I.kv) push_list(state_allocs, {c.buf_slab_table, c.idx.ring});
            push_list(state_allocs, {I.buf_kv_pt, I.buf_batch_pt, I.buf_batch_argmax, I.buf_qsa_tail_stage,
                       I.e, I.h, I.x, I.y, I.inject, I.h_last, I.logits, I.argmax,
                       I.h_anchor, I.h_sprev, I.h_s0});
            if (I.qtip_enc.ready()) push_vec(state_allocs, I.qtip_enc.scratch_buffers());
            if (I.fast_lmhead_enc.ready()) push_vec(state_allocs, I.fast_lmhead_enc.scratch_buffers());
            if (I.loop.active()) push_vec(state_allocs, I.loop.resident_buffers());
            if (I.df.on) {
                for (id b : I.df.k_cache) push_list(df_ring_allocs, {b});
                for (id b : I.df.v_cache) push_list(df_ring_allocs, {b});
                push_list(state_allocs, {I.df.buf_capture, I.df.buf_h, I.df.buf_x, I.df.buf_x2, I.df.buf_dyn, I.df.buf_o,
                           I.df.buf_q, I.df.buf_k, I.df.buf_v, I.df.buf_q_h, I.df.buf_kn, I.df.buf_vn, I.df.buf_attn_out,
                           I.df.buf_split_o, I.df.buf_split_lse, I.df.buf_mlp_mid, I.df.buf_sk_part,
                           I.df.buf_topk_part, I.df.buf_topk_out, I.df.buf_sel_h, I.df.buf_draft_ids, I.df.buf_draft_dists,
                           I.df.buf_dummy, I.df.buf_row_map,
                           I.verify.vlogits, I.verify.vargmax});
                if (I.df.bs_head.ready()) push_vec(state_allocs, I.df.bs_head.buffers());
                for (const q4m::GdnVerify& gv : I.verify.gv) {
                    push_list(state_allocs, {gv.qkv[0], gv.qkv[1], gv.tape[0], gv.tape[1],
                                             gv.wy_k[0], gv.wy_k[1], gv.wy_u[0], gv.wy_u[1],
                                             gv.wy_gamma[0], gv.wy_gamma[1]});
                }
                push_vec(state_allocs, I.verify.qsa_k[0]);
                push_vec(state_allocs, I.verify.qsa_k[1]);
                push_vec(state_allocs, I.verify.qsa_k_win);
            }
            if (I.compactor.ready()) push_vec(state_allocs, I.compactor.buffers());
            if (I.edit.on && I.edit.buf_b != nil) push_list(state_allocs, {I.edit.buf_b});
            I.res_allocs.reserve(state_allocs.size() + weight_allocs.size());
            I.res_allocs.insert(I.res_allocs.end(), state_allocs.begin(), state_allocs.end());
            I.res_allocs.insert(I.res_allocs.end(), weight_allocs.begin(), weight_allocs.end());
            I.slot_state_res_allocs.insert(I.slot_state_res_allocs.end(), df_ring_allocs.begin(), df_ring_allocs.end());
            if (!state_allocs.empty()) ctx.add_resident_allocations(state_allocs, /*commit_now=*/df_ring_allocs.empty() && weight_allocs.empty(), /*required=*/true);
            if (!df_ring_allocs.empty()) ctx.add_resident_allocations(df_ring_allocs, /*commit_now=*/weight_allocs.empty(), /*required=*/true);
            if (!weight_allocs.empty()) ctx.add_resident_allocations(weight_allocs, /*commit_now=*/true, /*required=*/false);
        }
    }

    // ---- info
    ModelInfo& info = I.info;
    info.arch = "qwen4";
    info.model_dir = model_dir;
    info.quant_desc = std::string("4-bit affine g64 (mlx), ") +
                      (kv_bits == 16 ? "f16" : ("kv" + std::to_string(kv_bits))) + " KV" +
                      (bd.bkeys_f16 ? "" : " (bk32)");
    if (has_q8_hc && has_q8_dense && has_q8_embed && has_q8_head) {
        info.quant_desc += " + Q8 spine";
    } else if (has_q8_hc && has_q8_dense) {
        info.quant_desc += has_q8_embed ? " + Q8 dense+emb" : " + Q8 dense";
    } else if (has_q8_hc) {
        info.quant_desc += " + Q8 HC";
    } else if (has_q8_dense || has_q8_embed || has_q8_head) {
        info.quant_desc += " + mixed Q8";
    }
    if (I.dyn_moe_cache.ready() && I.dyn_prec_mode != DynPrecMode::Off) {
        info.quant_desc += std::string(" + DynPrec(") + dyn_prec_mode_name(I.dyn_prec_mode) + ", MoE Cubic-246+H32)";
    }
    if (I.qtip_cache.ready() && I.qtip_enc.ready() && I.qtip_mode != QtipMoeMode::Off) {
        double bpw_sum = 0.0;
        for (int i = 0; i < n_layers; ++i) {
            if (static_cast<size_t>(i) < I.qtip_cache.num_layers()) {
                const auto& lv = I.qtip_cache.layer(static_cast<size_t>(i));
                bpw_sum += (qtip_effective_bpw(lv.eff_rate_gate(), dm.D) +
                            qtip_effective_bpw(lv.eff_rate_up(), dm.D) +
                            qtip_effective_bpw(lv.eff_rate_down(), dm.I)) / 3.0;
            } else {
                bpw_sum += (2.0 * qtip_effective_bpw(QtipRate::NativeQ4, dm.D) +
                            qtip_effective_bpw(QtipRate::NativeQ4, dm.I)) / 3.0;
            }
        }
        const double avg_bpw = (n_layers > 0) ? (bpw_sum / static_cast<double>(n_layers)) : 0.0;
        char qtb[64];
        std::snprintf(qtb, sizeof(qtb), " + QTIP-MoE(%s, %.2fb)", qtip_moe_mode_name(I.qtip_mode), avg_bpw);
        info.quant_desc += qtb;
    }
    if (I.has_fast_lmhead()) {
        info.quant_desc += std::string(" + FastLmHead(") + fast_lmhead_short_name(I.fast_lmhead_mode) + ")";
    }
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
        const char* mma_tag = (I.lm_head.quant == QuantKind::MLX_Q8_G64) ? "Q8 MMA" : "Q4 MMA";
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
                         "[qwen4] DFlash 2 draft head: %s over %u (+%u special) rows, BitScreen over %u (+%u special) rows for full vocab\n",
                         mma_tag, I.df.small_vocab, I.df.small_rows - I.df.small_vocab, I.df.bs_vocab, I.df.bs_extra);
        } else if (I.df.bs) {
            std::fprintf(stderr, "[qwen4] DFlash 2 draft head: BitScreen over %u (+%u special) rows\n",
                         I.df.bs_vocab, I.df.bs_extra);
        } else if (I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: %s over %d rows, adaptive %u (+%u special) rows while <= 1/64 tokens past them\n",
                         mma_tag, vocab, I.df.small_vocab, I.df.small_rows - I.df.small_vocab);
        } else {
            std::fprintf(stderr, "[qwen4] DFlash 2 draft head: %s over %d rows\n", mma_tag, vocab);
        }
    }
    info.mapped_weight_bytes = I.store.total_mapped_bytes() +
                               I.store_moe_prefill.total_mapped_bytes() +
                               (I.dyn_moe_cache.ready() ? I.dyn_moe_cache.mapped_bytes() : 0u) +
                               (I.tile_cache.ready() ? I.tile_cache.mapped_bytes() : 0u) +
                               (I.qtip_cache.ready() ? I.qtip_cache.mapped_bytes() : 0u) +
                               (I.fast_lmhead_cache.ready() ? I.fast_lmhead_cache.mapped_bytes() : 0u);
    I.gdn_state_bytes = size_t(n_gdn) * (size_t(bd.conv_kernel - 1) * bd.C() + size_t(bd.Hv) * bd.Dv * bd.Dk) * 4u;
    I.update_kv_cache_bytes();
    info.load_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4Model::~Qwen4Model() = default;

const ModelInfo& Qwen4Model::info() const { return impl_->info; }
int Qwen4Model::position() const { return seq_position(kDefaultSeq); }

void Qwen4Model::Impl::init_batch_runtime(id<MTLDevice> dev, uint64_t phys_ram) {
    // Compute packed per-slot state layout:
    //   [gdn_0.conv, gdn_0.ssm, ..., gdn_{n-1}.conv, gdn_{n-1}.ssm, ple_0, ..., qsa_tail_0, ...]
    // Prefix [gdn..., ple...] is byte-identical to RamSnapshot::state_buf for single-blit snapshot/attach.
    slot_layout.cs_bytes = size_t(bd.conv_kernel - 1u) * bd.C() * sizeof(float);
    slot_layout.ss_bytes = size_t(bd.Hv) * bd.Dv * bd.Dk * sizeof(float);
    slot_layout.gdn_layer_bytes = slot_layout.cs_bytes + slot_layout.ss_bytes;
    slot_layout.gdn_total_bytes = gdn.size() * slot_layout.gdn_layer_bytes;
    slot_layout.ple_offs.clear();
    slot_layout.ple_bytes.clear();
    size_t off = slot_layout.gdn_total_bytes;
    for (const auto& p : ples) {
        const size_t pb = p->conv_state_bytes();
        slot_layout.ple_offs.push_back(off);
        slot_layout.ple_bytes.push_back(pb);
        off += pb;
    }
    slot_layout.ple_total_bytes = off - slot_layout.gdn_total_bytes;
    slot_layout.qsa_tail_base = off;
    slot_layout.qsa_tail_layer_bytes = (bd.qsa && bd.qsa_dims.compress > 0u)
        ? (size_t(bd.qsa_dims.compress) * bd.qsa_dims.ID * sizeof(float))
        : 0ull;
    off += kv.size() * slot_layout.qsa_tail_layer_bytes;
    slot_layout.total_bytes = std::max<size_t>(off, 256ull);

    // Dynamic max_batch_seqs from physical RAM and loop pass count (slot state is 63.1 MiB at T=1, 88.2 MiB at T=2).
    if (phys_ram >= (44ull << 30)) {
        max_batch_seqs = loop.active() ? 8 : 16;
    } else if (phys_ram >= (30ull << 30)) {
        max_batch_seqs = 8;
    } else {
        max_batch_seqs = 4;
    }
    if (auto env_b = options::get_int(options::OptionId::MaxBatchSeqs)) {
        if (*env_b >= 1) max_batch_seqs = std::min(*env_b, kMaxBatchCap);
    }

    // Initialize slot 0 (kDefaultSeq) as in-use; its state_buf is allocated lazily on first multi-seq use.
    for (int i = 0; i < kTotalSeqSlots; ++i) {
        slots[i] = SeqSlot{};
        reset_slot_metadata(slots[i]);
    }
    slots[Model::kDefaultSeq].in_use = true;
    active_seq = Model::kDefaultSeq;
    active_dirty = true;
    spec_owner_seq = Model::kDefaultSeq;

    // Allocate shared multi-seq metadata buffers (batch_logits is allocated lazily only when want_logits=true).
    auto alloc_sh = [&](size_t bytes) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
        if (b == nil) throw std::runtime_error("qwen4: batch metadata buffer allocation failed");
        std::memset([(id<MTLBuffer>)b contents], 0, [(id<MTLBuffer>)b length]);
        return b;
    };
    const size_t init_pt_pages = std::max<size_t>(256u, std::min<size_t>(
        (static_cast<size_t>(ctx_limit) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT, 1024u));
    batch_pt_cap_elems = static_cast<size_t>(kMaxBatchCap) * init_pt_pages;
    buf_batch_pt = alloc_sh(batch_pt_cap_elems * sizeof(uint32_t));
    buf_batch_argmax = alloc_sh(static_cast<size_t>(kMaxBatchCap) * sizeof(uint32_t));
    if (kv.size() * slot_layout.qsa_tail_layer_bytes > 0u) {
        buf_qsa_tail_stage = alloc_sh(kv.size() * slot_layout.qsa_tail_layer_bytes);
    }

    // Compile batched Metal 3.0 pipelines from offline qwen4_batch_m30.metallib.
    @autoreleasepool {
        id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "qwen4_batch_m30.metallib");
        if (lib == nil) throw std::runtime_error("qwen4: embedded qwen4_batch_m30.metallib unavailable");

        const std::vector<std::pair<uint32_t, uint32_t>> gdn_u32 = {
            {mi::fc::FC_GDN_HK, bd.Hk}, {mi::fc::FC_GDN_HV, bd.Hv}
        };
        const std::vector<std::pair<uint32_t, bool>> gdn_b = {
            {mi::fc::FC_GATE_SIGMOID, bd.gate_sigmoid}
        };
        batch_pso.gdn_prework = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_prework_batch", gdn_u32, {}, 0x0032u, true);
        batch_pso.gdn_prework_verify = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_prework_verify_batch", gdn_u32, {}, 0x0032u, true);
        batch_pso.gdn_conv_commit = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_conv_commit_batch", gdn_u32, {}, 0x0u, true);
        batch_pso.gdn_rec = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_recurrence_batch_1024", gdn_u32, gdn_b, 0x0040u, true);
        batch_pso.gdn_rec_verify = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_rec_verify_batch_1024", gdn_u32, gdn_b, 0x0040u, true);
        batch_pso.gdn_commit = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_commit_batch_1024", gdn_u32, {}, 0x0u, true);
        batch_pso.gdn_rec_tg = 1024u;
        if ([(id<MTLComputePipelineState>)batch_pso.gdn_rec maxTotalThreadsPerThreadgroup] < 1024u ||
            [(id<MTLComputePipelineState>)batch_pso.gdn_rec_verify maxTotalThreadsPerThreadgroup] < 1024u ||
            [(id<MTLComputePipelineState>)batch_pso.gdn_commit maxTotalThreadsPerThreadgroup] < 1024u) {
            batch_pso.gdn_rec = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_recurrence_batch_512", gdn_u32, gdn_b, 0x0040u, true);
            batch_pso.gdn_rec_verify = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_rec_verify_batch_512", gdn_u32, gdn_b, 0x0040u, true);
            batch_pso.gdn_commit = q4m::make_tfc_pipeline(dev, lib, "q4b_gdn_commit_batch_512", gdn_u32, {}, 0x0u, true);
            batch_pso.gdn_rec_tg = 512u;
        }

        if (!ples.empty()) {
            const std::vector<std::pair<uint32_t, uint32_t>> ple_u32 = {
                {mi::fc::FC_DIM_D, dims.D}, {mi::fc::FC_HC_BRANCHES, dims.HC},
                {mi::fc::FC_CONV_WIDTH, ples[0]->conv_kernel()}
            };
            batch_pso.ple_conv = q4m::make_tfc_pipeline(dev, lib, "q4b_ple_conv_batch", ple_u32, {}, 0x0010u, true);
            batch_pso.ple_verify = q4m::make_tfc_pipeline(dev, lib, "q4b_ple_verify_batch", ple_u32, {}, 0x0010u, true);
            batch_pso.ple_commit = q4m::make_tfc_pipeline(dev, lib, "q4b_ple_commit_batch", ple_u32, {}, 0x0u, true);
        }

        const std::vector<std::pair<uint32_t, uint32_t>> prep_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, bd.Hq}, {mi::fc::FC_NUM_KV_HEADS, bd.Hkv}, {mi::fc::FC_KV_BITS, bd.kv_bits},
            {mi::fc::FC_IDX_HEADS, bd.qsa ? bd.qsa_dims.IH : 0u},
            {mi::fc::FC_IDX_COMPRESS, bd.qsa ? bd.qsa_dims.compress : 0u}
        };
        batch_pso.attn_prep = q4m::make_tfc_pipeline(
            dev, lib, bd.bkeys_f16 ? "q4b_attn_prep_paged_batch_f16" : "q4b_attn_prep_paged_batch_f32",
            prep_u32, {}, 0x0C18u, true);
        if (bd.qsa) {
            batch_pso.qsa_tail_commit = q4m::make_tfc_pipeline(
                dev, lib, "q4b_qsa_tail_commit_batch", {{mi::fc::FC_IDX_COMPRESS, bd.qsa_dims.compress}}, {}, 0x0u, true);
        }

        const std::vector<std::pair<uint32_t, uint32_t>> dec_u32 = {
            {mi::fc::FC_NUM_Q_HEADS, bd.Hq}, {mi::fc::FC_NUM_KV_HEADS, bd.Hkv}, {mi::fc::FC_KV_BITS, bd.kv_bits}
        };
        batch_pso.attn_dec = q4m::make_tfc_pipeline(dev, lib, "q4b_attn_dec_paged_batch", dec_u32, {}, 0x0u, true);

        if (bd.qsa) {
            const std::vector<std::pair<uint32_t, uint32_t>> qsa_sc_u32 = {
                {mi::fc::FC_IDX_HEADS, bd.qsa_dims.IH}, {mi::fc::FC_IDX_COMPRESS, bd.qsa_dims.compress}
            };
            batch_pso.qsa_score = q4m::make_tfc_pipeline(
                dev, lib, bd.bkeys_f16 ? "q4b_qsa_score_paged_batch_f16" : "q4b_qsa_score_paged_batch_f32",
                qsa_sc_u32, {}, 0x0u, true);

            const std::vector<std::pair<uint32_t, uint32_t>> qsa_tk_u32 = {
                {mi::fc::FC_IDX_COMPRESS, bd.qsa_dims.compress}
            };
            batch_pso.qsa_topk_tg = 1024u;
            batch_pso.qsa_topk_whole = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_topk_whole_batch", qsa_tk_u32, {}, 0x0u, true);
            batch_pso.qsa_topk_part  = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_topk_part_batch",  qsa_tk_u32, {}, 0x0u, true);
            batch_pso.qsa_topk_merge = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_topk_merge_batch", qsa_tk_u32, {}, 0x0u, true);
            if ([(id<MTLComputePipelineState>)batch_pso.qsa_topk_whole maxTotalThreadsPerThreadgroup] < 1024u ||
                [(id<MTLComputePipelineState>)batch_pso.qsa_topk_part  maxTotalThreadsPerThreadgroup] < 1024u ||
                [(id<MTLComputePipelineState>)batch_pso.qsa_topk_merge maxTotalThreadsPerThreadgroup] < 1024u) {
                batch_pso.qsa_topk_tg = 512u;
                batch_pso.qsa_topk_whole = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_topk_whole_batch_tg512", qsa_tk_u32, {}, 0x0u, true);
                batch_pso.qsa_topk_part  = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_topk_part_batch_tg512",  qsa_tk_u32, {}, 0x0u, true);
                batch_pso.qsa_topk_merge = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_topk_merge_batch_tg512", qsa_tk_u32, {}, 0x0u, true);
            }

            const std::vector<std::pair<uint32_t, uint32_t>> qsa_at_u32 = {
                {mi::fc::FC_NUM_Q_HEADS, bd.Hq}, {mi::fc::FC_NUM_KV_HEADS, bd.Hkv},
                {mi::fc::FC_KV_BITS, bd.kv_bits}, {mi::fc::FC_IDX_COMPRESS, bd.qsa_dims.compress}
            };
            batch_pso.qsa_attn16 = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_attn_batch_bk16", qsa_at_u32, {}, 0x0u, true);
            batch_pso.qsa_attn32 = q4m::make_tfc_pipeline(dev, lib, "q4b_qsa_attn_batch_bk32", qsa_at_u32, {}, 0x0u, true);
        }
        batch_pso.ready = true;
    }
}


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
void Qwen4Model::Impl::load_dflash(const std::string& model_dir, const std::string& dflash_dir, bool dflash_explicit) {
    if (dflash_dir.empty() || dflash_dir == "off" || dflash_dir == "none") return;
    if (!lm_head.is_q4() && lm_head.quant != QuantKind::MLX_Q8_G64) {
        std::fprintf(stderr, "[qwen4] Note: DFlash 2 skipped (unsupported lm_head quant)\n");
        return;
    }
    const bool explicit_req = dflash_explicit || (dflash_dir != "auto");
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
        df.engine.reset();
        df.on = false;
        if (explicit_req) throw;
        std::fprintf(stderr, "[qwen4] Warning: DFlash 2 disabled (%s)\n", e.what());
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

    const uint32_t lmh_qs = (lm_head.quant == QuantKind::MLX_Q8_G64) ? 2u : 0u;
    df.pso = df.engine->build_pipelines(ctx, lm_head.w, lm_head.s, lm_head.b, df.sel_top_k, lmh_qs);
    df.fc_sk = df.pso.fc_sk;
    df.down_sk = df.pso.down_sk;

    std::vector<mi::LinearShape> lin_shapes;
    auto want_lin = [&](const DFlashQ4Weight& w, uint32_t roles) {
        std::string why;
        if (!mi::linear_supported(w.out_dim, w.in_dim, &why)) throw std::runtime_error("qwen4 DFlash: " + why);
        const bool a16 = blocks::Q4MatRef{w.w, w.s, w.b, w.out_dim, w.in_dim, w.tile}.aligned16();
        for (auto& s : lin_shapes) {
            if (s.N == w.out_dim && s.K == w.in_dim && s.a16 == a16) { s.roles |= roles; return; }
        }
        lin_shapes.push_back(mi::LinearShape{w.out_dim, w.in_dim, a16, roles});
    };
    const uint32_t fc_roles = (1u << mi::LIN1_ST) | (1u << mi::LIN1_P) | (1u << mi::LIN2_ST) | (1u << mi::LIN2_P) |
                              (1u << mi::LIN3_ST) | (1u << mi::LIN3_P) | (1u << mi::LIN8_ST) | (1u << mi::LIN8_P) |
                              (1u << mi::LIN8_P8) | (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    const uint32_t dn_roles = (1u << mi::LIN8_ST) | (1u << mi::LIN8_P) | (1u << mi::LIN8_P8) |
                              (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    const uint32_t kv_roles = (1u << mi::LIN1_ST) | (1u << mi::LIN2_ST) | (1u << mi::LIN3_ST) | (1u << mi::LIN8_ST) |
                              (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    const uint32_t df_batch_roles = (1u << mi::LIN8_ST) | (1u << mi::LIN16_ST) | (1u << mi::LIN24_ST) | (1u << mi::LINT_ST);
    want_lin(df.engine->fc(), fc_roles);
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = df.engine->layer(l);
        want_lin(dl.attn_kernel_proj, df_batch_roles);
        want_lin(dl.mlp_kernel_proj, df_batch_roles);
        want_lin(dl.q_proj, df_batch_roles);
        want_lin(dl.o_proj, df_batch_roles);
        want_lin(dl.down_proj, dn_roles);
        want_lin(dl.k_proj, kv_roles);
        want_lin(dl.v_proj, kv_roles);
    }
    blocks::LinearExecConfig lcfg;
    lcfg.cache_tag = "tfc_lin_q4df";
    lcfg.enable_tile_q4 = df.engine->has_tiled_mlp();
    lcfg.imm_mask = 0x7u;
    lcfg.tg_mult32 = true;
    df.lin_exec.init(dev, lin_shapes, {{I_df, H}}, lcfg);

    // Speculative verify state (GDN verify tape, logits and argmax rows, plus QSA tree key staging).
    for (int j = 0; j < n_gdn; ++j) verify.gv.push_back(br.new_gdn_verify());
    if (bd.qsa && bd.qsa_dims.ID > 0u && !kv.empty()) {
        const size_t qk_bytes = size_t(q4m::Branches::kDecodeRows) * bd.qsa_dims.ID * sizeof(float);
        verify.qsa_k[0].resize(kv.size(), nil);
        verify.qsa_k[1].resize(kv.size(), nil);
        verify.qsa_k_win.resize(kv.size(), nil);
        for (size_t a = 0; a < kv.size(); ++a) {
            verify.qsa_k[0][a]  = buf(qk_bytes, true);
            verify.qsa_k[1][a]  = buf(qk_bytes, true);
            verify.qsa_k_win[a] = buf(qk_bytes, true);
        }
    }
    verify.vlogits = buf(size_t(q4m::Branches::kVerifyRows) * vocab * 4u, false);
    verify.vargmax = buf(size_t(q4m::Branches::kVerifyRows) * 4u, true);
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
    df.buf_topk_part   = buf(std::max<size_t>(size_t(P), 8u) * max_chunks * df.sel_top_k * sizeof(LogitCand), false);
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
    const auto df_head_opt = options::get_string(options::OptionId::Qwen4DfHead);
    if (df_head_opt.has_value() && *df_head_opt == "q4") df.bs_mode = 0;
    else if (df_head_opt.has_value() && *df_head_opt == "bs") df.bs_mode = 2;
    else df.bs_mode = 1;
    df.bs = (df.bs_mode != 0) && vocab >= 4096 && H % 64u == 0u && H <= 8192u && P >= 1u && P <= 8u;
    df.normal_vocab = std::min<uint32_t>(static_cast<uint32_t>(vocab), 248000u);
    df.small_vocab = std::min<uint32_t>(98304u, df.normal_vocab);
    df.bs_vocab = static_cast<uint32_t>(vocab) / 2048u * 2048u;
    df.bs_small = (df.bs_mode == 2) ? std::min<uint32_t>(98304u, df.bs_vocab) : 0u;
    if (auto ev = options::get_int(options::OptionId::Qwen4DfVocab)) {
        const uint32_t req = static_cast<uint32_t>(std::max(0, *ev));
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
        bso.p_mask = 0u;   // compile p=1..P so batched DFlash chunk remainders (tot_out_P % P) never miss a PSO
        bso.quant_scheme = lmh_qs;
        df.bs_head.init(ctx, lm_head.w.buffer, lm_head.w.offset,
                        lm_head.s.buffer, lm_head.s.offset,
                        lm_head.b.buffer, lm_head.b.offset, bso);
    }
}

void Qwen4Model::Impl::init_verify_compact() {
    if (compactor.ready()) return;
    if (info.vocab_size <= 0) {
        throw std::runtime_error("qwen4: init_verify_compact called before info.vocab_size was initialized");
    }
    compactor.init(ctx, static_cast<uint32_t>(info.vocab_size), q4m::Branches::kVerifyRows, Verify::kMaxVerifyCands);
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
    if (auto home = options::get_string(options::OptionId::Home)) {
        const fs::path h(*home);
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

bool Qwen4Model::has_mtp() const { return impl_->df.on; }
spec::SpecCapabilities Qwen4Model::spec_capabilities() const {
    return spec::SpecCapabilities::qwen4_moe(impl_->df.on, /*has_mtp=*/false);
}
int Qwen4Model::mtp_depth() const {
    return (impl_->df.on && impl_->df.engine) ? (impl_->df.engine->config().block_size - 1) : 0;
}
void Qwen4Model::set_max_spec_tokens(int max_tokens) { impl_->verify.max_spec = max_tokens; }
void Qwen4Model::add_suffix_corpus(const int* tokens, int n_tokens) { impl_->suffix.add_repo_doc(tokens, n_tokens); }
void Qwen4Model::Impl::attach_ane_proj(std::unique_ptr<q4m::AneProj> proj, const std::string& dir,
                                       const std::string& fmt, int min_tokens) {
    if (!proj) {
        std::lock_guard<std::mutex> lk(ane_mtx);
        ane_bg_active = false;
        return;
    }
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: ANE buffer allocation failed");
        return b;
    };
    const size_t R = dims.max_rows;
    const bool has_out = proj->has_out();
    const bool has_sh = proj->has_sh();
    const int proj_rows = proj->rows();
    const double proj_load_ms = proj->load_ms();
    const int eff_min = (min_tokens >= 2) ? min_tokens : 0;

    // Allocate ALL chunk buffers into temporary locals FIRST so any OOM leaves Impl untouched.
    id tmp_e1 = buf(R * dims.D * 4, true);
    id tmp_h1 = buf(R * dims.HC * dims.D * 4, false);
    id tmp_x1 = buf(R * dims.D * 2, false);
    id tmp_y1 = buf(R * dims.D * 4, false);
    id tmp_inject1 = buf(R * dims.HC * 4, false);
    id tmp_h_anchor1 = nil, tmp_h_sprev1 = nil, tmp_h_s01 = nil;
    if (loop.active()) {
        tmp_h_anchor1 = buf(R * dims.HC * dims.D * 4, false);
        tmp_h_sprev1  = buf(R * dims.HC * dims.D * 4, false);
        if (h_s0 != nil) tmp_h_s01 = buf(R * dims.HC * dims.D * 4, false);
    }
    id tmp_e2 = nil, tmp_h2 = nil, tmp_x2 = nil, tmp_y2 = nil, tmp_inject2 = nil;
    id tmp_h_anchor2 = nil, tmp_h_sprev2 = nil, tmp_h_s02 = nil;
    if (has_out) {
        tmp_e2 = buf(R * dims.D * 4, true);
        tmp_h2 = buf(R * dims.HC * dims.D * 4, false);
        tmp_x2 = buf(R * dims.D * 2, false);
        tmp_y2 = buf(R * dims.D * 4, false);
        tmp_inject2 = buf(R * dims.HC * 4, false);
        if (loop.active()) {
            tmp_h_anchor2 = buf(R * dims.HC * dims.D * 4, false);
            tmp_h_sprev2  = buf(R * dims.HC * dims.D * 4, false);
            if (h_s0 != nil) tmp_h_s02 = buf(R * dims.HC * dims.D * 4, false);
        }
    }

    std::vector<id> ane_allocs;
    bool res_registered = false;
    bool res_committed = false;
    if (ctx.supports_residency_set()) {
        ane_allocs = proj->all_buffers();
        for (id b : {tmp_e1, tmp_h1, tmp_x1, tmp_y1, tmp_inject1, tmp_h_anchor1, tmp_h_sprev1, tmp_h_s01,
                     tmp_e2, tmp_h2, tmp_x2, tmp_y2, tmp_inject2, tmp_h_anchor2, tmp_h_sprev2, tmp_h_s02}) {
            if (b != nil) ane_allocs.push_back(b);
        }
        ctx.add_resident_allocations(ane_allocs, /*commit_now=*/true, /*required=*/false);
        res_registered = true;
    }
    OnUnwind rollback_res([&]() {
        if (res_registered && !res_committed && !ane_allocs.empty()) {
            ctx.remove_resident_allocations(ane_allocs, /*commit_now=*/true);
        }
    });

    // Commit buffers, residency tracking, ane pointer, and ane_bg_active atomically under ane_mtx so
    // there is zero window where ane_bg_active == false && ane == nullptr (or half-attached buffers).
    {
        std::lock_guard<std::mutex> lk(ane_mtx);
        if (!ane_allocs.empty()) {
            ane_res_allocs.insert(ane_res_allocs.end(), ane_allocs.begin(), ane_allocs.end());
        }
        res_committed = true;
        e1 = tmp_e1;
        h1 = tmp_h1;
        x1 = tmp_x1;
        y1 = tmp_y1;
        inject1 = tmp_inject1;
        h_anchor1 = tmp_h_anchor1;
        h_sprev1 = tmp_h_sprev1;
        h_s01 = tmp_h_s01;
        e2 = tmp_e2;
        h2 = tmp_h2;
        x2 = tmp_x2;
        y2 = tmp_y2;
        inject2 = tmp_inject2;
        h_anchor2 = tmp_h_anchor2;
        h_sprev2 = tmp_h_sprev2;
        h_s02 = tmp_h_s02;
        ane_min = eff_min;
        ane = std::move(proj);
        ane_bg_active = false;
    }
    const size_t n_packs = layers.size() * (1u + (has_sh ? 1u : 0u) + (has_out ? 1u : 0u));
    std::fprintf(stderr, "[qwen4] ANE prefill: %zu packs (%s, %d rows%s%s%s) from %s, loaded in %.0f ms\n",
                 n_packs, fmt.c_str(), proj_rows, has_sh ? ", sh" : "",
                 has_out ? ", out" : "", loop.active() ? ", loop-aware" : "",
                 dir.c_str(), proj_load_ms);
}

void Qwen4Model::Impl::poll_ane_ready() {
    if (ane_bg_settled.load(std::memory_order_acquire) || !ane_bg_done.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> poll_lk(ane_poll_mtx);
    std::thread th_join;
    int min_tok = 0;
    {
        std::lock_guard<std::mutex> lk(ane_mtx);
        if (!ane_bg_active) {
            ane_bg_settled.store(true, std::memory_order_release);
            return;
        }
        if (ane_bg_thread.joinable()) th_join = std::move(ane_bg_thread);
        min_tok = ane_min;
    }
    if (th_join.joinable()) th_join.join();
    std::unique_ptr<q4m::AneProj> staged = std::move(ane_bg_staged);
    const std::string dir = ane_bg_dir;
    const std::string fmt = ane_bg_fmt;
    const std::string err = ane_bg_err;
    if (staged) {
        bool attached = false;
        std::string attach_err;
        try {
            @try {
                attach_ane_proj(std::move(staged), dir, fmt, min_tok);
                attached = true;
            } @catch (NSException* ex) {
                attach_err = (ex != nil && ex.reason != nil) ? std::string([ex.reason UTF8String]) : "NSException";
            }
        } catch (const std::exception& e) {
            attach_err = e.what();
        } catch (...) {
            attach_err = "unknown exception";
        }
        if (!attached) {
            {
                std::lock_guard<std::mutex> lk(ane_mtx);
                ane_bg_active = false;
            }
            std::fprintf(stderr, "[qwen4] ANE prefill attach failed (%s); running on the GPU only\n",
                         attach_err.empty() ? "unknown error" : attach_err.c_str());
        }
    } else {
        {
            std::lock_guard<std::mutex> lk(ane_mtx);
            ane_bg_active = false;
        }
        if (!err.empty() && err != "cancelled") {
            std::fprintf(stderr, "[qwen4] ANE prefill unavailable (%s); running on the GPU only\n", err.c_str());
        }
    }
    ane_bg_settled.store(true, std::memory_order_release);
}

bool Qwen4Model::ane_prefill() const {
    if (!impl_) return false;
    impl_->poll_ane_ready();
    std::lock_guard<std::mutex> lk(impl_->ane_mtx);
    return impl_->ane != nullptr;
}
bool Qwen4Model::has_ane() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->ane_mtx);
    return impl_->ane != nullptr || impl_->ane_bg_active;
}
int Qwen4Model::preferred_prefill_chunk_tokens() const noexcept {
    if (!impl_ || !impl_->ane_enabled.load(std::memory_order_relaxed)) return 512;
    const int max_rows = std::max(1, static_cast<int>(impl_->dims.max_rows));
    const bool unaligned = impl_->ane_unaligned.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(impl_->ane_mtx);
    if (impl_->ane != nullptr) {
        const int rows = std::max(1, impl_->ane->rows());
        const int subs = std::max(1, std::min(impl_->ane->subs(), std::max(1, max_rows / rows)));
        const int slot_cap = std::min(max_rows, rows * subs);
        if (impl_->ane->has_out()) {
            return unaligned ? std::min(3 * slot_cap, 4096) : std::min(3 * slot_cap, 3072);
        }
        return std::min(2 * slot_cap, 1024);
    }
    if (impl_->ane_bg_active) {
        return unaligned ? std::min(3 * max_rows, 4096) : std::min(3 * max_rows, 3072);
    }
    return 512;
}
void Qwen4Model::set_ane_enabled(bool enabled) noexcept {
    if (impl_) impl_->ane_enabled.store(enabled, std::memory_order_relaxed);
}
void Qwen4Model::set_ane_unaligned(bool enabled) noexcept {
    if (impl_) impl_->ane_unaligned.store(enabled, std::memory_order_relaxed);
}
uint64_t Qwen4Model::ane_offload_calls() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->ane_mtx);
    return impl_->ane ? impl_->ane->offload_calls() : 0u;
}
uint64_t Qwen4Model::ane_offload_tokens() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->ane_mtx);
    return impl_->ane ? impl_->ane->offload_tokens() : 0u;
}
void Qwen4Model::reset_ane_offload_counters() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->ane_mtx);
    if (impl_->ane) impl_->ane->reset_offload_counters();
}



} // namespace mi
