#include "qwen38_internal.hpp"

namespace mi {

namespace {

static inline uint64_t query_physical_ram_bytes() {
    if (const char* sim = std::getenv("MOMETAL_SIMULATE_RAM_GB"); sim && sim[0] != '\0') {
        char* endp = nullptr;
        const double gb = std::strtod(sim, &endp);
        if (endp != sim && gb > 0.0 && std::isfinite(gb)) {
            return static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
        }
    }
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && len == sizeof(mem_bytes)) {
        return mem_bytes;
    }
    return 0;
}

static inline uint64_t estimate_model_safetensors_bytes(const std::string& model_dir) {
    if (model_dir.empty()) return 0;
    std::error_code ec;
    uint64_t total = 0;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (entry.is_regular_file(fec) && !fec && entry.path().extension() == ".safetensors") {
            const uint64_t sz = entry.file_size(fec);
            if (!fec) total += sz;
        }
    }
    return total;
}

static inline bool can_access_aned_cache(int* out_errno = nullptr) {
#ifdef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
    if (out_errno) *out_errno = EPERM;
    return false;
#else
    if (const char* sim = std::getenv("MOMETAL_SIMULATE_SIP"); sim && std::strcmp(sim, "1") == 0) {
        if (out_errno) *out_errno = EPERM;
        return false;
    }
    if (access("/Library/Caches/com.apple.aned", R_OK | X_OK) == 0) {
        if (out_errno) *out_errno = 0;
        return true;
    }
    if (out_errno) *out_errno = errno;
    return false;
#endif
}

static std::string resolve_auto_dflash_dir(const std::string& model_dir, int hidden_size, int vocab_size, int num_layers) {
    namespace fs = std::filesystem;

    auto is_valid_dflash_dir = [&](const fs::path& dir) -> bool {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return false;
        fs::path cfg_path = dir / "config.json";
        if (!fs::is_regular_file(cfg_path, ec)) return false;

        bool has_safetensors = false;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.path().extension() == ".safetensors") {
                std::error_code e2;
                if (fs::is_regular_file(entry.path(), e2)) {
                    has_safetensors = true;
                    break;
                }
            }
        }
        if (!has_safetensors) return false;

        try {
            Json j = parse_json(read_file_to_string(cfg_path.string()));
            if (!j.is_object()) return false;
            bool saw_hidden = false, saw_vocab = false;
            auto check_dims = [&](const Json& obj) -> bool {
                if (obj.contains("hidden_size") && obj["hidden_size"].is_number()) {
                    saw_hidden = true;
                    if (static_cast<int>(obj["hidden_size"].as_int(-1)) != hidden_size) return false;
                }
                if (obj.contains("vocab_size") && obj["vocab_size"].is_number()) {
                    saw_vocab = true;
                    if (static_cast<int>(obj["vocab_size"].as_int(-1)) != vocab_size) return false;
                }
                if (obj.contains("dflash_config") && obj["dflash_config"].is_object()) {
                    const Json& dc = obj["dflash_config"];
                    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                        for (const auto& idv : dc["target_layer_ids"].as_array()) {
                            int lid = static_cast<int>(idv.as_int(-1));
                            if (lid < 0 || lid >= num_layers) return false;
                        }
                    }
                }
                return true;
            };
            if (!check_dims(j)) return false;
            if (j.contains("text_config") && j["text_config"].is_object()) {
                if (!check_dims(j["text_config"])) return false;
            }
            return saw_hidden && saw_vocab;
        } catch (...) {
            return false;
        }
    };

    auto scan_hf_snapshots = [&](const fs::path& snaps_dir) -> std::string {
        std::error_code ec;
        if (!fs::is_directory(snaps_dir, ec)) return "";
        std::vector<std::pair<fs::file_time_type, fs::path>> snaps;
        for (const auto& entry : fs::directory_iterator(snaps_dir, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!fs::is_directory(entry.path(), e2)) continue;
            auto mtime = fs::last_write_time(entry.path(), e2);
            if (e2) mtime = fs::file_time_type::min();
            snaps.emplace_back(mtime, entry.path());
        }
        std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first; // newest mtime first
            return a.second.string() > b.second.string();
        });
        for (const auto& sp : snaps) {
            if (is_valid_dflash_dir(sp.second)) return sp.second.string();
        }
        return "";
    };

    std::string base = model_dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();

    // 1. <model_dir>/dflash
    fs::path c1 = fs::path(base) / "dflash";
    if (is_valid_dflash_dir(c1)) return c1.string();

    // 2. <model_dir>-dflash
    fs::path c2(base + "-dflash");
    if (is_valid_dflash_dir(c2)) return c2.string();

    const char* home_env = std::getenv("HOME");
    if (home_env && home_env[0] != '\0') {
        fs::path home(home_env);

        // 3. $HOME/models/Qwen3.8-27B-DFlash2
        fs::path c3 = home / "models" / "Qwen3.8-27B-DFlash2";
        if (is_valid_dflash_dir(c3)) return c3.string();

        // 4. $HOME/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/
        std::string c4 = scan_hf_snapshots(
            home / ".cache" / "huggingface" / "hub" / "models--incoai--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!c4.empty()) return c4;

        // 5. $HOME/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/
        std::string c5 = scan_hf_snapshots(
            home / ".cache" / "huggingface" / "hub" / "models--z-lab--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!c5.empty()) return c5;
    }

    return "";
}

} // namespace

Qwen38Model::Q4Weight Qwen38Model::load_q4(const SafetensorsStore& st, const std::string& prefix,
                                           int expect_out, int expect_in) {
    Q4Weight q;
    q.w = st.get(prefix + ".weight");
    q.s = st.get(prefix + ".scales");
    q.b = st.get(prefix + ".biases");
    if (q.w.shape.size() != 2) {
        throw std::runtime_error(prefix + ".weight: expected a 2-D packed 4-bit weight");
    }
    q.out_dim = static_cast<uint32_t>(q.w.shape[0]);
    q.in_dim = static_cast<uint32_t>(q.w.shape[1] * 8);
    // Kernels size their buffers from config.json, so a weight of another size would read and write past them.
    if ((expect_out > 0 && q.out_dim != static_cast<uint32_t>(expect_out)) ||
        (expect_in > 0 && q.in_dim != static_cast<uint32_t>(expect_in))) {
        throw std::runtime_error(prefix + ".weight is " + std::to_string(q.out_dim) + " x " + std::to_string(q.in_dim) +
                                 " but config.json implies " + (expect_out > 0 ? std::to_string(expect_out) : "any") +
                                 " x " + (expect_in > 0 ? std::to_string(expect_in) : "any"));
    }
    return q;
}

// ANE arguments of the constructor, and the pack directory and tag that resolve_ane_pack derives from them.
// ane_share_layers refers to the constructor argument, which resolve_ane_pack sets to 0 for the CoreML-only path.
struct Qwen38Model::AneCtorState {
    const std::string& ane_models_dir;
    const std::string& ane_tag;
    int& ane_share_layers;
    int ane_rows;
    bool ane_conv4d;
    bool ane_share_explicit;
    std::string resolved_ane{};  // empty selects the GPU-only path
    std::string effective_tag{};
};

Qwen38Model::Qwen38Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len,
                         const std::string& mtp_dir, int mtp_depth, bool enable_pld,
                         const std::string& ane_models_dir, const std::string& ane_tag,
                         int kv_bits, int ane_share_layers, int sparse_kv_budget,
                         const std::string& dflash_dir, int ane_rows,
                         bool ane_conv4d, bool ane_share_explicit)
    : ctx_(ctx), max_seq_len_(max_seq_len), kv_bits_(kv_bits), sparse_kv_budget_(sparse_kv_budget),
      pld_enabled_(enable_pld),
      mtp_depth_(std::clamp(mtp_depth, 1, MAX_VERIFY - 1)) {
    if (kv_bits_ != 16 && kv_bits_ != 8 && kv_bits_ != 4) {
        throw std::runtime_error("Unsupported --kv-bits value (expected 16, 8, or 4): " + std::to_string(kv_bits_));
    }
    auto t0 = std::chrono::steady_clock::now();

    std::string shader_dir = MOMETAL_SHADER_DIR;
    load_base_pipelines(shader_dir);
    // The Q4, GDN-WY, wide-DAG, ANE, MTP, flat-KV and BitScreen pipelines are compiled further down, only
    // for the features and weight alignments of the loaded model.

    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    read_config(cfg, tc);
    compile_attn_pipelines();
    probe_metal4_backend();

    AneCtorState ane_st{ane_models_dir, ane_tag, ane_share_layers, ane_rows, ane_conv4d, ane_share_explicit};
    resolve_ane_pack(model_dir, ane_st);
    // The main store skips the vision weights: the vision tower loads them on the first image. It also skips
    // an untied embed_tokens, which is loaded later through CpuMmapQ4Weight or embed_store_ (see below).
    const bool tie_word_embeddings = tc.contains("tie_word_embeddings")
        ? tc["tie_word_embeddings"].as_bool(false)
        : (cfg.contains("tie_word_embeddings") ? cfg["tie_word_embeddings"].as_bool(false) : false);
    std::vector<std::string> skip_prefixes = {
        "vision_tower.",
        "model.visual.",
        "visual."
    };
    if (!tie_word_embeddings) {
        skip_prefixes.push_back("language_model.model.embed_tokens.");
        skip_prefixes.push_back("model.language_model.embed_tokens.");
        skip_prefixes.push_back("model.embed_tokens.");
    }
    std::string resolved_dflash;
    if (!dflash_dir.empty() && dflash_dir != "off" && dflash_dir != "none") {
        if (dflash_dir == "auto") {
            resolved_dflash = resolve_auto_dflash_dir(model_dir, hidden_size_, vocab_size_, num_layers_);
        } else {
            resolved_dflash = dflash_dir;
        }
    }
    const bool want_dflash = !resolved_dflash.empty();
    if (want_dflash || mtp_dir == "off" || mtp_dir == "none") {
        skip_prefixes.push_back("mtp.");
    }
    init_ane(ane_st.resolved_ane, ane_st.effective_tag, ane_share_layers, shader_dir, skip_prefixes);
    init_tile_cache(model_dir, skip_prefixes);

    std::string model_pfx = load_weight_store(model_dir, skip_prefixes, tie_word_embeddings);
    size_t kv_bytes = load_layers(model_pfx);

    // Residency registrations made in the constructor (for example KV slab 0) are removed from
    // ctx_.residency_set() if the constructor throws, before the member buffers are destroyed.
    struct CtorResidencyGuard {
        Qwen38Model* self;
        bool committed = false;
        ~CtorResidencyGuard() {
            if (!committed && self->ctx_.supports_residency_set()) {
                std::vector<id> dead = self->resident_slab_bufs_;
                dead.insert(dead.end(), self->keep_warm_bufs_.begin(), self->keep_warm_bufs_.end());
                if (self->scratch_arena_.heap() != nil) dead.push_back(self->scratch_arena_.heap());
                if (!dead.empty()) {
                    self->ctx_.remove_resident_allocations(dead, /*commit_now=*/true);
                }
                self->resident_slab_bufs_.clear();
                self->keep_warm_bufs_.clear();
            }
        }
    } ctor_res_guard{this, false};

    init_kv_pool(kv_bytes);

    // Scratch row capacities, computed before the MTP buffers, which are sized by C_attn. With the ANE,
    // attention and MTP scratch hold one half plus a 64-row GPU tail (512 + 64 rows with the defaults).
    // MLP scratch stays at chunk_size_ rows.
    size_t C_mlp  = static_cast<size_t>(chunk_size_);
    size_t C_attn = (ane_ && ane_->ready())
        ? std::max(std::max<size_t>(C_mlp, 512u),
                   static_cast<size_t>(ane_->active_subs() * ane_->block_rows() + 64))
        : std::max<size_t>(C_mlp, 512u);
    c_attn_ = C_attn;

    load_dflash(want_dflash, resolved_dflash, C_attn, kv_bytes);
    load_mtp(model_dir, mtp_dir, C_attn, kv_bytes);
    compile_weight_pipelines();
    init_kgen_mlp();
    init_stage_prof();
    init_gen_gdn_rest();
    init_gen_proj();
    init_gen_d1();
    alloc_verify_buffers(kv_bytes);
    load_embed_tokens(model_dir, model_pfx);

    // Vision tower, created lazily: no vision memory or shader compilation until the first image.
    vision_ = QwenVisionTower::create_lazy(ctx_, model_dir);

    alloc_scratch_buffers(C_mlp, C_attn);
    init_bitscreen(kv_bytes);
    load_special_tokens(cfg, tc, model_dir);

    if (mtp_loaded_ || dflash_loaded_) {
        init_draft_row_map();
    }

    fill_model_info(model_dir, kv_bytes);

    reset();

    collect_keep_warm_buffers();
    ctx_.flush_pso_cache();
    last_ane_warm_ = std::chrono::steady_clock::now();
    has_ane_warm_ = true;

    auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ctor_res_guard.committed = true;
}

id Qwen38Model::pso_q4_a16(const std::string& fn, bool is_swiglu) {
    PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true)
                                : PipelineHints::q4_weights(/*tg_mult32=*/true);
    return ctx_.pipeline_u32_constants("common", fn, fn + "_a16", {}, {{30u, true}}, h);
}

id Qwen38Model::make_lmh_max(const std::string& fn, bool indexed, bool a16) {
    std::vector<std::pair<uint32_t, bool>> bc = {{5u, indexed}};
    if (a16) bc.push_back({30u, true});
    PipelineHints h = PipelineHints::q4_weights(/*tg_mult32=*/true);
    return ctx_.pipeline_u32_constants("common", fn, "", {}, bc, h);
}

id Qwen38Model::make_q_prep(bool hier, uint32_t pos_mode) {
    std::string key = "h" + std::to_string(hier ? 1 : 0) + "_p" + std::to_string(pos_mode);
    return ctx_.pipeline_u32_constants("qwen38", "qwen_full_attn_q_prep_unified", key,
                                       {{1u, pos_mode}}, {{3u, hier}});
}

id Qwen38Model::make_kv_prep(uint32_t bits, uint32_t pos_mode, bool paged) {
    std::string key = "b" + std::to_string(bits) + "_p" + std::to_string(pos_mode) + (paged ? "_pg" : "_fl");
    return ctx_.pipeline_u32_constants("qwen38", "qwen_full_attn_kv_prep_unified", key,
                                       {{0u, bits}, {1u, pos_mode}}, {{2u, paged}});
}

id Qwen38Model::make_hier_prefill(uint32_t bits, bool paged) {
    std::string key = "b" + std::to_string(bits) + (paged ? "_pg" : "_fl");
    return ctx_.pipeline_u32_constants("qwen38", "qwen_gqa_prefill_flash_hier_unified", key,
                                       {{0u, bits}}, {{2u, paged}});
}

id Qwen38Model::make_quest_bounds(uint32_t bits, bool paged) {
    std::string key = "b" + std::to_string(bits) + (paged ? "_pg" : "_fl");
    return ctx_.pipeline_u32_constants("qwen38", "qwen_quest_build_bounds_unified", key,
                                       {{0u, bits}}, {{2u, paged}});
}

void Qwen38Model::load_base_pipelines(const std::string& shader_dir) {
    ctx_.load_shader_file("common", shader_dir + "/common.metal");
    ctx_.load_shader_file("unified_attn", shader_dir + "/unified_attn.metal");
    ctx_.load_shader_file("qwen38", shader_dir + "/qwen38.metal");

    pso_embed_           = ctx_.pipeline("common", "embed_q4_g64_f32");
    pso_mma_sk_reduce_   = ctx_.pipeline("common", "mma_qmm8_sk_reduce");
    pso_mma_sk_reduce_norm_f16_      = ctx_.pipeline_u32_constants("common", "mma_qmm8_sk_reduce_rmsnorm_f16_unified", "", {}, {{4u, false}});
    pso_mma_sk_reduce_dual_norm_f16_ = ctx_.pipeline_u32_constants("common", "mma_qmm8_sk_reduce_rmsnorm_f16_unified", "", {}, {{4u, true}});
    pso_mma_sk_reduce_rmsnorm_mt_p1_ = ctx_.pipeline("common", "mma_sk_reduce_rmsnorm_mt_p1");
    pso_mma_sk_reduce_rmsnorm_mt_p2_ = ctx_.pipeline_u32_constants("common", "mma_sk_reduce_rmsnorm_mt_p2_unified", "", {}, {{4u, false}});
    pso_mma_sk_reduce_dual_norm_mt_p2_ = ctx_.pipeline_u32_constants("common", "mma_sk_reduce_rmsnorm_mt_p2_unified", "", {}, {{4u, true}});
    pso_qmm_q4_in_proj_ab16_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_in_proj_ab16_f16x");
    pso_mma_in_proj_ab_f16x_   = ctx_.pipeline("common", "mma_qmm8_in_proj_ab_f16x");
    pso_rmsnorm_         = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, false}, {4u, false}});
    pso_rmsnorm_f16_     = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, true},  {4u, false}});
    pso_rmsnorm_dual_    = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, true},  {4u, true}});
    pso_swiglu_f16_      = ctx_.pipeline_u32_constants("common", "swiglu_f32_unified", "", {}, {{3u, true}});
    pso_copy_            = ctx_.pipeline("common", "vec_copy_f32");
    pso_argmax1_         = ctx_.pipeline("common", "argmax_stage1");
    pso_argmax2_         = ctx_.pipeline("common", "argmax_stage2");

    pso_gdn_prework_fused_            = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_unified", "dec_f32", {}, {{5u, false}, {6u, false}});
    pso_gdn_prework_tree_             = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_tree_unified",   "narrow", {}, {{7u, false}});
    pso_gdn_prework_replay_path_      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_replay_unified", "narrow", {}, {{7u, false}});
    pso_gdn_rec_tree_                 = ctx_.pipeline("qwen38", "qwen_gdn_recurrence_tree");

    pso_fa_q_prep_[0][0]  = make_q_prep(false, 0u);
    pso_fa_q_prep_[1][0]  = make_q_prep(true,  0u);
    pso_fa_q_prep_[0][1]  = make_q_prep(false, 1u);
    pso_fa_q_prep_[1][1]  = make_q_prep(true,  1u);
    pso_fa_q_prep_[0][2]  = make_q_prep(false, 2u);
    pso_scatter_embeds_   = ctx_.pipeline("qwen38", "qwen_scatter_embeds");
    pso_kv_copy_page_     = ctx_.pipeline("qwen38", "qwen_kv_copy_page");
    pso_kv_compact_paged_ = ctx_.pipeline_u32_constants("qwen38", "qwen_kv_compact_paged_unified", "narrow", {}, {{7u, false}});
    pso_kv_paged_transfer_ = ctx_.pipeline("qwen38", "qwen_kv_paged_transfer");
    pso_copy_hid_path_    = ctx_.pipeline("qwen38", "qwen_copy_hid_path");

    {
        const uint32_t kb = static_cast<uint32_t>(kv_bits_);
        pso_fa_kv_prep_paged_[0]   = make_kv_prep(kb, 0u, true);
        pso_fa_kv_prep_paged_[1]   = make_kv_prep(kb, 1u, true);
        pso_fa_kv_prep_paged_[2]   = make_kv_prep(kb, 2u, true);
        pso_fa_prefill_hier_paged_ = make_hier_prefill(kb, true);
        if (sparse_kv_budget_ > 0) {
            pso_quest_build_bounds_paged_ = make_quest_bounds(kb, true);
        }
    }
    if (sparse_kv_budget_ > 0) {
        pso_quest_score_pages_          = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_score_pages_unified", "s1",  {}, {{10u, false}});
        pso_quest_select_topk_          = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_select_topk_unified", "s1",  {}, {{10u, false}});
        pso_quest_score_pages_mblock8_  = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_score_pages_unified", "mb8", {}, {{10u, true}});
        pso_quest_select_topk_mblock8_  = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_select_topk_unified", "mb8", {}, {{10u, true}});
    }
}

void Qwen38Model::read_config(const Json& cfg, const Json& tc) {
    hidden_size_        = static_cast<int>(tc["hidden_size"].as_int(5120));
    intermediate_size_  = static_cast<int>(tc["intermediate_size"].as_int(17408));
    num_layers_         = static_cast<int>(tc["num_hidden_layers"].as_int(64));
    vocab_size_         = static_cast<int>(tc["vocab_size"].as_int(248320));
    full_attn_interval_ = static_cast<int>(tc["full_attention_interval"].as_int(4));
    num_heads_          = static_cast<int>(tc["num_attention_heads"].as_int(24));
    num_kv_heads_       = static_cast<int>(tc["num_key_value_heads"].as_int(4));
    head_dim_           = static_cast<int>(tc["head_dim"].as_int(256));
    rms_eps_            = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    lin_num_k_heads_    = static_cast<int>(tc["linear_num_key_heads"].as_int(16));
    lin_num_v_heads_    = static_cast<int>(tc["linear_num_value_heads"].as_int(48));
    lin_head_k_dim_     = static_cast<int>(tc["linear_key_head_dim"].as_int(128));
    lin_head_v_dim_     = static_cast<int>(tc["linear_value_head_dim"].as_int(128));
    lin_conv_dim_       = 2 * lin_num_k_heads_ * lin_head_k_dim_ + lin_num_v_heads_ * lin_head_v_dim_;

    double partial_rot = tc["partial_rotary_factor"].as_double(0.25);
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const auto& rp = tc["rope_parameters"];
        if (rp.contains("partial_rotary_factor")) partial_rot = rp["partial_rotary_factor"].as_double(0.25);
        if (rp.contains("rope_theta")) rope_theta_ = static_cast<float>(rp["rope_theta"].as_double(10000000.0));
    }
    rotary_dim_ = static_cast<int>(std::round(head_dim_ * partial_rot));
    image_token_id_ = static_cast<int>(cfg["image_token_id"].as_int(248056));

    // ane_min_ is the shortest prefill chunk sent to the ANE. It rises with the GPU core count.
    const int est_gpu_cores = ctx_.estimated_gpu_cores();
    ane_min_ = (est_gpu_cores <= 12) ? 64
             : ((est_gpu_cores <= 20) ? 96
             : ((est_gpu_cores <= 32) ? 128
             : ((est_gpu_cores >= 60) ? 320 : 176)));
}

void Qwen38Model::compile_attn_pipelines() {
    blocks::AttnExecConfig acfg;
    acfg.Hq = static_cast<uint32_t>(num_heads_);
    acfg.Hkv = static_cast<uint32_t>(num_kv_heads_);
    acfg.Dh = static_cast<uint32_t>(head_dim_);
    acfg.kv_bits = static_cast<uint32_t>(kv_bits_);
    acfg.enable_p1_scalar = true;
    acfg.enable_p1_2d     = (head_dim_ == 256);
    acfg.enable_p1_bq48   = (head_dim_ == 256);
    acfg.enable_p1_m1_reg = (head_dim_ == 256);
    acfg.enable_p1_reg4d  = (head_dim_ == 256);
    acfg.enable_prep      = false;
    acfg.cache_tag        = "uattn_q38";
    attn_exec_.init(ctx_.device(), acfg);
}

void Qwen38Model::probe_metal4_backend() {
    metal4_nax_active_ = blocks::LinearExec::probe_metal4_nax(ctx_);
}

void Qwen38Model::resolve_ane_pack(const std::string& model_dir, AneCtorState& st) {
#ifdef MOMETAL_PUBLIC_FRAMEWORKS_ONLY
    (void)model_dir;
    (void)can_access_aned_cache;
    (void)estimate_model_safetensors_bytes;
    (void)query_physical_ram_bytes;
    st.resolved_ane.clear();
    st.effective_tag.clear();
    st.ane_share_layers = 0;
    return;
#else
    const std::string& ane_models_dir = st.ane_models_dir;
    const std::string& ane_tag = st.ane_tag;
    int& ane_share_layers = st.ane_share_layers;
    const int ane_rows = st.ane_rows;
    const bool ane_conv4d = st.ane_conv4d;
    const bool ane_share_explicit = st.ane_share_explicit;

    // ANE MLP accelerator over CoreML and IOSurfaces. With ane_share_layers > 0 the GPU reads the ANE's
    // compiled model.hwx, so the MLP weights exist once. With ane_share_layers == 0 (--no-ane-share) the ANE
    // is loaded through CoreML only and /Library/Caches/com.apple.aned is not probed.
    std::string resolved_ane = ane_models_dir;
    std::string auto_fmt = resolve_ane_build_format("auto");
    std::string effective_tag = ane_tag;
    if (resolved_ane.empty() || resolved_ane == "off" || resolved_ane == "none") {
        resolved_ane.clear();
    } else if (ane_share_layers > 0) {
        const AneHostPolicy host_pol = probe_ane_host_policy();
        int aned_err = EPERM;
        if (host_pol.simulate_sip || !can_access_aned_cache(&aned_err)) {
            const bool prefer_m4_gpu = metal4_nax_active_ && ctx_.supports_apple10();
            uint64_t base_bytes = estimate_model_safetensors_bytes(model_dir);
            if (base_bytes == 0) {
                base_bytes = static_cast<uint64_t>(num_layers_) *
                    (3ull * static_cast<uint64_t>(hidden_size_) * static_cast<uint64_t>(intermediate_size_) +
                     4ull * static_cast<uint64_t>(hidden_size_) * static_cast<uint64_t>(hidden_size_)) *
                    55ull / 100ull;
            }
            const uint64_t ane_extra_bytes =
                static_cast<uint64_t>(num_layers_) * 3ull * static_cast<uint64_t>(hidden_size_) *
                static_cast<uint64_t>(intermediate_size_) * 60ull / 100ull + (512ull << 20);
            const uint64_t reserve_bytes = (base_bytes >= (4ull << 30)) ? (4ull << 30) : (2ull << 30);
            const uint64_t total_ram = (host_pol.total_ram_bytes > 0) ? host_pol.total_ram_bytes : query_physical_ram_bytes();
            const uint64_t needed_bytes = base_bytes + ane_extra_bytes + reserve_bytes;
            const bool ram_ok = (total_ram > 0) && (needed_bytes <= (total_ram * 85ull / 100ull));
            const double extra_gib = static_cast<double>(ane_extra_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double needed_gib = static_cast<double>(needed_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double ram_gib = static_cast<double>(total_ram) / (1024.0 * 1024.0 * 1024.0);

            if (ane_share_explicit) {
                std::fprintf(stderr,
                             "[ane-share] Explicit --ane-share requires readable /Library/Caches/com.apple.aned (%s); "
                             "refusing silent 2-copy CoreML fallback (+%.1f GiB RAM) and falling back to GPU-only.\n"
                             "[ane-share] (Pass --no-ane-share to explicitly opt into 2-copy CoreML ANE.)\n",
                             std::strerror(aned_err), extra_gib);
                resolved_ane.clear();
            } else if (!prefer_m4_gpu && ram_ok) {
                // Continue as with --no-ane-share: CoreML ANE with a second copy of the MLP weights.
                ane_share_layers = 0;
                std::fprintf(stderr,
                             "[ane] SIP restricts /Library/Caches/com.apple.aned; auto-enabling SIP-safe CoreML ANE prefill (--no-ane-share, ~+%.1f GiB RAM on %.0f GiB Mac).\n"
                             "[ane] (Pass --ane-models off for GPU-only, or disable SIP + read ACL for single-copy --ane-share.)\n",
                             extra_gib, ram_gib);
            } else if (prefer_m4_gpu) {
                std::fprintf(stderr,
                             "[ane-share] SIP restricts /Library/Caches/com.apple.aned; keeping M5 Metal 4 GPU-only prefill (0 B extra RAM; pass --no-ane-share to force CoreML ANE).\n");
                resolved_ane.clear();
            } else {
                std::fprintf(stderr,
                             "[ane-share] Cannot read /Library/Caches/com.apple.aned (%s); RAM headroom tight for 2-copy CoreML ANE (~%.1f GiB needed on %.0f GiB Mac), falling back to GPU-only.\n"
                             "[ane-share] (Pass --no-ane-share to force 2-copy CoreML ANE ~+%.1f GiB RAM, or disable SIP + read ACL for single-copy --ane-share.)\n",
                             std::strerror(aned_err), needed_gib, ram_gib, extra_gib);
                resolved_ane.clear();
            }
        }
    }

    auto pack_valid = [&](const std::string& p, const std::string& tag_chk, bool require_meta,
                          int exp_rows = 0, int exp_c4d = -1, bool log_reject = false) {
        std::string reason;
        if (verify_ane_pack_matches_model(model_dir, p, tag_chk, require_meta, exp_rows, exp_c4d, &reason)) {
            return true;
        }
        std::error_code ec;
        if (log_reject && std::filesystem::is_directory(p, ec) && !ec) {
            std::fprintf(stderr, "[ane] Ignoring stale/incomplete ANE pack %s (%s)\n", p.c_str(), reason.c_str());
        }
        return false;
    };
    if (resolved_ane == "auto") {
        std::string want_fmt = (ane_tag == "lut4" || ane_tag == "hf4" || ane_tag == "nf4") ? ane_tag : auto_fmt;
        std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
        std::string c1 = model_dir + "/ane-models";
        std::string c2 = model_dir + "-ane";
        std::string c3_pref = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/ane_conv4d);
        std::string c3_alt  = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/!ane_conv4d);
        if (ane_share_layers == 0) {
            std::string c3_r256 = default_ane_cache_dir(model_dir, want_fmt, 256, /*conv4d=*/ane_conv4d);
            if (pack_valid(c3_pref, want_tag, true, ane_rows, ane_conv4d ? 1 : 0, true)) resolved_ane = c3_pref;
            else if (pack_valid(c3_r256, want_tag, true, 256, ane_conv4d ? 1 : 0)) resolved_ane = c3_r256;
            else if (ane_conv4d && pack_valid(c3_alt, want_tag, true, ane_rows, 0)) resolved_ane = c3_alt;
            else if (pack_valid(c1, want_tag, false, 0, -1, true)) resolved_ane = c1;
            else if (pack_valid(c2, want_tag, false, 0, -1, true)) resolved_ane = c2;
            else resolved_ane.clear();
        } else {
            if (ane_rows == 256 && pack_valid(c1, want_tag, false, 0, -1, true)) resolved_ane = c1;
            else if (ane_rows == 256 && pack_valid(c2, want_tag, false, 0, -1, true)) resolved_ane = c2;
            else if (pack_valid(c3_pref, want_tag, true, ane_rows, ane_conv4d ? 1 : 0, true)) resolved_ane = c3_pref;
            else if (ane_conv4d && pack_valid(c3_alt, want_tag, true, ane_rows, 0)) resolved_ane = c3_alt;
            else resolved_ane.clear();
        }
        if (resolved_ane.empty()) {
            // No valid pack found: build the ANE MLP models into the cache directory (build_ane_mlps_native).
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = c3_pref;
            bopt.format = want_fmt;
            bopt.tag = (ane_tag == "auto" || ane_tag.empty()) ? "auto" : ane_tag;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            auto bres = build_ane_mlps_native(bopt);
            if (bres.ok) {
                resolved_ane = bres.out_dir;
                effective_tag = bres.tag;
            } else {
                std::fprintf(stderr, "[ane-build] Auto-build failed (%s); falling back to GPU-only\n", bres.error.c_str());
                resolved_ane.clear();
            }
        }
    } else if (!resolved_ane.empty()) {
        // Explicit --ane-models <dir>: validate the pack before using it, and build into the directory if invalid.
        std::string want_fmt = (ane_tag == "lut4" || ane_tag == "hf4" || ane_tag == "nf4") ? ane_tag : auto_fmt;
        std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
        if (!pack_valid(resolved_ane, want_tag, /*require_meta=*/false, 0, -1, true)) {
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = resolved_ane;
            bopt.format = want_fmt;
            bopt.tag = want_tag;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            auto bres = build_ane_mlps_native(bopt);
            if (bres.ok) {
                effective_tag = bres.tag;
            } else {
                std::fprintf(stderr, "[ane-build] Build into %s failed (%s); falling back to GPU-only\n",
                             resolved_ane.c_str(), bres.error.c_str());
                resolved_ane.clear();
            }
        }
    }
    st.resolved_ane = resolved_ane;
    st.effective_tag = effective_tag;
#endif
}

void Qwen38Model::init_ane(const std::string& resolved_ane, const std::string& effective_tag, int ane_share_layers,
                           const std::string& shader_dir, std::vector<std::string>& skip_prefixes) {
    if (!resolved_ane.empty()) {
        try {
            ane_ = std::make_unique<AneMlpEngine>(ctx_, resolved_ane, num_layers_, hidden_size_, effective_tag, /*defer_warmup=*/true);
            if (ane_ && ane_->ready() && ane_->block_rows() < 96) {
                std::fprintf(stderr,
                             "[ane] Pack %s was built for %d rows; packs below 96 rows are no longer supported. "
                             "Rebuild with `mometal build-ane` (default 256 rows). Continuing GPU-only.\n",
                             resolved_ane.c_str(), ane_->block_rows());
                ane_.reset();
            }
            if (ane_ && ane_->ready()) {
                if (ane_->is_conv4d()) {
                    // Pack and add kernels for the 4D conv1x1 layout (planar R16Float IOSurfaces).
                    pso_ane_prep_f16_       = ctx_.pipeline_u32_constants("qwen38", "qwen_rmsnorm_ane_prep_f16_unified", "tex", {}, {{8u, false}});
                    pso_ane_transpose_pack_ = ctx_.pipeline_u32_constants("qwen38", "qwen_ane_pack_conv4d_unified",      "tex", {}, {{8u, false}});
                    pso_ane_add_tiled32_    = ctx_.pipeline("qwen38", "qwen_ane_add_conv4d_tiled32");
                    if (ane_->has_mtl_buffers()) {
                        pso_ane_add_rmsnorm_conv4d_buf_ = ctx_.pipeline("qwen38", "qwen_ane_add_rmsnorm_conv4d_buf");
                        pso_ane_prep_buf_f16_           = ctx_.pipeline_u32_constants("qwen38", "qwen_rmsnorm_ane_prep_f16_unified", "buf", {}, {{8u, true}});
                        pso_ane_pack_conv4d_buf_        = ctx_.pipeline_u32_constants("qwen38", "qwen_ane_pack_conv4d_unified",      "buf", {}, {{8u, true}});
                    }
                } else {
                    pso_ane_pack_         = ctx_.pipeline("qwen38", "qwen_rmsnorm_ane_pack");
                    pso_ane_add_          = ctx_.pipeline("qwen38", "qwen_ane_add_output");
                    pso_ane_add_norm_f16_ = ctx_.pipeline("qwen38", "qwen_ane_add_and_rmsnorm_f16");
                }
                if (ane_share_layers <= 0) {
                    // --no-ane-share: ANE prefill through CoreML, without sharing model.hwx with the GPU.
                    ane_->start_warmup_async();
                } else {
                    // Check the manifest first. When it covers every layer, the warm-up runs in the background
                    // during weight loading. Otherwise warm up the ANE first, so `aned` compiles the active
                    // model.hwx before the full scan; without it the GPU would load a second copy of the weights.
                    ane_share_ = std::make_unique<AneShareManager>(
                        ctx_, resolved_ane, ane_->tag(), num_layers_,
                        static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_),
                        /*manifest_only=*/true);
                    if (ane_share_->shared_count() < num_layers_) {
                        ane_->start_warmup_async();
                        ane_->wait_warmup();
                        ane_share_ = std::make_unique<AneShareManager>(
                            ctx_, resolved_ane, ane_->tag(), num_layers_,
                            static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_),
                            /*manifest_only=*/false);
                    } else {
                        ane_->start_warmup_async();
                    }
                    if (ane_share_->shared_count() == num_layers_ && ane_share_->group_rows() == 8u) {
                        const bool is_nonuniform_lut = ane_share_->is_nonuniform_lut();
                        const AneShareLayer& sl0 = ane_share_->layer(0);
                        uint32_t hdr0 = sl0.lin_hdr_w[0];
                        bool uniform_hdr = true;
                        for (int li_layer = 0; li_layer < num_layers_ && uniform_hdr; ++li_layer) {
                            const AneShareLayer& sl = ane_share_->layer(li_layer);
                            uint32_t n_lin = sl.n_subblocks * 4u;
                            for (uint32_t li = 0; li < n_lin; ++li) {
                                if (sl.lin_hdr_w[li] != hdr0) { uniform_hdr = false; break; }
                            }
                        }
                        std::vector<std::pair<uint32_t, uint32_t>> ane_fc = {
                            {0u, sl0.hidden_size},
                            {1u, sl0.intermediate_size},
                            {2u, sl0.sub_size},
                            {3u, sl0.dk_size},
                            {4u, sl0.n_subblocks}
                        };
                        std::string ane_sfx = "_h" + std::to_string(sl0.hidden_size)
                                            + "_i" + std::to_string(sl0.intermediate_size)
                                            + "_s" + std::to_string(sl0.sub_size)
                                            + "_n" + std::to_string(sl0.n_subblocks);
                        if (uniform_hdr) {
                            ane_fc.push_back({5u, hdr0});
                            ane_sfx += "_w" + std::to_string(hdr0);
                        }
                        ctx_.load_shader_file("ane_mlp", shader_dir + "/ane_mlp.metal");
                        const std::vector<std::pair<uint32_t, bool>> ane_bool_fc = {
                            {6u, is_nonuniform_lut}
                        };
                        const std::string pfx = is_nonuniform_lut ? "lut4_g8_" : "hf4_g8_";
                        auto make_ane_pso = [&](const std::string& fn) {
                            return ctx_.pipeline_u32_constants("ane_mlp", "ane_mlp_" + fn,
                                                               pfx + fn + ane_sfx, ane_fc, ane_bool_fc);
                        };
                        pso_ane_hf4_swiglu_bf16_       = make_ane_pso("swiglu_bf16");
                        pso_ane_hf4_down_sk4_bf16_     = make_ane_pso("down_sk4_bf16");
                        pso_ane_hf4_swiglu_m1_         = make_ane_pso("swiglu_m1");
                        pso_ane_hf4_down_m1_sk_        = make_ane_pso("down_m1_sk");
                        pso_ane_hf4_tiled_gateup_      = make_ane_pso("tiled_gateup");
                        pso_ane_hf4_tiled_down_        = make_ane_pso("tiled_down");
                        pso_ane_hf4_swiglu_tiled32_    = make_ane_pso("swiglu_tiled32");
                        pso_ane_hf4_down_tiled32_sk_   = make_ane_pso("down_tiled32_sk");
                        pso_ane_hf4_swiglu_m16_bf16_   = make_ane_pso("swiglu_m16_bf16");
                        pso_ane_hf4_down_m16_sk4_bf16_ = make_ane_pso("down_m16_sk4_bf16");
                        pso_ane_hf4_swiglu_m24_bf16_   = make_ane_pso("swiglu_m24_bf16");
                        pso_ane_hf4_down_m24_sk4_bf16_ = make_ane_pso("down_m24_sk4_bf16");
                        for (int i = 0; i < num_layers_; ++i) {
                            std::string ls = "layers." + std::to_string(i) + ".mlp.";
                            skip_prefixes.push_back("model.language_model." + ls);
                            skip_prefixes.push_back("language_model.model." + ls);
                            skip_prefixes.push_back("model." + ls);
                        }
                    } else if (ane_share_->shared_count() == num_layers_) {
                        std::fprintf(stderr,
                                     "[ane-share] Verified %d/%d layers, but this chip stores the weights in %u-row groups and the GPU kernels "
                                     "read only the 8-row layout; unloading ANE and falling back to GPU-only (no 2-copy duplication).\n"
                                     "[ane-share] (Pass --no-ane-share for ANE prefill with a second weight copy.)\n",
                                     ane_share_->shared_count(), num_layers_, ane_share_->group_rows());
                        ane_share_.reset();
                        ane_.reset();
                    } else {
                        std::fprintf(stderr,
                                     "[ane-share] Only %d/%d layers verified single-copy; "
                                     "unloading ANE and falling back to GPU-only (no 2-copy duplication)\n",
                                     ane_share_->shared_count(), num_layers_);
                        ane_share_.reset();
                        ane_.reset();
                    }
                }
            } else {
                ane_.reset();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane-share] ANE init failed (%s); falling back to GPU-only\n", e.what());
            ane_share_.reset();
            ane_.reset();
        }
    }
}

void Qwen38Model::init_tile_cache(const std::string& model_dir,
                                  std::vector<std::string>& skip_prefixes) {
    if (std::getenv("MOMETAL_NO_TILE_CACHE") != nullptr &&
        std::string(std::getenv("MOMETAL_NO_TILE_CACHE")) == "1") {
        return;
    }
    const std::string model_pfx = TileQ4Cache::detect_key_prefix(
        model_dir, "norm.weight", {"language_model.model.", "model.language_model.", "model."});
    if (model_pfx.empty()) return;

    std::vector<TileSpec> specs;
    std::vector<std::string> tile_skip;
    const uint32_t H = static_cast<uint32_t>(hidden_size_);
    const uint32_t I = static_cast<uint32_t>(intermediate_size_);
    const uint32_t C = static_cast<uint32_t>(lin_conv_dim_);
    const uint32_t Z = static_cast<uint32_t>(lin_num_v_heads_ * lin_head_v_dim_);
    const uint32_t QN = 2u * static_cast<uint32_t>(num_heads_ * head_dim_);
    const uint32_t KVN = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
    const uint32_t OK = static_cast<uint32_t>(num_heads_ * head_dim_);

    auto add_t288 = [&](const std::string& key, const std::string& pfx, uint32_t N, uint32_t K) {
        if (N == 0u || K == 0u || (N % 64u) != 0u || (K % 64u) != 0u) return;
        specs.push_back(TileSpec{key, pfx, "", N, K, TileKind::TILE288});
        tile_skip.push_back(pfx + ".");
    };
    auto add_t576 = [&](const std::string& key, const std::string& pfx0, const std::string& pfx1, uint32_t N, uint32_t K) {
        if (N == 0u || K == 0u || (N % 32u) != 0u || (K % 64u) != 0u) return;
        specs.push_back(TileSpec{key, pfx0, pfx1, N, K, TileKind::TILE576});
        tile_skip.push_back(pfx0 + ".");
        tile_skip.push_back(pfx1 + ".");
    };

    for (int i = 0; i < num_layers_; ++i) {
        const std::string lp = model_pfx + "layers." + std::to_string(i) + ".";
        const std::string kp = "L" + std::to_string(i) + ".";
        const bool is_linear = ((i + 1) % full_attn_interval_) != 0;
        if (is_linear) {
            add_t288(kp + "gdn.qkv", lp + "linear_attn.in_proj_qkv", C, H);
            add_t288(kp + "gdn.z",   lp + "linear_attn.in_proj_z",   Z, H);
            add_t288(kp + "gdn.out", lp + "linear_attn.out_proj",    H, Z);
        } else {
            add_t288(kp + "fa.q", lp + "self_attn.q_proj", QN,  H);
            add_t288(kp + "fa.k", lp + "self_attn.k_proj", KVN, H);
            add_t288(kp + "fa.v", lp + "self_attn.v_proj", KVN, H);
            add_t288(kp + "fa.o", lp + "self_attn.o_proj", H,   OK);
        }
        if (!(ane_share_ && ane_share_->has_layer(i))) {
            add_t576(kp + "mlp.gu", lp + "mlp.gate_proj", lp + "mlp.up_proj", I, H);
            add_t288(kp + "mlp.dn", lp + "mlp.down_proj", H, I);
        }
    }
    if (specs.empty()) return;

    if (tile_cache_.open_or_build(ctx_.device(), model_dir, specs, /*prefetch_now=*/true)) {
        skip_prefixes.insert(skip_prefixes.end(), tile_skip.begin(), tile_skip.end());
    }
}

std::string Qwen38Model::load_weight_store(const std::string& model_dir,
                                           const std::vector<std::string>& skip_prefixes,
                                           bool tie_word_embeddings) {
    store_.load_dir(ctx_.device(), model_dir, skip_prefixes, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);

    std::string lm_pfx = store_.has("language_model.model.norm.weight")
        ? "language_model."
        : (store_.has("model.language_model.norm.weight") ? "model.language_model." : "");
    std::string model_pfx = (lm_pfx == "language_model.") ? "language_model.model."
                          : (lm_pfx == "model.language_model.") ? "model.language_model." : "model.";

    final_norm_ = store_.get(model_pfx + "norm.weight");
    std::string head_key = store_.has("language_model.lm_head.weight") ? "language_model.lm_head"
                         : (store_.has("lm_head.weight") ? "lm_head" : "");
    if (!head_key.empty()) {
        lm_head_ = load_q4(store_, head_key, 0, hidden_size_);
        if (tie_word_embeddings && store_.has(model_pfx + "embed_tokens.weight")) {
            embed_tokens_ = load_q4(store_, model_pfx + "embed_tokens", 0, hidden_size_);
        }
    } else {
        // Weight-tied model with no lm_head.weight: embed_tokens is loaded as a Metal buffer and serves as lm_head.
        if (store_.has(model_pfx + "embed_tokens.weight")) {
            embed_tokens_ = load_q4(store_, model_pfx + "embed_tokens", 0, hidden_size_);
        } else {
            embed_store_.load_dir_only(ctx_.device(), model_dir, {model_pfx + "embed_tokens."}, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
            embed_tokens_ = load_q4(embed_store_, model_pfx + "embed_tokens", 0, hidden_size_);
        }
        lm_head_ = embed_tokens_;
    }
    return model_pfx;
}

size_t Qwen38Model::load_layers(const std::string& model_pfx) {
    layers_.resize(num_layers_);
    states_.resize(num_layers_);
    lin_layer_index_.assign(static_cast<size_t>(num_layers_), -1);
    num_lin_layers_ = 0;
    kv_cap_ = std::min(max_seq_len_, 1024);
    size_t kv_bytes = 0;

    auto load_q4_or_tile = [&](const std::string& tkey, const std::string& pfx,
                               int expect_out = 0, int expect_in = 0) -> Q4Weight {
        if (tile_cache_.ready() && tile_cache_.has(tkey)) {
            TensorView tv = tile_cache_.get(tkey);
            Q4Weight q;
            q.tile    = tv;
            q.out_dim = static_cast<uint32_t>(tv.shape[0]);
            q.in_dim  = static_cast<uint32_t>(tv.shape[1]);
            return q;
        }
        return load_q4(store_, pfx, expect_out, expect_in);
    };

    for (int i = 0; i < num_layers_; ++i) {
        std::string lp = model_pfx + "layers." + std::to_string(i) + ".";
        std::string kp = "L" + std::to_string(i) + ".";
        LayerWeights& lw = layers_[i];
        lw.is_linear = ((i + 1) % full_attn_interval_) != 0;
        lw.input_norm     = store_.get(lp + "input_layernorm.weight");
        lw.post_attn_norm = store_.get(lp + "post_attention_layernorm.weight");

        if (lw.is_linear) {
            lin_layer_index_[static_cast<size_t>(i)] = num_lin_layers_++;
            lw.in_proj_qkv = load_q4_or_tile(kp + "gdn.qkv", lp + "linear_attn.in_proj_qkv", 0, hidden_size_);
            lw.in_proj_z   = load_q4_or_tile(kp + "gdn.z",   lp + "linear_attn.in_proj_z", 0, hidden_size_);
            lw.in_proj_b   = load_q4(store_, lp + "linear_attn.in_proj_b", 0, hidden_size_);
            lw.in_proj_a   = load_q4(store_, lp + "linear_attn.in_proj_a", 0, hidden_size_);
            lw.out_proj    = load_q4_or_tile(kp + "gdn.out", lp + "linear_attn.out_proj", hidden_size_, 0);
            lw.conv1d_w    = store_.get(lp + "linear_attn.conv1d.weight");
            lw.A_log       = store_.get(lp + "linear_attn.A_log");
            lw.dt_bias     = store_.get(lp + "linear_attn.dt_bias");
            lw.gdn_norm    = store_.get(lp + "linear_attn.norm.weight");

            size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
            size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
            states_[i].conv_state = ctx_.alloc_private(cs_bytes);
            states_[i].ssm_state  = ctx_.alloc_private(ss_bytes);
            kv_bytes += cs_bytes + ss_bytes;
        } else {
            lw.q_proj = load_q4_or_tile(kp + "fa.q", lp + "self_attn.q_proj", 0, hidden_size_);
            lw.k_proj = load_q4_or_tile(kp + "fa.k", lp + "self_attn.k_proj", 0, hidden_size_);
            lw.v_proj = load_q4_or_tile(kp + "fa.v", lp + "self_attn.v_proj", 0, hidden_size_);
            lw.o_proj = load_q4_or_tile(kp + "fa.o", lp + "self_attn.o_proj", hidden_size_, 0);
            lw.q_norm = store_.get(lp + "self_attn.q_norm.weight");
            lw.k_norm = store_.get(lp + "self_attn.k_norm.weight");

            states_[i].buf_slab_table = ctx_.alloc_shared(sizeof(KvSlabTableHost));
            std::memset([(id<MTLBuffer>)states_[i].buf_slab_table contents], 0, sizeof(KvSlabTableHost));
            if (sparse_kv_budget_ > 0) {
                size_t kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(kv_cap_), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
                states_[i].k_bounds = ctx_.alloc_private(kb_sz);
                states_[i].quest_built_pages = 0;
                kv_bytes += kb_sz;
            }
        }

        if (ane_share_ && ane_share_->has_layer(i)) {
            lw.ane_share_idx = i;
            id inv1_buf = ane_->inv1_buffer(i);
            if (inv1_buf != nil && lw.post_attn_norm.host_ptr != nullptr) {
                const uint16_t* nw = reinterpret_cast<const uint16_t*>(lw.post_attn_norm.host_ptr);
                const float* iv = reinterpret_cast<const float*>([(id<MTLBuffer>)inv1_buf contents]);
                id<MTLBuffer> fbuf = ctx_.alloc_shared(static_cast<size_t>(hidden_size_) * sizeof(uint16_t));
                uint16_t* dst = reinterpret_cast<uint16_t*>([fbuf contents]);
                for (int j = 0; j < hidden_size_; ++j) {
                    uint32_t u = static_cast<uint32_t>(nw[j]) << 16;
                    float w = 0.0f;
                    std::memcpy(&w, &u, 4);
                    float v = w * iv[j];
                    uint32_t vu = 0;
                    std::memcpy(&vu, &v, 4);
                    uint32_t r = vu + 0x7FFFu + ((vu >> 16) & 1u);
                    dst[j] = static_cast<uint16_t>(r >> 16);
                }
                ane_share_->layer_mut(i).buf_folded_norm = fbuf;
                lw.post_attn_norm_share = TensorView{fbuf, 0, static_cast<size_t>(hidden_size_) * 2u,
                                                     reinterpret_cast<const uint8_t*>(dst), DType::BF16,
                                                     {hidden_size_}};
            } else {
                lw.post_attn_norm_share = lw.post_attn_norm;
            }
        } else {
            if (tile_cache_.ready() && tile_cache_.has(kp + "mlp.gu")) {
                TensorView tv = tile_cache_.get(kp + "mlp.gu");
                lw.gate_proj = Q4Weight{};
                lw.gate_proj.tile    = tv;
                lw.gate_proj.out_dim = static_cast<uint32_t>(tv.shape[0]);
                lw.gate_proj.in_dim  = static_cast<uint32_t>(tv.shape[1]);
                lw.up_proj = Q4Weight{};
                lw.up_proj.out_dim = lw.gate_proj.out_dim;
                lw.up_proj.in_dim  = lw.gate_proj.in_dim;
            } else {
                lw.gate_proj = load_q4(store_, lp + "mlp.gate_proj", intermediate_size_, hidden_size_);
                lw.up_proj   = load_q4(store_, lp + "mlp.up_proj", intermediate_size_, hidden_size_);
            }
            lw.down_proj = load_q4_or_tile(kp + "mlp.dn", lp + "mlp.down_proj", hidden_size_, intermediate_size_);
        }
    }
    return kv_bytes;
}

void Qwen38Model::init_kv_pool(size_t& kv_bytes) {
    // Paged copy-on-write KV pool with 32-token pages. Slab 0 holds 32 pages, 1,024 tokens.
    const size_t max_pt_entries = static_cast<size_t>(ceil_div(static_cast<uint32_t>(max_seq_len_), RadixKvPool::PAGE_TOK)) + 4ull;
    buf_kv_page_table_ = ctx_.alloc_shared(max_pt_entries * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_kv_page_table_ contents], 0, max_pt_entries * sizeof(uint32_t));
    const uint32_t s0_pages = RadixKvPool::SLAB_SCHEDULE[0];
    if (!alloc_kv_slab(0u, s0_pages)) {
        throw std::runtime_error("Failed to allocate initial Paged COW KV Slab 0");
    }
    kv_pool_.register_slab(0u, s0_pages);
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t slab0_kv = (static_cast<size_t>(s0_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    const size_t slab0_sb = (kv_bits_ < 16)
        ? (static_cast<size_t>(s0_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0ull;
    int n_fa = 0;
    for (int i = 0; i < num_layers_; ++i) {
        if (!layers_[i].is_linear) ++n_fa;
    }
    kv_bytes += static_cast<size_t>(n_fa) * (2 * slab0_kv + 2 * slab0_sb);
}

void Qwen38Model::load_dflash(bool want_dflash, const std::string& resolved_dflash,
                              size_t C_attn, size_t& kv_bytes) {
    // DFlash 2 block-diffusion drafter. When it loads, the MTP drafter and BitScreen are not loaded.
    if (want_dflash) {
        try {
            dflash_ = std::make_unique<DFlashEngine>(ctx_, resolved_dflash);
            const DFlashConfig& dcfg = dflash_->config();
            if (!dflash_->ready()) {
                throw std::runtime_error("Failed to initialize DFlash 2 engine from " + resolved_dflash);
            }
            if (dcfg.hidden_size != hidden_size_ || dcfg.vocab_size != vocab_size_) {
                throw std::runtime_error("DFlash 2 hidden_size/vocab_size mismatch with target Qwen3.8 model");
            }
            const int max_df_block = std::min(MAX_VERIFY, 8);
            if (dcfg.block_size < 2 || dcfg.block_size > max_df_block) {
                throw std::runtime_error("Unsupported DFlash 2 block_size (expected 2.." + std::to_string(max_df_block) + ")");
            }
            if (dcfg.head_dim != 128) {
                throw std::runtime_error("Unsupported DFlash 2 head_dim=" + std::to_string(dcfg.head_dim) + " (expected 128)");
            }
            if (dcfg.num_heads <= 0 || dcfg.num_kv_heads <= 0 || (dcfg.num_heads % dcfg.num_kv_heads) != 0) {
                throw std::runtime_error("Invalid DFlash 2 head counts (num_heads must be divisible by num_kv_heads)");
            }
            if (dcfg.conv_kernel_size != 2) {
                throw std::runtime_error("Unsupported DFlash 2 conv_kernel_size=" + std::to_string(dcfg.conv_kernel_size) + " (expected 2)");
            }
            const size_t target_kv_dim = static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_);
            const size_t target_q_cap = std::max<size_t>(
                static_cast<size_t>(lin_num_k_heads_) * static_cast<size_t>(lin_head_k_dim_),
                static_cast<size_t>(num_heads_) * static_cast<size_t>(head_dim_));
            if (static_cast<size_t>(dcfg.num_kv_heads) * static_cast<size_t>(dcfg.head_dim) > target_kv_dim) {
                throw std::runtime_error("DFlash 2 KV dim exceeds target scratch capacity");
            }
            if (static_cast<size_t>(dcfg.num_heads) * static_cast<size_t>(dcfg.head_dim) > target_q_cap) {
                throw std::runtime_error("DFlash 2 Q dim exceeds target scratch capacity");
            }
            if (dcfg.selector_top_k <= 0 || dcfg.selector_top_k > 256) {
                throw std::runtime_error("DFlash 2 selector_top_k out of valid range (1..256)");
            }
            // Always 32: the top-K reducer keeps at most 32, and smaller configured values are raised to 32.
            df_sel_top_k_ = std::clamp<uint32_t>(std::max<uint32_t>(32u, static_cast<uint32_t>(dcfg.selector_top_k)), 1u, 32u);
            for (int tid : dcfg.target_layer_ids) {
                if (tid < 0 || tid >= num_layers_) {
                    throw std::runtime_error("DFlash 2 target_layer_id=" + std::to_string(tid) +
                                             " out of range for target num_layers=" + std::to_string(num_layers_));
                }
            }
            if (dflash_->fc().out_dim != static_cast<uint32_t>(hidden_size_) ||
                dflash_->fc().in_dim != static_cast<uint32_t>(dcfg.target_layer_ids.size()) * static_cast<uint32_t>(hidden_size_)) {
                throw std::runtime_error("DFlash 2 fc.weight shape mismatch with target_layer_ids x hidden_size");
            }

            df_pso_ = dflash_->build_pipelines(ctx_, lm_head_.w, lm_head_.s, lm_head_.b, df_sel_top_k_);

            // Sliding-window ring KV cache: FP16 [Hkv, sliding_window, D] for K and for V, per layer.
            df_k_cache_.resize(static_cast<size_t>(dcfg.num_layers), nil);
            df_v_cache_.resize(static_cast<size_t>(dcfg.num_layers), nil);
            const size_t ring_sz = static_cast<size_t>(dcfg.num_kv_heads) * dcfg.sliding_window * dcfg.head_dim * sizeof(uint16_t);
            for (int l = 0; l < dcfg.num_layers; ++l) {
                df_k_cache_[l] = ctx_.alloc_private(ring_sz);
                df_v_cache_[l] = ctx_.alloc_private(ring_sz);
                kv_bytes += 2 * ring_sz;
            }

            // Capture buffer for the target hiddens, sized per chunk (df_cap_rows_), and the draft scratch.
            const size_t n_tgt = dcfg.target_layer_ids.size();
            const size_t B = static_cast<size_t>(dcfg.block_size);
            const size_t P = B - 1u;
            const size_t H = static_cast<size_t>(dcfg.hidden_size);
            const size_t G_dyn = 2u * static_cast<size_t>(dcfg.conv_kernel_size) * (H / static_cast<size_t>(dcfg.conv_group_size));
            const size_t num_chunks = std::max<size_t>(256u, ceil_div(static_cast<uint32_t>(vocab_size_), 2048u));

            df_cap_rows_      = (ane_ && ane_->ready()) ? (2 * C_attn) : C_attn;
            buf_df_capture_   = ctx_.alloc_private(df_cap_rows_ * n_tgt * H * sizeof(uint16_t));
            buf_df_ids_       = ctx_.alloc_shared(B * sizeof(int));
            buf_df_h_         = ctx_.alloc_shared(B * H * sizeof(float));
            buf_df_x_         = ctx_.alloc_private(B * H * sizeof(uint16_t));
            buf_df_x2_        = ctx_.alloc_private(B * H * sizeof(uint16_t));
            buf_df_dyn_       = ctx_.alloc_private(B * G_dyn * sizeof(float));
            buf_df_o_         = ctx_.alloc_private(B * H * sizeof(float));
            buf_df_q_h_       = ctx_.alloc_private(static_cast<size_t>(dcfg.num_heads) * 8u * dcfg.head_dim * sizeof(uint16_t));
            buf_df_kn_        = ctx_.alloc_private(static_cast<size_t>(dcfg.num_kv_heads) * B * dcfg.head_dim * sizeof(uint16_t));
            buf_df_vn_        = ctx_.alloc_private(static_cast<size_t>(dcfg.num_kv_heads) * B * dcfg.head_dim * sizeof(uint16_t));
            buf_df_attn_out_  = ctx_.alloc_private(B * static_cast<size_t>(dcfg.num_heads) * dcfg.head_dim * sizeof(uint16_t));
            buf_df_topk_part_ = ctx_.alloc_private(P * num_chunks * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
            buf_df_topk_out_  = ctx_.alloc_shared(P * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
            buf_df_sel_h_     = ctx_.alloc_shared(P * static_cast<size_t>(dcfg.selector_rank) * sizeof(uint16_t));
            dflash_loaded_ = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[dflash] Disabling DFlash drafter (%s)\n", e.what());
            df_k_cache_.clear();
            df_v_cache_.clear();
            dflash_.reset();
            dflash_loaded_ = false;
        }
    }
}

void Qwen38Model::load_mtp(const std::string& model_dir, const std::string& mtp_dir, size_t C_attn,
                           size_t& kv_bytes) {
    // MTP drafter, loaded only when DFlash is not. "auto" looks in the bundled store_ first.
    std::string resolved_mtp = dflash_loaded_ ? std::string() : mtp_dir;
    if (resolved_mtp == "off" || resolved_mtp == "none") {
        resolved_mtp.clear();
    } else if (resolved_mtp == "auto") {
        std::string cand_dir = model_dir + "-mtp";
        std::string cand_file = model_dir + "/model-mtp.safetensors";
        std::string cand_sibling = std::filesystem::path(model_dir).parent_path().string() + "/awq4-mtp";
        if (store_.has("mtp.fc.weight")) resolved_mtp = "__bundled__";
        else if (std::filesystem::is_directory(cand_dir)) resolved_mtp = cand_dir;
        else if (std::filesystem::is_regular_file(cand_file)) resolved_mtp = cand_file;
        else if (model_dir.find("rowq4") != std::string::npos && std::filesystem::is_directory(cand_sibling)) resolved_mtp = cand_sibling;
        else resolved_mtp.clear();
    }

    if (!resolved_mtp.empty()) {
        const SafetensorsStore* ms = &store_;
        std::string mp = "mtp.";
        if (resolved_mtp != "__bundled__") {
            if (std::filesystem::is_directory(resolved_mtp)) {
                for (const auto& entry : std::filesystem::directory_iterator(resolved_mtp)) {
                    if (entry.path().extension() == ".safetensors") {
                        mtp_store_.load_file(ctx_.device(), entry.path().string(), /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
                    }
                }
            } else {
                mtp_store_.load_file(ctx_.device(), resolved_mtp, /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
            }
            ms = &mtp_store_;
            mp = mtp_store_.has("mtp.fc.weight") ? "mtp." : "";
        }

        mtp_.fc                    = load_q4(*ms, mp + "fc", hidden_size_, 0);
        mtp_.pre_fc_norm_embedding = ms->get(mp + "pre_fc_norm_embedding.weight");
        mtp_.pre_fc_norm_hidden    = ms->get(mp + "pre_fc_norm_hidden.weight");
        mtp_.norm                  = ms->get(mp + "norm.weight");

        std::string lp = mp + "layers.0.";
        mtp_.layer.is_linear      = false;
        mtp_.layer.input_norm     = ms->get(lp + "input_layernorm.weight");
        mtp_.layer.post_attn_norm = ms->get(lp + "post_attention_layernorm.weight");
        mtp_.layer.q_proj         = load_q4(*ms, lp + "self_attn.q_proj", 0, hidden_size_);
        mtp_.layer.k_proj         = load_q4(*ms, lp + "self_attn.k_proj", 0, hidden_size_);
        mtp_.layer.v_proj         = load_q4(*ms, lp + "self_attn.v_proj", 0, hidden_size_);
        mtp_.layer.o_proj         = load_q4(*ms, lp + "self_attn.o_proj", hidden_size_, 0);
        mtp_.layer.q_norm         = ms->get(lp + "self_attn.q_norm.weight");
        mtp_.layer.k_norm         = ms->get(lp + "self_attn.k_norm.weight");
        mtp_.layer.gate_proj      = load_q4(*ms, lp + "mlp.gate_proj", 0, hidden_size_);
        mtp_.layer.up_proj        = load_q4(*ms, lp + "mlp.up_proj", 0, hidden_size_);
        mtp_.layer.down_proj      = load_q4(*ms, lp + "mlp.down_proj", hidden_size_, 0);

        // Pipelines that only the MTP drafter and its flat KV cache use.
        pso_mma_lmhead_max_f16x_indexed_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", true, false);
        pso_qmv_q4_f16x_indexed_max_     = make_lmh_max("qmv_q4_g64_f16x_max_unified",      true, false);
        pso_mtp_sample_draft_            = ctx_.pipeline("common", "mtp_sample_draft_gpu");
        pso_mtp_sample_draft_batch_      = ctx_.pipeline("common", "mtp_sample_draft_batch_gpu");
        pso_mtp_embed_concat_f16_        = ctx_.pipeline_u32_constants("qwen38", "qwen_mtp_embed_concat_f16_unified", "seq",    {}, {{9u, false}});
        pso_mtp_embed_concat_gather_f16_ = ctx_.pipeline_u32_constants("qwen38", "qwen_mtp_embed_concat_f16_unified", "gather", {}, {{9u, true}});
        pso_rmsnorm_dual_scatter_f16_    = ctx_.pipeline("qwen38", "qwen_rmsnorm_dual_scatter_f16");

        // The MTP drafter stores its KV in 4 bits when head_dim_ is 256, whatever the target's kv_bits_.
        mtp_kv_bits_ = (head_dim_ == 256) ? 4 : kv_bits_;
        const uint32_t mkb = static_cast<uint32_t>(mtp_kv_bits_);
        pso_fa_kv_prep_mtp_[0]    = make_kv_prep(mkb, 0u, false);
        pso_fa_kv_prep_mtp_[1]    = make_kv_prep(mkb, 1u, false);
        pso_fa_kv_prep_mtp_[2]    = make_kv_prep(mkb, 2u, false);
        pso_fa_prefill_hier_mtp_  = make_hier_prefill(mkb, false);
        if (mtp_kv_bits_ == kv_bits_) {
            mtp_attn_exec_ = attn_exec_;
        } else {
            blocks::AttnExecConfig mcfg;
            mcfg.Hq = static_cast<uint32_t>(num_heads_);
            mcfg.Hkv = static_cast<uint32_t>(num_kv_heads_);
            mcfg.Dh = static_cast<uint32_t>(head_dim_);
            mcfg.kv_bits = static_cast<uint32_t>(mtp_kv_bits_);
            mcfg.enable_p1_scalar = true;
            mcfg.enable_p1_2d     = (head_dim_ == 256);
            mcfg.enable_p1_bq48   = (head_dim_ == 256);
            mcfg.enable_p1_m1_reg = (head_dim_ == 256);
            mcfg.enable_p1_reg4d  = false;
            mcfg.enable_prep      = false;
            mcfg.cache_tag        = "uattn_q38_mtp";
            mtp_attn_exec_.init(ctx_.device(), mcfg);
        }
        if (sparse_kv_budget_ > 0) {
            pso_quest_build_bounds_flat_ = make_quest_bounds(mkb, false);
        }

        size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        size_t kv_sz = (static_cast<size_t>(kv_cap_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        mtp_k_cache_ = ctx_.alloc_private(kv_sz);
        mtp_v_cache_ = ctx_.alloc_private(kv_sz);
        kv_bytes += 2 * kv_sz;
        if (mtp_kv_bits_ < 16) {
            size_t sb_sz = static_cast<size_t>(kv_cap_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t);
            mtp_k_sb_ = ctx_.alloc_private(sb_sz);
            mtp_v_sb_ = ctx_.alloc_private(sb_sz);
            kv_bytes += 2 * sb_sz;
        }

        buf_mtp_seed_hid_   = ctx_.alloc_private(16ull * hidden_size_ * sizeof(float));
        buf_mtp_last_hid_   = ctx_.alloc_private(hidden_size_ * sizeof(float));
        buf_mtp_verify_hid_ = ctx_.alloc_private(16ull * hidden_size_ * sizeof(float));
        buf_mtp_in_hid_     = ctx_.alloc_private((C_attn + 1) * hidden_size_ * sizeof(float));
        buf_mtp_sync_ids_   = ctx_.alloc_shared(static_cast<size_t>(MAX_VERIFY + 10) * sizeof(int));
        mtp_loaded_ = true;
    }
}

void Qwen38Model::compile_weight_pipelines() {
    // Compile the LM-head max, GDN-WY, and wide-DAG pipelines that this model needs.
    // Linear/SwiGLU/Metal4-NAX pipelines are initialized by lin_exec_ in init_kgen_mlp().
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    if (lmh_a16) {
        pso_qmv_q4_f16x_max_a16_ = make_lmh_max("qmv_q4_g64_f16x_max_unified", false, true);
        if (mtp_loaded_ || dflash_loaded_) {
            pso_mma_lmhead_max_f16x_a16_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", false, true);
        }
    } else {
        pso_qmv_q4_f16x_max_ = make_lmh_max("qmv_q4_g64_f16x_max_unified", false, false);
        if (mtp_loaded_ || dflash_loaded_) {
            pso_mma_lmhead_max_f16x_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", false, false);
        }
    }

    const bool need_gdn_wy = (num_lin_layers_ > 0 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128);
    need_gdn_wy_ = need_gdn_wy;   // the WY prefill kernels and the tree-WY commit are generated (init_gen_gdn_rest)
    if (need_gdn_wy) {
        if (mtp_loaded_ || dflash_loaded_) {
            pso_gdn_tree_wy_verify_m8_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_verify_m8");
        }
    }
    if ((mtp_loaded_ || dflash_loaded_) && !(need_gdn_wy && !mtp_loaded_)) {
        pso_gdn_prework_lazy_     = ctx_.pipeline("qwen38", "qwen_gdn_prework_lazy");
        pso_gdn_rec_lazy_         = ctx_.pipeline("qwen38", "qwen_gdn_recurrence_lazy");
        pso_gdn_rec_tree_lazy_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s4", {{4u, 4u}});
        pso_gdn_rec_tree_lazy_s1_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s1", {{4u, 1u}});
        pso_gdn_rec_tree_lazy_s2_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s2", {{4u, 2u}});
    }
    if (dflash_loaded_ && pld_enabled_) {
        pso_gdn_prework_tree_wide_      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_tree_unified", "wide", {}, {{7u, true}});
        pso_gdn_rec_tree_hl_bf16_s4_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_hl_bf16_unified", "s4", {{4u, 4u}});
        pso_gdn_rec_tree_hl_bf16_       = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_hl_bf16_unified", "s7", {{4u, 7u}});
        pso_gdn_prework_replay_wide_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_replay_unified", "wide", {}, {{7u, true}});
        pso_fa_q_prep_[0][3]            = make_q_prep(false, 3u);
        pso_fa_kv_prep_paged_[3]        = make_kv_prep(static_cast<uint32_t>(kv_bits_), 3u, true);
        pso_kv_compact_paged_wide_      = ctx_.pipeline_u32_constants("qwen38", "qwen_kv_compact_paged_unified", "wide", {}, {{7u, true}});
        if (need_gdn_wy) {
            pso_gdn_tree_wy_factor_m64_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_factor_m64");
            pso_gdn_tree_wy_verify_m64_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_verify_m64");
        }
    }
}

void Qwen38Model::alloc_verify_buffers(size_t& kv_bytes) {
    // Verification and GDN replay buffers, shared by the MTP and DFlash paths. Each holds 16 rows.
    if (mtp_loaded_ || dflash_loaded_) {
        for (int sl = 0; sl < 2; ++sl) {
            rec_qkv_[sl].resize(num_layers_, nil);
            rec_a_[sl].resize(num_layers_, nil);
            rec_b_[sl].resize(num_layers_, nil);
        }
        rec_slot_ = 0;
        rec_slot_used_wy_[0] = false;
        rec_slot_used_wy_[1] = false;
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) continue;
            for (int sl = 0; sl < 2; ++sl) {
                rec_qkv_[sl][i] = ctx_.alloc_private(16ull * lin_conv_dim_ * sizeof(float));
                rec_a_[sl][i]   = ctx_.alloc_private(16ull * lin_num_v_heads_ * sizeof(float));
                rec_b_[sl][i]   = ctx_.alloc_private(16ull * lin_num_v_heads_ * sizeof(float));
                kv_bytes += 16ull * (lin_conv_dim_ + 2 * lin_num_v_heads_) * sizeof(float);
            }
        }
        // Tree-WY rank-L commit buffers: each packs all linear layers, and there are 2 alternating slots.
        if (num_lin_layers_ > 0 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) {
            auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
            rec_wy_k_stride_     = align256(8ull * static_cast<size_t>(lin_num_k_heads_) * lin_head_k_dim_ * sizeof(float));
            rec_wy_u_stride_     = align256(8ull * static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * sizeof(float));
            rec_wy_gamma_stride_ = align256(8ull * static_cast<size_t>(lin_num_v_heads_) * 2ull * sizeof(float));
            const size_t nl = static_cast<size_t>(num_lin_layers_);
            for (int sl = 0; sl < 2; ++sl) {
                buf_rec_wy_k_[sl]     = ctx_.alloc_private(nl * rec_wy_k_stride_);
                buf_rec_wy_u_[sl]     = ctx_.alloc_private(nl * rec_wy_u_stride_);
                buf_rec_wy_gamma_[sl] = ctx_.alloc_private(nl * rec_wy_gamma_stride_);
                kv_bytes += nl * (rec_wy_k_stride_ + rec_wy_u_stride_ + rec_wy_gamma_stride_);
            }
        }
        buf_mtp_logits_     = ctx_.alloc_private(16ull * vocab_size_ * sizeof(float));
        buf_mtp_argmax_     = ctx_.alloc_shared(16ull * sizeof(uint32_t));
        compactor_.init(ctx_, static_cast<uint32_t>(vocab_size_), 16u, MAX_VERIFY_CANDS);
        buf_draft_dists_    = ctx_.alloc_shared(16ull * sizeof(DraftDist));
    }
}

void Qwen38Model::load_embed_tokens(const std::string& model_dir, const std::string& model_pfx) {
    // embed_tokens is loaded last, because the choice depends on the drafter:
    // - With MTP, or DFlash with GPU codebooks: a Metal buffer over the mmapped embed_store_, so the draft
    //   and the target verify embed on the GPU inside one command buffer.
    // - Otherwise: CpuMmapQ4Weight, which wires no Metal memory.
    const bool want_df_1cb = dflash_loaded_ && dflash_->has_gpu_codebooks();
    if (!embed_tokens_.w.valid()) {
        if (!mtp_loaded_ && !want_df_1cb && cpu_embed_.open(model_dir, model_pfx + "embed_tokens")) {
            if (cpu_embed_.in_dim() != static_cast<uint32_t>(hidden_size_)) {
                throw std::runtime_error("embed_tokens.weight is " + std::to_string(cpu_embed_.in_dim()) +
                                         " wide but config.json hidden_size is " + std::to_string(hidden_size_));
            }
            use_cpu_embed_ = true;
            if (dflash_loaded_) {
                df_mask_embed_.resize(static_cast<size_t>(hidden_size_));
                int mask_id = dflash_->config().mask_token_id;
                cpu_embed_.gather_f32(&mask_id, 1, df_mask_embed_.data());
            }
        } else {
            embed_store_.load_dir_only(ctx_.device(), model_dir, {model_pfx + "embed_tokens."}, /*prefetch_now=*/false, /*allow_unaligned_q4=*/true);
            embed_tokens_ = load_q4(embed_store_, model_pfx + "embed_tokens", 0, hidden_size_);
        }
    }
    df_use_1cb_ = dflash_loaded_ && dflash_->has_gpu_codebooks() && !use_cpu_embed_;
}

void Qwen38Model::alloc_scratch_buffers(size_t C_mlp, size_t C_attn) {
    // Scratch buffers. Those that are never live together share byte ranges of one tracked
    // MTLHeapTypePlacement heap (scratch_heap_), which is smaller than the sum of their sizes.
    size_t val_dim = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_;
    size_t q_full_dim = static_cast<size_t>(num_heads_) * head_dim_;
    size_t kv_full_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;

    buf_token_ids_    = ctx_.alloc_shared(2 * C_attn * sizeof(int));
    buf_hidden_       = use_cpu_embed_
        ? ctx_.alloc_shared(C_attn * hidden_size_ * sizeof(float))
        : ctx_.alloc_private(C_attn * hidden_size_ * sizeof(float));
    if (ane_ && ane_->ready()) {
        buf_hidden_alt_ = use_cpu_embed_
            ? ctx_.alloc_shared(C_attn * hidden_size_ * sizeof(float))
            : ctx_.alloc_private(C_attn * hidden_size_ * sizeof(float));
    }
    // Only the ANE-share MLP path writes FP16 SwiGLU output into buf_normed_ (C_mlp * intermediate_size_
    // halves). Without shared layers buf_normed_ holds hidden rows only, and buf_mlp_gate_ holds FP16.
    const bool has_ane_share_any = (ane_share_ && ane_share_->shared_count() > 0);
    const size_t sz_normed = has_ane_share_any
        ? std::max(C_attn * static_cast<size_t>(hidden_size_) * sizeof(float),
                   C_mlp  * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t))
        : (C_attn * static_cast<size_t>(hidden_size_) * sizeof(float));
    buf_a_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_b_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_g_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_beta_         = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));

    const size_t sz_qkv        = C_attn * std::max<size_t>(lin_conv_dim_, 2 * q_full_dim) * sizeof(float);
    const size_t sz_qkv_conv   = C_attn * lin_conv_dim_ * sizeof(float);
    const size_t sz_z          = C_attn * std::max(val_dim, q_full_dim) * sizeof(float);
    const size_t sz_q          = C_attn * std::max<size_t>(lin_num_k_heads_ * lin_head_k_dim_, q_full_dim) * sizeof(float);
    const size_t sz_k          = C_attn * std::max<size_t>(lin_num_k_heads_ * lin_head_k_dim_, kv_full_dim) * sizeof(float);
    const size_t sz_v          = C_attn * kv_full_dim * sizeof(float);
    const size_t sz_attn_out   = C_attn * std::max(val_dim, q_full_dim) * sizeof(float);
    const size_t sz_gdn_normed = C_attn * val_dim * sizeof(float);
    const size_t sz_mlp_gate   = has_ane_share_any
        ? (C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(float))
        : std::max<size_t>(C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t),
                           static_cast<size_t>(24u) * static_cast<size_t>(intermediate_size_) * sizeof(float));
    const size_t sz_mlp_up     = has_ane_share_any
        ? (C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(float))
        : (static_cast<size_t>(24u) * static_cast<size_t>(intermediate_size_) * sizeof(float));
    max_split_slots_ = std::max<size_t>(
        16ull * static_cast<size_t>(num_heads_) * 128ull,
        dflash_loaded_ ? (static_cast<size_t>(dflash_->config().block_size) * static_cast<size_t>(dflash_->config().num_heads) * 128ull) : 0ull
    );
    const size_t split_o_half_bytes = max_split_slots_ * static_cast<size_t>(head_dim_) * sizeof(uint16_t);
    const size_t hier_o_f32_bytes   = C_attn * static_cast<size_t>(num_heads_) * head_dim_ * sizeof(float);
    const size_t sz_split_o    = std::max(split_o_half_bytes, hier_o_f32_bytes);
    const size_t sz_mtp_emb    = mtp_loaded_ ? (C_attn * hidden_size_ * sizeof(float)) : 0u;
    const size_t sz_mtp_concat = mtp_loaded_ ? (C_attn * 2 * hidden_size_ * sizeof(float)) : 0u;
    const size_t sz_sk_part    = 8ull * 16ull * hidden_size_ * sizeof(float);
    draft_row_map_cap_ = std::max<uint32_t>(static_cast<uint32_t>(vocab_size_), 1024u);
    const size_t max_am_parts  = std::max<size_t>(128u, ceil_div(static_cast<uint32_t>(vocab_size_), 32u));
    const size_t min_draft_parts = mtp_loaded_ ? ceil_div(draft_row_map_cap_, 8u) : 0u;
    const size_t m1_am_parts   = ceil_div(static_cast<uint32_t>(vocab_size_), 8u);
    const size_t sz_argmax_parts = std::max({static_cast<size_t>(16u) * max_am_parts, min_draft_parts, m1_am_parts}) * 8u;

    // Interval-colored PlacementArena over one tracked private MTLHeap.
    // Every phase bit represents a set of buffers that may be live concurrently.
    enum : uint64_t {
        P_IN_PROJ   = 1ull << 0,
        P_ATTN_PREP = 1ull << 1,
        P_ATTN_CORE = 1ull << 2,
        P_GDN_PREP  = 1ull << 3,
        P_GDN_CORE  = 1ull << 4,
        P_OUT_PROJ  = 1ull << 5,
        P_MLP       = 1ull << 6,
        P_MTP       = 1ull << 7,
        P_LM_HEAD   = 1ull << 8,
        P_DF_FC     = 1ull << 9,
    };
    scratch_arena_.reset();
    const uint32_t h_qkv        = scratch_arena_.declare("qkv",        sz_qkv,        P_IN_PROJ | P_ATTN_PREP | P_GDN_PREP | P_DF_FC);
    const uint32_t h_qkv_conv   = scratch_arena_.declare("qkv_conv",   sz_qkv_conv,   P_ATTN_PREP | P_ATTN_CORE | P_GDN_PREP | P_GDN_CORE);
    const uint32_t h_z          = scratch_arena_.declare("z",          sz_z,          P_IN_PROJ | P_ATTN_PREP | P_ATTN_CORE | P_GDN_PREP | P_GDN_CORE);
    const uint32_t h_q          = scratch_arena_.declare("q",          sz_q,          P_ATTN_PREP | P_ATTN_CORE | P_GDN_PREP | P_GDN_CORE);
    const uint32_t h_k          = scratch_arena_.declare("k",          sz_k,          P_IN_PROJ | P_ATTN_PREP | P_GDN_PREP | P_GDN_CORE);
    const uint32_t h_v          = scratch_arena_.declare("v",          sz_v,          P_IN_PROJ | P_ATTN_PREP);
    const uint32_t h_attn_out   = scratch_arena_.declare("attn_out",   sz_attn_out,   P_ATTN_CORE | P_GDN_CORE | P_OUT_PROJ);
    const uint32_t h_gdn_normed = scratch_arena_.declare("gdn_normed", sz_gdn_normed, P_GDN_CORE | P_OUT_PROJ);
    const uint32_t h_split_o    = scratch_arena_.declare("split_o",    sz_split_o,    P_ATTN_CORE);
    const uint32_t h_mlp_gate   = scratch_arena_.declare("mlp_gate",   sz_mlp_gate,   P_MLP);
    const uint32_t h_mlp_up     = scratch_arena_.declare("mlp_up",     sz_mlp_up,     P_MLP);
    const uint32_t h_normed     = scratch_arena_.declare("normed",     sz_normed,     P_IN_PROJ | P_OUT_PROJ | P_MLP | P_MTP | P_LM_HEAD | P_DF_FC);
    const uint32_t h_sk_part    = scratch_arena_.declare("sk_part",    sz_sk_part,    P_OUT_PROJ | P_MLP | P_MTP | P_DF_FC);
    const uint32_t h_am_parts   = scratch_arena_.declare("am_parts",   sz_argmax_parts, P_LM_HEAD);
    uint32_t h_mtp_emb = 0u, h_mtp_concat = 0u;
    if (mtp_loaded_) {
        h_mtp_emb    = scratch_arena_.declare("mtp_emb",    sz_mtp_emb,    P_MTP);
        h_mtp_concat = scratch_arena_.declare("mtp_concat", sz_mtp_concat, P_MTP);
    }
    scratch_arena_.finalize((id<MTLDevice>)ctx_.device(), /*untracked=*/false);

    buf_qkv_          = scratch_arena_.buffer(h_qkv);
    buf_qkv_conv_     = scratch_arena_.buffer(h_qkv_conv);
    buf_z_            = scratch_arena_.buffer(h_z);
    buf_q_            = scratch_arena_.buffer(h_q);
    buf_k_            = scratch_arena_.buffer(h_k);
    buf_v_            = scratch_arena_.buffer(h_v);
    buf_attn_out_     = scratch_arena_.buffer(h_attn_out);
    buf_gdn_normed_   = scratch_arena_.buffer(h_gdn_normed);
    buf_split_o_      = scratch_arena_.buffer(h_split_o);
    buf_mlp_gate_     = scratch_arena_.buffer(h_mlp_gate);
    buf_mlp_up_       = scratch_arena_.buffer(h_mlp_up);
    buf_normed_       = scratch_arena_.buffer(h_normed);
    buf_sk_part_      = scratch_arena_.buffer(h_sk_part);
    buf_argmax_parts_ = scratch_arena_.buffer(h_am_parts);
    if (mtp_loaded_) {
        buf_mtp_emb_    = scratch_arena_.buffer(h_mtp_emb);
        buf_mtp_concat_ = scratch_arena_.buffer(h_mtp_concat);
    }
    buf_split_m_      = ctx_.alloc_private(max_split_slots_ * sizeof(float));
    buf_sk_part_sq_   = ctx_.alloc_private(16ull * std::max<size_t>(64u, ceil_div(static_cast<uint32_t>(hidden_size_), 128u)) * sizeof(float));
    buf_dummy_        = ctx_.alloc_private(256ull);
    buf_tree_params_        = ctx_.alloc_shared(sizeof(TreeParams));
    buf_gdn_tree_wy_params_ = ctx_.alloc_shared(sizeof(GdnTreeWyParams));
    buf_dag_masks_          = ctx_.alloc_shared(192ull * 8ull * sizeof(uint32_t));
    if (sparse_kv_budget_ > 0) {
        buf_quest_scores_ = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * 7ull * QUEST_SCORE_STRIDE * sizeof(float));
        buf_quest_pages_  = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * QUEST_MAX_ACTIVE_PAGES * sizeof(uint32_t));
        buf_quest_counts_ = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * sizeof(uint32_t));
    }
    buf_logits_       = ctx_.alloc_shared(static_cast<size_t>(vocab_size_) * sizeof(float));
    buf_argmax_out_   = ctx_.alloc_shared(16ull * sizeof(uint32_t));
    if (mtp_loaded_ || dflash_loaded_) {
        buf_draft_row_map_ = ctx_.alloc_shared(static_cast<size_t>(draft_row_map_cap_) * sizeof(uint32_t));
    }
}

void Qwen38Model::init_bitscreen(size_t& kv_bytes) {
    // Unified offline tfc_head_m30.metallib BitScreen head for BOTH MTP (B=1..3) and full-vocab 248k DFlash (P=1..8).
    // vocab_size_ >= 4096 keeps R = bs_vocab_ >> 11 at 2 or more; with R == 1 a top-2 slot stays at -INF.
    const bool want_bs = (mtp_loaded_ || dflash_loaded_) && (vocab_size_ >= 4096) &&
                         (hidden_size_ > 0 && (hidden_size_ % 64) == 0 && hidden_size_ <= 8192);
    if (dflash_loaded_) {
        df_dyn_horizon_.init_priors(num_layers_, num_layers_, "MOMETAL_QWEN38_DYN_M");
        df_dyn_horizon_.set_dense_profile();
    }
    if (!want_bs) return;

    const uint32_t max_v = static_cast<uint32_t>(vocab_size_);
    mi::spec::BitScreenHead::InitOptions bso{};
    bso.hidden_size = static_cast<uint32_t>(hidden_size_);
    if (dflash_loaded_) {
        const uint32_t P = static_cast<uint32_t>(std::clamp(dflash_->config().block_size - 1, 1, 8));
        bs_vocab_ = (max_v / 2048u) * 2048u;
        bso.bs_vocab = bs_vocab_;
        bso.max_batch_p = P;
        bso.need_topk = true;
        bso.p_mask = 1u << (P - 1u);
    } else {
        const uint32_t min_v = std::min<uint32_t>(32768u, max_v);
        bs_vocab_ = (std::clamp(98304u, min_v, max_v) / 2048u) * 2048u;
        bso.bs_vocab = bs_vocab_;
        bso.max_batch_p = 3u;
        bso.p_mask = 0x7u;
    }
    bitscreen_.init(ctx_, lm_head_.w.buffer, lm_head_.w.offset,
                    lm_head_.s.buffer, lm_head_.s.offset,
                    lm_head_.b.buffer, lm_head_.b.offset, bso);
    kv_bytes += bitscreen_.table_bytes();
    bs_enabled_ = bitscreen_.ready();
}

void Qwen38Model::load_special_tokens(const Json& cfg, const Json& tc, const std::string& model_dir) {
    if (cfg.contains("eos_token_id")) {
        const auto& e = cfg["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    } else if (tc.contains("eos_token_id")) {
        const auto& e = tc["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    }
    if (info_.eos_token_ids.empty()) info_.eos_token_ids = {248046, 248044};

    // Collect the special and added token ids from config.json and tokenizer_config.json.
    auto add_special_id = [&](int64_t tid) {
        if (tid >= 0 && tid < vocab_size_) {
            special_tok_ids_.push_back(static_cast<uint32_t>(tid));
        }
    };
    for (int eid : info_.eos_token_ids) add_special_id(eid);
    add_special_id(image_token_id_);
    for (const char* k : {"bos_token_id", "pad_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"}) {
        if (cfg.contains(k) && cfg[k].is_int()) add_special_id(cfg[k].as_int());
        if (tc.contains(k) && tc[k].is_int()) add_special_id(tc[k].as_int());
    }
    std::string tok_cfg_path = model_dir + "/tokenizer_config.json";
    if (std::filesystem::is_regular_file(tok_cfg_path)) {
        try {
            Json tcfg = parse_json(read_file_to_string(tok_cfg_path));
            if (tcfg.contains("added_tokens_decoder") && tcfg["added_tokens_decoder"].is_object()) {
                for (const auto& kv : tcfg["added_tokens_decoder"].as_object()) {
                    char* endp = nullptr;
                    long long val = std::strtoll(kv.first.c_str(), &endp, 10);
                    if (endp && *endp == '\0') add_special_id(static_cast<int64_t>(val));
                }
            }
        } catch (...) {
            // Not fatal: the ids from config.json are used.
        }
    }
    std::sort(special_tok_ids_.begin(), special_tok_ids_.end());
    special_tok_ids_.erase(std::unique(special_tok_ids_.begin(), special_tok_ids_.end()), special_tok_ids_.end());
    const uint32_t tail_floor = (vocab_size_ > 4096) ? static_cast<uint32_t>(vocab_size_ - 4096) : FAST_DRAFT_VOCAB;
    bool has_tail_special = false;
    for (uint32_t sid : special_tok_ids_) {
        if (sid >= tail_floor) { has_tail_special = true; break; }
    }
    if (!has_tail_special && vocab_size_ >= 248077) {
        for (uint32_t sid = 248044u; sid < 248077u; ++sid) special_tok_ids_.push_back(sid);
    }
    special_tok_lo_ = static_cast<uint32_t>(vocab_size_);
    for (uint32_t sid : special_tok_ids_) {
        if (sid >= tail_floor) {
            special_tok_lo_ = sid;
            break;
        }
    }
}

void Qwen38Model::fill_model_info(const std::string& model_dir, size_t kv_bytes) {
    info_.arch = "qwen38";
    info_.model_dir = model_dir;
    info_.quant_desc = metal4_nax_active_ ? "Q4_AFFINE_G64 (Metal4-NAX) + GDN-BF16"
                                          : "Q4_AFFINE_G64 (MMA) + GDN-BF16";
    if (kv_bits_ < 16) {
        info_.quant_desc += " + KV" + std::to_string(kv_bits_);
    }
    if (sparse_kv_budget_ > 0) {
        info_.quant_desc += " + Quest(" + std::to_string(sparse_kv_budget_) + ")";
    }
    // Wait for the ANE warm-up before the ANE part of info_.quant_desc is written. A warm-up failure drops
    // the ANE and prefill falls back to the GPU; it does not abort the load.
    if (ane_ && ane_->ready()) {
        try {
            ane_->wait_warmup();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane] Async ANE warmup failed (%s); falling back to GPU prefill\n", e.what());
            ane_.reset();
        }
    }
    if (ane_ && ane_->ready()) {
        info_.quant_desc += " + ANE(" + ane_->tag() + ")";
        if (ane_share_ && ane_share_->shared_count() > 0) {
            info_.quant_desc += " + ANE-Share(" + std::to_string(ane_share_->shared_count()) + "/" + std::to_string(num_layers_) + ")";
        }
    } else if (ane_share_ && ane_share_->shared_count() > 0) {
        info_.quant_desc += " + ANE-Share-GPU(" + std::to_string(ane_share_->shared_count()) + "/" + std::to_string(num_layers_) + ")";
    }
    if (vision_ && vision_->ready()) {
        info_.quant_desc += " + Vision";
    }
    if (mtp_loaded_) {
        info_.quant_desc += " + MTP depth " + std::to_string(mtp_depth_) + (pld_enabled_ ? " + PLD" : "");
    }
    if (dflash_loaded_) {
        const DFlashConfig& dcfg = dflash_->config();
        char fp_buf[24];
        std::snprintf(fp_buf, sizeof(fp_buf), "%016llx",
                      static_cast<unsigned long long>(dflash_->fingerprint()));
        info_.quant_desc += " + DFlash2(b" + std::to_string(dcfg.block_size) + ", " +
                            std::to_string(dcfg.num_layers) + "L, " + fp_buf + ")";
    }
    if (tile_cache_.ready()) {
        info_.quant_desc += " + TileQ4";
    }
    info_.vocab_size = vocab_size_;
    info_.hidden_size = hidden_size_;
    info_.num_layers = num_layers_;
    info_.num_visits = num_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + tile_cache_.mapped_bytes()
                              + mtp_store_.total_mapped_bytes() + embed_store_.total_mapped_bytes()
                              + (dflash_loaded_ ? dflash_->gpu_weight_bytes() : 0ull);
    info_.kv_cache_bytes = kv_bytes;
    mem_shedder_id_ = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
        const uint8_t v = static_cast<uint8_t>(lvl);
        uint8_t prev = pending_pressure_shed_.load(std::memory_order_relaxed);
        while (v > prev && !pending_pressure_shed_.compare_exchange_weak(prev, v, std::memory_order_release)) {}
        return 0u;
    });
}

Qwen38Model::~Qwen38Model() {
    if (mem_shedder_id_ != 0) {
        MemoryGovernor::instance().unregister_shedder(mem_shedder_id_);
        mem_shedder_id_ = 0;
    }
    wait_pending_save();
    // Wait for GPU work still in flight (keep_warm pings, snapshot blits) before any no-copy buffer is unmapped.
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx_.queue();
        if (q) {
            id<MTLCommandBuffer> drain_cb = [q commandBuffer];
            if (drain_cb) {
                [drain_cb commit];
                [drain_cb waitUntilCompleted];
            }
        }
    }
    for (auto& s : ram_snapshots_) {
        s.save_cb = nil;
        mi::state_bank::discard_and_release_buffer(s.gdn_buf);
        kv_pool_.release_pages(s.page_slots);
    }
    // Release every Metal buffer reference before the backing memory is unmapped. That includes
    // keep_warm_bufs_, which retains the ANE-share hwx buffers, and the tensor views over the no-copy mmaps.
    @autoreleasepool {
        if (ctx_.supports_residency_set()) {
            std::vector<id> to_remove;
            to_remove.reserve(keep_warm_bufs_.size() + resident_slab_bufs_.size() + 16u);
            to_remove.insert(to_remove.end(), keep_warm_bufs_.begin(), keep_warm_bufs_.end());
            to_remove.insert(to_remove.end(), resident_slab_bufs_.begin(), resident_slab_bufs_.end());
            if (scratch_arena_.heap() != nil) to_remove.push_back(scratch_arena_.heap());
            ctx_.remove_resident_allocations(to_remove, /*commit_now=*/true);
        }
        resident_slab_bufs_.clear();
        ram_snapshots_.clear();
        kv_pool_.release_pages(active_kv_pages_);
        keep_warm_bufs_.clear();
        layers_.clear();
        states_.clear();
        mtp_ = MtpWeights{};
        embed_tokens_ = Q4Weight{};
        final_norm_ = TensorView{};
        lm_head_ = Q4Weight{};
        buf_gdn_wy_scratch_ = nil;
        buf_wide_wy_k_ = nil;
        buf_wide_wy_u_ = nil;
        buf_wide_wy_gamma_ = nil;
        buf_wide_wy_scratch_ = nil;
        buf_gdn_cancel_bak_ = nil;
        buf_rec_wy_k_[0] = buf_rec_wy_k_[1] = nil;
        buf_rec_wy_u_[0] = buf_rec_wy_u_[1] = nil;
        buf_rec_wy_gamma_[0] = buf_rec_wy_gamma_[1] = nil;
        ane_share_.reset();
        dflash_.reset();
        ane_.reset();
        vision_.reset();
        tile_cache_.release();
    }
}

void Qwen38Model::init_draft_row_map() {
    if (!buf_draft_row_map_) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    const uint32_t lo = std::min<uint32_t>(1024u, hi);
    draft_vbase_ = std::clamp(32768u, lo, hi);
    draft_in_map_.assign(static_cast<size_t>(vocab_size_), 0u);
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    uint32_t n = 0u;
    for (uint32_t id = 0u; id < draft_vbase_; ++id) {
        rm[n++] = id;
        draft_in_map_[id] = 1u;
    }
    // The special and control tokens found at load time (for example <|im_end|>, <think>) are always mapped.
    for (uint32_t id : special_tok_ids_) {
        if (id < static_cast<uint32_t>(vocab_size_) && !draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_base_count_ = n;
    draft_row_count_ = n;

    if (bs_enabled_ && bitscreen_.extra_ids_host() != nullptr) {
        bs_in_extra_.assign(static_cast<size_t>(vocab_size_), 0u);
        uint32_t* ex = bitscreen_.extra_ids_host();
        uint32_t ne = 0u;
        for (uint32_t id : special_tok_ids_) {
            if (id < static_cast<uint32_t>(vocab_size_) && id >= bs_vocab_ && !bs_in_extra_[id] && ne < 128u) {
                ex[ne++] = id;
                bs_in_extra_[id] = 1u;
            }
        }
        bs_extra_base_ = ne;
        bs_extra_count_ = ne;
    }
}

void Qwen38Model::reset_draft_row_map() {
    if (!buf_draft_row_map_ || draft_in_map_.empty()) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    if (draft_vbase_ != std::clamp(32768u, std::min<uint32_t>(1024u, hi), hi)) {
        init_draft_row_map();
        return;
    }
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    for (uint32_t i = draft_base_count_; i < draft_row_count_; ++i) {
        uint32_t id = rm[i];
        if (id < draft_in_map_.size()) draft_in_map_[id] = 0u;
    }
    draft_row_count_ = draft_base_count_;
    if (bs_enabled_ && bitscreen_.extra_ids_host() != nullptr && !bs_in_extra_.empty()) {
        uint32_t* ex = bitscreen_.extra_ids_host();
        for (uint32_t i = bs_extra_base_; i < bs_extra_count_; ++i) {
            uint32_t id = ex[i];
            if (id < bs_in_extra_.size()) bs_in_extra_[id] = 0u;
        }
        bs_extra_count_ = bs_extra_base_;
    }
}

void Qwen38Model::rebuild_draft_row_map_for_vocab(uint32_t new_vbase) {
    if (!buf_draft_row_map_) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    const uint32_t clamped = std::min(new_vbase, hi);
    if (clamped <= draft_vbase_) return;

    // Keep the extra tokens with id >= clamped while the contiguous base range grows to [0..clamped-1].
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    std::vector<uint32_t> extras;
    extras.reserve(draft_row_count_ > draft_base_count_ ? (draft_row_count_ - draft_base_count_) : 0u);
    for (uint32_t i = draft_base_count_; i < draft_row_count_; ++i) {
        if (rm[i] >= clamped && rm[i] < static_cast<uint32_t>(vocab_size_)) {
            extras.push_back(rm[i]);
        }
    }
    draft_vbase_ = clamped;
    draft_in_map_.assign(static_cast<size_t>(vocab_size_), 0u);
    uint32_t n = 0u;
    for (uint32_t id = 0u; id < draft_vbase_; ++id) {
        rm[n++] = id;
        draft_in_map_[id] = 1u;
    }
    for (uint32_t id : special_tok_ids_) {
        if (id < static_cast<uint32_t>(vocab_size_) && !draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_base_count_ = n;
    for (uint32_t id : extras) {
        if (!draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_row_count_ = n;
}

void Qwen38Model::add_draft_token(int tok) {
    if (tok < 0) return;
    if (buf_draft_row_map_ && static_cast<uint32_t>(tok) < draft_in_map_.size() &&
        !draft_in_map_[tok] && draft_row_count_ < draft_row_map_cap_) {
        uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
        draft_in_map_[tok] = 1u;
        rm[draft_row_count_++] = static_cast<uint32_t>(tok);
    }
    if (bs_enabled_ && static_cast<uint32_t>(tok) >= bs_vocab_ &&
        static_cast<uint32_t>(tok) < bs_in_extra_.size() &&
        bitscreen_.extra_ids_host() != nullptr && !bs_in_extra_[tok] && bs_extra_count_ < 128u) {
        uint32_t* ex = bitscreen_.extra_ids_host();
        bs_in_extra_[tok] = 1u;
        ex[bs_extra_count_++] = static_cast<uint32_t>(tok);
    }
}

id Qwen38Model::encode_draft_lm_head(id enc_id, uint32_t B, uint32_t& out_V, uint32_t& out_n_parts) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    // BitScreen covers bs_vocab_ tokens. Once draft_vocab_size_ grows past that, the Q4 path below is used.
    if (bs_enabled_ && !dflash_loaded_ && B >= 1u && B <= 3u && draft_vocab_size_ <= bs_vocab_) {
        id cands = bitscreen_.encode_rescore(
            enc, buf_normed_,
            lm_head_.w.buffer, lm_head_.w.offset,
            lm_head_.s.buffer, lm_head_.s.offset,
            lm_head_.b.buffer, lm_head_.b.offset,
            B, /*use_small=*/false, bs_extra_count_, buf_mtp_logits_, buf_argmax_parts_);
        out_V = 256u;
        out_n_parts = 64u;
        return cands;
    }

    if (buf_draft_row_map_ != nil && draft_vocab_size_ > draft_vbase_) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    const uint32_t V = draft_row_count_;
    out_V = V;
    if (B >= 2u) {
        uint32_t n_tg_am = ceil_div(V, 32u);
        out_n_parts = n_tg_am;
        QmmParams qp{B, V, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_lmhead_max_f16x_indexed_];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_mtp_logits_, buf_argmax_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_draft_row_map_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t n_tg_am = ceil_div(V, 8u);
        out_n_parts = n_tg_am;
        QmmParams qp{1u, V, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_indexed_max_];
        bind_buffers(enc, {lm_head_.w, lm_head_.s, lm_head_.b, buf_normed_, buf_mtp_logits_, buf_argmax_parts_});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_draft_row_map_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    barrier();
    return buf_draft_row_map_;
}

void Qwen38Model::maybe_widen_draft_vocab(int tok) {
    if (draft_vocab_size_ >= static_cast<uint32_t>(vocab_size_)) return;
    if (tok < 0 || static_cast<uint32_t>(tok) >= special_tok_lo_) return; // special and control tokens do not count
    const uint32_t utok = static_cast<uint32_t>(tok);
    bool missed = (utok >= draft_vocab_size_);
    if (missed) {
        // Do not widen for a repeated token already mapped in row_map (and in BitScreen when BitScreen is active).
        const bool in_rmap = (buf_draft_row_map_ != nil && utok < draft_in_map_.size() && draft_in_map_[utok] != 0u);
        const bool bs_active = bs_enabled_ && (draft_vocab_size_ <= bs_vocab_);
        const bool in_bs = (!bs_active) || (utok < bs_vocab_) ||
                           (utok < bs_in_extra_.size() && bs_in_extra_[utok] != 0u);
        if (in_rmap && in_bs) missed = false;
    }
    draft_miss_mask_ = ((draft_miss_mask_ << 1) | (missed ? 1u : 0u)) & 0xFFFFu;
    if (!missed) return;
    // Widen only when at least 2 of the last 16 bonus tokens missed the current tier, so a single rare word
    // does not enlarge the draft head.
    if (__builtin_popcount(draft_miss_mask_) >= 2) {
        if (draft_vocab_size_ < MED_DRAFT_VOCAB) {
            draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        } else if (draft_vocab_size_ < HI_DRAFT_VOCAB) {
            draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        } else {
            draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
        }
        draft_miss_mask_ = 0u;
    }
}

void Qwen38Model::init_kgen_mlp() {
    const uint32_t H = static_cast<uint32_t>(hidden_size_), I = static_cast<uint32_t>(intermediate_size_);
    std::vector<std::pair<uint32_t, uint32_t>> shapes;
    auto want = [&](const Q4Weight& g) {
        if (g.w.buffer == nil && g.tile.buffer == nil) return;
        const std::pair<uint32_t, uint32_t> nk{g.out_dim, g.in_dim};
        if (std::find(shapes.begin(), shapes.end(), nk) == shapes.end()) shapes.push_back(nk);
    };
    for (int l = 0; l < num_layers_; ++l)
        if (layers_[l].ane_share_idx < 0) want(layers_[l].gate_proj);
    if (mtp_loaded_) want(mtp_.layer.gate_proj);
    if (dflash_loaded_)
        for (int l = 0; l < dflash_->config().num_layers; ++l) want(as_q4(dflash_->layer(l).gate_proj));
    if (shapes.size() > 4u) throw std::runtime_error("tfc_linear: more than 4 SwiGLU shapes");
    for (const auto& [N, K] : shapes) {
        std::string sw_why;
        if (!mi::swiglu_supported(N, K, &sw_why)) throw std::runtime_error("tfc_linear: " + sw_why);
    }
    const bool fused = (std::getenv("MOMETAL_HAND_MLP") == nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    const bool mlp_ok = fused && mi::mlp_fused_supported(H, I, &why);
    // Linear sets: one per (N, K, alignment), with the roles its weights' call sites can pick.
    std::vector<mi::LinearShape> lin;
    auto want_lin = [&](const Q4Weight& w, uint32_t roles) {
        if ((w.w.buffer == nil && w.tile.buffer == nil) || !mi::linear_supported(w.out_dim, w.in_dim)) return;
        const bool a16 = q4_is_aligned16(w);
        for (auto& x : lin) if (x.N == w.out_dim && x.K == w.in_dim && x.a16 == a16) { x.roles |= roles; return; }
        lin.push_back(mi::LinearShape{w.out_dim, w.in_dim, a16, roles});
    };
    want_lin(lm_head_, qmm_roles(lm_head_, false));   // full logits (sampling); argmax paths use their own kernels
    for (int l = 0; l < num_layers_; ++l) {
        const LayerWeights& lw = layers_[l];
        if (lw.is_linear) {
            for (const Q4Weight* w : {&lw.in_proj_qkv, &lw.in_proj_z, &lw.in_proj_a, &lw.in_proj_b}) want_lin(*w, qmm_roles(*w, false));
            want_lin(lw.out_proj, qmm_roles(lw.out_proj, true));
        } else {
            for (const Q4Weight* w : {&lw.q_proj, &lw.k_proj, &lw.v_proj}) want_lin(*w, qmm_roles(*w, false));
            want_lin(lw.o_proj, qmm_roles(lw.o_proj, true));
        }
        if (lw.ane_share_idx < 0) want_lin(lw.down_proj, qmm_roles(lw.down_proj, true));
    }
    if (mtp_loaded_) {
        for (const Q4Weight* w : {&mtp_.fc, &mtp_.layer.q_proj, &mtp_.layer.k_proj, &mtp_.layer.v_proj}) want_lin(*w, qmm_roles(*w, false));
        for (const Q4Weight* w : {&mtp_.layer.o_proj, &mtp_.layer.down_proj}) want_lin(*w, qmm_roles(*w, true));
    }
    if (dflash_loaded_) {   // drafter weights: either epilogue, plus the split-K partials its own steps dispatch directly
        auto df = [&](const Q4Weight& w) {
            uint32_t r = qmm_roles(w, false) | qmm_roles(w, true) | (1u << mi::LIN1_P) | (1u << mi::LIN8_P);
            if (w.in_dim >= 12288u) r |= (1u << mi::LIN8_P8);
            want_lin(w, r);
        };
        df(as_q4(dflash_->fc()));
        for (int l = 0; l < dflash_->config().num_layers; ++l) {
            const DFlashLayerWeights& dl = dflash_->layer(l);
            for (const auto* t : {&dl.attn_kernel_proj, &dl.mlp_kernel_proj, &dl.q_proj, &dl.k_proj, &dl.v_proj, &dl.o_proj, &dl.down_proj})
                df(as_q4(*t));
        }
    }
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    blocks::LinearExecConfig lcfg;
    lcfg.cache_tag = "tfc_lin_q38";
    lcfg.enable_metal4_nax = metal4_nax_active_;
    lcfg.enable_smalln_fallback = true;
    lcfg.enable_tile_q4 = tile_cache_.ready() || (dflash_loaded_ && dflash_ && dflash_->has_tiled_mlp());
    lcfg.want_m4_lmhead_base = (dflash_loaded_ && pld_enabled_ && !lmh_a16);
    lcfg.want_m4_lmhead_a16  = (dflash_loaded_ && pld_enabled_ && lmh_a16);
    lcfg.imm_mask = 0x7u;
    lcfg.tg_mult32 = true;
    lin_exec_.init(ctx_, lin, shapes, lcfg);
    metal4_nax_active_ = lin_exec_.metal4_nax_active();

    if (dflash_loaded_ && pld_enabled_) {
        if (metal4_nax_active_) {
            if (lmh_a16) pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = lin_exec_.pso_m4_lmhead(true);
            else         pso_qmm_q4_tiled_lmhead_max_f16x_     = lin_exec_.pso_m4_lmhead(false);
        } else {
            if (lmh_a16) pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = pso_q4_a16("qmm_q4_g64_tiled_lmhead_max_f16x");
            else         pso_qmm_q4_tiled_lmhead_max_f16x_     = ctx_.pipeline("common", "qmm_q4_g64_tiled_lmhead_max_f16x");
        }
    }

    size_t n_psos = lin_exec_.pso_count();
    const bool has_target_sw = (std::find(shapes.begin(), shapes.end(), std::pair<uint32_t, uint32_t>{I, H}) != shapes.end());
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        if (lib == nil) throw std::runtime_error("qwen38: embedded tfc_linear_m30.metallib unavailable");
        auto make_fc = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                           const std::vector<std::pair<uint32_t, bool>>& bs = {},
                           uint32_t imm = 0x7u, bool mult32 = true) -> id {
            ++n_psos;
            return MetalContext::pipeline_fc_cached(dev, "tfc_lin_q38", lib, fn, u32s, bs,
                                                    PipelineHints::immutable_buffers(imm, mult32));
        };
        auto make_plain = [&](const char* fn, uint32_t imm = 0x0u, bool mult32 = true) -> id {
            ++n_psos;
            return MetalContext::pipeline_cached(dev, "tfc_lin_q38", lib, fn,
                                                 PipelineHints::immutable_buffers(imm, mult32));
        };
        if (mlp_ok && has_target_sw) {
            const uint32_t sk = mi::linear_sk(I);
            pso_gen_mlp_[0] = lin_exec_.pso_swiglu(I, H, mi::SW8_A16);
            pso_gen_mlp_[4] = lin_exec_.pso_swiglu(I, H, mi::SW8_U);
            pso_gen_mlp_[1] = make_fc("tfc_lin_nb1_part", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}, {mi::fc::FC_SPLIT_K, sk}},
                                      {{mi::fc::FC_ALIGNED16, true}}, 0x7u, true);
            pso_gen_mlp_[5] = make_fc("tfc_lin_nb1_part", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}, {mi::fc::FC_SPLIT_K, sk}},
                                      {{mi::fc::FC_ALIGNED16, false}}, 0x7u, true);
            pso_gen_mlp_[2] = make_fc("tfc_lin_reduce_add_sumsq", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, sk}}, {}, 0x0u, true);
            pso_gen_mlp_[3] = make_plain("tfc_lin_rms_apply", 0x2u, true);
            if ((H % 512u) == 0u) {
                pso_tfc_out_red_p1_ = make_fc("tfc_lin_reduce_add_sumsq", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, 2u}}, {}, 0x0u, true);
            }
            pso_gen_gemv_[0] = lin_exec_.pso_swiglu(I, H, mi::SW1);
            pso_gen_gemv_[1] = make_fc("tfc_lin_gemv1_part", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}, {mi::fc::FC_SPLIT_K, 2u}}, {}, 0x7u, true);
            pso_gen_gemv_[2] = make_fc("tfc_lin_reduce1_norm", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, 2u}}, {}, 0x4u, true);
            pso_tfc_red1_norm_skm_ = (sk == 2u)
                ? pso_gen_gemv_[2]
                : make_fc("tfc_lin_reduce1_norm", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, sk}}, {}, 0x4u, true);
            pso_gen_gemv_[3] = lin_exec_.pso_swiglu(I, H, mi::SW2);
            pso_gen_gemv_[4] = lin_exec_.pso_swiglu(I, H, mi::SW3);
            pso_gen_gemv_[5] = lin_exec_.pso_swiglu(I, H, mi::SW4);
            pso_gen_gemv_[6] = make_fc("tfc_lin_gemv2_part", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}, {mi::fc::FC_SPLIT_K, sk}}, {}, 0x7u, true);
            pso_gen_gemv_[7] = make_fc("tfc_lin_gemv3_part", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}, {mi::fc::FC_SPLIT_K, sk}}, {}, 0x7u, true);
            pso_gen_gemv_[8] = pso_gen_mlp_[2];
            pso_gen_gemv_[9] = pso_gen_mlp_[2];
            pso_gen_gemv_[10] = pso_gen_mlp_[2]; pso_gen_gemv_[11] = pso_gen_mlp_[3]; pso_gen_gemv_[12] = pso_gen_mlp_[5];
            pso_gen_tiled_[0] = lin_exec_.pso_swiglu(I, H, mi::SWT_U);
            pso_gen_tiled_[1] = make_fc("tfc_lin_tiled_res", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}}, {{mi::fc::FC_ALIGNED16, false}}, 0x7u, true);
            pso_gen_nb_[0] = lin_exec_.pso_swiglu(I, H, mi::SW16_U);
            pso_gen_nb_[1] = lin_exec_.pso_swiglu(I, H, mi::SW24_U);
            pso_gen_nb_[2] = make_fc("tfc_lin_nb1_res", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}}, {{mi::fc::FC_ALIGNED16, false}}, 0x7u, true);
            pso_gen_nb_[3] = make_fc("tfc_lin_nb2_res", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}}, {{mi::fc::FC_ALIGNED16, false}}, 0x7u, true);
            pso_gen_nb_[4] = make_fc("tfc_lin_nb3_res", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_DIM_K, I}}, {{mi::fc::FC_ALIGNED16, false}}, 0x7u, true);
            gen_mlp_sk_ = sk;
            if (clamp_tg_width(pso_gen_gemv_[2], 1024u) != 1024u || clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u) != 1024u) {
                std::fprintf(stderr, "[tfc] one-row reduce width differs from the engine's; 1..4 rows use the unfused path\n");
                for (auto& x : pso_gen_gemv_) x = nil;
            }
        } else if (fused) {
            std::fprintf(stderr, "[tfc] fused MLP paths off for H=%u I=%u: %s\n", H, I, why.c_str());
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[tfc] %zu linear/MLP PSOs (%zu SwiGLU shape%s, %zu linear shape%s, fused MLP %s) specialized in %.0f ms\n",
                 n_psos, lin_exec_.swiglu_shape_count(), lin_exec_.swiglu_shape_count() == 1 ? "" : "s",
                 lin_exec_.linear_shape_count(), lin_exec_.linear_shape_count() == 1 ? "" : "s",
                 mlp_ok ? "on" : "off", ms);
}

id Qwen38Model::lin_pso(const Q4Weight& w, int role) const {
    return lin_exec_.pso_linear(as_q4_ref(w), role);
}

uint32_t Qwen38Model::qmm_roles(const Q4Weight& w, bool residual) const {
    const uint32_t H = static_cast<uint32_t>(hidden_size_), N = w.out_dim, K = w.in_dim;
    const int s = residual ? 1 : 0;
    auto b = [](int r) { return 1u << r; };
    uint32_t m = b(mi::LIN8_ST + s) | b(mi::LIN16_ST + s) | b(mi::LIN24_ST + s) | b(mi::LINT_ST + s);
    if (N <= H && K >= 6144u) m |= b(mi::LIN1_P) | b(mi::LIN_RED1);
    else                      m |= b(mi::LIN1_ST + s);
    if (N == H && K >= 6144u) m |= b(mi::LIN2_P) | b(mi::LIN3_P) | b(mi::LIN8_P) | b(mi::LIN_RED);
    else                      m |= b(mi::LIN2_ST + s) | b(mi::LIN3_ST + s);
    return m;
}

void Qwen38Model::encode_swiglu(id enc_id, const Q4Weight& g, const Q4Weight& u, id x_buf, size_t x_off, id y_buf, uint32_t M,
                                bool rows8) {
    lin_exec_.encode_swiglu(enc_id, as_q4_ref(g), as_q4_ref(u), x_buf, x_off, y_buf, M, rows8);
}

void Qwen38Model::init_stage_prof() {
    if (std::getenv("MOMETAL_STAGE_PROF") == nullptr) return;
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> cs in dev.counterSets) if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
    if (ts == nil || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        std::fprintf(stderr, "[stage_prof] no stage-boundary timestamps on this GPU\n");
        return;
    }
    MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts;
    d.storageMode = MTLStorageModeShared;
    d.sampleCount = 4096;
    NSError* err = nil;
    prof_samples_ = [dev newCounterSampleBufferWithDescriptor:d error:&err];
    prof_fence_ = [dev newFence];
    prof_on_ = (prof_samples_ != nil);
    std::fprintf(stderr, "[stage_prof] on: %d\n", prof_on_ ? 1 : 0);
}

id Qwen38Model::prof_new_enc(const char* name) {
    MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
    d.dispatchType = MTLDispatchTypeConcurrent;
    d.sampleBufferAttachments[0].sampleBuffer = (id<MTLCounterSampleBuffer>)prof_samples_;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2u * prof_n_;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2u * prof_n_ + 1u;
    id<MTLComputeCommandEncoder> e = [(id<MTLCommandBuffer>)prof_cb_ computeCommandEncoderWithDescriptor:d];
    if (prof_n_ > 0) [e waitForFence:(id<MTLFence>)prof_fence_];
    prof_names_.emplace_back(name);
    ++prof_n_;
    prof_cur_enc_ = e;
    return e;
}

id Qwen38Model::prof_begin(id cb, const char* name) {
    prof_cb_ = cb;
    prof_n_ = 0;
    prof_names_.clear();
    return prof_new_enc(name);
}

id Qwen38Model::prof_mark(id enc_id, const char* name) {
    if (prof_cb_ == nil || prof_n_ >= 2040u) return enc_id;
    id<MTLComputeCommandEncoder> e = enc_id;
    [e updateFence:(id<MTLFence>)prof_fence_];
    [e endEncoding];
    return prof_new_enc(name);
}

void Qwen38Model::prof_finish_round(double cb_ms) {
    NSData* data = [(id<MTLCounterSampleBuffer>)prof_samples_ resolveCounterRange:NSMakeRange(0, 2u * prof_n_)];
    if (data == nil) return;
    const MTLCounterResultTimestamp* r = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    const uint64_t t0 = r[0].timestamp, t1 = r[2u * prof_n_ - 1u].timestamp;
    if (t1 <= t0 || r[0].timestamp == MTLCounterErrorValue) return;
    const double ms_per_tick = cb_ms / static_cast<double>(t1 - t0);   // the first start to the last end spans the CB
    double sum = 0.0;
    for (uint32_t i = 0; i < prof_n_; ++i) {
        const uint64_t a = r[2u * i].timestamp, b = r[2u * i + 1u].timestamp;
        if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
        const double ms = static_cast<double>(b - a) * ms_per_tick;
        sum += ms;
        auto it = std::find_if(prof_acc_.begin(), prof_acc_.end(), [&](const auto& x) { return x.first == prof_names_[i]; });
        if (it == prof_acc_.end()) prof_acc_.emplace_back(prof_names_[i], ms);
        else it->second += ms;
    }
    ++prof_rounds_;
    prof_cb_ms_ += cb_ms;
    prof_sum_ms_ += sum;
    if (prof_rounds_ % 50 == 0) {
        std::string line;
        char buf[96];
        for (const auto& [n, v] : prof_acc_) {
            std::snprintf(buf, sizeof(buf), " %s=%.2f", n.c_str(), v / prof_rounds_);
            line += buf;
        }
        std::fprintf(stderr, "[stage_prof] rounds=%d stages=%u cb=%.2f sum=%.2f |%s\n", prof_rounds_, prof_n_,
                     prof_cb_ms_ / prof_rounds_, prof_sum_ms_ / prof_rounds_, line.c_str());
    }
}

// Offline Two-Tier TFC recurrent-layer kernels (prefill, 1..8-row recurrence/norm, chunkwise WY, and Tree-WY commit)
// specialized from embedded tfc_gdn_m30.metallib via global function constants in shaders/mometal_fc.h.
void Qwen38Model::init_gen_gdn_rest() {
    if (num_lin_layers_ <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    blocks::GdnExecConfig gcfg;
    gcfg.Hk = static_cast<uint32_t>(lin_num_k_heads_);
    gcfg.Hv = static_cast<uint32_t>(lin_num_v_heads_);
    gcfg.Dk = static_cast<uint32_t>(lin_head_k_dim_);
    gcfg.Dv = static_cast<uint32_t>(lin_head_v_dim_);
    gcfg.gate_sigmoid = false;
    gcfg.state_f32 = false;
    gcfg.need_f16_path = true;
    gcfg.need_f32_path = true;
    gcfg.need_wy = need_gdn_wy_;
    gcfg.need_tree_commit = (need_gdn_wy_ && (mtp_loaded_ || dflash_loaded_));
    gcfg.cache_tag = "tfc_gdn_q38";
    gdn_exec_.init(ctx_.device(), gcfg);
    if (gcfg.Dk == 128u && gcfg.Dv == 128u && (gcfg.Hv % gcfg.Hk) == 0u) {
        @autoreleasepool {
            id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
            id<MTLLibrary> glib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_gdn_m30.metallib");
            if (glib != nil) {
                const std::vector<std::pair<uint32_t, uint32_t>> gu32 = {
                    {mi::fc::FC_GDN_HK, gcfg.Hk}, {mi::fc::FC_GDN_HV, gcfg.Hv}, {mi::fc::FC_HEAD_DIM, gcfg.Dv}
                };
                pso_gdn_prework_tree_ = MetalContext::pipeline_fc_cached(
                    dev, "tfc_gdn_q38", glib, "tfc_gdn_prework_tree", gu32, {},
                    PipelineHints::immutable_buffers(0x0602u, true));
                if (need_gdn_wy_ && (mtp_loaded_ || dflash_loaded_)) {
                    pso_gdn_tree_wy_verify_m8_ = MetalContext::pipeline_fc_cached(
                        dev, "tfc_gdn_q38", glib, "tfc_gdn_tree_wy_verify_m8", gu32, {},
                        PipelineHints::immutable_buffers(0x0u, true));
                }
            }
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[tfc] recurrent layer (prefill, 1..8-row, WY, commit) specialized in %.0f ms\n", ms);
}


void Qwen38Model::init_gen_proj() {
    // Fused offline TFC input projections: a/b (M<=8 and M>8 from tfc_head_m30.metallib),
    // and fused GDN qkv+z / FA q+k+v (M=4..8 from tfc_q4dec_m30.metallib).
    const uint32_t H = static_cast<uint32_t>(hidden_size_);
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        if (std::getenv("MOMETAL_HAND_AB16") == nullptr && lin_num_v_heads_ > 0 && (H % 64u) == 0u && (lin_num_v_heads_ % 8) == 0) {
            id<MTLLibrary> lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
            if (lib != nil) {
                const std::vector<std::pair<uint32_t, uint32_t>> ab_u32 = {
                    {mi::fc::FC_DIM_N, static_cast<uint32_t>(lin_num_v_heads_)}, {mi::fc::FC_DIM_K, H}
                };
                pso_gen_ab8_ = MetalContext::pipeline_fc_cached(
                    dev, "tfc_ab_q38", lib, "tfc_ab_proj8", ab_u32, {},
                    PipelineHints::immutable_buffers(0x3Fu, true));
                pso_gen_ab16_ = MetalContext::pipeline_fc_cached(
                    dev, "tfc_ab_q38", lib, "tfc_ab_proj16", ab_u32, {},
                    PipelineHints::immutable_buffers(0x3Fu, true));
            }
        }
        if ((H % 64u) == 0u) {
            id<MTLLibrary> q4d_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
            if (q4d_lib != nil) {
                const uint32_t C = static_cast<uint32_t>(lin_conv_dim_);
                const uint32_t Z = static_cast<uint32_t>(lin_num_v_heads_ * lin_head_v_dim_);
                if (num_lin_layers_ > 0 && C > 0u && Z > 0u && (C % 32u) == 0u && (Z % 32u) == 0u) {
                    const std::vector<std::pair<uint32_t, uint32_t>> u32 = {
                        {mi::fc::FC_DIM_K, H}, {mi::fc::FC_SEG_N0, C}, {mi::fc::FC_SEG_N1, Z},
                        {mi::fc::FC_SEG_N2, 0u}, {mi::fc::FC_SEG_N3, 0u}
                    };
                    for (int al = 0; al < 2; ++al) {
                        pso_tfc_gdn_qkvz_[al] = MetalContext::pipeline_fc_cached(
                            dev, "tfc_seg_q38", q4d_lib, "tfc_q4d_seg4_m8_tn4", u32,
                            {{mi::fc::FC_ALIGNED16, al != 0}},
                            PipelineHints::immutable_buffers(0x3Fu, true));
                    }
                }
                const uint32_t QN = 2u * static_cast<uint32_t>(num_heads_ * head_dim_);
                const uint32_t KVN = static_cast<uint32_t>(num_kv_heads_ * head_dim_);
                if (num_heads_ > 0 && QN > 0u && KVN > 0u && (QN % 32u) == 0u && (KVN % 32u) == 0u) {
                    const std::vector<std::pair<uint32_t, uint32_t>> u32 = {
                        {mi::fc::FC_DIM_K, H}, {mi::fc::FC_SEG_N0, QN}, {mi::fc::FC_SEG_N1, KVN},
                        {mi::fc::FC_SEG_N2, KVN}, {mi::fc::FC_SEG_N3, 0u}
                    };
                    for (int al = 0; al < 2; ++al) {
                        pso_tfc_fa_qkv_[al] = MetalContext::pipeline_fc_cached(
                            dev, "tfc_seg_q38", q4d_lib, "tfc_q4d_seg4_m8_tn4", u32,
                            {{mi::fc::FC_ALIGNED16, al != 0}},
                            PipelineHints::immutable_buffers(0x1FFu, true));
                    }
                }
            }
        }
    }
}



void Qwen38Model::init_gen_d1() {
    // Offline Two-Tier TFC 1-row decode step outside the MLP: projections, a/b (row-guarded), output projection with
    // reduce + norm, and vocabulary head (specialized from tfc_linear_m30.metallib and tfc_head_m30.metallib).
    if (std::getenv("MOMETAL_HAND_D1") != nullptr) return;
    if (num_lin_layers_ <= 0 || num_heads_ <= 0) return;
    const uint32_t H0 = static_cast<uint32_t>(hidden_size_);
    const uint32_t d_Hk = static_cast<uint32_t>(lin_num_k_heads_);
    const uint32_t d_Hv = static_cast<uint32_t>(lin_num_v_heads_);
    const uint32_t d_Dk = static_cast<uint32_t>(lin_head_k_dim_);
    const uint32_t d_Dv = static_cast<uint32_t>(lin_head_v_dim_);
    const uint32_t d_C  = 2u * d_Hk * d_Dk + d_Hv * d_Dv;
    const uint32_t Z0   = d_Hv * d_Dv;
    const uint32_t a_Hq = static_cast<uint32_t>(num_heads_), a_Hkv = static_cast<uint32_t>(num_kv_heads_),
                   a_D = static_cast<uint32_t>(head_dim_), a_vocab = lm_head_.out_dim;
    const char* bad = nullptr;
    if (H0 == 0 || d_Hk == 0 || d_Hv == 0 || a_Hq == 0 || a_Hkv == 0 || a_vocab == 0) bad = "zero shape";
    else if (d_Dk != 128 || d_Dv != 128) bad = "recurrent heads need Dk == Dv == 128";
    else if (d_Hv % d_Hk != 0) bad = "value heads must be a multiple of key heads";
    else if (d_Hv % 8 != 0) bad = "value heads must be a multiple of 8 (a/b projection)";
    else if (a_D != 256) bad = "attention needs head_dim 256";
    else if (a_Hq % a_Hkv != 0) bad = "query heads must be a multiple of KV heads";
    else if (H0 % 64 != 0) bad = "hidden size must be a multiple of 64";
    else if (H0 > 8192) bad = "hidden size above 8192 (one-row reduce)";
    else if (a_vocab % 8 != 0) bad = "vocabulary size must be a multiple of 8";
    if (bad != nullptr) {
        std::fprintf(stderr, "[tfc] 1-row decode: %s; using the hand-written path\n", bad);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    gen_out_k_ = Z0;
    @autoreleasepool {
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLLibrary> lin_lib  = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_linear_m30.metallib");
        id<MTLLibrary> head_lib = (id<MTLLibrary>)MetalContext::load_embedded_library(dev, "tfc_head_m30.metallib");
        if (lin_lib == nil || head_lib == nil) {
            std::fprintf(stderr, "[tfc] 1-row decode: embedded metallib unavailable; using the hand-written path\n");
            return;
        }
        auto lin_fc = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u32s) -> id {
            return MetalContext::pipeline_fc_cached(dev, "tfc_d1_q38", lin_lib, fn, u32s, {});
        };
        pso_gen_d1_[0] = lin_fc("tfc_lin_gemv1_store",  {{mi::fc::FC_DIM_N, d_C},            {mi::fc::FC_DIM_K, H0}});
        pso_gen_d1_[1] = lin_fc("tfc_lin_gemv1_store",  {{mi::fc::FC_DIM_N, Z0},             {mi::fc::FC_DIM_K, H0}});
        pso_gen_d1_[2] = lin_fc("tfc_lin_gemv1_store",  {{mi::fc::FC_DIM_N, 2u * a_Hq * a_D},{mi::fc::FC_DIM_K, H0}});
        pso_gen_d1_[3] = lin_fc("tfc_lin_gemv1_store",  {{mi::fc::FC_DIM_N, a_Hkv * a_D},    {mi::fc::FC_DIM_K, H0}});
        pso_gen_d1_[4] = MetalContext::pipeline_fc_cached(
            dev, "tfc_d1_q38", head_lib, "tfc_ab_proj8",
            {{mi::fc::FC_DIM_N, d_Hv}, {mi::fc::FC_DIM_K, H0}}, {}, PipelineHints::immutable_buffers(0x3Fu, true));
        pso_gen_d1_[5] = lin_fc("tfc_lin_gemv1_part",   {{mi::fc::FC_DIM_N, H0}, {mi::fc::FC_DIM_K, Z0}, {mi::fc::FC_SPLIT_K, 2u}});
        pso_gen_d1_[6] = lin_fc("tfc_lin_reduce1_norm", {{mi::fc::FC_DIM_N, H0}, {mi::fc::FC_SPLIT_K, 2u}});
        pso_gen_d1_[7] = lin_fc("tfc_lin_gemv1_argmax", {{mi::fc::FC_DIM_N, a_vocab}, {mi::fc::FC_DIM_K, H0}});
        if (clamp_tg_width(pso_gen_d1_[6], 1024u) != 1024u) {
            std::fprintf(stderr, "[tfc] 1-row decode: one-row reduce width differs; using the hand-written path\n");
            for (auto& x : pso_gen_d1_) x = nil;
            return;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[tfc] 1-row decode: 8 PSOs specialized in %.0f ms\n", ms);
}


} // namespace mi
