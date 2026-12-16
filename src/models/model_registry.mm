#import <Foundation/Foundation.h>

#include "model_registry.hpp"

#include "../ane/ane_builder.hpp"
#include "../ane/ane_policy.hpp"
#include "../blocks/arch_specs.hpp"
#include "../blocks/block_graph_model.hpp"
#include "../core/gguf.hpp"
#include "../core/json.hpp"
#include "../core/options.hpp"
#include "../core/safetensors.hpp"
#include "../core/tile_cache.hpp"
#include "inkling2/inkling2.hpp"
#include "qwen4/qwen4.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
#include <vector>

namespace mi {

namespace {

void reject_unsupported_mtp(const std::string& arch_label, const ModelLoadConfig& cfg) {
    if (cfg.mtp_explicit && !cfg.mtp_path.empty() && cfg.mtp_path != "auto" &&
        cfg.mtp_path != "off" && cfg.mtp_path != "none") {
        throw std::runtime_error(
            arch_label + ": --mtp is not supported (legacy 1-layer MTP was retired; use --dflash <dir> for speculative decoding)");
    }
}

blocks::BlockGraphConfig make_block_graph_config(const ModelLoadConfig& cfg,
                                                 const blocks::BlockPlan& plan,
                                                 const GgufFile* preloaded_gguf) {
    blocks::BlockGraphConfig bcfg{};
    bcfg.max_seq_len      = cfg.max_seq_explicit ? cfg.max_seq_len : plan.default_max_context;
    bcfg.kv_bits          = cfg.kv_bits_explicit ? cfg.kv_bits : plan.default_kv_bits;
    bcfg.preloaded_gguf   = preloaded_gguf;
    bcfg.allow_lossy_q4   = cfg.allow_lossy_q4;
    bcfg.enable_pld       = cfg.enable_pld;
    bcfg.sparse_kv_budget = cfg.sparse_kv_budget;
    bcfg.ane_dir          = cfg.ane_dir;
    bcfg.ane_rows         = cfg.ane_rows;
    bcfg.ane_split_inter  = cfg.ane_split_inter;
    bcfg.dflash_dir       = cfg.dflash_dir;
    bcfg.dflash_explicit  = cfg.dflash_explicit;
    return bcfg;
}

std::unique_ptr<Model> load_qwen4_model(MetalContext& ctx, const ModelLoadConfig& cfg) {
    const std::string& dir = cfg.model_dir;
    reject_unsupported_mtp("qwen4", cfg);
    if (cfg.sparse_kv_budget > 0) {
        std::fprintf(stderr,
                     "[mometal] Warning: Qwen4 does not support --sparse-kv-budget and ignores it "
                     "(native QSA sparse attention)\n");
    }
    const int q4_kv_bits = cfg.kv_bits_explicit ? cfg.kv_bits : 8;
    Qwen4AneConfig acfg;
    const bool models_off = (cfg.ane_dir == "off" || cfg.ane_dir == "none");
    if (!models_off) {
        const int q4_ane_rows = cfg.ane_rows_explicit ? cfg.ane_rows : 256;
        const bool auto_dir = (cfg.ane_dir == "auto");
        const std::string ane_arch = detect_ane_arch();
        const bool prefer_w8a8 = is_h16_or_newer_ane_arch(ane_arch);
        const AneHostPolicy host_pol = probe_ane_host_policy();
        uint64_t ram = host_pol.total_ram_bytes;
        if (ram == 0) {
            size_t len = sizeof(ram);
            if (sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) != 0) ram = 0;
        }
        uint64_t weights = qwen4_wired_weight_bytes(dir);
        if (weights == 0) {
            std::error_code ec;
            for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
                if (ec) break;
                std::error_code fec;
                if (f.path().extension() == ".safetensors" && f.is_regular_file(fec) && !fec) {
                    const auto sz = f.file_size(fec);
                    if (!fec) weights += sz;
                }
            }
        }
        std::string q4_fmt;
        if (cfg.ane_tag != "auto" && !cfg.ane_tag.empty()) {
            q4_fmt = cfg.ane_tag;
        } else if (!auto_dir) {
            auto has_fmt = [&](const std::string& f) {
                std::error_code dec;
                return std::filesystem::is_directory(cfg.ane_dir + "/L0_in_" + f + ".mlmodelc", dec) && !dec;
            };
            if (auto env_fmt = options::get_string(options::OptionId::Qwen4AneFormat);
                env_fmt.has_value() && is_ane_linear_format(*env_fmt) && has_fmt(*env_fmt)) {
                q4_fmt = *env_fmt;
            } else {
                const char* fmts_h16[3] = {"w8a8", "f16", "i8"};
                const char* fmts_old[3] = {"f16", "w8a8", "i8"};
                for (const char* f : (prefer_w8a8 ? fmts_h16 : fmts_old)) {
                    if (has_fmt(f)) { q4_fmt = f; break; }
                }
            }
        }
        if (q4_fmt.empty()) {
            if (auto env_fmt = options::get_string(options::OptionId::Qwen4AneFormat);
                env_fmt.has_value() && !env_fmt->empty()) {
                q4_fmt = *env_fmt;
            } else {
                q4_fmt = default_qwen4_ane_format(ane_arch, ram, weights, qwen4_ane_linear_pack_bytes(dir, "f16"));
            }
        }
        AneLinearBuildOptions lo;
        lo.model_dir = dir;
        lo.format = q4_fmt;
        lo.rows = q4_ane_rows;
        lo.packs = qwen4_ane_linear_packs(dir);
        bool want = !auto_dir;
        if (!want) {
            if (!host_pol.ane_calibrated) {
                std::fprintf(stderr,
                             "[mometal] Qwen4 Neural Engine prefill off by default on uncalibrated device class \"%s\" "
                             "(pass --ane-models <dir> to opt in)\n",
                             host_pol.chip_brand.c_str());
            } else {
                const uint64_t packs = qwen4_ane_linear_pack_bytes(dir, lo.format);
                want = ram > 0 && weights + packs + (4ull << 30) <= ram / 100 * 85;
                if (!want) {
                    std::fprintf(stderr,
                                 "[mometal] Qwen4 prefill on the GPU only: wired weights (%.1f GB) and ANE packs (%.1f GB) "
                                 "leave too little of %.0f GB RAM (pass --ane-models <dir> to use the ANE anyway)\n",
                                 weights / 1e9, packs / 1e9, ram / 1e9);
                }
            }
        }
        if (want) {
            const std::string pdir = auto_dir ? default_ane_linear_dir(dir, lo.format, q4_ane_rows) : cfg.ane_dir;
            if (cfg.ane_sync_init) {
                std::string why;
                bool ok = verify_ane_linear_packs(lo, pdir, &why);
                if (!ok && auto_dir) {
                    lo.out_dir = pdir;
                    const AneBuildResult br = build_ane_linear_packs(lo);
                    ok = br.ok;
                    if (!ok) why = br.error;
                }
                if (ok) {
                    acfg.dir = pdir;
                    acfg.format = lo.format;
                    acfg.verified = true;
                    acfg.async_init = false;
                } else {
                    std::fprintf(stderr,
                                 "[mometal] Warning: Qwen4 ANE packs in %s are not usable (%s); prefill runs on the GPU only\n",
                                 pdir.c_str(), why.c_str());
                }
            } else {
                // NORTH_STAR 4.8 (ANE-START): verify/build/load packs on a background thread so startup
                // overhead stays <= 0.1s on both cold and warm caches; run GPU-only until ready.
                acfg.dir = pdir;
                acfg.format = lo.format;
                acfg.verified = false;
                acfg.async_init = true;
                acfg.auto_build = auto_dir;
                acfg.model_dir_for_build = dir;
                acfg.build_rows = q4_ane_rows;
            }
        }
    }

    q4m::LoopOptions q4_loop{};
    q4_loop.dir      = cfg.loop_opt.dir;
    q4_loop.depth    = cfg.loop_opt.depth;
    q4_loop.cd_omega = cfg.loop_opt.cd_omega;
    q4_loop.cd_ref   = cfg.loop_opt.cd_ref;

    q4m::EditOptions q4_edit{};
    q4_edit.path  = cfg.edit_opt.path;
    q4_edit.scale = cfg.edit_opt.scale;

    return std::make_unique<Qwen4Model>(
        ctx, dir, cfg.max_seq_explicit ? cfg.max_seq_len : Qwen4Model::kDefaultMaxContext,
        acfg, cfg.mtp_path, cfg.mtp_depth, cfg.enable_pld, q4_kv_bits,
        cfg.dflash_dir, q4_loop, q4_edit, cfg.dyn_prec_mode, cfg.dflash_explicit);
}

} // namespace

std::unique_ptr<Model> ModelRegistry::load(MetalContext& ctx, const ModelLoadConfig& cfg) {
    const std::string& path = cfg.model_dir;
    const ModelSourceInfo src = probe_model_source(path);
    if (src.format == ModelFormat::UNKNOWN) {
        throw std::runtime_error(
            "Model path '" + path + "' is neither a valid Safetensors directory (missing config.json) nor a GGUF file/directory");
    }

    // 1. GGUF single-file or multi-shard path -> declarative BlockGraphModel.
    if (src.is_gguf()) {
        GgufFile gguf;
        gguf.open(path);
        const std::string norm_arch = normalize_arch_name(gguf.arch());
        if (!blocks::is_block_plan_arch(norm_arch)) {
            throw std::runtime_error(
                "GGUF architecture '" + gguf.arch() + "' is not yet supported by BlockGraphModel "
                "(supported GGUF architectures: llama, mistral, mixtral, qwen2, qwen2_moe, qwen3, qwen3_moe, gemma2, gemma3)");
        }
        reject_unsupported_mtp(norm_arch + " (GGUF)", cfg);
        blocks::BlockPlan plan = blocks::build_block_plan_from_gguf(gguf);
        const auto bcfg = make_block_graph_config(cfg, plan, &gguf);
        return std::make_unique<blocks::BlockGraphModel>(ctx, path, std::move(plan), bcfg);
    }

    // 2. Safetensors directory (config.json).
    Json jcfg = parse_json(read_file_to_string(path + "/config.json"));
    blocks::validate_hf_config_strict(jcfg);
    const Json& tc = (jcfg.contains("text_config") && jcfg["text_config"].is_object()) ? jcfg["text_config"] : jcfg;
    std::string mtype;
    if (tc.contains("model_type") && tc["model_type"].is_string()) {
        mtype = tc["model_type"].as_string();
    } else if (jcfg.contains("model_type") && jcfg["model_type"].is_string()) {
        mtype = jcfg["model_type"].as_string();
    }
    const std::string norm_arch = normalize_arch_name(mtype);

    if (norm_arch == "qwen4") {
        return load_qwen4_model(ctx, cfg);
    }

    if (norm_arch == "inkling2") {
        std::vector<std::string> ignored;
        if (cfg.kv_bits_explicit && cfg.kv_bits != 16) ignored.push_back("--kv-bits");
        if (cfg.dflash_explicit && !cfg.dflash_dir.empty() && cfg.dflash_dir != "off" && cfg.dflash_dir != "none") {
            ignored.push_back("--dflash");
        }
        if (cfg.ane_dir != "auto" && cfg.ane_dir != "off" && cfg.ane_dir != "none") ignored.push_back("--ane-models");
        if (cfg.sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[mometal] Warning: Inkling2 ignores Qwen-only options:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, "\n");
        }
        const int i_max_seq = cfg.max_seq_explicit ? cfg.max_seq_len : 8192;
        const int i_depth = (cfg.mtp_depth > 0) ? cfg.mtp_depth : 3;
        return std::make_unique<Inkling2Model>(ctx, path, i_max_seq, cfg.exact_nvfp4_act, cfg.mtp_path, i_depth);
    }

    // Declarative BlockGraphModel families (Qwen3.5/3.8, Qwen3.5-MoE, LFM3, Llama, Mistral, Mixtral, Qwen2/3, Gemma2/3).
    if (blocks::is_block_plan_arch(norm_arch)) {
        reject_unsupported_mtp(norm_arch, cfg);
        const char* probe_norm = (norm_arch == "lfm3") ? "embedding_norm.weight" : "norm.weight";
        const std::string detected_pfx = TileQ4Cache::detect_key_prefix(
            path, probe_norm, {"language_model.model.", "model.language_model.", "model."});
        const std::string model_pfx = detected_pfx.empty() ? "model." : detected_pfx;
        const std::string lm_pfx = TileQ4Cache::detect_key_prefix(
            path, "lm_head.weight", {"language_model.", "model.language_model."});
        const bool sep_lm_present = !lm_pfx.empty() ||
                                    !TileQ4Cache::detect_key_prefix(path, "weight", {"lm_head."}).empty();

        blocks::BlockPlan plan = blocks::build_block_plan_from_hf(
            jcfg, path, model_pfx, lm_pfx, sep_lm_present);
        const auto bcfg = make_block_graph_config(cfg, plan, nullptr);
        return std::make_unique<blocks::BlockGraphModel>(ctx, path, std::move(plan), bcfg);
    }

    throw std::runtime_error("Unsupported model_type in config.json: " + mtype);
}

} // namespace mi
