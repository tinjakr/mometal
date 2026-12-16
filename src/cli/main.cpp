// Pure C++20 CLI entry point (zero ObjC++ / zero Metal headers).

#include "cli.hpp"
#include "ane_builder.hpp"
#include "ane_policy.hpp"
#include "binding_check.hpp"
#include "blocks/arch_specs.hpp"
#include "byte_budget.hpp"
#include "exec/ir.hpp"
#include "gguf.hpp"
#include "hal/checked_metal.hpp"
#include "hf_pull.hpp"
#include "json.hpp"
#include "output_fsm.hpp"
#include "prefix_cache.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "server/model_router.hpp"
#include "tokenizer.hpp"
#include "version.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef __APPLE__
#include <malloc/malloc.h>
#endif
#include <memory>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace mi {

namespace {

bool is_preserved_markup_token(std::string_view s) noexcept {
    return s == "<think>" || s == "</think>" || s == "<tool_call>" || s == "</tool_call>";
}

bool is_chat_framing_token(std::string_view s) noexcept {
    return s == "<|im_start|>" || s == "<|im_end|>" || s == "<|endoftext|>" ||
           s == "<|end|>" || s == "<end_of_turn>" || s == "<start_of_turn>" ||
           s == "<|eot_id|>" || s == "<|eom_id|>" ||
           s == "<|begin_of_text|>" || s == "<|end_of_text|>" ||
           s == "<|start_header_id|>" || s == "<|end_header_id|>" ||
           s == "<|startoftext|>" || s == "<s>" || s == "</s>" ||
           s == "<bos>" || s == "<eos>";
}

// Decodes a non-EOS token for CLI output/OutputFsm, mirroring server.cpp:
// keeps <think>, </think>, <tool_call>, </tool_call> even when marked special/CONTROL
// (Qwen4 and CONTROL-token GGUFs), while stripping chat framing, BOS/EOS, and other specials.
std::string decode_cli_token(const Tokenizer& tok, int t, bool keep_markup, bool is_inkling) {
    if (!keep_markup || is_inkling) {
        return tok.decode_token(t, /*skip_special=*/true);
    }
    std::string piece = tok.decode_token(t, /*skip_special=*/false);
    if (piece.empty()) return piece;
    if (is_preserved_markup_token(piece)) return piece;
    if (is_chat_framing_token(piece)) return {};
    if (tok.is_special(t)) return {};
    return piece;
}

size_t count_path_components(const std::filesystem::path& p) {
    size_t n = 0;
    for (const auto& part : p) {
        const std::string s = part.string();
        if (s.empty() || s == "/" || s == ".") continue;
        ++n;
    }
    return n;
}

bool is_cache_subdir_name(std::string name) {
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (name == "mometal" || name == "cache" || name == ".cache") return true;
    if (name.find("mometal") != std::string::npos) return true;
    if (name.ends_with("cache")) return true;
    return false;
}

bool is_prefix_checkpoint_name(std::string_view fn) noexcept {
    if (fn.ends_with(".micache")) return true;
    if (fn.find(".micache.") != std::string_view::npos &&
        (fn.ends_with(".tmp") || fn.find(".micache.tmp.") != std::string_view::npos)) {
        return true;
    }
    return false;
}

bool has_known_cache_lock_prefix(std::string_view fn) noexcept {
    if (!fn.ends_with(".lock")) return false;
    if (fn == ".micache.lock" || fn == "split_cal_v1.json.lock") return true;
    if (fn.ends_with(".mlmodelc.lock") || fn.ends_with(".q4bin.lock")) return true;
    static constexpr std::string_view kPrefixes[] = {
        "tileq4_",
        "fast_lmhead_",
        "lmhead_svd_",
        "lmhead_usvd_",
        "dynprec_moe_",
        "qtip_moe_",
        "pso_archive_",
        "lane_probe_",
        "dyn-swiglu-",
        "dyn-geglu-",
    };
    for (std::string_view pfx : kPrefixes) {
        if (fn.starts_with(pfx)) return true;
    }
    return false;
}

bool is_known_root_cache_file(std::string_view fn) noexcept {
    if (fn == "split_cal_v1.json" || fn.starts_with("split_cal_v1.json.tmp.")) return true;
    if (has_known_cache_lock_prefix(fn)) return true;
    auto match_bin = [&](std::string_view pfx) {
        return fn.starts_with(pfx) &&
               (fn.ends_with(".bin") || fn.find(".bin.tmp.") != std::string_view::npos);
    };
    if (match_bin("tileq4_") || match_bin("fast_lmhead_") ||
        match_bin("lmhead_svd_") || match_bin("lmhead_usvd_") ||
        match_bin("dynprec_moe_") || match_bin("qtip_moe_")) {
        return true;
    }
    if (fn.starts_with("pso_archive_") &&
        (fn.ends_with(".metallib") || fn.find(".metallib.tmp.") != std::string_view::npos)) {
        return true;
    }
    if (fn.starts_with("lane_probe_") &&
        (fn.ends_with(".txt") || fn.find(".txt.tmp.") != std::string_view::npos)) {
        return true;
    }
    if (fn.ends_with(".q4bin") || fn.find(".q4bin.tmp.") != std::string_view::npos) {
        return true;
    }
    return false;
}

bool is_qwen4_linear_pack_dir(const std::filesystem::path& p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const char* mf : {".ane_linear_meta_w8a8", ".ane_linear_meta_f16", ".ane_linear_meta_i8"}) {
        if (fs::is_regular_file(p / mf, ec) && !ec) return true;
    }
    return false;
}

uint64_t dir_size_no_symlinks(const std::filesystem::path& dir_path) {
    namespace fs = std::filesystem;
    uint64_t total = 0;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(dir_path, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator();
         it.increment(ec)) {
        std::error_code fec;
        if (it->is_symlink(fec) || fec) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(fec) && !fec) {
            const uintmax_t fsz = it->file_size(fec);
            if (!fec) total += static_cast<uint64_t>(fsz);
        }
    }
    return total;
}

size_t count_missing_gguf_plan_tensors(const GgufFile& gg, const mi::blocks::BlockPlan& plan) {
    size_t missing = 0;
    auto req = [&](const std::string& name) {
        if (!name.empty() && !gg.has_tensor(name)) ++missing;
    };
    req(plan.embed_tokens);
    req(plan.final_norm);
    req(plan.lm_head);
    for (const auto& lp : plan.layers) {
        req(lp.weights.pre_mixer_norm);
        req(lp.weights.pre_mlp_norm);
        if (lp.residual == mi::blocks::ResidualStyle::SANDWICH_NORM) {
            req(lp.weights.post_mixer_norm);
            req(lp.weights.post_mlp_norm);
        }
        req(lp.weights.q_proj);
        req(lp.weights.k_proj);
        req(lp.weights.v_proj);
        req(lp.weights.o_proj);
        if (lp.has_qkv_bias) {
            req(lp.weights.q_bias);
            req(lp.weights.k_bias);
            req(lp.weights.v_bias);
        }
        if (lp.has_o_bias) req(lp.weights.o_bias);
        if (lp.has_qk_norm) {
            req(lp.weights.q_norm);
            req(lp.weights.k_norm);
        }
        if (lp.mlp == mi::blocks::MlpKind::MOE_SWIGLU) {
            req(lp.weights.moe_router);
            req(lp.weights.moe_expert_gate);
            req(lp.weights.moe_expert_up);
            req(lp.weights.moe_expert_down);
            if (lp.moe_has_shared_expert) {
                req(lp.weights.moe_shared_gate);
                req(lp.weights.moe_shared_up);
                req(lp.weights.moe_shared_down);
                if (lp.moe_has_shared_gate) req(lp.weights.moe_shared_router);
            }
        } else {
            req(lp.weights.mlp_gate);
            req(lp.weights.mlp_up);
            req(lp.weights.mlp_down);
        }
    }
    return missing;
}

} // namespace

ModelLoadConfig Cli::make_load_config() const {
    ModelLoadConfig cfg;
    cfg.model_dir = model_dir;
    cfg.mtp_path = mtp_dir;
    cfg.dflash_dir = dflash_dir;
    cfg.ane_dir = ane_models_dir;
    cfg.ane_tag = ane_tag;
    cfg.dyn_prec_mode = dyn_prec_explicit
        ? dyn_prec_mode
        : options::get_string(options::OptionId::DynPrec).value_or("off");
    if (invariant_mode) {
        cfg.ane_split_inter = 0;
    } else if (ane_split_explicit) {
        cfg.ane_split_inter = ane_split_inter;
    } else if (auto env_as = options::get_string(options::OptionId::AneSplit);
               env_as.has_value() && !env_as->empty()) {
        const std::string& s = *env_as;
        if (s == "auto") {
            cfg.ane_split_inter = -1;
        } else if (s == "off" || s == "none" || s == "0") {
            cfg.ane_split_inter = 0;
        } else {
            const int v = parse_strict_int(s, "MOMETAL_ANE_SPLIT");
            if (v < 64 || v > 32768 || (v % 64) != 0) {
                throw std::runtime_error(
                    "Invalid MOMETAL_ANE_SPLIT value: " + s +
                    " (expected off, auto, or multiple of 64 in 64..32768)");
            }
            cfg.ane_split_inter = v;
        }
    } else {
        cfg.ane_split_inter = -2;
    }
    cfg.max_seq_len = max_seq;
    cfg.max_seq_explicit = max_seq_explicit;
    cfg.kv_bits = kv_bits;
    cfg.kv_bits_explicit = kv_bits_explicit;
    cfg.sparse_kv_budget = sparse_kv_budget;
    cfg.mtp_depth = mtp_depth;
    cfg.mtp_explicit = mtp_explicit;
    cfg.enable_pld = enable_pld;
    cfg.ane_rows = ane_rows;
    cfg.ane_rows_explicit = ane_rows_explicit;
    cfg.ane_sync_init = (eval_compare_ane || cmd == "bench");
    cfg.dflash_explicit = dflash_explicit;
    cfg.exact_nvfp4_act = exact_nvfp4_act;
    cfg.allow_lossy_q4 = allow_lossy_q4;
    cfg.loop_opt = loop_opt;
    cfg.edit_opt = edit_opt;
    return cfg;
}

// mometal triage: inspects checkpoint config/metadata and tensor bindings without loading weights.
int Cli::triage() {
    auto emit_report = [&](const std::string& format_name,
                           const std::string& model_type,
                           const std::string& arch,
                           bool config_ok,
                           const std::string& config_err,
                           size_t tensors_indexed,
                           bool bind_checked,
                           bool bind_ok,
                           size_t missing_n,
                           size_t unbound_n,
                           size_t mismatch_n,
                           const std::string& bind_err,
                           bool ready) -> int {
        if (json_output) {
            Json::Object obj;
            obj["model_dir"] = model_dir;
            obj["format"] = format_name;
            obj["model_type"] = model_type;
            obj["arch"] = arch;
            obj["config_ok"] = config_ok;
            obj["config_error"] = config_err;
            obj["tensors_indexed"] = static_cast<int64_t>(tensors_indexed);
            obj["bind_checked"] = bind_checked;
            obj["bind_ok"] = bind_ok;
            obj["missing"] = static_cast<int64_t>(missing_n);
            obj["unbound"] = static_cast<int64_t>(unbound_n);
            obj["mismatches"] = static_cast<int64_t>(mismatch_n);
            obj["bind_error"] = bind_err;
            obj["ready"] = ready;
            const std::string dumped = Json(std::move(obj)).dump();
            std::printf("%s\n", dumped.c_str());
        } else {
            std::printf("mometal triage: %s\n", model_dir.c_str());
            std::printf("  format: %s\n", format_name.c_str());
            std::printf("  model_type: %s (normalized arch: %s)\n", model_type.c_str(), arch.c_str());
            std::printf("  config_strict: %s%s\n", config_ok ? "PASS" : "FAIL: ", config_err.c_str());
            std::printf("  tensors_indexed: %zu (zero weight bytes loaded)\n", tensors_indexed);
            if (bind_checked) {
                std::printf("  tensor_binding: %s (missing=%zu unbound=%zu mismatches=%zu) %s\n",
                            bind_ok ? "PASS" : "FAIL", missing_n, unbound_n, mismatch_n, bind_err.c_str());
            } else if (!bind_ok && !bind_err.empty()) {
                std::printf("  tensor_binding: FAIL (%s)\n", bind_err.c_str());
            }
            std::printf("  verdict: %s\n", ready ? "ADMITTED (day-0 ready)" : "ACTION REQUIRED");
        }
        return ready ? 0 : 1;
    };

    ModelSourceInfo src;
    try {
        src = probe_model_source(model_dir);
    } catch (const std::exception& e) {
        return emit_report("unknown", "", "", false, e.what(), 0, false, false, 0, 0, 0, "", false);
    }

    if (src.is_gguf()) {
        std::string raw_type = src.raw_model_type;
        std::string arch = src.arch;
        bool config_ok = true;
        std::string config_err;
        size_t tensors_indexed = 0;
        bool bind_checked = false;
        bool bind_ok = false;
        size_t missing_n = 0;
        std::string bind_err;
        try {
            GgufFile gg;
            gg.open(model_dir);
            raw_type = gg.arch();
            arch = mi::normalize_arch_name(raw_type);
            tensors_indexed = gg.tensors().size();
            const mi::blocks::BlockPlan plan = mi::blocks::build_block_plan_from_gguf(gg);
            bind_checked = true;
            missing_n = count_missing_gguf_plan_tensors(gg, plan);
            if (tensors_indexed == 0u) {
                bind_ok = false;
                bind_err = "no GGUF tensors found";
            } else if (missing_n > 0u) {
                bind_ok = false;
                bind_err = "missing required GGUF tensors";
            } else {
                bind_ok = true;
            }
        } catch (const std::exception& e) {
            config_ok = false;
            config_err = e.what();
        }
        const bool ready = config_ok && bind_checked && bind_ok;
        return emit_report("gguf", raw_type, arch, config_ok, config_err, tensors_indexed,
                           bind_checked, bind_ok, missing_n, 0, 0, bind_err, ready);
    }

    const auto ckpt = mi::exec::ShapeOnlyCheckpoint::from_dir(model_dir);
    const std::string arch = mi::normalize_arch_name(ckpt.model_type);
    bool config_ok = true;
    std::string config_err;
    try {
        mi::blocks::validate_hf_config_strict(ckpt.config);
    } catch (const std::exception& e) {
        config_ok = false;
        config_err = e.what();
    }

    bool bind_checked = false;
    bool bind_ok = false;
    std::string bind_err;
    size_t missing_n = 0, unbound_n = 0, mismatch_n = 0;
    if (ckpt.tensors.empty()) {
        bind_ok = false;
        bind_err = "no .safetensors weight shards or index.json found";
    } else if (config_ok) {
        bind_checked = true;
        try {
            const auto rep = mi::check_safetensors_binding(model_dir);
            bind_ok = rep.ok;
            missing_n = rep.missing.size();
            unbound_n = rep.unbound.size();
            mismatch_n = rep.mismatches.size();
        } catch (const std::exception& e) {
            bind_ok = false;
            bind_err = e.what();
        }
    }

    const bool ready = config_ok && !ckpt.tensors.empty() && bind_checked && bind_ok;
    return emit_report("safetensors", ckpt.model_type, arch, config_ok, config_err, ckpt.tensors.size(),
                       bind_checked, bind_ok, missing_n, unbound_n, mismatch_n, bind_err, ready);
}

int Cli::pull_cmd() {
    HfPullOptions opts;
    opts.spec = model_dir;
    opts.revision = pull_revision;
    opts.file_filter = pull_file_filter;
    return hf_pull_model(opts);
}

int Cli::doctor() {
    if (memory_budget_mb >= (1ull << 44u)) {
        std::fprintf(stderr, "Error: --memory-budget-mb %llu exceeds maximum representable byte cap.\n",
                     static_cast<unsigned long long>(memory_budget_mb));
        return 1;
    }
    const auto snap = vm::capture_snapshot();
    const uint64_t total_ram = MemoryGovernor::effective_total_ram_bytes();
    const uint64_t wired_lim = (snap.iogpu_wired_limit_bytes > 0)
        ? snap.iogpu_wired_limit_bytes : ((total_ram * 3ull) / 4ull);
    const uint64_t user_cap = memory_budget_mb << 20u;
    const auto fits = compute_reference_fit_table(total_ram, wired_lim, user_cap);
    const auto tier = MemoryGovernor::compute_budgets(wired_lim);

    if (json_output) {
        std::printf("{\"total_ram_bytes\":%llu,\"wired_limit_bytes\":%llu,\"snapshot_dirty_cap_bytes\":%zu,"
                    "\"user_cap_bytes\":%llu,\"models\":[",
                    static_cast<unsigned long long>(total_ram),
                    static_cast<unsigned long long>(wired_lim),
                    tier.snapshot_dirty_cap_bytes,
                    static_cast<unsigned long long>(user_cap));
        for (size_t i = 0; i < fits.size(); ++i) {
            const auto& f = fits[i];
            std::printf("%s{\"name\":\"%s\",\"arch\":\"%s\",\"fits\":%s,\"max_context_tokens\":%d,"
                        "\"state_budget_bytes\":%llu,\"weight_bytes\":%llu,\"ane_pack_bytes\":%llu}",
                        i ? "," : "", f.name.c_str(), f.arch.c_str(), f.fits ? "true" : "false",
                        f.max_context_tokens, static_cast<unsigned long long>(f.state_budget_bytes),
                        static_cast<unsigned long long>(f.weight_bytes),
                        static_cast<unsigned long long>(f.ane_pack_bytes));
        }
        std::printf("]}\n");
        return 0;
    }

    std::printf("mometal doctor\n");
    std::printf("  RAM: %.1f GiB | Wired limit: %.1f GiB | RAM snapshot tier: %.0f MiB\n",
                static_cast<double>(total_ram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(wired_lim) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(tier.snapshot_dirty_cap_bytes) / (1024.0 * 1024.0));
    std::printf("  Reference checkpoint fit table:\n");
    for (const auto& f : fits) {
        if (f.fits) {
            std::printf("    %-28s  FITS   max_ctx=%-7d  state_budget=%.0f MiB\n",
                        f.name.c_str(), f.max_context_tokens,
                        static_cast<double>(f.state_budget_bytes) / (1024.0 * 1024.0));
        } else {
            std::printf("    %-28s  NO-FIT (state_budget=%.0f MiB)\n",
                        f.name.c_str(),
                        static_cast<double>(f.state_budget_bytes) / (1024.0 * 1024.0));
        }
    }
    return 0;
}

int Cli::cache_cmd() {
    const std::string default_dir = expand_tilde("~/.cache/mometal");
    std::string dir = cache_dir.empty() ? default_dir : cache_dir;
    while (dir.size() > 1u && dir.back() == '/') dir.pop_back();

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::file_status root_st = fs::symlink_status(dir, ec);
    if (!ec && fs::is_symlink(root_st)) {
        std::fprintf(stderr, "Error: refusing to operate on symlinked cache directory: %s\n", dir.c_str());
        return 1;
    }

    const fs::path raw_p(dir);
    std::error_code aec, cec, dcec;
    const fs::path abs_norm = fs::absolute(raw_p, aec).lexically_normal();
    const fs::path canon_p = fs::weakly_canonical(raw_p, cec);
    const fs::path eff_norm = (!aec && !abs_norm.empty()) ? abs_norm : raw_p.lexically_normal();
    const fs::path eff_canon = (!cec && !canon_p.empty()) ? canon_p : eff_norm;

    const fs::path def_raw(default_dir);
    const fs::path def_canon = fs::weakly_canonical(def_raw, dcec);
    const fs::path eff_def = (!dcec && !def_canon.empty()) ? def_canon : def_raw.lexically_normal();

    fs::path home_norm, home_canon;
    if (auto home_opt = options::get_string(options::OptionId::Home);
        home_opt.has_value() && !home_opt->empty()) {
        std::string hs = *home_opt;
        while (hs.size() > 1u && hs.back() == '/') hs.pop_back();
        home_norm = fs::path(hs).lexically_normal();
        std::error_code hcec;
        const fs::path hc = fs::weakly_canonical(home_norm, hcec);
        home_canon = (!hcec && !hc.empty()) ? hc : home_norm;
    }

    const bool is_root_dir = (eff_norm == "/" || eff_canon == "/");
    const bool is_home_dir = !home_norm.empty() && (eff_norm == home_norm || eff_canon == home_canon);
    const bool is_default_cache = (eff_canon == eff_def || eff_norm == def_raw.lexically_normal());
    const bool ends_in_cache = is_cache_subdir_name(eff_norm.filename().string());
    const size_t n_comp = count_path_components(eff_norm);
    if (is_root_dir || is_home_dir ||
        (cache_subcmd == "rm" && n_comp < 2u && !is_default_cache && !ends_in_cache)) {
        std::fprintf(stderr, "Error: refusing unsafe cache directory target: %s\n", dir.c_str());
        return 1;
    }

    if (ec || !fs::exists(root_st)) {
        std::printf("Cache directory does not exist: %s\n", dir.c_str());
        return 0;
    }
    if (!fs::is_directory(root_st)) {
        std::fprintf(stderr, "Error: cache path is not a directory: %s\n", dir.c_str());
        return 1;
    }

    struct CacheEntry {
        fs::path path;
        std::string rel_name;
        uint64_t bytes = 0;
        bool is_prefix = false;
        bool is_dir = false;
    };
    std::vector<CacheEntry> entries;
    uint64_t total_bytes = 0;

    auto add_file = [&](const fs::path& p, const std::string& rel, bool is_prefix) {
        std::error_code sec;
        const uintmax_t fsz = fs::file_size(p, sec);
        const uint64_t sz = (!sec) ? static_cast<uint64_t>(fsz) : 0u;
        total_bytes += sz;
        entries.push_back(CacheEntry{p, rel, sz, is_prefix, false});
    };
    auto add_dir_bundle = [&](const fs::path& p, const std::string& rel) {
        const uint64_t sz = dir_size_no_symlinks(p);
        total_bytes += sz;
        entries.push_back(CacheEntry{p, rel, sz, false, true});
    };

    // Pass 1: Top-level known mometal cache artifacts (non-recursive; never descend into .mlmodelc).
    std::error_code it_ec;
    for (auto it = fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, it_ec);
         !it_ec && it != fs::directory_iterator();
         it.increment(it_ec)) {
        std::error_code fec;
        const fs::file_status st = fs::symlink_status(it->path(), fec);
        if (fec || fs::is_symlink(st)) continue;
        const std::string fn = it->path().filename().string();
        if (fs::is_regular_file(st)) {
            if (is_prefix_checkpoint_name(fn)) {
                add_file(it->path(), fn, /*is_prefix=*/true);
            } else if (is_known_root_cache_file(fn)) {
                add_file(it->path(), fn, /*is_prefix=*/false);
            }
        } else if (fs::is_directory(st)) {
            if (fn.ends_with(".mlmodelc") || is_qwen4_linear_pack_dir(it->path())) {
                add_dir_bundle(it->path(), fn);
            }
        }
    }

    // Pass 2: dflash/ (1-level: *.q4bin, *.q4bin.tmp.*, *.lock).
    {
        const fs::path dflash_dir = fs::path(dir) / "dflash";
        std::error_code dec;
        const fs::file_status dst = fs::symlink_status(dflash_dir, dec);
        if (!dec && !fs::is_symlink(dst) && fs::is_directory(dst)) {
            std::error_code dit_ec;
            for (auto it = fs::directory_iterator(dflash_dir, fs::directory_options::skip_permission_denied, dit_ec);
                 !dit_ec && it != fs::directory_iterator();
                 it.increment(dit_ec)) {
                std::error_code fec;
                const fs::file_status st = fs::symlink_status(it->path(), fec);
                if (fec || fs::is_symlink(st) || !fs::is_regular_file(st)) continue;
                const std::string fn = it->path().filename().string();
                if (fn.ends_with(".q4bin") ||
                    fn.find(".q4bin.tmp.") != std::string::npos ||
                    fn.ends_with(".lock")) {
                    add_file(it->path(), "dflash/" + fn, /*is_prefix=*/false);
                }
            }
        }
    }

    // Pass 3: ane/ (1-level: whole *.mlmodelc / Qwen4 linear pack dirs, split_cal_v1.json, *.lock).
    {
        const fs::path ane_dir = fs::path(dir) / "ane";
        std::error_code aec2;
        const fs::file_status ast = fs::symlink_status(ane_dir, aec2);
        if (!aec2 && !fs::is_symlink(ast) && fs::is_directory(ast)) {
            std::error_code ait_ec;
            for (auto it = fs::directory_iterator(ane_dir, fs::directory_options::skip_permission_denied, ait_ec);
                 !ait_ec && it != fs::directory_iterator();
                 it.increment(ait_ec)) {
                std::error_code fec;
                const fs::file_status st = fs::symlink_status(it->path(), fec);
                if (fec || fs::is_symlink(st)) continue;
                const std::string fn = it->path().filename().string();
                if (fs::is_directory(st)) {
                    if (fn.ends_with(".mlmodelc") || is_qwen4_linear_pack_dir(it->path())) {
                        add_dir_bundle(it->path(), "ane/" + fn);
                    }
                } else if (fs::is_regular_file(st)) {
                    if (fn == "split_cal_v1.json" ||
                        fn.starts_with("split_cal_v1.json.tmp.") ||
                        fn.ends_with(".lock")) {
                        add_file(it->path(), "ane/" + fn, /*is_prefix=*/false);
                    }
                }
            }
        }
    }

    std::sort(entries.begin(), entries.end(),
              [](const CacheEntry& a, const CacheEntry& b) { return a.rel_name < b.rel_name; });

    if (cache_subcmd == "ls") {
        std::printf("Cache dir: %s (%zu items, %.1f MiB)\n",
                    dir.c_str(), entries.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        for (const auto& e : entries) {
            std::printf("  %s (%.1f MiB)\n", e.rel_name.c_str(),
                        static_cast<double>(e.bytes) / (1024.0 * 1024.0));
        }
        return 0;
    }

    size_t removed = 0;
    for (const auto& e : entries) {
        if (!cache_rm_all && !e.is_prefix) continue;
        std::error_code rec;
        const fs::file_status st = fs::symlink_status(e.path, rec);
        if (rec || !fs::exists(st) || fs::is_symlink(st)) continue;
        if (e.is_dir) {
            if (fs::is_directory(st)) {
                const auto n = fs::remove_all(e.path, rec);
                if (!rec && n > 0u) ++removed;
            }
        } else {
            if (fs::is_regular_file(st) && fs::remove(e.path, rec) && !rec) ++removed;
        }
    }
    std::printf("Removed %zu cache item(s) from %s\n", removed, dir.c_str());
    return 0;
}

int Cli::router_cmd() {
    mi::server::RouterConfig rcfg;
    rcfg.host = host;
    rcfg.port = port;
    rcfg.max_resident = static_cast<size_t>(max_resident);
    rcfg.mometal_bin = self_exe_path.empty() ? "mometal" : self_exe_path;
    rcfg.api_key = api_key;
    rcfg.cors_origin = cors_origin;
    for (const auto& spec : router_routes) {
        mi::server::RouteEntry ent;
        if (!mi::server::parse_route_spec(spec, ent)) {
            std::fprintf(stderr, "Error: invalid --route '%s' (expected id=model_spec).\n", spec.c_str());
            return 1;
        }
        rcfg.routes.push_back(std::move(ent));
    }
    mi::server::ModelRouter router(std::move(rcfg));
    const int bound = router.bind_and_listen();
    std::fprintf(stdout, "Router listening on http://%s:%d (%zu routes, max_resident=%d)\n",
                 host.c_str(), bound, router_routes.size(), max_resident);
    std::fflush(stdout);
    static std::atomic<bool> stop_router{false};
    stop_router.store(false);
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGTERM, [](int) { stop_router.store(true); });
    std::signal(SIGINT,  [](int) { stop_router.store(true); });
    router.serve_until(stop_router);
    router.shutdown_all();
    return 0;
}

// mometal build-ane: builds the CoreML MLP packs for the Neural Engine. Loads no model.
int Cli::build_ane() {
    try {
        ScopedAutoreleasePool arp;
        // Qwen4: the input projection packs (FP16 by default, i8 for W8A16, w8a8 for dynamic W8A8).
        if (std::vector<AneLinearPack> lp = discover_qwen4_ane_linear_packs(model_dir); !lp.empty()) {
            AneLinearBuildOptions lo;
            lo.model_dir = model_dir;
            lo.out_dir = ane_out_dir;
            if (ane_format != "auto" && !ane_format.empty()) {
                lo.format = ane_format;
            } else if (ane_tag != "auto" && !ane_tag.empty() && is_ane_linear_format(ane_tag)) {
                lo.format = ane_tag;
            } else if (auto env_fmt = options::get_string(options::OptionId::Qwen4AneFormat)) {
                lo.format = *env_fmt;
            } else {
                lo.format = is_h16_or_newer_ane_arch(detect_ane_arch()) ? "w8a8" : "f16";
            }
            lo.rows = ane_rows_explicit ? ane_rows : 256;
            lo.workers = ane_workers;
            lo.packs = std::move(lp);
            AneBuildResult r = build_ane_linear_packs(lo);
            if (!r.ok) {
                std::fprintf(stderr, "Error: %s\n", r.error.c_str());
                return 1;
            }
            return 0;
        }
        std::fprintf(stderr,
                     "Note: `mometal build-ane` builds Qwen4 input-projection linear packs only.\n"
                     "Universal BlockGraphModel architectures (dense SwiGLU/GeGLU and MoE shared experts) "
                     "build FWHT-W8A8 ANE-Split v2 bundles automatically on demand via `--ane-split auto`.\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what());
        return 1;
    }
}

void Cli::prepare_ane_models() {
    ScopedAutoreleasePool arp;
    auto is_dir_safe = [](const std::string& p) {
        std::error_code ec;
        return std::filesystem::is_directory(p, ec) && !ec;
    };
    // When --ane-models <dir> is given with --ane-tag auto, auto-detect Qwen4 linear packs L0_in_<fmt>.mlmodelc.
    if (!ane_models_dir.empty() && ane_models_dir != "auto" &&
        ane_models_dir != "off" && ane_models_dir != "none" &&
        (ane_tag == "auto" || ane_tag.empty()) && is_dir_safe(ane_models_dir)) {
        std::string detected_tag;
        if (auto env_fmt = options::get_string(options::OptionId::Qwen4AneFormat);
            env_fmt.has_value() && is_ane_linear_format(*env_fmt) &&
            is_dir_safe(ane_models_dir + "/L0_in_" + *env_fmt + ".mlmodelc")) {
            detected_tag = *env_fmt;
        } else {
            const bool prefer_w8a8 = is_h16_or_newer_ane_arch(mi::detect_ane_arch());
            const char* fmts_h16[3] = {"w8a8", "f16", "i8"};
            const char* fmts_old[3] = {"f16", "w8a8", "i8"};
            for (const char* f : (prefer_w8a8 ? fmts_h16 : fmts_old)) {
                if (is_dir_safe(ane_models_dir + "/L0_in_" + f + ".mlmodelc")) {
                    detected_tag = f;
                    break;
                }
            }
        }
        if (!detected_tag.empty()) {
            ane_tag = detected_tag;
        }
    }
}

// Loads the model, and the tokenizer for the commands that need one, then runs the command.
int Cli::run_command() {
    prepare_ane_models();

    // Apply Wave-4B/5 CLI load-time env overrides before launching any worker thread or load_model().
    if (auto flm = resolved_fast_lmhead_env()) {
        ::setenv("MOMETAL_FAST_LMHEAD", flm->c_str(), 1);
    }
    if (auto qm = resolved_qtip_moe_env()) {
        ::setenv("MOMETAL_QTIP_MOE", qm->c_str(), 1);
    }

    const bool need_tokenizer = (cmd == "serve" || cmd == "run" || cmd == "chat" ||
                                 (cmd == "bench" && !bench_synthetic));

    // Load the tokenizer on a second thread while the model initializes.
    if (need_tokenizer) {
        std::string pre_arch;
        try {
            const ModelSourceInfo src = probe_model_source(model_dir);
            if (!src.arch.empty()) {
                pre_arch = src.arch;
            }
        } catch (...) {}
        if (!pre_arch.empty()) {
            tok_started = true;
            tok_thread = std::thread([this, model_dir = model_dir, pre_arch]() {
                try {
                    auto t0 = std::chrono::steady_clock::now();
                    tok.load(model_dir, pre_arch);
                    tok_load_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                } catch (...) {
                    tok_err = std::current_exception();
                }
            });
        }
    }

    // Model initialization runs in its own autorelease scope so temporary framework objects are freed before serving.
    {
        ScopedAutoreleasePool arp;
        rt_ctx = std::make_unique<RuntimeContext>();
        model = rt_ctx->load_model(make_load_config());
    }
    if (ane_unaligned && !invariant_mode) {
        model->set_ane_unaligned(true);
    }
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#endif
    const GpuDeviceSummary gpu = rt_ctx->gpu_summary();
    const ModelInfo& info = model->info();

    std::fprintf(stderr,
        "[mometal] GPU: %s (Apple%d | ~%d cores | ~%.0f GB/s | max working set %.1f GB)\n"
        "[mometal] Model: %s | %s | layers=%d visits=%d | weights=%.2f GB (mmap) | cache=%.2f GB | load=%.1f ms\n",
        gpu.device_name.c_str(),
        gpu.gpu_tier,
        gpu.estimated_gpu_cores,
        gpu.estimated_bandwidth_gbs,
        gpu.recommended_max_working_set_size / (1024.0 * 1024.0 * 1024.0),
        info.arch.c_str(), info.quant_desc.c_str(),
        info.num_layers, info.num_visits,
        info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
        info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
        info.load_time_ms);

    if (cmd == "verify") return verify();
    if (cmd == "eval-ppl") return eval_ppl();
    if (cmd == "bench") return bench();

    // The remaining commands need the tokenizer.
    {
        ScopedAutoreleasePool arp;
        wait_for_tokenizer();
        if (!suffix_dirs.empty()) index_suffix_dirs();
    }
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#endif

    if (cmd == "serve") return serve();
    if (cmd == "run") return run();
    if (cmd == "chat") return chat();

    std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    print_usage();
    return 1;
}

// Joins the tokenizer thread, or loads the tokenizer here when no thread was started.
void Cli::wait_for_tokenizer() {
    const ModelInfo& info = model->info();
    auto tok_t0 = std::chrono::steady_clock::now();
    if (tok_thread.joinable()) tok_thread.join();
    if (tok_err) std::rethrow_exception(tok_err);
    if (!tok_started) {
        tok.load(model_dir, info.arch);
        tok_load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tok_t0).count();
    }
    double wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tok_t0).count();
    std::fprintf(stderr, "[mometal] Tokenizer loaded (%d tokens) in %.1f ms%s\n",
                 tok.vocab_size(), tok_started ? wait_ms : tok_load_ms,
                 tok_started ? " (overlapped)" : "");
}

// --suffix-dir: tokenizes the source and text files under each directory into the suffix cache, up to 2M tokens.
void Cli::index_suffix_dirs() {
        auto st0 = std::chrono::steady_clock::now();
        constexpr size_t kMaxSuffixTokens = 2000000u;
        size_t n_files = 0, n_toks = 0;
        auto is_code_ext = [](std::string ext) -> bool {
            for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            static const char* exts[] = {
                ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".mm", ".m", ".metal",
                ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".sh", ".zsh",
                ".md", ".json", ".toml", ".yaml", ".yml", ".cmake", ".txt", ".swift", ".zig"
            };
            for (const char* e : exts) if (ext == e) return true;
            return false;
        };
        auto is_noisy_file = [](const std::string& fname) -> bool {
            if (fname == "package-lock.json" || fname == "yarn.lock" || fname == "pnpm-lock.yaml") return true;
            if (fname.size() > 7 && fname.compare(fname.size() - 7, 7, ".min.js") == 0) return true;
            if (fname.size() > 8 && fname.compare(fname.size() - 8, 8, ".min.css") == 0) return true;
            return false;
        };
        auto looks_binary = [](const std::string& s) -> bool {
            const size_t probe = std::min<size_t>(s.size(), 4096u);
            if (probe == 0) return true;
            size_t ctrl = 0;
            for (size_t k = 0; k < probe; ++k) {
                const unsigned char c = static_cast<unsigned char>(s[k]);
                if (c == 0u) return true; // a NUL byte means binary or UTF-16
                if (c < 0x20u && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') {
                    ++ctrl;
                }
            }
            return (ctrl * 20u > probe); // more than 5% control bytes
        };
        namespace fs = std::filesystem;
        for (const auto& dir : suffix_dirs) {
            if (n_toks >= kMaxSuffixTokens) break;
            std::error_code ec;
            struct stat dir_st{};
            if (::stat(dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) continue;
            for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                if (n_toks >= kMaxSuffixTokens) break;
                const auto& p = it->path();
                std::string pstr = p.string();
                struct stat lst{};
                if (::lstat(pstr.c_str(), &lst) != 0) continue;
                // Skip every symlink, whether it points to a directory or a file.
                if (S_ISLNK(lst.st_mode)) {
                    it.disable_recursion_pending();
                    continue;
                }
                std::string fname = p.filename().string();
                if (S_ISDIR(lst.st_mode)) {
                    if (fname == ".git" || fname == "build" || fname == "node_modules" ||
                        fname == ".venv" || fname == "__pycache__" || fname == "target" ||
                        fname == "dist" || fname == ".next" || fname == "vendor" ||
                        fname == "third_party" || fname == "Pods" || fname == "DerivedData") {
                        it.disable_recursion_pending();
                    }
                    continue;
                }
                if (!S_ISREG(lst.st_mode)) continue;
                if (lst.st_size <= 0 || static_cast<uint64_t>(lst.st_size) > 262144u) continue;
                if (is_noisy_file(fname)) continue;
                if (!is_code_ext(p.extension().string()) && fname != "CMakeLists.txt" && fname != "Makefile") continue;
                std::ifstream ifs(p, std::ios::binary);
                if (!ifs) continue;
                const size_t fsz = static_cast<size_t>(lst.st_size);
                std::string content(fsz, '\0');
                ifs.read(content.data(), static_cast<std::streamsize>(fsz));
                const std::streamsize got = ifs.gcount();
                if (got <= 0) continue;
                content.resize(static_cast<size_t>(got));
                if (looks_binary(content)) continue;
                auto ids = tok.encode(content, false);
                if (ids.size() >= 4) {
                    const size_t cap_rem = (kMaxSuffixTokens > n_toks) ? (kMaxSuffixTokens - n_toks) : 0u;
                    if (cap_rem < 4u) break;
                    const size_t take = std::min(ids.size(), cap_rem);
                    model->add_suffix_corpus(ids.data(), static_cast<int>(take));
                    ++n_files;
                    n_toks += take;
                    if (n_toks >= kMaxSuffixTokens) break;
                }
            }
            if (n_toks >= kMaxSuffixTokens) break;
        }
        double s_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        std::fprintf(stderr, "[mometal] Indexed suffix corpus: %zu files, %zu tokens in %.1f ms\n",
                     n_files, n_toks, s_ms);
}


int Cli::transcribe_cmd() {
    try {
        ScopedAutoreleasePool arp;
        std::string stt_dir = model_dir;
        if (stt_dir.empty()) {
            for (const char* cand : {"cohere-transcribe-2-nano", "cohere-transcribe-2"}) {
                try {
                    stt_dir = resolve_model_spec(cand, /*require_config=*/true);
                    break;
                } catch (...) {}
            }
            if (stt_dir.empty()) {
                std::fprintf(stderr,
                             "Error: no cached STT model found. Download with:\n"
                             "  mometal pull cohere-transcribe-2-nano\n");
                return 1;
            }
        }

        // Read WAV file into memory
        std::ifstream ifs(stt_audio_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            std::fprintf(stderr, "Error: cannot open audio file: %s\n", stt_audio_path.c_str());
            return 1;
        }
        const std::streamsize fsz = ifs.tellg();
        if (fsz <= 0) {
            std::fprintf(stderr, "Error: audio file is empty: %s\n", stt_audio_path.c_str());
            return 1;
        }
        std::vector<uint8_t> wav_bytes(static_cast<size_t>(fsz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(wav_bytes.data()), fsz)) {
            std::fprintf(stderr, "Error: failed reading audio file: %s\n", stt_audio_path.c_str());
            return 1;
        }

        RuntimeContext rt;
        auto engine = rt.load_stt(stt_dir);
        const SttResult res = engine->transcribe_wav_bytes(
            wav_bytes.data(), wav_bytes.size(), stt_language, stt_mode, max_tokens);

        if (json_output) {
            Json::Object obj;
            obj["text"] = res.text;
            obj["language"] = res.language;
            obj["model"] = res.model_id;
            obj["audio_seconds"] = res.audio_seconds;
            obj["load_ms"] = engine->load_time_ms();
            obj["frontend_ms"] = res.frontend_ms;
            obj["encode_ms"] = res.encode_ms;
            obj["decode_ms"] = res.decode_ms;
            obj["total_ms"] = res.total_ms;
            obj["tokens"] = res.tokens;
            std::printf("%s\n", Json(std::move(obj)).dump().c_str());
        } else {
            std::printf("%s\n", res.text.c_str());
            std::fprintf(stderr,
                         "[stt] %s | %.2fs audio -> %d tok in %.1f ms (fe %.1f, enc %.1f, dec %.1f | load %.0f ms)\n",
                         res.model_id.c_str(), res.audio_seconds, res.tokens, res.total_ms,
                         res.frontend_ms, res.encode_ms, res.decode_ms, engine->load_time_ms());
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        return 1;
    }
}

// mometal serve: the HTTP server.
int Cli::serve() {
    std::string stt_spec = stt_explicit
        ? stt_model
        : options::get_string(options::OptionId::SttModel).value_or(stt_model);
    if (!stt_spec.empty() && stt_spec != "off" && stt_spec != "none") {
        std::string resolved_stt;
        if (stt_spec == "auto") {
            for (const char* cand : {"cohere-transcribe-2-nano", "cohere-transcribe-2"}) {
                try {
                    resolved_stt = resolve_model_spec(cand, /*require_config=*/true);
                    break;
                } catch (...) {}
            }
        } else {
            resolved_stt = resolve_model_spec(stt_spec, /*require_config=*/true);
        }
        if (!resolved_stt.empty() && rt_ctx) {
            ScopedAutoreleasePool arp;
            stt = rt_ctx->load_stt(resolved_stt);
            std::fprintf(stderr, "[mometal] Loaded STT %s (%s, %.1f MiB) in %.0f ms\n",
                         stt->model_id().c_str(), stt->arch().c_str(),
                         static_cast<double>(stt->weight_bytes()) / (1024.0 * 1024.0),
                         stt->load_time_ms());
        }
    }

    ServerConfig srv_cfg;
    srv_cfg.host = host;
    srv_cfg.port = port;
    srv_cfg.model_id = model_name.empty() ? default_model_id(model_dir) : model_name;
    srv_cfg.cache_dir = cache_dir;
    srv_cfg.cache_max_bytes = cache_max_bytes;
    srv_cfg.min_disk_cache_tokens = min_disk_cache_tokens;
    srv_cfg.enable_keep_warm = enable_keep_warm;
    srv_cfg.cors_origin = cors_origin;
    srv_cfg.api_key = api_key;
    srv_cfg.default_effort = effort;
    srv_cfg.strip_attribution = strip_attribution;
    if (has_temp)  srv_cfg.default_temperature = sc.temperature;
    if (has_top_k) srv_cfg.default_top_k = sc.top_k;
    if (has_top_p) srv_cfg.default_top_p = sc.top_p;
    if (has_seed)  srv_cfg.default_seed = sc.seed;
    srv_cfg.parent_pid = parent_pid;
    srv_cfg.vision_sock_path = !vision_sock_path.empty()
        ? vision_sock_path
        : options::get_string(options::OptionId::VisionSock).value_or("");
    srv_cfg.stt = stt.get();
    run_http_server(*model, tok, srv_cfg);
    return 0;
}

// mometal run: one prompt, generated text on stdout.
int Cli::run() {
    const ModelInfo& info = model->info();
    const bool is_inkling = (info.arch == "inkling2");
    auto is_stop_token = [&](int t) -> bool {
        if (is_eos_token(t, info.eos_token_ids)) return true;
        if (is_inkling && tok.decode_token(t, false) == "<|content_model_end_sampling|>") return true;
        return false;
    };
    {
        ScopedAutoreleasePool arp;
        std::vector<int> ids;
        if (!raw_prompt) {
            std::vector<ChatMessage> msgs;
            if (!system_prompt.empty()) msgs.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            msgs.push_back(ChatMessage{"user", prompt, {}, {}, {}, {}, {}});
            ids = tok.encode_chat_template(msgs, true, effort);
        } else {
            ids = tok.encode(prompt, true);
        }
        if (ids.empty()) {
            std::fprintf(stderr, "Empty prompt after tokenization.\n");
            return 1;
        }
        if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
            std::fprintf(stderr, "Error: prompt length %zu exceeds --max-seq %d.\n",
                         ids.size(), info.max_seq_len);
            return 1;
        }

        PrefixCacheManager disk_cache(cache_dir, cache_max_bytes);
        int start_idx = 0;
        double restore_ms = 0.0;
        if (disk_cache.enabled()) {
            auto tr0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            start_idx = disk_cache.try_restore(*model, ids, restored);
            auto tr1 = std::chrono::steady_clock::now();
            if (start_idx > 0) restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        }

        const int eff_smc_particles = resolved_smc_particles();
        const float eff_smc_beta = resolved_smc_beta();
        if (eff_smc_particles != 0 && (eff_smc_particles < 2 || eff_smc_particles > 16)) {
            std::fprintf(stderr, "Error: --smc-particles / MOMETAL_SMC_PARTICLES must be 0 or in 2..16 (got %d).\n",
                         eff_smc_particles);
            return 1;
        }
        if (!std::isfinite(eff_smc_beta) || eff_smc_beta < 0.0f) {
            std::fprintf(stderr, "Error: --smc-beta / MOMETAL_SMC_BETA must be >= 0 (got %g).\n", eff_smc_beta);
            return 1;
        }

        if (eff_smc_particles >= 2) {
            if (!model->supports_batched_decode() || model->max_batch_seqs() < 2) {
                std::fprintf(stderr,
                             "Error: --smc-particles %d requires a model with batched decode support (arch=%s, max_batch_seqs=%d).\n",
                             eff_smc_particles, info.arch.c_str(), model->max_batch_seqs());
                return 1;
            }
            StepStats pf{};
            const int prompt_len = static_cast<int>(ids.size());
            const int prefill_end = prompt_len - 1;
            const size_t min_save_toks = std::max<size_t>(32u, static_cast<size_t>(min_disk_cache_tokens));
            if (start_idx < prefill_end) {
                model->forward(ids.data() + start_idx, prefill_end - start_idx, nullptr, &pf);
                if (disk_cache.enabled() && ids.size() >= min_save_toks) {
                    std::vector<int> prefix_toks(ids.begin(), ids.begin() + prefill_end);
                    disk_cache.save(*model, prefix_toks);
                }
            }

            const int first_tok = ids.back();
            const int actual_np = std::min(eff_smc_particles, std::min(model->max_batch_seqs(), 16));
            SmcRunConfig smc_cfg{};
            smc_cfg.num_particles = eff_smc_particles;
            smc_cfg.temperature   = has_temp ? sc.temperature : 1.0f;
            smc_cfg.twist_beta    = eff_smc_beta;
            smc_cfg.ess_threshold = smc_ess;
            smc_cfg.seed          = sc.seed;
            smc_cfg.max_tokens    = std::min(max_tokens, std::max(0, info.max_seq_len - prompt_len + 1));
            smc_cfg.select_map    = true;

            const SmcRunResult smc_res = run_feynman_kac_smc(*rt_ctx, *model, first_tok, smc_cfg);

            mi::text::OutputFsmConfig run_fsm_cfg{};
            run_fsm_cfg.parse_think_tags = false;
            run_fsm_cfg.parse_think_open = false;
            run_fsm_cfg.parse_tool_calls = false;
            run_fsm_cfg.validate_utf8 = true;
            mi::text::OutputFsm run_fsm(std::move(run_fsm_cfg));
            std::vector<mi::text::OutputEvent> run_evs;
            run_evs.reserve(4);
            auto flush_run_evs = [&]() {
                for (const auto& ev : run_evs) {
                    if (!ev.text.empty()) {
                        std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                    }
                }
                if (!run_evs.empty()) std::fflush(stdout);
                run_evs.clear();
            };
            for (int t : smc_res.best_tokens) {
                if (is_stop_token(t)) break;
                std::string piece = decode_cli_token(tok, t, /*keep_markup=*/true, is_inkling);
                if (!piece.empty()) {
                    run_fsm.feed(piece, run_evs);
                    flush_run_evs();
                }
            }
            run_fsm.flush(run_evs);
            flush_run_evs();
            std::printf("\n");

            const double world_tok_s = (smc_res.elapsed_ms > 0.0)
                ? ((static_cast<double>(actual_np) * static_cast<double>(smc_res.steps)) / (smc_res.elapsed_ms / 1000.0))
                : 0.0;
            std::fprintf(stderr,
                "\n[stats] prefill: %zu tok (cached=%d, rest=%.1fms) in %.1f ms (%.1f tok/s)\n"
                "[smc] N_p=%d beta=%.2f T=%.2f | %.2f ms/step (%.1f world-tok/s, %d steps in %.1f ms) | "
                "logZ=%.3f | PPL=%.3f (NLL=%.4f) | resamples=%d (clones=%d) | mean_ESS=%.2f\n",
                ids.size(), start_idx, restore_ms, pf.gpu_ms,
                (pf.gpu_ms > 0.0) ? ((prefill_end - start_idx) / (pf.gpu_ms / 1000.0)) : 0.0,
                actual_np, smc_cfg.twist_beta, smc_cfg.temperature,
                smc_res.ms_per_step, world_tok_s, smc_res.steps, smc_res.elapsed_ms,
                smc_res.log_z, smc_res.best_ppl, smc_res.best_mean_nll,
                smc_res.resamples, smc_res.total_clones, smc_res.mean_ess);
            return 0;
        }

        Sampler sampler(sc);
        for (int id : ids) sampler.observe(id);

        StepStats pf{};
        int argmax_tok = 0;
        const float* logits = nullptr;
        const size_t min_save_toks = std::max<size_t>(32u, static_cast<size_t>(min_disk_cache_tokens));
        if (disk_cache.enabled() && ids.size() >= min_save_toks && start_idx < static_cast<int>(ids.size()) - 1) {
            int save_len = static_cast<int>(ids.size()) - 1;
            model->forward(ids.data() + start_idx, save_len - start_idx, nullptr, &pf);
            std::vector<int> prefix_toks(ids.begin(), ids.begin() + save_len);
            disk_cache.save(*model, prefix_toks);
            StepStats tail{};
            logits = model->forward(ids.data() + save_len, 1, sampler.is_greedy() ? &argmax_tok : nullptr, &tail);
            pf.gpu_ms += tail.gpu_ms;
        } else {
            logits = model->forward(
                ids.data() + start_idx, static_cast<int>(ids.size()) - start_idx,
                sampler.is_greedy() ? &argmax_tok : nullptr, &pf
            );
        }
        int next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, info.vocab_size);

        int generated = 0;
        int mtp_acc = 0, mtp_dft = 0, mtp_rounds = 0, pld_hits = 0;
        auto t_dec0 = std::chrono::steady_clock::now();

        mi::text::OutputFsmConfig run_fsm_cfg{};
        run_fsm_cfg.parse_think_tags = false;
        run_fsm_cfg.parse_think_open = false;
        run_fsm_cfg.parse_tool_calls = false;
        run_fsm_cfg.validate_utf8 = true;
        mi::text::OutputFsm run_fsm(std::move(run_fsm_cfg));
        std::vector<mi::text::OutputEvent> run_evs;
        run_evs.reserve(4);
        auto flush_run_evs = [&]() {
            for (const auto& ev : run_evs) {
                if (!ev.text.empty()) {
                    std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                }
            }
            if (!run_evs.empty()) std::fflush(stdout);
            run_evs.clear();
        };

        auto emit_tok = [&](int t) -> bool {
            if (is_stop_token(t)) return false;
            std::string piece = decode_cli_token(tok, t, /*keep_markup=*/true, is_inkling);
            if (!piece.empty()) {
                run_fsm.feed(piece, run_evs);
                flush_run_evs();
            }
            ++generated;
            return generated < max_tokens;
        };

        bool keep = (max_tokens > 0) ? emit_tok(next_tok) : false;
        std::vector<int> batch;
        while (keep) {
            if (model->position() >= info.max_seq_len) break;
            sampler.observe(next_tok);
            const int rem_toks = max_tokens - generated;
            const bool allow_spec = (rem_toks >= 2);
            if (allow_spec && sampler.is_greedy() && model->has_mtp()) {
                model->set_max_spec_tokens(rem_toks);
                batch.clear();
                StepStats ms{};
                model->forward_mtp_greedy(next_tok, batch, &ms);
                mtp_acc += ms.mtp_accepted;
                mtp_dft += ms.mtp_drafted;
                pld_hits += ms.pld_hits;
                ++mtp_rounds;
                for (size_t j = 0; j < batch.size(); ++j) {
                    if (j + 1 < batch.size()) sampler.observe(batch[j]);
                    keep = emit_tok(batch[j]);
                    if (!keep) break;
                }
                if (batch.empty()) break;
                next_tok = batch.back();
            } else if (allow_spec && !sampler.is_greedy() && model->supports_mtp_sampled()) {
                model->set_max_spec_tokens(rem_toks);
                batch.clear();
                StepStats ms{};
                model->forward_mtp_sampled(next_tok, sampler, batch, &ms);
                mtp_acc += ms.mtp_accepted;
                mtp_dft += ms.mtp_drafted;
                pld_hits += ms.pld_hits;
                ++mtp_rounds;
                for (size_t j = 0; j < batch.size(); ++j) {
                    keep = emit_tok(batch[j]);
                    if (!keep) break;
                }
                if (batch.empty()) break;
                next_tok = batch.back();
            } else if (sampler.is_greedy()) {
                next_tok = model->forward_greedy(next_tok);
                keep = emit_tok(next_tok);
            } else {
                const float* lg = model->forward(&next_tok, 1);
                next_tok = sampler.sample(lg, info.vocab_size);
                keep = emit_tok(next_tok);
            }
        }
        model->set_max_spec_tokens(0);
        run_fsm.flush(run_evs);
        flush_run_evs();
        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        std::printf("\n");
        std::fprintf(stderr,
            "\n[stats] prefill: %zu tok (cached=%d, rest=%.1fms) in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)",
            ids.size(), start_idx, restore_ms, pf.gpu_ms,
            (pf.gpu_ms > 0.0) ? ((ids.size() - start_idx) / (pf.gpu_ms / 1000.0)) : 0.0,
            generated, dec_s * 1000.0, (generated > 1 && dec_s > 0.0) ? ((generated - 1) / dec_s) : 0.0);
        if (mtp_dft > 0) {
            std::fprintf(stderr, " | spec: %d/%d (%.1f%%, %.2f tok/rnd, pld=%d)",
                         mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft,
                         static_cast<double>(generated - 1) / std::max(1, mtp_rounds), pld_hits);
        }
        std::fprintf(stderr, "\n");
        return 0;
    }
}

// mometal chat: interactive conversation on stdin and stdout.
int Cli::chat() {
    const ModelInfo& info = model->info();
    std::vector<ChatMessage> history;
    if (!system_prompt.empty()) history.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
    std::vector<int> cached_ids;
    size_t sampler_observed_len = 0;
    PrefixCacheManager disk_cache(cache_dir, cache_max_bytes);
    Sampler sampler(sc);
    const bool is_inkling = (info.arch == "inkling2");
    const bool is_thinking_arch =
        (info.arch == "qwen4" || info.arch == "qwen38" || info.arch == "qwen3_5" ||
         info.arch == "qwen3_5_moe" || info.arch == "qwen3" || info.arch == "qwen3_moe" ||
         info.arch == "lfm3" || info.arch == "inkling2");
    auto is_thinking_effort = [](const std::string& eff) {
        std::string lo = eff;
        for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return !(lo.empty() || lo == "none" || lo == "off");
    };
    const bool thinking_enabled = is_thinking_arch && is_thinking_effort(effort);

    std::fprintf(stderr, "Interactive chat started. Type /reset to clear context, /quit to exit.\n");
    std::string line;
    while (true) {
        std::fprintf(stderr, "\n> ");
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            history.clear();
            if (!system_prompt.empty()) history.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            cached_ids.clear();
            sampler_observed_len = 0;
            model->reset();
            model->clear_ram_snapshots();
            sampler.reset(sc.seed);
            std::fprintf(stderr, "[context cleared]\n");
            continue;
        }
        if (line.empty()) continue;

        {
            ScopedAutoreleasePool arp;
            history.push_back(ChatMessage{"user", line, {}, {}, {}, {}, {}});
            std::vector<int> ids = tok.encode_chat_template(history, true, effort);
            if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
                history.pop_back();
                std::fprintf(stderr, "[error: prompt length %zu exceeds --max-seq %d; type /reset to clear context]\n",
                             ids.size(), info.max_seq_len);
                continue;
            }

            int start_idx = 0;
            if (!cached_ids.empty() &&
                cached_ids.size() == static_cast<size_t>(model->position()) &&
                ids.size() > cached_ids.size() &&
                std::equal(cached_ids.begin(), cached_ids.end(), ids.begin())) {
                start_idx = static_cast<int>(cached_ids.size());
            } else {
                // Try a RAM snapshot first, then a reset followed by the disk cache.
                bool ram_hit = false;
                if (ids.size() >= 2) {
                    std::vector<int> restored;
                    int n_ram = model->restore_best_ram_snapshot(ids, restored);
                    if (n_ram > 0 && static_cast<size_t>(n_ram) < ids.size() &&
                        restored.size() == static_cast<size_t>(n_ram) &&
                        n_ram == model->position()) {
                        cached_ids = std::move(restored);
                        start_idx = n_ram;
                        ram_hit = true;
                        if (disk_cache.enabled()) {
                            disk_cache.touch_prefix(*model, cached_ids);
                        }
                    }
                }
                if (!ram_hit) {
                    model->reset();
                    cached_ids.clear();
                    if (disk_cache.enabled()) {
                        std::vector<int> restored;
                        int n_rest = disk_cache.try_restore(*model, ids, restored);
                        if (n_rest > 0 && static_cast<size_t>(n_rest) < ids.size() &&
                            restored.size() == static_cast<size_t>(n_rest) &&
                            n_rest == model->position()) {
                            cached_ids = std::move(restored);
                            start_idx = n_rest;
                        } else if (n_rest > 0 || model->position() != 0) {
                            model->reset();
                        }
                    }
                }
            }

            // The sampler observes the prompt tokens, so --presence-penalty behaves as in run and serve.
            if (static_cast<size_t>(start_idx) < sampler_observed_len) {
                sampler.reset(sc.seed);
                sampler_observed_len = 0;
            }
            for (size_t k = sampler_observed_len; k < ids.size(); ++k) {
                sampler.observe(ids[k]);
            }
            sampler_observed_len = ids.size();

            StepStats pf{};
            int argmax_tok = 0;
            const float* logits = model->forward(
                ids.data() + start_idx, static_cast<int>(ids.size()) - start_idx,
                sampler.is_greedy() ? &argmax_tok : nullptr, &pf
            );
            cached_ids = ids;
            if (cached_ids.size() >= 32 && static_cast<int>(cached_ids.size()) == model->position()) {
                model->save_ram_snapshot(cached_ids, {}, /*pin_priority=*/1);
            }
            const int remaining_ctx = std::max(0, info.max_seq_len - model->position());
            const int eff_max_tokens = std::min(max_tokens, remaining_ctx);
            int next_tok = (eff_max_tokens > 0)
                ? (sampler.is_greedy() ? argmax_tok : sampler.sample(logits, info.vocab_size))
                : 0;

            mi::text::OutputFsmConfig chat_fsm_cfg{};
            chat_fsm_cfg.start_in_reasoning = thinking_enabled;
            chat_fsm_cfg.parse_think_tags = is_thinking_arch && !is_inkling;
            chat_fsm_cfg.parse_think_open = false;
            chat_fsm_cfg.parse_tool_calls = false;
            chat_fsm_cfg.strip_post_think_newlines = is_thinking_arch && !is_inkling;
            chat_fsm_cfg.validate_utf8 = true;
            mi::text::OutputFsm chat_fsm(std::move(chat_fsm_cfg));
            std::vector<mi::text::OutputEvent> chat_evs;
            chat_evs.reserve(4);
            std::string clean_reasoning;
            std::string clean_content;
            int gen = 0;
            int mtp_acc = 0, mtp_dft = 0;
            auto t0 = std::chrono::steady_clock::now();

            auto drain_chat_evs = [&]() {
                bool wrote = false;
                for (const auto& ev : chat_evs) {
                    if (ev.kind == mi::text::OutputEventKind::REASONING_DELTA) {
                        clean_reasoning += ev.text;
                        std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                        wrote = true;
                    } else if (ev.kind == mi::text::OutputEventKind::TEXT_DELTA) {
                        clean_content += ev.text;
                        std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                        wrote = true;
                    }
                }
                if (wrote) std::fflush(stdout);
                chat_evs.clear();
            };

            auto emit_chat = [&](int t, bool* was_emitted = nullptr) -> bool {
                if (was_emitted) *was_emitted = false;
                if (is_eos_token(t, info.eos_token_ids)) return false;
                if (is_inkling) {
                    std::string raw_sp = tok.decode_token(t, false);
                    if (raw_sp == "<|content_model_end_sampling|>") return false;
                    if (raw_sp == "<|content_thinking|>") {
                        chat_fsm.enter_reasoning(chat_evs);
                        drain_chat_evs();
                        ++gen;
                        if (was_emitted) *was_emitted = true;
                        return gen < eff_max_tokens;
                    }
                    if (raw_sp == "<|content_text|>") {
                        chat_fsm.enter_text(chat_evs);
                        drain_chat_evs();
                        ++gen;
                        if (was_emitted) *was_emitted = true;
                        return gen < eff_max_tokens;
                    }
                    if (tok.is_special(t)) {
                        ++gen;
                        if (was_emitted) *was_emitted = true;
                        return gen < eff_max_tokens;
                    }
                    std::string piece = tok.decode_token(t, true);
                    chat_fsm.feed(piece, chat_evs);
                    drain_chat_evs();
                    ++gen;
                    if (was_emitted) *was_emitted = true;
                    return gen < eff_max_tokens;
                }
                std::string piece = decode_cli_token(tok, t, /*keep_markup=*/true, /*is_inkling=*/false);
                if (!piece.empty()) {
                    chat_fsm.feed(piece, chat_evs);
                    drain_chat_evs();
                }
                ++gen;
                if (was_emitted) *was_emitted = true;
                return gen < eff_max_tokens;
            };

            bool keep = (eff_max_tokens > 0) ? emit_chat(next_tok) : false;
            std::vector<int> batch;
            const int spec_max_batch = std::max(8, model->mtp_depth() + 1);
            while (keep) {
                if (model->position() >= info.max_seq_len) break;
                sampler.observe(next_tok);
                const int rem_toks = eff_max_tokens - gen;
                const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                if (allow_spec && sampler.is_greedy() && model->has_mtp()) {
                    model->set_max_spec_tokens(rem_toks);
                    batch.clear();
                    StepStats ms{};
                    model->forward_mtp_greedy(next_tok, batch, &ms);
                    mtp_acc += ms.mtp_accepted;
                    mtp_dft += ms.mtp_drafted;
                    cached_ids.push_back(next_tok);
                    for (size_t j = 0; j < batch.size(); ++j) {
                        if (j + 1 < batch.size()) sampler.observe(batch[j]);
                        bool emitted_j = false;
                        keep = emit_chat(batch[j], &emitted_j);
                        if (emitted_j && j + 1 < batch.size()) cached_ids.push_back(batch[j]);
                        if (!keep) break;
                    }
                    if (batch.empty()) break;
                    next_tok = batch.back();
                } else if (allow_spec && !sampler.is_greedy() && model->supports_mtp_sampled()) {
                    model->set_max_spec_tokens(rem_toks);
                    batch.clear();
                    StepStats ms{};
                    model->forward_mtp_sampled(next_tok, sampler, batch, &ms);
                    mtp_acc += ms.mtp_accepted;
                    mtp_dft += ms.mtp_drafted;
                    cached_ids.push_back(next_tok);
                    for (size_t j = 0; j < batch.size(); ++j) {
                        bool emitted_j = false;
                        keep = emit_chat(batch[j], &emitted_j);
                        if (emitted_j && j + 1 < batch.size()) cached_ids.push_back(batch[j]);
                        if (!keep) break;
                    }
                    if (batch.empty()) break;
                    next_tok = batch.back();
                } else if (sampler.is_greedy()) {
                    cached_ids.push_back(next_tok);
                    next_tok = model->forward_greedy(next_tok);
                    keep = emit_chat(next_tok);
                } else {
                    cached_ids.push_back(next_tok);
                    const float* lg = model->forward(&next_tok, 1);
                    next_tok = sampler.sample(lg, info.vocab_size);
                    keep = emit_chat(next_tok);
                }
            }
            model->set_max_spec_tokens(0);
            chat_fsm.flush(chat_evs);
            drain_chat_evs();
            if (static_cast<int>(cached_ids.size()) != model->position()) {
                cached_ids.clear();
                sampler.reset(sc.seed);
            } else if (cached_ids.size() >= 32) {
                model->save_ram_snapshot(cached_ids, {}, /*pin_priority=*/1);
            }
            const size_t min_chat_save_toks = std::max<size_t>(64u, static_cast<size_t>(min_disk_cache_tokens));
            if (disk_cache.enabled() && cached_ids.size() >= min_chat_save_toks &&
                static_cast<int>(cached_ids.size()) == model->position()) {
                disk_cache.save(*model, cached_ids);
            }
            sampler_observed_len = cached_ids.size();

            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            std::printf("\n");
            std::fprintf(stderr, "[prefill +%d tok in %.0fms | %d tok @ %.1f tok/s",
                         static_cast<int>(ids.size()) - start_idx, pf.gpu_ms, gen,
                         (gen > 1 && dt > 0) ? ((gen - 1) / dt) : 0.0);
            if (mtp_dft > 0) {
                std::fprintf(stderr, " | spec %d/%d", mtp_acc, mtp_dft);
            }
            std::fprintf(stderr, "]\n");

            // Trim edge newlines on reasoning for Qwen chat history parity with the cached prefix.
            if (is_thinking_arch && !is_inkling) {
                size_t a = 0;
                while (a < clean_reasoning.size() && (clean_reasoning[a] == '\n' || clean_reasoning[a] == '\r')) ++a;
                if (a > 0) clean_reasoning.erase(0, a);
                while (!clean_reasoning.empty() && (clean_reasoning.back() == '\n' || clean_reasoning.back() == '\r')) {
                    clean_reasoning.pop_back();
                }
            }
            history.push_back(ChatMessage{"assistant", std::move(clean_content),
                                          is_thinking_arch ? std::move(clean_reasoning) : std::string{},
                                          {}, {}, {}, {}});
        }
    }
    return 0;
}

} // namespace mi

int main(int argc, char** argv) {
    if (argc < 2) {
        mi::print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        mi::print_usage();
        return 0;
    }
    if (cmd == "-V" || cmd == "--version" || cmd == "version") {
        mi::print_version();
        return 0;
    }

    try {
        mi::Cli cli;
        cli.cmd = cmd;
        if (argc > 0 && argv[0]) cli.self_exe_path = argv[0];
        if (!cli.parse_args(argc, argv)) return 1;
        if (cli.show_help) return 0;
        if (cli.checked_metal) {
            mi::checked_metal::set_enabled(true);
        }
        int rc = (cli.cmd == "build-ane") ? cli.build_ane()
               : (cli.cmd == "pull") ? cli.pull_cmd()
               : (cli.cmd == "transcribe") ? cli.transcribe_cmd()
               : (cli.cmd == "doctor") ? cli.doctor()
               : (cli.cmd == "cache") ? cli.cache_cmd()
               : (cli.cmd == "triage") ? cli.triage()
               : (cli.cmd == "router") ? cli.router_cmd()
               : cli.run_command();
        if (!cli.dispatch_log_path.empty()) {
            mi::checked_metal::write_tape_json(cli.dispatch_log_path);
        }
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what());
        return 1;
    }
}
